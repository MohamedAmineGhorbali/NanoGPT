
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F


# ============================================================
# 0. CONFIGURATION
# ============================================================

torch.manual_seed(1337)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

BATCH_SIZE = 16
BLOCK_SIZE = 128
MAX_ITERS = 5000
EVAL_INTERVAL = 500
EVAL_ITERS = 100
LEARNING_RATE = 3e-4

N_EMBED = 128
N_HEAD = 4
N_LAYER = 4
DROPOUT = 0.1

print(f"Using device: {device}")


# ============================================================
# 1. DATASET
# ============================================================

# Load the same input.txt used by the Bigram model.
input_path = Path(__file__).resolve().parent / "input.txt"

with open(input_path, "r", encoding="utf-8") as f:
    text = f.read()

print("Dataset length:", len(text), "characters")

# Character-level tokenizer.
chars = sorted(list(set(text)))
vocab_size = len(chars)

stoi = {ch: i for i, ch in enumerate(chars)}
itos = {i: ch for i, ch in enumerate(chars)}

encode = lambda s: [stoi[c] for c in s]
decode = lambda l: "".join([itos[i] for i in l])

print("Vocabulary size:", vocab_size)

# Convert the entire dataset into token IDs.
data = torch.tensor(encode(text), dtype=torch.long)

# Split into training and validation datasets.
n = int(0.9 * len(data))

train_data = data[:n]
val_data = data[n:]

print("Training tokens:", len(train_data))
print("Validation tokens:", len(val_data))


# ============================================================
# 2. BATCH GENERATION
# ============================================================

def get_batch(split):
    """
    Generate a random batch of input sequences and targets.

    x contains the input tokens.
    y contains the same sequences shifted one position forward.

    Example:

        x = [The, cat, sat]
        y = [cat, sat, down]

    The model learns to predict the next character.
    """

    data_split = train_data if split == "train" else val_data

    # Random starting positions.
    ix = torch.randint(
        len(data_split) - BLOCK_SIZE,
        (BATCH_SIZE,)
    )

    # Create consecutive positions for each sequence.
    offsets = torch.arange(BLOCK_SIZE)

    # Input sequences.
    x = data_split[ix[:, None] + offsets]

    # Targets are shifted one character forward.
    y = data_split[ix[:, None] + offsets + 1]

    # Move batches to the selected device.
    x = x.to(device)
    y = y.to(device)

    return x, y


# ============================================================
# 3. SINGLE ATTENTION HEAD
# ============================================================

class Head(nn.Module):
    """
    One head of causal self-attention.

    Each token:
    1. Produces a Query, Key and Value vector.
    2. Compares its Query against all Keys.
    3. Converts scores into attention weights.
    4. Uses those weights to combine Values.

    Causal masking prevents tokens from looking at future tokens.
    """

    def __init__(self, head_size):
        super().__init__()

        self.key = nn.Linear(N_EMBED, head_size, bias=False)
        self.query = nn.Linear(N_EMBED, head_size, bias=False)
        self.value = nn.Linear(N_EMBED, head_size, bias=False)

        # Lower triangular causal mask.
        self.register_buffer(
            "tril",
            torch.tril(torch.ones(BLOCK_SIZE, BLOCK_SIZE))
        )

        self.dropout = nn.Dropout(DROPOUT)

    def forward(self, x):

        # x: (B, T, C)
        B, T, C = x.shape

        # Generate Keys and Queries.
        k = self.key(x)       # (B, T, head_size)
        q = self.query(x)     # (B, T, head_size)

        # Calculate Query-Key dot products.
        wei = q @ k.transpose(-2, -1)

        # Scale attention scores.
        wei = wei * k.shape[-1] ** -0.5

        # Prevent tokens from looking at future positions.
        wei = wei.masked_fill(
            self.tril[:T, :T] == 0,
            float("-inf")
        )

        # Convert scores into attention probabilities.
        wei = F.softmax(wei, dim=-1)

        # Apply dropout to attention weights.
        wei = self.dropout(wei)

        # Generate Values.
        v = self.value(x)

        # Weighted aggregation of Values.
        out = wei @ v

        return out


# ============================================================
# 4. MULTI-HEAD ATTENTION
# ============================================================

class MultiHeadAttention(nn.Module):
    """
    Runs multiple independent attention heads in parallel.
    """

    def __init__(self, num_heads, head_size):
        super().__init__()

        self.heads = nn.ModuleList([
            Head(head_size) for _ in range(num_heads)
        ])

        # Combine all attention head outputs.
        self.proj = nn.Linear(num_heads * head_size, N_EMBED)

        self.dropout = nn.Dropout(DROPOUT)

    def forward(self, x):

        # Run every attention head.
        out = torch.cat(
            [head(x) for head in self.heads],
            dim=-1
        )

        # Project back to embedding dimension.
        out = self.proj(out)

        out = self.dropout(out)

        return out


# ============================================================
# 5. FEED-FORWARD NETWORK
# ============================================================

class FeedForward(nn.Module):
    """
    Processes each token representation independently.

    Attention exchanges information between tokens.
    FeedForward transforms the resulting representations.
    """

    def __init__(self):
        super().__init__()

        self.net = nn.Sequential(
            nn.Linear(N_EMBED, 4 * N_EMBED),
            nn.ReLU(),
            nn.Linear(4 * N_EMBED, N_EMBED),
            nn.Dropout(DROPOUT)
        )

    def forward(self, x):
        return self.net(x)


# ============================================================
# 6. TRANSFORMER BLOCK
# ============================================================

class Block(nn.Module):
    """
    One Transformer block.

    Contains:
    - Multi-head self-attention.
    - Feed-forward network.
    - Layer normalization.
    - Residual connections.
    """

    def __init__(self):
        super().__init__()

        head_size = N_EMBED // N_HEAD

        self.sa = MultiHeadAttention(N_HEAD, head_size)
        self.ffwd = FeedForward()

        self.ln1 = nn.LayerNorm(N_EMBED)
        self.ln2 = nn.LayerNorm(N_EMBED)

    def forward(self, x):

        # Attention + residual connection.
        x = x + self.sa(self.ln1(x))

        # Feed-forward + residual connection.
        x = x + self.ffwd(self.ln2(x))

        return x


# ============================================================
# 7. COMPLETE GPT LANGUAGE MODEL
# ============================================================

class GPTLanguageModel(nn.Module):
    """
    Decoder-only GPT architecture.

    Token embeddings
        +
    Positional embeddings
        |
    Transformer blocks
        |
    Final LayerNorm
        |
    Vocabulary logits
    """

    def __init__(self, vocab_size):
        super().__init__()

        # Token embeddings.
        self.token_embedding_table = nn.Embedding(
            vocab_size, N_EMBED
        )

        # Positional embeddings.
        self.position_embedding_table = nn.Embedding(
            BLOCK_SIZE, N_EMBED
        )

        # Stack Transformer blocks.
        self.blocks = nn.Sequential(
            *[Block() for _ in range(N_LAYER)]
        )

        # Final normalization.
        self.ln_f = nn.LayerNorm(N_EMBED)

        # Predict vocabulary logits.
        self.lm_head = nn.Linear(N_EMBED, vocab_size)

        # Initialize weights.
        self.apply(self._init_weights)

    def _init_weights(self, module):

        if isinstance(module, nn.Linear):
            nn.init.normal_(
                module.weight,
                mean=0.0,
                std=0.02
            )

            if module.bias is not None:
                nn.init.zeros_(module.bias)

        elif isinstance(module, nn.Embedding):
            nn.init.normal_(
                module.weight,
                mean=0.0,
                std=0.02
            )

    def forward(self, idx, targets=None):

        # idx: (B, T)
        B, T = idx.shape

        # Token embeddings: (B, T, N_EMBED)
        tok_emb = self.token_embedding_table(idx)

        # Positional embeddings: (T, N_EMBED)
        pos_emb = self.position_embedding_table(
            torch.arange(T, device=idx.device)
        )

        # Add token identity and positional information.
        x = tok_emb + pos_emb

        # Transformer blocks.
        x = self.blocks(x)

        # Final normalization.
        x = self.ln_f(x)

        # Vocabulary logits: (B, T, vocab_size)
        logits = self.lm_head(x)

        loss = None

        if targets is not None:

            # Flatten batch and time dimensions.
            B, T, C = logits.shape

            logits_flat = logits.reshape(B * T, C)
            targets_flat = targets.reshape(B * T)

            # Cross-entropy loss.
            loss = F.cross_entropy(
                logits_flat,
                targets_flat
            )

        return logits, loss

    @torch.no_grad()
    def generate(self, idx, max_new_tokens):

        """
        Autoregressive text generation.

        Predict one token at a time and append it to the context.
        """

        for _ in range(max_new_tokens):

            # Keep only the latest BLOCK_SIZE tokens.
            idx_cond = idx[:, -BLOCK_SIZE:]

            # Forward pass.
            logits, loss = self(idx_cond)

            # Select the final time step.
            logits = logits[:, -1, :]

            # Convert logits into probabilities.
            probs = F.softmax(logits, dim=-1)

            # Sample the next token.
            idx_next = torch.multinomial(
                probs,
                num_samples=1
            )

            # Append the new token.
            idx = torch.cat((idx, idx_next), dim=1)

        return idx


# ============================================================
# 8. EVALUATION
# ============================================================

@torch.no_grad()
def estimate_loss():
    """
    Estimate average loss on training and validation data.

    No gradients are calculated and no weights are updated.
    """

    model.eval()

    results = {}

    for split in ["train", "val"]:

        losses = torch.zeros(EVAL_ITERS)

        for k in range(EVAL_ITERS):

            xb, yb = get_batch(split)

            logits, loss = model(xb, yb)

            losses[k] = loss.item()

        results[split] = losses.mean().item()

    model.train()

    return results


# ============================================================
# 9. MODEL INITIALIZATION
# ============================================================

model = GPTLanguageModel(vocab_size).to(device)

# Number of trainable parameters.
num_params = sum(
    p.numel() for p in model.parameters()
    if p.requires_grad
)

print(f"Model parameters: {num_params:,}")

# AdamW optimizer.
optimizer = torch.optim.AdamW(
    model.parameters(),
    lr=LEARNING_RATE
)


# ============================================================
# 10. TRAINING LOOP
# ============================================================

print("\nStarting training...\n")

for step in range(MAX_ITERS):

    # Evaluate training and validation loss periodically.
    if step % EVAL_INTERVAL == 0 or step == MAX_ITERS - 1:

        losses = estimate_loss()

        print(
            f"Step {step:5d} | "
            f"Train loss: {losses['train']:.4f} | "
            f"Validation loss: {losses['val']:.4f}"
        )

    # Get a random training batch.
    xb, yb = get_batch("train")

    # Forward pass.
    logits, loss = model(xb, yb)

    # Clear previous gradients.
    optimizer.zero_grad(set_to_none=True)

    # Backpropagation.
    loss.backward()

    # Update model parameters.
    optimizer.step()


# ============================================================
# 11. FINAL EVALUATION
# ============================================================

final_losses = estimate_loss()

print("\nTraining completed.")
print(f"Final training loss:   {final_losses['train']:.4f}")
print(f"Final validation loss: {final_losses['val']:.4f}")


# ============================================================
# 12. TEXT GENERATION
# ============================================================

model.eval()

# Start generation with token ID 0.
context = torch.zeros((1, 1), dtype=torch.long, device=device)

generated_tokens = model.generate(
    context,
    max_new_tokens=500
)

generated_text = decode(generated_tokens[0].tolist())

print("\nGenerated text:\n")
print(generated_text)
