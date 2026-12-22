
from pathlib import Path

import torch
import torch.nn as nn
from torch.nn import functional as F


# ============================================================
# 1. Configuration
# ============================================================

torch.manual_seed(1337)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

batch_size = 32
block_size = 8
learning_rate = 1e-3

max_iters = 10_000
eval_interval = 1_000
eval_iters = 200

print(f"Using device: {device}")


# ============================================================
# 2. Load and prepare dataset
# ============================================================

# Assumes input.txt is in the same directory as this script.
input_path = Path(__file__).resolve().parent / "input.txt"

with open(input_path, "r", encoding="utf-8") as f:
    text = f.read()

print(f"Dataset length: {len(text):,} characters")

# Build character vocabulary
chars = sorted(set(text))
vocab_size = len(chars)

print(f"Vocabulary size: {vocab_size}")

# Character <-> integer mappings
stoi = {ch: i for i, ch in enumerate(chars)}
itos = {i: ch for i, ch in enumerate(chars)}

def encode(s):
    return [stoi[c] for c in s]

def decode(indices):
    return "".join(itos[i] for i in indices)


# Encode the entire dataset
data = torch.tensor(encode(text), dtype=torch.long)

# Train / validation split
split_index = int(0.9 * len(data))

train_data = data[:split_index].to(device)
val_data = data[split_index:].to(device)

if len(train_data) <= block_size or len(val_data) <= block_size:
    raise ValueError("Dataset is too small for the selected block_size.")

print(f"Training characters: {len(train_data):,}")
print(f"Validation characters: {len(val_data):,}")


# ============================================================
# 3. Batch generation
# ============================================================

def get_batch(split):
    data_split = train_data if split == "train" else val_data

    # Random starting positions
    ix = torch.randint(
        len(data_split) - block_size,
        (batch_size,),
        device=device
    )

    # Consecutive positions for each sequence
    offsets = torch.arange(block_size, device=device)

    # Inputs and next-character targets
    x = data_split[ix[:, None] + offsets]
    y = data_split[ix[:, None] + offsets + 1]

    return x, y


# ============================================================
# 4. Bigram language model
# ============================================================

class BigramLanguageModel(nn.Module):

    def __init__(self, vocab_size):
        super().__init__()

        # Each character directly retrieves next-character logits
        self.token_embedding_table = nn.Embedding(
            vocab_size,
            vocab_size
        )

    def forward(self, idx, targets=None):

        # idx: (B, T)
        # logits: (B, T, C)
        logits = self.token_embedding_table(idx)

        loss = None

        if targets is not None:
            B, T, C = logits.shape

            # Flatten batch and time dimensions for cross-entropy
            logits_flat = logits.reshape(B * T, C)
            targets_flat = targets.reshape(B * T)

            loss = F.cross_entropy(logits_flat, targets_flat)

        # Always return logits in their original (B, T, C) shape
        return logits, loss

    @torch.no_grad()
    def generate(self, idx, max_new_tokens):

        for _ in range(max_new_tokens):

            # Forward pass
            logits, _ = self(idx)

            # Keep only the last time step
            logits = logits[:, -1, :]

            # Convert logits into probabilities
            probs = F.softmax(logits, dim=-1)

            # Sample the next character
            idx_next = torch.multinomial(probs, num_samples=1)

            # Append it to the sequence
            idx = torch.cat((idx, idx_next), dim=1)

        return idx


# ============================================================
# 5. Model initialization
# ============================================================

model = BigramLanguageModel(vocab_size).to(device)

print(f"Model parameters: {sum(p.numel() for p in model.parameters()):,}")


# ============================================================
# 6. Loss evaluation
# ============================================================

@torch.no_grad()
def estimate_loss():

    model.eval()

    results = {}

    for split in ["train", "val"]:

        losses = torch.zeros(eval_iters)

        for k in range(eval_iters):

            xb, yb = get_batch(split)

            logits, loss = model(xb, yb)

            losses[k] = loss.item()

        results[split] = losses.mean().item()

    model.train()

    return results


# ============================================================
# 7. Training
# ============================================================

optimizer = torch.optim.AdamW(
    model.parameters(),
    lr=learning_rate
)

for step in range(max_iters):

    # Periodically evaluate training and validation loss
    if step % eval_interval == 0 or step == max_iters - 1:

        losses = estimate_loss()

        print(
            f"Step {step:5d} | "
            f"Train loss: {losses['train']:.4f} | "
            f"Val loss: {losses['val']:.4f}"
        )

    # Sample a training batch
    xb, yb = get_batch("train")

    # Forward pass and loss
    logits, loss = model(xb, yb)

    # Backpropagation and optimization
    optimizer.zero_grad(set_to_none=True)
    loss.backward()
    optimizer.step()


# ============================================================
# 8. Generate text
# ============================================================

model.eval()

context = torch.zeros((1, 1), dtype=torch.long, device=device)

generated = model.generate(
    idx=context,
    max_new_tokens=500
)

print("\nGenerated text:\n")
print(decode(generated[0].tolist()))
