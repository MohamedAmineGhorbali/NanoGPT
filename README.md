# NanoGPT

A character-level language model project inspired by Andrej Karpathy’s GPT tutorial. It includes a simple bigram model and a small GPT-style Transformer, trained on `input.txt`.

`input.txt` is Karpathy’s Tiny Shakespeare dataset, sourced from [karpathy/char-rnn](https://github.com/karpathy/char-rnn/blob/master/data/tinyshakespeare/input.txt).

## Run

Install PyTorch, then run either model:

```bash
python bigram.py
python model.py
```

Each script trains the model and prints generated text.
