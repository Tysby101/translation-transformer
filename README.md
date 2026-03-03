# English → French Machine Translation

A complete sequence-to-sequence Transformer built from scratch in PyTorch, trained on the [Helsinki-NLP/opus_books](https://huggingface.co/datasets/Helsinki-NLP/opus_books) en-fr corpus.

**BLEU: 21.3** on the validation set (4-layer, 256d model, ~7M parameters).

---

## Results
Input: The sun is shining and the sky is blue.

| Decoding | Example output |
|----------|---------------|
| Greedy | *Le soleil brillait et le ciel est bleu.* |
| Top-p | *L'aube est brillante, comme le ciel est bleu.* |
| Top-k | *Le soleil, éclatant, est bleu.* |

---

## Architecture

Standard encoder-decoder Transformer (Vaswani et al., 2017) implemented from scratch:

- Scaled Dot-Product Attention with causal masking
- Multi-Head Attention (encoder self-attention, decoder self-attention + cross-attention)
- Positional Encoding (sinusoidal)
- Post-LN residual connections
- **Three-way weight tying**: encoder embedding = decoder embedding = output projection (Press & Wolf, 2017)
- Warmup learning rate schedule

| Hyperparameter | Value |
|---|---|
| d_model | 256 |
| d_ff | 512 |
| num_layers | 4 |
| heads | 8 |
| vocab_size | 8000 (shared BPE) |
| max_len | 128 |
| Parameters | ~7M |

---

## Project Structure

```
mt_transformer/
├── config.py           # all hyperparameters and paths
├── train.py            # training loop, warmup scheduler, checkpointing
├── inference.py        # translate(), BLEU evaluation, CLI
├── src/
│   ├── __init__.py
│   ├── models/
│   │   ├── __init__.py
│   │   └── transformer_base.py  # full model: attention, encoder, decoder, decoding
│   └── layers/
│       ├── __init__.py
│       ├── attention.py
│       ├── feedforward.py
│       ├── transformer_decoder.py
│       └── ... (other components)
├── data/
│   └── dataset.py      # tokenizer training, Dataset, collate_fn, DataLoaders
├── tokenizer/          # saved SentencePiece .model and .vocab files
├── checkpoints/        # best_model.pt, history.json, training_curves.png
└── notebooks/
    └── machine_translation.ipynb  # exploration notebook

```

---

## Quickstart

```bash
# Install dependencies
uv sync

# Train
python train.py

# Translate a sentence
python inference.py --sentence "The sun is shining and the sky is blue."

# Compute BLEU
python inference.py --bleu --bleu_n 500

# Use sampling
python inference.py --sentence "She opened the book." --method top_p
```

---

## Dataset

[Helsinki-NLP/opus_books](https://huggingface.co/datasets/Helsinki-NLP/opus_books) en-fr split:
- ~130k sentence pairs (literary texts)
- Filtered to max 128 tokens per side → ~120k pairs kept
- 2000 pairs reserved for validation
- Shared BPE vocabulary (8000 tokens) trained with SentencePiece

---

## References

- Vaswani et al. (2017) — [Attention Is All You Need](https://arxiv.org/abs/1706.03762)
- Press & Wolf (2017) — [Using the Output Embedding to Improve Language Models](https://arxiv.org/abs/1608.05859)