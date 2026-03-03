"""
Dataset utilities for English to French machine translation.

Covers:
- SentencePiece tokenizer training and loading
- TranslationDataset: returns raw token id tensors (no padding)
- collate_fn: dynamic padding + src_mask + teacher-forcing shift
- build_dataloaders: end-to-end convenience function
"""

import random
from functools import partial
from pathlib import Path
from typing import List, Tuple

import sentencepiece as spm
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader


# Tokenizer

def train_tokenizer(corpus_path, model_prefix, vocab_size=8000,
                    pad_id=0, bos_id=1, eos_id=2, unk_id=3):
    """
    Train a SentencePiece BPE tokenizer on corpus_path.
    Skips training if the model file already exists.
    Returns a loaded SentencePieceProcessor.
    """
    model_file = model_prefix + ".model"
    if not Path(model_file).exists():
        print(f"Training SentencePiece on {corpus_path} ...")
        spm.SentencePieceTrainer.train(
            input=str(corpus_path),
            model_prefix=model_prefix,
            vocab_size=vocab_size,
            model_type="bpe",
            pad_id=pad_id, bos_id=bos_id, eos_id=eos_id, unk_id=unk_id,
            pad_piece="<pad>", bos_piece="<bos>",
            eos_piece="<eos>",
            character_coverage=0.9995,
            input_sentence_size=5_000_000,
            shuffle_input_sentence=True,
        )
        print(f"Saved: {model_file}")
    else:
        print(f"Tokenizer already exists at {model_file}, loading ...")
    tokenizer = spm.SentencePieceProcessor()
    tokenizer.load(model_file)
    print(f"Vocab size: {tokenizer.get_piece_size()}")
    return tokenizer


def load_tokenizer(model_path):
    """Load a pre-trained SentencePiece model from disk."""
    tokenizer = spm.SentencePieceProcessor()
    tokenizer.load(model_path)
    return tokenizer


# Dataset
class TranslationDataset(Dataset):
    """
    Wraps a list of (en, fr) string pairs.
    __getitem__ returns (src_tensor, tgt_tensor) with bos/eos added.
    No padding here -- handled in collate_fn.

    src: [bos, tok1, ..., tokN, eos]
    tgt: [bos, tok1, ..., tokM, eos]
    """
    def __init__(self, pairs, tokenizer, bos_id=1, eos_id=2):
        self.pairs     = pairs
        self.tokenizer = tokenizer
        self.bos_id    = bos_id
        self.eos_id    = eos_id

    def __len__(self):
        return len(self.pairs)

    def __getitem__(self, idx):
        en, fr = self.pairs[idx]
        src = [self.bos_id] + self.tokenizer.encode(en) + [self.eos_id]
        tgt = [self.bos_id] + self.tokenizer.encode(fr) + [self.eos_id]
        return (torch.tensor(src, dtype=torch.long),
                torch.tensor(tgt, dtype=torch.long))


# Collate
def collate_fn(batch, pad_id=0):
    """
    Pads to the longest sequence in the batch (dynamic padding).

    Returns
    -------
    src      : [B, src_len]          encoder input  (bos + tokens + eos)
    tgt_in   : [B, tgt_len]          decoder input  (bos + tokens)
    tgt_out  : [B, tgt_len]          decoder target (tokens + eos)
    src_mask : [B, 1, 1, src_len]    True = real token, False = pad
    """
    src_list, tgt_list = zip(*batch)

    src = nn.utils.rnn.pad_sequence(src_list, batch_first=True, padding_value=pad_id)
    tgt = nn.utils.rnn.pad_sequence(tgt_list, batch_first=True, padding_value=pad_id)

    # For teacher forcing
    tgt_in  = tgt[:, :-1]   # drop eos  -> decoder input
    tgt_out = tgt[:, 1:]    # drop bos  -> decoder target

    src_mask = (src != pad_id).unsqueeze(1).unsqueeze(2)  # [B, 1, 1, src_len]

    return src, tgt_in, tgt_out, src_mask


# Filter and split
def filter_pairs(raw_dataset, tokenizer, max_len=128):
    """
    Keep only pairs where both sides fit within max_len tokens (incl. bos/eos).
    """
    pairs, skipped = [], 0
    for item in raw_dataset:
        en = item["translation"]["en"].strip()
        fr = item["translation"]["fr"].strip()
        if not en or not fr:
            skipped += 1
            continue
        if (len(tokenizer.encode(en)) + 2 <= max_len and
                len(tokenizer.encode(fr)) + 2 <= max_len):
            pairs.append((en, fr))
        else:
            skipped += 1
    print(f"Kept: {len(pairs):,}   Skipped: {skipped:,}")
    return pairs


def split_pairs(pairs, val_size=2000, seed=42):
    random.seed(seed)
    random.shuffle(pairs)
    return pairs[val_size:], pairs[:val_size]  # train, val


# DataLoaders
def build_dataloaders(train_pairs, val_pairs, tokenizer,
                      batch_size=64, pad_id=0, bos_id=1, eos_id=2,
                      num_workers=0, pin_memory=False):
    _collate     = partial(collate_fn, pad_id=pad_id)
    train_ds     = TranslationDataset(train_pairs, tokenizer, bos_id, eos_id)
    val_ds       = TranslationDataset(val_pairs,   tokenizer, bos_id, eos_id)
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True,
                              collate_fn=_collate, num_workers=num_workers,
                              pin_memory=pin_memory)
    val_loader   = DataLoader(val_ds, batch_size=batch_size, shuffle=False,
                              collate_fn=_collate, num_workers=num_workers,
                              pin_memory=pin_memory)
    print(f"Train batches: {len(train_loader):,}   Val batches: {len(val_loader):,}")
    return train_loader, val_loader