"""
Training script for English -> French Transformer.

Usage:
    python train.py
    python train.py --epochs 40 --batch_size 64
    python train.py --resume checkpoints/best_model.pt
"""

import argparse
from dataclasses import asdict
import json
import math
import time
from pathlib import Path

import torch
import torch.nn as nn
from datasets import load_dataset

from config import Config
from data.dataset import train_tokenizer, filter_pairs, split_pairs, build_dataloaders
from src.models.transformer_base import Transformer


class WarmupScheduler(torch.optim.lr_scheduler.LambdaLR):
    """Vaswani et al. 2017 warmup: d_model^-0.5 * min(step^-0.5, step*warmup^-1.5)"""
    def __init__(self, optimizer, d_model, warmup_steps):
        self.d_model = d_model
        self.warmup_steps = warmup_steps
        super().__init__(optimizer, self._lr_lambda)

    def _lr_lambda(self, step):
        step = max(step, 1)
        return (self.d_model ** -0.5) * min(step ** -0.5, step * self.warmup_steps ** -1.5)

def train_epoch(model, loader, optimizer, scheduler, criterion, device, clip):
    model.train()
    total_loss, total_tokens = 0.0, 0
    for src, tgt_in, tgt_out, src_mask in loader:
        src, tgt_in, tgt_out, src_mask = (
            src.to(device), tgt_in.to(device), tgt_out.to(device), src_mask.to(device)
        )
        logits = model(src, tgt_in, src_mask)
        loss = criterion(logits.reshape(-1, logits.size(-1)), tgt_out.reshape(-1))
        optimizer.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), clip)
        optimizer.step()
        scheduler.step()
        n = (tgt_out != 0).sum().item()
        total_loss += loss.item() * n
        total_tokens += n
    return total_loss / total_tokens

@torch.no_grad()
def eval_epoch(model, loader, criterion, device):
    model.eval()
    total_loss, total_tokens = 0.0, 0
    for src, tgt_in, tgt_out, src_mask in loader:
        src, tgt_in, tgt_out, src_mask = (
            src.to(device), tgt_in.to(device), tgt_out.to(device), src_mask.to(device)
        )
        logits = model(src, tgt_in, src_mask)
        loss = criterion(logits.reshape(-1, logits.size(-1)), tgt_out.reshape(-1))
        n = (tgt_out != 0).sum().item()
        total_loss += loss.item() * n
        total_tokens += n
    return total_loss / total_tokens


def main(args):

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    cfg = Config()
    print(f"Device: {device}")
    for key in ["data_dir", "tokenizer_dir", "checkpoint_dir"]:
        getattr(cfg, key).mkdir(parents=True, exist_ok=True)
    torch.manual_seed(cfg.seed)

    corpus_path = cfg.data_dir / "corpus.txt"
    sp_prefix   = str(cfg.tokenizer_dir / "spm_enfr")

    print("Loading dataset ...")
    raw = load_dataset("Helsinki-NLP/opus_books", "en-fr", split="train")

    if not corpus_path.exists():
        print("Writing corpus.txt ...")
        with open(corpus_path, "w", encoding="utf-8") as f:
            for item in raw:
                en = item["translation"]["en"].strip()
                fr = item["translation"]["fr"].strip()
                if en and fr:
                    f.write(en + "\n")
                    f.write(fr + "\n")

    # Train tokenizer
    tokenizer = train_tokenizer(
        corpus_path, sp_prefix, vocab_size=cfg.vocab_size,
        pad_id=cfg.pad_id, bos_id=cfg.bos_id,
        eos_id=cfg.eos_id, unk_id=cfg.unk_id,
    )

    # Filter data based max_len
    pairs = filter_pairs(raw, tokenizer, cfg.max_len)

    # Split in train, test
    train_pairs, val_pairs = split_pairs(pairs, cfg.val_size, cfg.seed)

    # Set dataloader
    train_loader, val_loader = build_dataloaders(
        train_pairs, val_pairs, tokenizer,
        batch_size=args.batch_size, pad_id=cfg.pad_id,
        bos_id=cfg.bos_id, eos_id=cfg.eos_id,
        pin_memory=(device.type == "cuda"),
    )

    # Instantiate model
    model = Transformer(
        vocab_size=cfg.vocab_size, num_layers=cfg.num_layers,
        heads=cfg.heads, d_model=cfg.d_model,
        d_ff=cfg.d_ff, dropout=cfg.dropout,
    ).to(device)
    print(f"Parameters: {sum(p.numel() for p in model.parameters() if p.requires_grad):,}")
    
    # Loss and optimizer
    criterion = nn.CrossEntropyLoss(ignore_index=cfg.pad_id,
                                    label_smoothing=cfg.label_smoothing)
    optimizer = torch.optim.Adam(model.parameters(), lr=1.0, betas=(0.9, 0.98), eps=1e-9)
    scheduler = WarmupScheduler(optimizer, cfg.d_model, cfg.warmup_steps)

    start_epoch, best_val_loss = 1, float("inf")
    history = {"train_loss": [], "val_loss": [], "lr": []}

    if args.resume and Path(args.resume).exists():
        print(f"Resuming from {args.resume} ...")
        ckpt = torch.load(args.resume, map_location=device)
        model.load_state_dict(ckpt["model_state"])
        optimizer.load_state_dict(ckpt["optim_state"])
        start_epoch, best_val_loss = ckpt["epoch"] + 1, ckpt["val_loss"]

    # Training loop
    for epoch in range(start_epoch, args.epochs + 1):
        t0 = time.time()
        train_loss = train_epoch(model, train_loader, optimizer, scheduler,
                                 criterion, device, cfg.clip_grad)
        val_loss   = eval_epoch(model, val_loader, criterion, device)
        lr         = scheduler.get_last_lr()[0]

        history["train_loss"].append(train_loss)
        history["val_loss"].append(val_loss)
        history["lr"].append(lr)

        print(f"Epoch {epoch:02d}/{args.epochs} | train={train_loss:.4f} | "
              f"val={val_loss:.4f} | ppl={math.exp(val_loss):.2f} | "
              f"lr={lr:.2e} | {time.time()-t0:.0f}s")

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            torch.save({
                "epoch": epoch, "model_state": model.state_dict(),
                "optim_state": optimizer.state_dict(), "val_loss": val_loss,
                "cfg": {k: str(v) if isinstance(v, Path) else v for k, v in cfg.to_dict_with_path_str().items()},
            }, cfg.checkpoint_dir / "best_model.pt")
            print(f"  Saved best checkpoint (val={val_loss:.4f})")

    with open(cfg.checkpoint_dir / "history.json", "w") as f:
        json.dump(history, f, indent=2)
    print("Training complete.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    cfg = Config()
    parser.add_argument("--epochs",     type=int,  default=cfg.epochs)
    parser.add_argument("--batch_size", type=int,  default=cfg.batch_size)
    parser.add_argument("--resume",     type=str,  default=None)
    main(parser.parse_args())