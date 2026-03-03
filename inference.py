"""
Inference and BLEU evaluation for English -> French Transformer.

Usage:
    python inference.py --sentence "The sun is shining."
    python inference.py --method top_p --bleu
    python inference.py --bleu --bleu_n 1000
"""

import argparse
import torch
import sacrebleu
from datasets import load_dataset

from config import Config
from data.dataset import load_tokenizer, filter_pairs, split_pairs
from src.models.transformer_base import Transformer


@torch.no_grad()
def translate(sentence, model, tokenizer, device,
              max_len=128, method="greedy", **kwargs):
    """Translate a single English sentence to French."""
    model.eval()
    bos_id = Config.bos_id
    eos_id = Config.eos_id
    pad_id = Config.pad_id

    src_ids  = [bos_id] + tokenizer.encode(sentence) + [eos_id]
    src      = torch.tensor(src_ids, dtype=torch.long).unsqueeze(0).to(device)
    src_mask = (src != pad_id).unsqueeze(1).unsqueeze(2).to(device)

    generated = model.generate(
        src=src, src_mask=src_mask, max_len=max_len,
        start_token=bos_id, end_token=eos_id,
        method=method, **kwargs,
    )

    ids = generated[0].tolist()
    if ids and ids[0] == bos_id:
        ids = ids[1:]
    if eos_id in ids:
        ids = ids[:ids.index(eos_id)]
    return tokenizer.decode(ids)


def compute_bleu(model, tokenizer, val_pairs, device, n=500, method="greedy"):
    """Compute corpus BLEU on the first n validation pairs."""
    hypotheses, references = [], []
    for en, fr in val_pairs[:n]:
        hypotheses.append(translate(en, model, tokenizer, device, method=method))
        references.append(fr)
    bleu = sacrebleu.corpus_bleu(hypotheses, [references])
    return bleu, hypotheses, references


def load_model(device):
    model = Transformer(
        vocab_size=Config.vocab_size,
        num_layers=Config.num_layers,
        heads=Config.heads,
        d_model=Config.d_model,
        d_ff=Config.d_ff,
        dropout=Config.dropout,
    ).to(device)
    ckpt_path = Config.checkpoint_dir / "best_model.pt"
    ckpt = torch.load(ckpt_path, map_location=device)
    model.load_state_dict(ckpt["model_state"])
    epoch    = ckpt["epoch"]
    val_loss = ckpt["val_loss"]
    print(f"Loaded checkpoint  epoch={epoch}  val_loss={val_loss:.4f}")
    return model


def main(args):
    device    = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tokenizer = load_tokenizer(str(Config.tokenizer_dir / "spm_enfr.model"))
    model     = load_model(device)

    if args.sentence:
        pred = translate(args.sentence, model, tokenizer, device, method=args.method)
        print(f"EN : {args.sentence}")
        print(f"FR : {pred}")

    if args.bleu:
        print(f"\nComputing BLEU  n={args.bleu_n}  method={args.method} ...")
        raw = load_dataset("Helsinki-NLP/opus_books", "en-fr", split="train")
        pairs = filter_pairs(raw, tokenizer, Config.max_len)
        _, val_pairs = split_pairs(pairs, Config.val_size, Config.seed)
        bleu, hyps, refs = compute_bleu(
            model, tokenizer, val_pairs, device,
            n=args.bleu_n, method=args.method,
        )
        print(f"BLEU: {bleu.score:.2f}")
        print(bleu)
        print("\nSample translations:")
        print(f"{'EN':<45}  {'REF':<40}  PRED")
        print("-" * 130)
        for (en, _), ref, hyp in zip(val_pairs[:8], refs[:8], hyps[:8]):
            print(f"{en[:43]:<45}  {ref[:38]:<40}  {hyp[:43]}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="MT Inference")
    parser.add_argument("--sentence", type=str, default=None,
                        help="Single sentence to translate")
    parser.add_argument("--method",   type=str, default="greedy",
                        choices=["greedy", "top_k", "top_p"],
                        help="Decoding method")
    parser.add_argument("--bleu",     action="store_true",
                        help="Compute BLEU on validation set")
    parser.add_argument("--bleu_n",   type=int, default=2000,
                        help="Number of validation pairs for BLEU")
    main(parser.parse_args())