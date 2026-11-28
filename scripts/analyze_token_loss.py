"""Which Italian tokens get easier? Per-token loss of several checkpoints, grouped by token type.

Planned analysis of the proposal ("Analyses planned in advance"). For each checkpoint the
full-vocabulary next-token loss of every predicted token in the first --sequences windows of
2,048 tokens of the Italian dev set is computed (same windows as scripts/evaluate_loss_ita.py),
then averaged per token category:

- byte_fragment: the token alone is not valid UTF-8 (a piece of a multi-byte character, e.g. half
  of an accented letter: 57% of accented letters are split across tokens, notes/tokenizer_stats.md);
- in_accented_word: every token of a word that contains an Italian accented letter
  (à è é ì í î ò ó ù ú), however the word is split;
- in_function_word: every token of an Italian article, preposition (simple and articulated),
  conjunction or clitic (list below). Word-level on purpose: the English-trained tokenizer splits
  36 of these 69 words, e.g. "della" -> " d" + "ella", "una" -> " un" + "a". Words are the text
  between whitespace, compared in lower case without surrounding punctuation; elided forms such
  as "l'acqua" are not matched;
- frequency bands (computed on the first --freq-tokens tokens of the Italian train split):
  top_100, top_1k, top_10k, rare (rank above 10,000 or unseen).

Categories overlap (a function word is also in a frequency band). The first checkpoint is the
reference; for every other one the report gives the mean loss change per category and the
category's share of the total loss reduction.

Example:
  .venv/bin/python scripts/analyze_token_loss.py baselines/50b/final_l3_mix.pt runs/r1/final.pt \
      runs/r2/final.pt runs/t/final.pt --labels R0 R1 R2 T --out runs/analysis/token_loss.json
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
from corpus_stats import byte_decoder  # noqa: E402
from model import MiniPLE, MiniPLEConfig  # noqa: E402
from tokenizer_utils import load_fixed_nanochat_tokenizer  # noqa: E402
from train import choose_device  # noqa: E402

ACCENTED = set("àèéìíîòóùúÀÈÉÌÍÎÒÓÙÚ")
FUNCTION_WORDS = set("""
il lo la i gli le un uno una un'
di a da in con su per tra fra
del dello della dei degli delle al allo alla ai agli alle dal dallo dalla dai dagli dalle
nel nello nella nei negli nelle col coi sul sullo sulla sui sugli sulle
e ed o od ma che se non né anche come
mi ti si ci vi ne lo li
""".split())
BANDS = (("top_100", 100), ("top_1k", 1_000), ("top_10k", 10_000))


def token_bytes(tokenizer) -> list[bytes]:
    """UTF-8 bytes of every token id; special tokens (<|...|>) are empty."""
    decode = byte_decoder()
    out = []
    for token_id in range(tokenizer.get_vocab_size()):
        piece = tokenizer.id_to_token(token_id)
        special = piece is None or (piece.startswith("<|") and piece.endswith("|>"))
        out.append(b"" if special else bytes(decode[c] for c in piece))
    return out


def token_categories(tokenizer, train_tokens: np.ndarray) -> dict[str, np.ndarray]:
    """Token-level boolean masks over the vocabulary: byte fragments and frequency bands."""
    vocab = tokenizer.get_vocab_size()
    masks = {"byte_fragment": np.zeros(vocab, dtype=bool)}
    for token_id, raw in enumerate(token_bytes(tokenizer)):
        try:
            raw.decode("utf-8")
        except UnicodeDecodeError:
            masks["byte_fragment"][token_id] = True
    counts = np.bincount(train_tokens.astype(np.int64), minlength=vocab)
    rank = np.empty(vocab, dtype=np.int64)
    rank[np.argsort(-counts, kind="stable")] = np.arange(vocab)
    previous = 0
    for name, limit in BANDS:
        masks[name] = (rank >= previous) & (rank < limit) & (counts > 0)
        previous = limit
    masks["rare"] = (rank >= previous) | (counts == 0)
    return masks


def word_categories(targets: np.ndarray, pieces: list[bytes]) -> dict[str, np.ndarray]:
    """Word-level masks over a token sequence: a token belongs to the word it is part of.
    A new word starts at a token whose bytes start with whitespace, or after a special token."""
    in_function = np.zeros(len(targets), dtype=bool)
    in_accented = np.zeros(len(targets), dtype=bool)

    def close(start: int, end: int, raw: bytes):
        if end <= start:
            return
        word = raw.decode("utf-8", errors="replace").strip().strip(".,;:!?\"'«»()[]“”‘’…").lower()
        if word in FUNCTION_WORDS:
            in_function[start:end] = True
        if ACCENTED & set(word):
            in_accented[start:end] = True

    start, raw = 0, b""
    for position, token_id in enumerate(targets):
        piece = pieces[token_id]
        if not piece or piece[:1].isspace():
            close(start, position, raw)
            start, raw = position, b""
            if not piece:  # special token: its own "word", never in a category
                start = position + 1
                continue
        raw += piece
    close(start, len(targets), raw)
    return {"in_accented_word": in_accented, "in_function_word": in_function}


@torch.inference_mode()
def per_token_losses(checkpoint: Path, tokens: np.ndarray, sequences: int, seq_len: int, device,
                     batch: int, chunk: int = 512) -> np.ndarray:
    # Only load trusted instructor or self-produced checkpoints: full training states use pickle.
    state = torch.load(checkpoint, map_location="cpu", weights_only=False)
    cfg = MiniPLEConfig.from_checkpoint(state["model_config"])
    cfg.attn_backend = "flash" if device.type == "cuda" else "sdpa"
    model = MiniPLE(cfg)
    model.load_state_dict(state["model"], strict=True)
    del state
    model.to(device).eval()
    out = np.empty(sequences * seq_len, dtype=np.float32)
    for start in range(0, sequences, batch):
        rows = min(batch, sequences - start)
        window = torch.from_numpy(np.asarray(
            tokens[start * seq_len:(start + rows) * seq_len + 1], dtype=np.int64)).to(device)
        x = window[:-1].view(rows, seq_len)
        y = window[1:].view(rows, seq_len)
        autocast = torch.autocast("cuda", dtype=torch.bfloat16) if device.type == "cuda" else torch.autocast("cpu", enabled=False)
        with autocast:
            hidden = model._decoder(x).reshape(-1, cfg.d_model)
        targets = y.reshape(-1)
        losses = torch.empty(targets.numel(), device=device)
        for c in range(0, targets.numel(), chunk):
            logits = F.linear(hidden[c:c + chunk], model.token_embedding.weight).float()
            losses[c:c + chunk] = F.cross_entropy(logits, targets[c:c + chunk], reduction="none")
        out[start * seq_len:(start + rows) * seq_len] = losses.cpu().numpy()
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("checkpoints", nargs="+", type=Path, help="Reference first (normally R0)")
    p.add_argument("--labels", nargs="+")
    p.add_argument("--ita-dir", type=Path, default=ROOT / "data/ita_v2")
    p.add_argument("--sequences", default="all", help="Dev windows to use, or 'all' (1,221)")
    p.add_argument("--seq-len", type=int, default=2048)
    p.add_argument("--freq-tokens", type=int, default=100_000_000, help="Train tokens used for frequency bands")
    p.add_argument("--batch-size", type=int, default=4)
    p.add_argument("--device", default="auto")
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    labels = args.labels or [c.parent.name or c.stem for c in args.checkpoints]
    if len(labels) != len(args.checkpoints) or len(args.checkpoints) < 2:
        p.error("give at least two checkpoints and one label per checkpoint")

    dev = np.memmap(args.ita_dir / "dev.bin", dtype=np.uint16, mode="r")
    available = (len(dev) - 1) // args.seq_len
    sequences = available if args.sequences == "all" else int(args.sequences)
    if not 0 < sequences <= available:
        p.error(f"--sequences must be in 1..{available}")
    tokenizer, _ = load_fixed_nanochat_tokenizer(ROOT / "baselines/validation")
    train = np.memmap(args.ita_dir / "train.bin", dtype=np.uint16, mode="r")[:args.freq_tokens]
    masks = token_categories(tokenizer, np.asarray(train))
    targets = np.asarray(dev[1:sequences * args.seq_len + 1], dtype=np.int64)
    device = choose_device(args.device)

    losses = {}
    for label, checkpoint in zip(labels, args.checkpoints):
        start = time.perf_counter()
        losses[label] = per_token_losses(checkpoint, dev, sequences, args.seq_len, device, args.batch_size)
        print(f"{label}: mean loss {losses[label].mean():.6f} ({time.perf_counter() - start:.0f}s)", flush=True)

    reference = labels[0]
    words = word_categories(targets, token_bytes(tokenizer))
    categories = {"all": np.ones(len(targets), dtype=bool), "byte_fragment": masks["byte_fragment"][targets],
                  **words, **{n: masks[n][targets] for n, _ in BANDS}, "rare": masks["rare"][targets]}
    report = {"checkpoints": dict(zip(labels, map(str, args.checkpoints))), "split": "dev",
              "sequences": sequences, "sequence_length": args.seq_len, "predicted_tokens": len(targets),
              "device": str(device), "reference": reference, "categories": {}}
    for name, mask in categories.items():
        row = {"tokens": int(mask.sum()), "share_of_tokens": float(mask.mean())}
        for label in labels:
            row[f"loss_{label}"] = float(losses[label][mask].mean()) if mask.any() else None
        for label in labels[1:]:
            delta = losses[label] - losses[reference]
            total = float(delta.sum())
            row[f"change_{label}"] = float(delta[mask].mean()) if mask.any() else None
            row[f"share_of_reduction_{label}"] = float(delta[mask].sum() / total) if total else None
        report["categories"][name] = row
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2) + "\n")

    print(f"\n{'category':15s} {'share':>6s} " + " ".join(f"{'loss ' + l:>10s}" for l in labels)
          + " " + " ".join(f"{'chg ' + l:>9s} {'red%':>6s}" for l in labels[1:]))
    for name, row in report["categories"].items():
        line = f"{name:15s} {row['share_of_tokens']:6.1%} " + " ".join(f"{row['loss_' + l]:10.4f}" for l in labels)
        line += " " + " ".join(f"{row['change_' + l]:9.4f} {row['share_of_reduction_' + l]:6.1%}"
                               if row['share_of_reduction_' + l] is not None else f"{row['change_' + l]:9.4f} {'-':>6s}"
                               for l in labels[1:])
        print(line)


if __name__ == "__main__":
    main()
