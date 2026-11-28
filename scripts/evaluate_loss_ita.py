"""Full-vocabulary next-token loss and bits per byte on the Italian dev/test sets or the English validation.

Protocol (fixed in notes/evaluation_plan.md):
- the token file is cut into consecutive, non-overlapping windows of --seq-len (2048) tokens from
  its start; window i predicts tokens i*T+1 .. (i+1)*T (the same layout as the course validation);
- loss = mean full-vocabulary cross-entropy in nats per predicted token (train.evaluate, the
  function used by scripts/evaluate_loss.py);
- bits per byte = total nats / ln 2 / UTF-8 bytes of the predicted tokens; special tokens such as
  <|bos|> count 0 bytes. Bits per byte do not depend on the tokenizer, so they compare Italian
  with English (Italian needs about 1.7x more tokens for the same text);
- --sequences defaults to every full window of the split ("all"); the English validation uses
  the first 128 windows, the course protocol;
- the report also lists the loss of every window ("window_losses", nats per token, in file order),
  computed in the same forward pass with the same loss backend as the mean; their mean is the
  reported loss. Two models scored on the same windows are compared window by window
  (scripts/paired_stats.py: paired difference with a block-bootstrap standard error).

Sources: --split dev|test reads data/ita_v2 (sha256 checked against its metadata); --split eng-val
reads the frozen course validation (sha256 checked).

Example:
  .venv/bin/python scripts/evaluate_loss_ita.py --checkpoint baselines/50b/final_l3_mix.pt --split dev \
      --out runs/r0/loss_ita_dev.json
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import sys
import time

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
from corpus_stats import byte_decoder  # noqa: E402
from model import MiniPLE, MiniPLEConfig  # noqa: E402
from tokenizer_utils import load_fixed_nanochat_tokenizer  # noqa: E402
from train import MemmapTokenLoader, autocast_context, choose_device, sha256_file  # noqa: E402
from validation_reference import verify_validation_reference  # noqa: E402

ENGLISH_PROTOCOL_SEQUENCES = 128


def token_byte_lengths(tokenizer) -> np.ndarray:
    """UTF-8 byte length of every token id; special tokens (<|...|>) are 0 bytes."""
    decode = byte_decoder()
    lengths = np.zeros(tokenizer.get_vocab_size(), dtype=np.int64)
    for token_id in range(len(lengths)):
        piece = tokenizer.id_to_token(token_id)
        if piece is None or (piece.startswith("<|") and piece.endswith("|>")):
            continue
        lengths[token_id] = len(bytes(decode[c] for c in piece))
    return lengths


@torch.inference_mode()
def window_losses(model: MiniPLE, loader: MemmapTokenLoader, sequences: int, device, dtype) -> list[float]:
    """Mean full-vocabulary CE of each of the first `sequences` windows, in file order. Same windows,
    autocast and loss backend as train.evaluate (which averages them), one forward pass per batch."""
    if sequences * loader.seq_len + 1 > len(loader.tokens):
        raise ValueError("The file is too short for this many windows without repeating data")
    model.eval()
    loader.reset(0)
    out, remaining = [], sequences
    while remaining > 0:
        take = min(remaining, loader.batch_size)
        x, y = loader.next_batch(batch_size=take)
        with autocast_context(device, dtype):
            hidden = model._decoder(x)
            for row in range(take):
                out.append(float(model._linear_ce(hidden[row], y[row])))
        remaining -= take
    return out


def resolve_source(args) -> tuple[Path, dict]:
    if args.split == "eng-val":
        verify_validation_reference(args.val_file)
        return args.val_file, {"file": str(args.val_file), "sha256": sha256_file(args.val_file)}
    meta = json.loads((args.ita_dir / "metadata.json").read_text())
    record = meta["splits"][args.split]
    path = args.ita_dir / record["file"]
    digest = sha256_file(path)
    if digest != record["sha256"]:
        raise ValueError(f"{path}: sha256 does not match {args.ita_dir}/metadata.json")
    return path, {"file": str(path), "sha256": digest, "corpus_format": meta["format"],
                  "source": meta["source"]["dataset"], "source_revision": meta["source"]["revision"]}


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--checkpoint", type=Path, required=True)
    p.add_argument("--split", choices=["dev", "test", "eng-val"], required=True)
    p.add_argument("--ita-dir", type=Path, default=ROOT / "data/ita_v2")
    p.add_argument("--val-file", type=Path, default=ROOT / "baselines/validation/val_l2.bin")
    p.add_argument("--sequences", default=None,
                   help="Number of windows, or 'all' (default: all for dev/test, 128 for eng-val)")
    p.add_argument("--seq-len", type=int, default=2048)
    p.add_argument("--batch-size", type=int, default=4)
    p.add_argument("--device", default="auto")
    p.add_argument("--dtype", choices=["auto", "fp32", "bf16"], default="auto",
                   help="auto = bf16 on CUDA, fp32 elsewhere")
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()

    path, source = resolve_source(args)
    tokens = np.memmap(path, dtype=np.uint16, mode="r")
    available = (len(tokens) - 1) // args.seq_len
    if args.sequences in (None, "all"):
        sequences = ENGLISH_PROTOCOL_SEQUENCES if args.split == "eng-val" and args.sequences is None else available
    else:
        sequences = int(args.sequences)
    if not 0 < sequences <= available:
        raise ValueError(f"--sequences must be in 1..{available} for this file")

    device = choose_device(args.device)
    dtype = {"fp32": torch.float32, "bf16": torch.bfloat16}.get(
        args.dtype, torch.bfloat16 if device.type == "cuda" else torch.float32)
    torch.set_float32_matmul_precision("high")
    # Only load trusted instructor or self-produced checkpoints: full training states use pickle.
    state = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    cfg = MiniPLEConfig.from_checkpoint(state["model_config"])
    cfg.attn_backend = "flash" if device.type == "cuda" else "sdpa"
    cfg.loss_backend = "liger" if device.type == "cuda" else "chunked"
    cfg.gradient_checkpointing = False
    model = MiniPLE(cfg)
    model.load_state_dict(state["model"], strict=True)
    step = int(state.get("step", -1)) + 1
    lineage = (state.get("schedule") or {}).get("init_weights")
    del state
    model.to(device).eval()

    start = time.perf_counter()
    loader = MemmapTokenLoader(path, args.batch_size, args.seq_len, device, seed=0)
    windows = window_losses(model, loader, sequences, device, dtype)
    loss = math.fsum(windows) / len(windows)
    seconds = time.perf_counter() - start

    tokenizer, _ = load_fixed_nanochat_tokenizer(ROOT / "baselines/validation")
    predicted = np.asarray(tokens[1:sequences * args.seq_len + 1], dtype=np.int64)
    n_bytes = int(token_byte_lengths(tokenizer)[predicted].sum())
    n_tokens = sequences * args.seq_len
    report = {
        "checkpoint": str(args.checkpoint), "checkpoint_sha256": sha256_file(args.checkpoint),
        "checkpoint_step": step, "init_weights": lineage,
        "split": args.split, "source": source,
        "sequences": sequences, "sequence_length": args.seq_len, "predicted_tokens": n_tokens,
        "predicted_utf8_bytes": n_bytes, "bytes_per_token": n_bytes / n_tokens,
        "loss": loss, "perplexity": math.exp(loss),
        "bits_per_byte": loss * n_tokens / math.log(2) / n_bytes,
        "full_vocabulary": True, "device": str(device), "dtype": str(dtype),
        "batch_size": args.batch_size, "torch_version": torch.__version__, "seconds": round(seconds, 1),
        "window_losses": windows,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps({k: v for k, v in report.items() if k != "window_losses"}, indent=2))


if __name__ == "__main__":
    main()
