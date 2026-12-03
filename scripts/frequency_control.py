"""Frequency control B for research question 3 (proposal version 3): R0 plus one fitted output bias.

B is the original 50B (R0) with a single vector of 32,768 values added to its output logits. All
model weights stay fixed; only the bias is fitted. B measures how much of an Italian loss gain can
come from re-weighting token frequencies alone, which the tables-only run T could also do. The
question 3 verdict compares G(T) with G(B) (notes/proposal.md).

Two commands:

  fit    Fit the bias on the first --train-tokens tokens of the Italian train split (default 20M,
         the proposal), read once in consecutive, non-overlapping windows of --seq-len tokens from
         token 0. Loss: mean full-vocabulary cross-entropy of (R0 logits + bias) plus a small L2
         penalty 0.5 * --l2 * ||bias||^2, so tokens that never occur do not drift to extreme values.
         Optimizer: Adam (--lr, constant), one step per batch of --batch-size windows, one pass.
         Writes OUT_DIR/bias.pt (the vector and its metadata) and OUT_DIR/fit.json (settings,
         per-step loss, bias statistics).

  score  Score B like scripts/evaluate_loss_ita.py scores a checkpoint: same splits (dev, test,
         eng-val), same windows, same full-vocabulary loss, bits per byte and per-window losses,
         so scripts/paired_stats.py compares B with R0, R1 or T window by window. With a zero bias
         the scores equal R0's (tests/test_frequency_control.py).

The gradient of the bias is computed in closed form, chunk by chunk, so the 32,768-wide logits of
a whole batch never sit in memory at once: d loss / d bias = mean over predicted tokens of
(softmax(logits + bias) - one_hot(target)) + l2 * bias. Model weights get no gradient.

B is not a checkpoint and does not go through the benchmark tools (proposal). The Italian test is
opened once for B, together with the English validation, after the fit.

Examples:
  .venv/bin/python scripts/frequency_control.py fit --device mps --out-dir runs/b
  .venv/bin/python scripts/frequency_control.py score --bias runs/b/bias.pt --split test \
      --device cpu --dtype fp32 --out runs/eval/b/loss_ita_test.json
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
from evaluate_loss_ita import ENGLISH_PROTOCOL_SEQUENCES, resolve_source, token_byte_lengths  # noqa: E402
from model import MiniPLE, MiniPLEConfig  # noqa: E402
from tokenizer_utils import load_fixed_nanochat_tokenizer  # noqa: E402
from train import MemmapTokenLoader, autocast_context, choose_device, sha256_file  # noqa: E402

DEFAULT_CHECKPOINT = ROOT / "baselines/50b/final_l3_mix.pt"
FORMAT = "miniple-frequency-control-v1"


def load_model(checkpoint: Path, device: torch.device) -> tuple[MiniPLE, dict]:
    # Only load trusted instructor or self-produced checkpoints: full training states use pickle.
    state = torch.load(checkpoint, map_location="cpu", weights_only=False)
    cfg = MiniPLEConfig.from_checkpoint(state["model_config"])
    cfg.attn_backend = "flash" if device.type == "cuda" else "sdpa"
    cfg.loss_backend = "liger" if device.type == "cuda" else "chunked"
    cfg.gradient_checkpointing = False
    model = MiniPLE(cfg)
    model.load_state_dict(state["model"], strict=True)
    info = {"path": str(checkpoint), "sha256": sha256_file(checkpoint), "step": int(state.get("step", -1)) + 1}
    del state
    model.to(device).eval()
    for p in model.parameters():
        p.requires_grad_(False)
    return model, info


def biased_ce_and_grad(hidden: torch.Tensor, weight: torch.Tensor, bias: torch.Tensor,
                       targets: torch.Tensor, chunk: int, want_grad: bool):
    """Sum of full-vocabulary CE of (hidden @ weight.T + bias) over the rows of `hidden`, and,
    if `want_grad`, the sum over rows of softmax(logits) - one_hot(target). fp32 logits."""
    total = 0.0  # Python float (double): MPS has no float64 tensors
    grad = torch.zeros_like(bias, dtype=torch.float32) if want_grad else None
    b = bias.float()
    w = weight.float()
    for start in range(0, hidden.size(0), chunk):
        h = hidden[start:start + chunk].float()
        y = targets[start:start + chunk]
        logits = h @ w.T + b
        lse = torch.logsumexp(logits, dim=-1)
        total += float((lse - logits.gather(1, y[:, None]).squeeze(1)).sum())
        if want_grad:
            grad += torch.softmax(logits, dim=-1).sum(0)
            grad.index_add_(0, y, torch.full(y.shape, -1.0, device=y.device))
    return total, grad


def fit(args) -> None:
    device = choose_device(args.device)
    torch.manual_seed(args.seed)
    torch.set_float32_matmul_precision("high")
    meta = json.loads((args.ita_dir / "metadata.json").read_text())
    record = meta["splits"]["train"]
    path = args.ita_dir / record["file"]
    if sha256_file(path) != record["sha256"]:
        raise ValueError(f"{path}: sha256 does not match {args.ita_dir}/metadata.json")
    tokens = np.memmap(path, dtype=np.uint16, mode="r")
    windows = args.train_tokens // args.seq_len
    if windows < 1 or windows * args.seq_len + 1 > len(tokens):
        raise ValueError(f"--train-tokens must give 1..{(len(tokens) - 1) // args.seq_len} windows")
    model, model_info = load_model(args.checkpoint, device)
    weight = model.token_embedding.weight
    bias = torch.zeros(model.cfg.vocab_size, device=device, requires_grad=True)
    optimizer = torch.optim.Adam([bias], lr=args.lr, betas=(0.9, 0.999), eps=1e-8)
    log, start_time, done = [], time.perf_counter(), 0
    args.out_dir.mkdir(parents=True, exist_ok=True)
    while done < windows:
        take = min(args.batch_size, windows - done)
        span = np.asarray(tokens[done * args.seq_len: (done + take) * args.seq_len + 1], dtype=np.int64)
        x = torch.from_numpy(span[:-1].reshape(take, args.seq_len)).to(device)
        y = torch.from_numpy(span[1:].reshape(take, args.seq_len)).to(device).reshape(-1)
        with torch.no_grad(), autocast_context(device, torch.float32):
            hidden = model._decoder(x).reshape(-1, model.cfg.d_model)
            ce_sum, grad = biased_ce_and_grad(hidden, weight, bias.detach(), y, args.chunk, want_grad=True)
        n = y.numel()
        optimizer.zero_grad(set_to_none=False)
        bias.grad = grad / n + args.l2 * bias.detach()
        optimizer.step()
        done += take
        step = len(log) + 1
        entry = {"step": step, "windows": done, "tokens": done * args.seq_len, "ce": float(ce_sum / n),
                 "bias_norm": float(bias.detach().norm())}
        log.append(entry)
        if step % args.log_interval == 0 or done == windows:
            rate = done * args.seq_len / (time.perf_counter() - start_time)
            print(f"step {step} | {done}/{windows} windows | ce {entry['ce']:.4f} (before this step's update) | "
                  f"|bias| {entry['bias_norm']:.3f} | {rate:,.0f} tok/s", flush=True)
    seconds = time.perf_counter() - start_time
    b = bias.detach().float().cpu()
    torch.save({"format": FORMAT, "bias": b, "base_checkpoint": model_info,
                "train_tokens": windows * args.seq_len, "seq_len": args.seq_len}, args.out_dir / "bias.pt")
    report = {
        "format": FORMAT, "base_checkpoint": model_info,
        "train_source": {"file": str(path), "sha256": record["sha256"], "first_token": 0,
                         "tokens": windows * args.seq_len, "windows": windows},
        "settings": {"lr": args.lr, "l2": args.l2, "batch_size": args.batch_size, "seq_len": args.seq_len,
                     "optimizer": "Adam(betas=(0.9, 0.999), eps=1e-8), constant lr, one pass",
                     "seed": args.seed, "device": str(device), "dtype": "fp32"},
        "bias": {"sha256_file": sha256_file(args.out_dir / "bias.pt"), "norm": float(b.norm()),
                 "min": float(b.min()), "max": float(b.max()), "mean": float(b.mean())},
        "first_step_ce": log[0]["ce"], "last_step_ce": log[-1]["ce"], "steps": len(log),
        "seconds": round(seconds, 1), "torch_version": torch.__version__, "log": log,
    }
    (args.out_dir / "fit.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps({k: v for k, v in report.items() if k != "log"}, indent=2))


@torch.inference_mode()
def biased_window_losses(model: MiniPLE, bias: torch.Tensor, loader: MemmapTokenLoader, sequences: int,
                         device, dtype, chunk: int) -> list[float]:
    """Mean CE of each of the first `sequences` windows with the bias added to the logits; same
    windows and order as evaluate_loss_ita.window_losses."""
    if sequences * loader.seq_len + 1 > len(loader.tokens):
        raise ValueError("The file is too short for this many windows without repeating data")
    loader.reset(0)
    out, remaining = [], sequences
    while remaining > 0:
        take = min(remaining, loader.batch_size)
        x, y = loader.next_batch(batch_size=take)
        with autocast_context(device, dtype):
            hidden = model._decoder(x)
        for row in range(take):
            total, _ = biased_ce_and_grad(hidden[row], model.token_embedding.weight, bias, y[row], chunk, False)
            out.append(float(total / y.size(1)))
        remaining -= take
    return out


def score(args) -> None:
    saved = torch.load(args.bias, map_location="cpu", weights_only=True)
    if saved.get("format") != FORMAT:
        raise ValueError(f"{args.bias} is not a {FORMAT} file")
    device = choose_device(args.device)
    dtype = {"fp32": torch.float32, "bf16": torch.bfloat16}.get(
        args.dtype, torch.bfloat16 if device.type == "cuda" else torch.float32)
    torch.set_float32_matmul_precision("high")
    model, model_info = load_model(args.checkpoint, device)
    if model_info["sha256"] != saved["base_checkpoint"]["sha256"]:
        raise ValueError("the bias was fitted on a different base checkpoint")
    path, source = resolve_source(args)
    tokens = np.memmap(path, dtype=np.uint16, mode="r")
    available = (len(tokens) - 1) // args.seq_len
    if args.sequences in (None, "all"):
        sequences = ENGLISH_PROTOCOL_SEQUENCES if args.split == "eng-val" and args.sequences is None else available
    else:
        sequences = int(args.sequences)
    if not 0 < sequences <= available:
        raise ValueError(f"--sequences must be in 1..{available} for this file")
    bias = saved["bias"].to(device)
    start = time.perf_counter()
    loader = MemmapTokenLoader(path, args.batch_size, args.seq_len, device, seed=0)
    windows = biased_window_losses(model, bias, loader, sequences, device, dtype, args.chunk)
    loss = math.fsum(windows) / len(windows)
    seconds = time.perf_counter() - start
    tokenizer, _ = load_fixed_nanochat_tokenizer(ROOT / "baselines/validation")
    predicted = np.asarray(tokens[1:sequences * args.seq_len + 1], dtype=np.int64)
    n_bytes = int(token_byte_lengths(tokenizer)[predicted].sum())
    n_tokens = sequences * args.seq_len
    report = {
        "checkpoint": f"{model_info['path']} + bias {args.bias}", "checkpoint_sha256": model_info["sha256"],
        "bias_file": str(args.bias), "bias_sha256": sha256_file(args.bias), "model": "B (R0 + fitted output bias)",
        "checkpoint_step": model_info["step"], "split": args.split, "source": source,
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


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="command", required=True)
    f = sub.add_parser("fit", help="fit the bias on the start of the Italian train split")
    f.add_argument("--checkpoint", type=Path, default=DEFAULT_CHECKPOINT)
    f.add_argument("--ita-dir", type=Path, default=ROOT / "data/ita_v2")
    f.add_argument("--train-tokens", type=int, default=20_000_000)
    f.add_argument("--seq-len", type=int, default=2048)
    f.add_argument("--batch-size", type=int, default=4, help="windows per Adam step")
    f.add_argument("--lr", type=float, default=1e-2)
    f.add_argument("--l2", type=float, default=1e-5, help="L2 penalty 0.5 * l2 * ||bias||^2")
    f.add_argument("--chunk", type=int, default=1024, help="rows per logits chunk (memory bound)")
    f.add_argument("--seed", type=int, default=1337)
    f.add_argument("--device", default="auto")
    f.add_argument("--log-interval", type=int, default=50)
    f.add_argument("--out-dir", type=Path, required=True)
    s = sub.add_parser("score", help="score B on dev, test or the English validation")
    s.add_argument("--bias", type=Path, required=True)
    s.add_argument("--checkpoint", type=Path, default=DEFAULT_CHECKPOINT)
    s.add_argument("--split", choices=["dev", "test", "eng-val"], required=True)
    s.add_argument("--ita-dir", type=Path, default=ROOT / "data/ita_v2")
    s.add_argument("--val-file", type=Path, default=ROOT / "baselines/validation/val_l2.bin")
    s.add_argument("--sequences", default=None,
                   help="Number of windows, or 'all' (default: all for dev/test, 128 for eng-val)")
    s.add_argument("--seq-len", type=int, default=2048)
    s.add_argument("--batch-size", type=int, default=4)
    s.add_argument("--chunk", type=int, default=1024)
    s.add_argument("--device", default="auto")
    s.add_argument("--dtype", choices=["auto", "fp32", "bf16"], default="auto")
    s.add_argument("--out", type=Path, required=True)
    return p.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    fit(args) if args.command == "fit" else score(args)


if __name__ == "__main__":
    main()
