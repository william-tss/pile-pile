"""Explore a MiniPLE checkpoint on a Mac (MPS or CPU): generate text, inspect tokens, measure loss.

Exploration tool only. It is NOT an official evaluation and does not replace
scripts/evaluate_loss.py (frozen validation protocol) or scripts/evaluate.py
(benchmarks). Generation recomputes the whole sequence at every step (no KV
cache), so it is simple but slow for long outputs.

Every run appends one JSON line to notes/play_log.jsonl.

Examples:
  .venv/bin/python scripts/play_mac.py generate --prompt "La capitale d'Italia è" --max-new-tokens 30
  .venv/bin/python scripts/play_mac.py tokens --text "Il gatto dorme sul divano."
  .venv/bin/python scripts/play_mac.py loss --file my_text.txt
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path
import sys
import time

import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from model import MiniPLE, MiniPLEConfig  # noqa: E402
from tokenizer_utils import load_fixed_nanochat_tokenizer  # noqa: E402

DEFAULT_CHECKPOINT = ROOT / "baselines/50b/final_l3_mix.pt"
LOG_PATH = ROOT / "notes/play_log.jsonl"
PREVIEW_CHARS = 300


def pick_device(spec: str) -> torch.device:
    if spec == "auto":
        return torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    return torch.device(spec)


def load_model(checkpoint: Path, device: torch.device, dtype: torch.dtype):
    # Only load trusted instructor/self-produced checkpoints: full states use pickle.
    state = torch.load(checkpoint, map_location="cpu", weights_only=False)
    cfg = MiniPLEConfig.from_checkpoint(state["model_config"])
    cfg.attn_backend = "sdpa"
    cfg.loss_backend = "chunked"
    cfg.gradient_checkpointing = False
    model = MiniPLE(cfg)
    model.load_state_dict(state["model"], strict=True)
    shown = checkpoint.resolve()
    shown = shown.relative_to(ROOT) if shown.is_relative_to(ROOT) else shown
    info = {"checkpoint": str(shown), "step": int(state["step"]) + 1}
    schedule = state.get("schedule") or {}
    if "tokens_per_step" in schedule:
        info["training_tokens"] = info["step"] * int(schedule["tokens_per_step"])
    del state
    model.to(device=device, dtype=dtype).eval()
    return model, cfg, info


def sync(device: torch.device):
    if device.type == "mps":
        torch.mps.synchronize()


def sample_next(logits: torch.Tensor, temperature: float, top_k: int, top_p: float,
                generator: torch.Generator) -> int:
    """Same filtering order as inference.KVGenerator: top-k, then nucleus (top-p)."""
    logits = logits.float().cpu()
    if temperature == 0:
        return int(logits.argmax())
    logits = logits / temperature
    indices = None
    if top_k:
        logits, indices = logits.topk(top_k)
    elif top_p < 1:
        logits, indices = logits.sort(descending=True)
    probs = logits.softmax(dim=-1)
    if top_p < 1:
        remove = probs.cumsum(dim=-1) > top_p
        remove[1:] = remove[:-1].clone()  # keep the token that crosses the threshold
        remove[0] = False
        probs = probs.masked_fill(remove, 0)
    choice = int(torch.multinomial(probs, 1, generator=generator))
    return choice if indices is None else int(indices[choice])


@torch.inference_mode()
def run_generate(args, model, cfg, tokenizer, device):
    bos = tokenizer.token_to_id("<|bos|>")
    ids = [bos] + tokenizer.encode(args.prompt, add_special_tokens=False).ids
    prompt_tokens = len(ids)
    if prompt_tokens + args.max_new_tokens > cfg.max_seq_len:
        raise SystemExit(f"Prompt plus continuation exceeds the {cfg.max_seq_len}-token context")
    generator = torch.Generator().manual_seed(args.seed)
    new_ids: list[int] = []
    stopped_on_bos = False
    printed = ""
    print(args.prompt, end="", flush=True)
    sync(device)
    start = time.perf_counter()
    first_token_seconds = None
    for _ in range(args.max_new_tokens):
        x = torch.tensor([ids], dtype=torch.long, device=device)
        hidden = model._decoder(x)  # recompute the whole sequence: no KV cache
        logits = F.linear(hidden[0, -1], model.token_embedding.weight)
        token = sample_next(logits, args.temperature, args.top_k, args.top_p, generator)
        if first_token_seconds is None:
            first_token_seconds = time.perf_counter() - start
        if token == bos:
            stopped_on_bos = True
            break
        ids.append(token)
        new_ids.append(token)
        text = tokenizer.decode(new_ids, skip_special_tokens=False)
        if not text.endswith("�"):  # wait for complete UTF-8 characters
            print(text[len(printed):], end="", flush=True)
            printed = text
    sync(device)
    seconds = time.perf_counter() - start
    continuation = tokenizer.decode(new_ids, skip_special_tokens=False)
    print(continuation[len(printed):])
    result = {
        "continuation": continuation,
        "prompt_tokens": prompt_tokens,
        "new_tokens": len(new_ids),
        "stopped_on_bos": stopped_on_bos,
        "first_token_seconds": round(first_token_seconds or 0.0, 3),
        "tokens_per_second": round(len(new_ids) / seconds, 2) if seconds > 0 else None,
    }
    params = {"max_new_tokens": args.max_new_tokens, "temperature": args.temperature,
              "top_k": args.top_k, "top_p": args.top_p, "seed": args.seed}
    return {"prompt": args.prompt}, params, result, seconds


def read_text(args) -> tuple[str, dict]:
    if args.file is not None:
        text = args.file.read_text(encoding="utf-8")
        return text, {"file": str(args.file), "chars": len(text),
                      "sha256": hashlib.sha256(text.encode("utf-8")).hexdigest(),
                      "preview": text[:PREVIEW_CHARS]}
    return args.text, {"text": args.text}


def run_tokens(args, tokenizer):
    text, source = read_text(args)
    start = time.perf_counter()
    ids = tokenizer.encode(text, add_special_tokens=False).ids
    pieces = [tokenizer.decode([i], skip_special_tokens=False) for i in ids]
    seconds = time.perf_counter() - start
    words = len(text.split())
    shown = pieces if args.show_all else pieces[:args.show]
    for position, (token_id, piece) in enumerate(zip(ids, shown)):
        print(f"{position:5d}  id={token_id:6d}  {piece!r}")
    if len(shown) < len(pieces):
        print(f"... ({len(pieces) - len(shown)} more tokens; use --show-all)")
    result = {
        "tokens": len(ids), "chars": len(text), "words": words,
        "tokens_per_char": round(len(ids) / len(text), 4) if text else None,
        "tokens_per_word": round(len(ids) / words, 4) if words else None,
        "pieces": pieces[:200],
    }
    print(json.dumps({k: v for k, v in result.items() if k != "pieces"}, indent=2))
    return source, {}, result, seconds


@torch.inference_mode()
def run_loss(args, model, cfg, tokenizer, device):
    text, source = read_text(args)
    bos = tokenizer.token_to_id("<|bos|>")
    ids = [bos] + tokenizer.encode(text, add_special_tokens=False).ids
    if len(ids) < 2:
        raise SystemExit("Text is too short: need at least one token after <|bos|>")
    block = cfg.max_seq_len
    total_nats = 0.0
    predicted = 0
    blocks = 0
    sync(device)
    start = time.perf_counter()
    # Non-overlapping blocks: block k predicts tokens [k*T+1, (k+1)*T]. Later
    # blocks do not see earlier context, so long texts score slightly worse.
    for offset in range(0, len(ids) - 1, block):
        chunk = ids[offset:offset + block + 1]
        x = torch.tensor([chunk[:-1]], dtype=torch.long, device=device)
        y = torch.tensor([chunk[1:]], dtype=torch.long, device=device)
        mean_loss = float(model(x, y))  # full-vocabulary next-token CE (mean, nats)
        total_nats += mean_loss * y.numel()
        predicted += y.numel()
        blocks += 1
    sync(device)
    seconds = time.perf_counter() - start
    loss = total_nats / predicted
    n_bytes = len(text.encode("utf-8"))
    result = {
        "loss_nats_per_token": round(loss, 4),
        "perplexity": round(math.exp(loss), 2),
        # Tokenizer-independent: compare languages with this, not per-token loss.
        "bits_per_byte": round(total_nats / math.log(2) / n_bytes, 4),
        "predicted_tokens": predicted, "utf8_bytes": n_bytes, "blocks": blocks,
        "block_size": block,
    }
    print(json.dumps(result, indent=2))
    return source, {"block_size": block}, result, seconds


def append_log(entry: dict):
    LOG_PATH.parent.mkdir(parents=True, exist_ok=True)
    with LOG_PATH.open("a", encoding="utf-8") as f:
        f.write(json.dumps(entry, ensure_ascii=False) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--checkpoint", type=Path, default=DEFAULT_CHECKPOINT)
    common.add_argument("--device", choices=["auto", "mps", "cpu"], default="auto")
    common.add_argument("--dtype", choices=["fp32", "fp16"], default="fp32",
                        help="fp32 is safest; fp16 is faster on MPS but less precise")
    common.add_argument("--no-log", action="store_true", help="Do not append to notes/play_log.jsonl")
    sub = parser.add_subparsers(dest="mode", required=True)

    gen = sub.add_parser("generate", parents=[common], help="Continue a prompt")
    gen.add_argument("--prompt", required=True)
    gen.add_argument("--max-new-tokens", type=int, default=50)
    gen.add_argument("--temperature", type=float, default=0.8, help="0 = greedy (always the most likely token)")
    gen.add_argument("--top-k", type=int, default=20, help="0 disables top-k")
    gen.add_argument("--top-p", type=float, default=0.95, help="1 disables nucleus sampling")
    gen.add_argument("--seed", type=int, default=1337)

    for name, help_text in [("tokens", "Show how a text is split into tokens"),
                            ("loss", "Mean next-token cross-entropy and perplexity of a text")]:
        p = sub.add_parser(name, parents=[common], help=help_text)
        source = p.add_mutually_exclusive_group(required=True)
        source.add_argument("--text")
        source.add_argument("--file", type=Path)
        if name == "tokens":
            p.add_argument("--show", type=int, default=60, help="How many tokens to print")
            p.add_argument("--show-all", action="store_true")

    args = parser.parse_args()
    if args.mode == "generate":
        if args.max_new_tokens < 1 or args.temperature < 0 or not 0 < args.top_p <= 1 or args.top_k < 0:
            parser.error("Need max-new-tokens >= 1, temperature >= 0, 0 < top-p <= 1, top-k >= 0")

    tokenizer, _ = load_fixed_nanochat_tokenizer(ROOT / "baselines/validation")
    entry = {"time": datetime.now(timezone.utc).isoformat(timespec="seconds"), "mode": args.mode}

    if args.mode == "tokens":
        source, params, result, seconds = run_tokens(args, tokenizer)
    else:
        device = pick_device(args.device)
        dtype = torch.float16 if args.dtype == "fp16" else torch.float32
        load_start = time.perf_counter()
        model, cfg, info = load_model(args.checkpoint, device, dtype)
        load_seconds = time.perf_counter() - load_start
        print(f"[loaded {info['checkpoint']} step={info['step']} on {device} {args.dtype} "
              f"in {load_seconds:.1f}s]", file=sys.stderr)
        runner = run_generate if args.mode == "generate" else run_loss
        source, params, result, seconds = runner(args, model, cfg, tokenizer, device)
        entry.update(model=info, device=str(device), dtype=args.dtype,
                     load_seconds=round(load_seconds, 2))
        print(f"[{seconds:.2f}s]", file=sys.stderr)

    entry.update(input=source, params=params, output=result, seconds=round(seconds, 3),
                 torch_version=torch.__version__)
    if not args.no_log:
        append_log(entry)


if __name__ == "__main__":
    main()
