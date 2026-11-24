"""Generate the frozen qualitative comparison set for one checkpoint.

Reads prompts and fixed decoding settings from notes/fixed_prompts.json, runs every
prompt with every variant/seed, and writes <out>.json (machine-readable) and
<out>.md (for reading and blind grading with notes/grading_rubric.md).

Each generation reseeds its own generator, so an output depends only on
(checkpoint, prompt, variant, seed), not on the order of the runs. Outputs are a
qualitative snapshot, not a benchmark score.

Examples:
  .venv/bin/python scripts/fixed_prompts.py --label 50B-original --out notes/prompts_baseline
  .venv/bin/python scripts/fixed_prompts.py --checkpoint runs/r1/final.pt --label R1 --out runs/r1/fixed_prompts
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import sys
import time

import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent))
import play_mac  # noqa: E402

ROOT = play_mac.ROOT
DEFAULT_PROMPTS = ROOT / "notes/fixed_prompts.json"


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as f:
        while chunk := f.read(1 << 20):
            digest.update(chunk)
    return digest.hexdigest()


@torch.inference_mode()
def generate(model, tokenizer, device, prompt: str, max_new_tokens: int,
             temperature: float, top_k: int, top_p: float, seed: int) -> dict:
    """Same loop as play_mac.run_generate (no KV cache), without printing."""
    bos = tokenizer.token_to_id("<|bos|>")
    ids = [bos] + tokenizer.encode(prompt, add_special_tokens=False).ids
    generator = torch.Generator().manual_seed(seed)
    new_ids: list[int] = []
    stopped_on_bos = False
    for _ in range(max_new_tokens):
        hidden = model._decoder(torch.tensor([ids], dtype=torch.long, device=device))
        logits = F.linear(hidden[0, -1], model.token_embedding.weight)
        token = play_mac.sample_next(logits, temperature, top_k, top_p, generator)
        if token == bos:
            stopped_on_bos = True
            break
        ids.append(token)
        new_ids.append(token)
    return {"continuation": tokenizer.decode(new_ids, skip_special_tokens=False),
            "new_tokens": len(new_ids), "stopped_on_bos": stopped_on_bos}


def write_markdown(path: Path, meta: dict, prompts: list[dict], results: list[dict]):
    lines = [f"# Fixed prompts: {meta['label']}", "",
             f"- Checkpoint: `{meta['checkpoint']}` (step {meta['step']}, sha256 `{meta['checkpoint_sha256'][:16]}…`)",
             f"- Generated: {meta['generated_at']} on {meta['device']} {meta['dtype']}, torch {meta['torch_version']}",
             f"- Prompt set: `{meta['prompts_file']}` (frozen on {meta['frozen_on']}, sha256 `{meta['prompts_sha256'][:16]}…`)",
             f"- Settings: max_new_tokens={meta['settings']['max_new_tokens']}; "
             + "; ".join(f"{v['name']}: temperature={v['temperature']}, top_k={v['top_k']}, "
                         f"top_p={v['top_p']}, seeds={v['seeds']}" for v in meta['settings']['variants']),
             "- Qualitative snapshot only, not a benchmark. Grade with `notes/grading_rubric.md`.", ""]
    by_prompt: dict[str, list[dict]] = {}
    for row in results:
        by_prompt.setdefault(row["id"], []).append(row)
    for prompt in prompts:
        lines += [f"## {prompt['id']} ({prompt['lang']}): {prompt['text']}", "",
                  f"Focus: {prompt['focus']}." + (f" Paired with {prompt['pair']}." if prompt["pair"] else ""), ""]
        for row in by_prompt[prompt["id"]]:
            tag = row["variant"] if row["variant"] == "greedy" else f"{row['variant']}, seed {row['seed']}"
            stop = " (stopped on <|bos|>)" if row["stopped_on_bos"] else ""
            lines += [f"**{tag}**{stop}", "", "```text", prompt["text"] + row["continuation"], "```", ""]
    path.write_text("\n".join(lines), encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--checkpoint", type=Path, default=play_mac.DEFAULT_CHECKPOINT)
    parser.add_argument("--prompts", type=Path, default=DEFAULT_PROMPTS)
    parser.add_argument("--label", required=True, help="Model name shown in the output, e.g. 50B-original or R1")
    parser.add_argument("--out", type=Path, required=True, help="Output path without extension")
    parser.add_argument("--device", choices=["cpu", "mps"],
                        help="Override the frozen device (outputs may then differ slightly)")
    parser.add_argument("--overwrite", action="store_true", help="Replace existing output files")
    args = parser.parse_args()

    json_path, md_path = args.out.with_suffix(".json"), args.out.with_suffix(".md")
    existing = [str(p) for p in (json_path, md_path) if p.exists()]
    if existing and not args.overwrite:
        parser.error(f"Refusing to overwrite {', '.join(existing)} (pass --overwrite)")

    spec = json.loads(args.prompts.read_text(encoding="utf-8"))
    settings, prompts = spec["settings"], spec["prompts"]
    device = torch.device(args.device or settings["device"])
    dtype = torch.float16 if settings["dtype"] == "fp16" else torch.float32
    model, _, info = play_mac.load_model(args.checkpoint, device, dtype)
    tokenizer, _ = play_mac.load_fixed_nanochat_tokenizer(ROOT / "baselines/validation")

    results = []
    start = time.perf_counter()
    for prompt in prompts:
        for variant in settings["variants"]:
            for seed in variant["seeds"]:
                out = generate(model, tokenizer, device, prompt["text"], settings["max_new_tokens"],
                               variant["temperature"], variant["top_k"], variant["top_p"], seed)
                results.append({"id": prompt["id"], "lang": prompt["lang"], "variant": variant["name"],
                                "seed": seed, **out})
        print(f"{prompt['id']}: done", file=sys.stderr)
    seconds = time.perf_counter() - start

    meta = {"label": args.label, "checkpoint": info["checkpoint"], "step": info["step"],
            "checkpoint_sha256": sha256_file(args.checkpoint),
            "prompts_file": str(args.prompts.resolve().relative_to(ROOT)) if args.prompts.resolve().is_relative_to(ROOT) else str(args.prompts),
            "prompts_sha256": sha256_file(args.prompts), "frozen_on": spec["frozen_on"],
            "settings": settings, "device": str(device), "dtype": settings["dtype"],
            "torch_version": torch.__version__,
            "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "seconds": round(seconds, 1)}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    json_path.write_text(json.dumps({"meta": meta, "results": results}, ensure_ascii=False, indent=1) + "\n",
                         encoding="utf-8")
    write_markdown(md_path, meta, prompts, results)
    print(f"Wrote {json_path} and {md_path} ({len(results)} generations in {seconds:.0f}s)", file=sys.stderr)


if __name__ == "__main__":
    main()
