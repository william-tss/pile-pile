"""Table of adaptation runs from their metrics.jsonl (monitoring, pilot selection). Standard library only.

For each run directory: status, steps done, tokens per language, Italian dev and English
validation loss at step 0 and at the last evaluation, the largest gradient norm, median
throughput. With --pilots, applies the selection rule of the proposal: lowest final Italian dev
loss; if two are within 0.01, the one with the lower English validation loss.

Example:
  python3 scripts/summarize_runs.py runs/pilot_q runs/pilot_h runs/pilot_f --pilots
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import statistics


def summarize(directory: Path) -> dict:
    events = [json.loads(line) for line in (directory / "metrics.jsonl").read_text().splitlines()]
    start = next(e for e in events if e["event"] == "start")
    train = [e for e in events if e["event"] == "train"]
    validation = [e for e in events if e["event"] == "validation"]
    last = train[-1] if train else {}
    status = (directory / "status").read_text().strip() if (directory / "status").exists() else "?"
    return {
        "run": directory.name, "status": status,
        "steps": f"{last.get('step', 0)}/{start['schedule']['total_steps']}",
        "ita_tokens": last.get("ita_tokens", 0), "eng_tokens": last.get("eng_tokens", 0),
        "dev_ita_0": validation[0]["dev_ita_loss"] if validation and validation[0]["step"] == 0 else None,
        "val_eng_0": validation[0]["val_eng_loss"] if validation and validation[0]["step"] == 0 else None,
        "eval_step": validation[-1]["step"] if validation else None,
        "dev_ita": validation[-1]["dev_ita_loss"] if validation else None,
        "val_eng": validation[-1]["val_eng_loss"] if validation else None,
        "max_grad_norm": max((e["grad_norm"] for e in train), default=None),
        "median_tok_s": statistics.median(e["tokens_per_second"] for e in train[1:]) if len(train) > 1 else None,
    }


def fmt(value) -> str:
    if value is None:
        return "-"
    return f"{value:.4f}" if isinstance(value, float) and value < 100 else (
        f"{value:,.0f}" if isinstance(value, (int, float)) else str(value))


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("runs", nargs="+", type=Path)
    p.add_argument("--pilots", action="store_true", help="Apply the pilot selection rule")
    args = p.parse_args()
    rows = [summarize(d) for d in args.runs]
    columns = list(rows[0])
    print(" | ".join(columns))
    for row in rows:
        print(" | ".join(fmt(row[c]) for c in columns))
    if args.pilots:
        finished = [r for r in rows if r["status"] == "complete" and r["dev_ita"] is not None]
        if len(finished) != len(rows):
            print("\nNot all pilots are complete; no selection.")
            return
        best = min(finished, key=lambda r: r["dev_ita"])
        close = [r for r in finished if r["dev_ita"] - best["dev_ita"] <= 0.01]
        winner = min(close, key=lambda r: r["val_eng"])
        print(f"\nSelection rule -> {winner['run']} (dev {winner['dev_ita']:.4f}, English {winner['val_eng']:.4f}; "
              f"{len(close)} run(s) within 0.01 of the best dev loss)")


if __name__ == "__main__":
    main()
