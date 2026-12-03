"""Forgetting curves: Italian dev loss and English validation loss versus training tokens.

Planned analysis of the proposal. Reads the "validation" events of each run's metrics.jsonl
(train_adapt.py evaluates both every --eval-interval steps, at step 0 and at the end) and draws
two panels sharing the x axis (training tokens). Dashed vertical lines mark the end of warmup and
the start of the decay of each run's schedule. The underlying numbers are written next to the
figure as CSV, as the course asks for plots.

With --x ita_tokens the x axis is the number of Italian tokens seen instead (the proposal asks for
both: R2 sees 10% fewer Italian tokens than R1 at every step). The schedule lines are then placed at
the Italian share of each run's schedule; a run that saw no Italian tokens is refused.

Example:
  .venv/bin/python scripts/plot_curves.py runs/r1 runs/r2 runs/t --out runs/analysis/curves
  .venv/bin/python scripts/plot_curves.py runs/r1 runs/r2 runs/t --x ita_tokens --out runs/analysis/curves_ita
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402


def load(run: Path) -> tuple[dict, list[dict]]:
    events = [json.loads(line) for line in (run / "metrics.jsonl").read_text().splitlines()]
    start = next(e for e in events if e["event"] == "start")
    points = {e["step"]: e for e in events if e["event"] == "validation"}  # a resumed run may repeat a step
    return start["schedule"], [points[s] for s in sorted(points)]


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("runs", nargs="+", type=Path)
    p.add_argument("--labels", nargs="+")
    p.add_argument("--out", type=Path, required=True, help="Output path without extension (.png, .csv)")
    p.add_argument("--x", choices=["tokens", "ita_tokens"], default="tokens",
                   help="x axis: all training tokens (default) or Italian tokens seen")
    args = p.parse_args()
    labels = args.labels or [r.name for r in args.runs]
    if len(labels) != len(args.runs):
        p.error("one label per run")

    figure, (ita, eng) = plt.subplots(2, 1, figsize=(8, 7), sharex=True)
    rows = []
    for label, run in zip(labels, args.runs):
        schedule, points = load(run)
        if args.x == "ita_tokens" and not any(pt.get("ita_tokens") for pt in points):
            p.error(f"{run} saw no Italian tokens; leave it out of an --x ita_tokens plot")
        if any(args.x not in pt for pt in points):
            p.error(f"{run}: some validation events have no {args.x} field")
        tokens = [pt[args.x] / 1e6 for pt in points]
        line, = ita.plot(tokens, [pt["dev_ita_loss"] for pt in points], marker="o", markersize=3, label=label)
        eng.plot(tokens, [pt["val_eng_loss"] for pt in points], marker="o", markersize=3, color=line.get_color())
        share = 1.0 if args.x == "tokens" else schedule["ita_tokens"] / schedule["total_scheduled_tokens"]
        per_step = schedule["tokens_per_step"] * share / 1e6
        last_step = points[-1]["step"]
        for axis in (ita, eng):  # only the schedule points the run actually reached
            if last_step >= schedule["warmup_steps"]:
                axis.axvline(schedule["warmup_steps"] * per_step, color=line.get_color(), linestyle=":", linewidth=0.8)
            if last_step >= schedule["stage1_steps"]:
                axis.axvline(schedule["stage1_steps"] * per_step, color=line.get_color(), linestyle="--", linewidth=0.8)
        rows += [{"run": label, "step": pt["step"], "tokens": pt["tokens"], "ita_tokens": pt.get("ita_tokens"),
                  "eng_tokens": pt.get("eng_tokens"), "dev_ita_loss": pt["dev_ita_loss"],
                  "val_eng_loss": pt["val_eng_loss"]} for pt in points]
    ita.set_ylabel("Italian dev loss (nats/token)")
    eng.set_ylabel("English validation loss (nats/token)")
    eng.set_xlabel("training tokens (millions)" if args.x == "tokens" else "Italian tokens seen (millions)")
    ita.set_title("Italian gain and English forgetting during adaptation\n"
                  "(dotted: end of warmup, dashed: start of decay)", fontsize=10)
    ita.legend()
    for axis in (ita, eng):
        axis.grid(alpha=0.3)
    figure.tight_layout()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(args.out.with_suffix(".png"), dpi=150)
    with args.out.with_suffix(".csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(f"Wrote {args.out.with_suffix('.png')} and {args.out.with_suffix('.csv')} ({len(rows)} points)")


if __name__ == "__main__":
    main()
