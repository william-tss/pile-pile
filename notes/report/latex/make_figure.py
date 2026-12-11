"""Draw fig_curves.pdf for the LaTeX report: GPU training-log validation of R1, R2, T and t_replay.

Reads only the committed training logs (notes/day1, day2, day3) and writes the figure and the
plotted values (fig_curves.csv) next to this file. Run from the repository root:
  .venv/bin/python notes/report/latex/make_figure.py
"""
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[3]
OUT = Path(__file__).resolve().parent
RUNS = [("R1", "notes/day1/r1"), ("R2", "notes/day2/r2"), ("T", "notes/day2/t"),
        ("T+replay (post hoc)", "notes/day3/t_replay")]
TARGET_CE = 3.0081611946225166  # course scratch-training target on the frozen English validation

plt.rcParams.update({"font.size": 7, "font.family": "serif"})
fig, (ita, eng) = plt.subplots(2, 1, figsize=(3.3, 3.3), sharex=True)
rows, decay = [], None
for label, path in RUNS:
    events = [json.loads(l) for l in (ROOT / path / "metrics.jsonl").open()]
    start = next(e for e in events if e["event"] == "start")
    decay = start["schedule"]["stage1_steps"] * start["schedule"]["tokens_per_step"] / 1e6
    vals = [e for e in events if e["event"] == "validation"]
    x = [e["tokens"] / 1e6 for e in vals]
    style = {"ls": "--"} if "post hoc" in label else {}
    line, = ita.plot(x, [e["dev_ita_loss"] for e in vals], lw=1, label=label, **style)
    eng.plot(x, [e["val_eng_loss"] for e in vals], lw=1, color=line.get_color(), **style)
    rows += [{"run": label, "tokens": e["tokens"], "dev_ita_loss": e["dev_ita_loss"],
              "val_eng_loss": e["val_eng_loss"]} for e in vals]
for ax in (ita, eng):
    ax.axvline(decay, color="grey", lw=0.6, ls=":")
    ax.grid(alpha=0.3, lw=0.4)
eng.axhline(TARGET_CE, color="black", lw=0.6, ls="-.")
eng.text(1000, TARGET_CE - 0.04, "course CE target (scratch)", fontsize=5.5, ha="right", va="top")
ita.set_ylabel("Italian dev loss")
eng.set_ylabel("English val. CE")
eng.set_xlabel("training tokens (millions); dotted: start of decay")
ita.legend(fontsize=6, frameon=False)
fig.tight_layout(pad=0.3, h_pad=0.4)
fig.savefig(OUT / "fig_curves.pdf")
with (OUT / "fig_curves.csv").open("w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0]))
    w.writeheader()
    w.writerows(rows)
