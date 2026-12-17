"""Draw the two figures of the LaTeX report.

fig_curves.pdf: GPU training-log validation of R1, R1+replay (R2), T and t_replay (committed logs in notes/day1,
day2, day3). fig_tradeoff.pdf: Italian test gain against English forgetting of the final models
(final Mac CPU fp32 evaluation: notes/results/<run>_summary.json; B from
notes/results/result_json/b.json). Each figure is written with its plotted values (.csv).

Encoding of the 2x2 design: hue = what trains (blue: all parameters, vermillion: token tables only;
Okabe-Ito colour-blind-safe pair), line style / marker fill = data (solid or filled: 100% Italian;
dashed or open: 10% English replay); grey for the controls R0 and B. Figures are drawn at the
column width (3.25 in) so LaTeX does not rescale the fonts.

Run from the repository root:
  .venv/bin/python notes/report/latex/make_figure.py
"""
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import FancyArrowPatch

ROOT = Path(__file__).resolve().parents[3]
OUT = Path(__file__).resolve().parent
TARGET_CE = 3.0081611946225166  # course scratch-training target on the frozen English validation
WIDTH = 3.25  # CVPR column width in inches
BLUE, VERM, GREY, INK = "#0072B2", "#D55E00", "#777777", "#222222"

plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Times New Roman", "Times", "STIXGeneral"],
    "mathtext.fontset": "stix",
    "font.size": 8, "axes.labelsize": 8, "xtick.labelsize": 7, "ytick.labelsize": 7,
    "legend.fontsize": 7, "pdf.fonttype": 42, "ps.fonttype": 42,
    "figure.constrained_layout.use": True, "savefig.pad_inches": 0.015,
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.linewidth": 0.6, "axes.edgecolor": "#333333", "axes.labelcolor": INK,
    "axes.grid": True, "axes.grid.axis": "y", "axes.axisbelow": True,
    "grid.linewidth": 0.4, "grid.color": "#DDDDDD",
    "xtick.major.size": 3, "ytick.major.size": 3, "xtick.major.width": 0.6,
    "ytick.major.width": 0.6, "xtick.color": "#333333", "ytick.color": "#333333",
    "lines.linewidth": 1.2, "legend.frameon": False,
})

# ---------- Figure 1: training curves (GPU training-log validation) ----------

RUNS = [("R1", "notes/day1/r1", BLUE, "-"), ("R1+replay", "notes/day2/r2", BLUE, "--"),
        ("T", "notes/day2/t", VERM, "-"), ("T+replay (post hoc)", "notes/day3/t_replay", VERM, "--")]
fig, (ita, eng) = plt.subplots(2, 1, sharex=True, figsize=(WIDTH, 2.25))
rows, decay = [], None
for label, path, color, ls in RUNS:
    events = [json.loads(line) for line in (ROOT / path / "metrics.jsonl").open()]
    start = next(e for e in events if e["event"] == "start")
    decay = start["schedule"]["stage1_steps"] * start["schedule"]["tokens_per_step"] / 1e6
    vals = [e for e in events if e["event"] == "validation"]
    x = [e["tokens"] / 1e6 for e in vals]
    ita.plot(x, [e["dev_ita_loss"] for e in vals], color=color, ls=ls, label=label)
    eng.plot(x, [e["val_eng_loss"] for e in vals], color=color, ls=ls)
    rows += [{"run": label, "tokens": e["tokens"], "dev_ita_loss": e["dev_ita_loss"],
              "val_eng_loss": e["val_eng_loss"]} for e in vals]
for ax in (ita, eng):
    ax.axvline(decay, color=GREY, lw=0.6, ls=":")
    ax.set_xlim(0, 1000)
eng.axhline(TARGET_CE, color=GREY, lw=0.6, ls=(0, (4, 2)))
eng.text(300, TARGET_CE - 0.05, "course CE target", fontsize=6.5, color=GREY, ha="center", va="top")
eng.text(decay + 10, TARGET_CE - 0.05, "LR decay", fontsize=6.5, color=GREY, ha="left", va="top")
ita.set_yticks([2.0, 2.5, 3.0, 3.5, 4.0])
eng.set_yticks([3.0, 3.5, 4.0, 4.5])
ita.set_ylabel("Italian dev loss")
eng.set_ylabel("English CE")
eng.set_xlabel("Training tokens (millions)")
ita.legend(ncol=2, loc="upper right", handlelength=2.2, columnspacing=1.2, borderaxespad=0.2)
for ax, tag in ((ita, "(a)"), (eng, "(b)")):
    ax.text(0.06, 0.97, tag, transform=ax.transAxes, fontweight="bold", va="top", ha="left")
fig.savefig(OUT / "fig_curves.pdf")
with (OUT / "fig_curves.csv").open("w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0]))
    w.writeheader()
    w.writerows(rows)

# ---------- Figure 2: Italian gain against English forgetting (final evaluation) ----------


def losses(name):
    if name == "b":
        b = json.loads((ROOT / "notes/results/result_json/b.json").read_text())["evaluation"]
        ita_loss = next(t["value"] for t in b["task_specific_outputs"] if t["name"] == "italian_test_loss")
        return ita_loss, b["final_ce"]
    s = json.loads((ROOT / f"notes/results/{name}_summary.json").read_text())
    return s["loss"]["ita_test"]["loss"], s["english_val_loss_course_protocol"]


r0_ita, r0_eng = losses("r0")
# name: (label, colour, marker, filled, label offset in points, horizontal alignment)
MODELS = {
    "r0": ("R0", GREY, "o", True, (0, -9), "center"),
    "b": ("B", GREY, "D", True, (5, 1), "left"),
    "r1": ("R1", BLUE, "o", True, (0, 7), "center"),
    "r2": ("R1+replay", BLUE, "o", False, (0, 7), "center"),
    "t": ("T", VERM, "s", True, (0, -11), "center"),
    "t_replay": ("T+replay\n(post hoc)", VERM, "s", False, (0, -14), "center"),
}
points = {}
for name in MODELS:
    ita_loss, eng_loss = losses(name)
    points[name] = (eng_loss - r0_eng, r0_ita - ita_loss)
fig, ax = plt.subplots(figsize=(WIDTH, 1.55))
ax.grid(axis="both")
for start, end, color, dy in (("r1", "r2", BLUE, 6), ("t", "t_replay", VERM, -9)):
    ax.add_patch(FancyArrowPatch(points[start], points[end], arrowstyle="-|>", mutation_scale=8,
                                 lw=0.9, color=color, shrinkA=6, shrinkB=6, zorder=2))
    mid = ((points[start][0] + points[end][0]) / 2, (points[start][1] + points[end][1]) / 2)
    ax.annotate("+10% English replay", mid, xytext=(0, dy), textcoords="offset points", fontsize=6.5,
                color=color, style="italic", ha="center", va="center")
for name, (label, color, marker, filled, offset, ha) in MODELS.items():
    f_val, g_val = points[name]
    ax.plot(f_val, g_val, marker, ms=5, mec=color, mew=1.0, mfc=color if filled else "white", zorder=3)
    ax.annotate(label, (f_val, g_val), xytext=offset, textcoords="offset points", fontsize=7,
                color=INK, ha=ha, va="center")
ax.set_xlim(-0.08, 1.8)
ax.set_ylim(-0.42, 2.65)
ax.set_xlabel("English forgetting $F$ (nats/token)")
ax.set_ylabel("Italian gain $G$")
ax.legend(handles=[Line2D([], [], ls="", marker="o", color=BLUE, ms=4, label="all parameters"),
                   Line2D([], [], ls="", marker="s", color=VERM, ms=4, label="token tables only")],
          loc="lower right", handletextpad=0.3, borderaxespad=0.2)
fig.savefig(OUT / "fig_tradeoff.pdf")
with (OUT / "fig_tradeoff.csv").open("w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["model", "english_forgetting_F", "italian_gain_G"])
    for name, (f_val, g_val) in points.items():
        w.writerow([name, f_val, g_val])
