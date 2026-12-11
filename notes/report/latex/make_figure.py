"""Draw the two figures of the LaTeX report.

fig_curves.pdf: GPU training-log validation of R1, R2, T and t_replay (committed logs in notes/day1,
day2, day3). fig_tradeoff.pdf: Italian test gain against English forgetting of the final models
(final Mac CPU fp32 evaluation: notes/results/<run>_summary.json; B from
notes/results/result_json/b.json). Each figure is written with its plotted values (.csv). Run from the repository root:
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
fig, (ita, eng) = plt.subplots(2, 1, figsize=(3.3, 2.6), sharex=True)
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
ita.set_ylabel("Italian dev", fontsize=6.5)
eng.set_ylabel("English CE", fontsize=6.5)
eng.set_xlabel("training tokens (millions); dotted: start of decay")
ita.legend(fontsize=6, frameon=False)
fig.tight_layout(pad=0.3, h_pad=0.4)
fig.savefig(OUT / "fig_curves.pdf", bbox_inches="tight", pad_inches=0.02)
with (OUT / "fig_curves.csv").open("w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0]))
    w.writeheader()
    w.writerows(rows)


# ---------- Italian gain against English forgetting (final evaluation) ----------

def losses(name):
    if name == "b":
        b = json.loads((ROOT / "notes/results/result_json/b.json").read_text())["evaluation"]
        ita = next(t["value"] for t in b["task_specific_outputs"] if t["name"] == "italian_test_loss")
        return ita, b["final_ce"]
    s = json.loads((ROOT / f"notes/results/{name}_summary.json").read_text())
    return s["loss"]["ita_test"]["loss"], s["english_val_loss_course_protocol"]


r0_ita, r0_eng = losses("r0")
MODELS = [("R0", "r0"), ("R1", "r1"), ("R2", "r2"), ("T", "t"), ("B", "b"), ("T+replay\n(post hoc)", "t_replay")]
points = {}
for label, name in MODELS:
    ita, eng = losses(name)
    points[name] = (eng - r0_eng, r0_ita - ita, label)
fig, ax = plt.subplots(figsize=(3.3, 1.9))
offsets = {"r0": (4, -8), "r1": (-4, 4), "r2": (4, 3), "t": (-4, -9), "b": (4, -3), "t_replay": (4, -14)}
for name, (f, g, label) in points.items():
    ax.plot(f, g, "o", ms=4, mfc="white" if name == "t_replay" else None,
            color="black" if name in ("r0", "b") else "C0")
    ha = "right" if offsets[name][0] < 0 else "left"
    ax.annotate(label, (f, g), xytext=offsets[name], textcoords="offset points", fontsize=6, ha=ha)
for a, b in (("r1", "r2"), ("t", "t_replay")):
    ax.annotate("", xy=points[b][:2], xytext=points[a][:2],
                arrowprops={"arrowstyle": "->", "color": "C1", "lw": 0.8, "shrinkA": 4, "shrinkB": 4})
ax.text(0.97, 0.5, "arrows: + 10% English replay", transform=ax.transAxes, fontsize=5.5,
        color="C1", ha="right")
ax.set_xlabel("English forgetting F (nats/token)")
ax.set_ylabel("Italian gain G")
ax.set_xlim(-0.1, 1.85)
ax.set_ylim(-0.2, 2.55)
ax.grid(alpha=0.3, lw=0.4)
fig.tight_layout(pad=0.3)
fig.savefig(OUT / "fig_tradeoff.pdf", bbox_inches="tight", pad_inches=0.02)
with (OUT / "fig_tradeoff.csv").open("w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["model", "english_forgetting_F", "italian_gain_G"])
    for name, (fv, gv, _) in points.items():
        w.writerow([name, fv, gv])
