"""Layered versions of two presentation charts, so the slides can reveal them step by step.

Draws the trade-off scatter (slide "tradeoff") and the token-movement grid (slide "tokens")
exactly as make_charts.py does, then saves them as a base image (axes, labels, legend) plus
transparent overlay images of the same size. Stacked in order, the layers give back the
full chart; tradeoff_full.png and l2rot_main_full.png are the stacked result, for checking.

Layers:
  tradeoff_0_base.png, then one per run in order R0, B, R1, R1+replay, T, T+replay
  (tradeoff_1_r0.png ... tradeoff_6_t_replay.png), then tradeoff_7_arrows.png.
  l2rot_main_0_base.png, then l2rot_main_1.png ... _5.png (the token dots, in five random
  batches with a fixed seed, all four panels at once), then l2rot_main_6_avg.png (averages).

Usage: .venv/bin/python notes/presentation/make_chart_layers.py <output-dir>
Run from the repository root with .venv/bin/python.
"""
import csv, json, random, sys
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch

ROOT = Path.cwd()
OUT = Path(sys.argv[1])
OUT.mkdir(parents=True, exist_ok=True)
BG, INK, MUTED, GRID = "#FAF8F3", "#14213D", "#5B6475", "#E4E1D8"
BLUE, VERM, GREY = "#0072B2", "#D55E00", "#8A8F98"
IT_C, EN_C = "#009E73", "#CC79A7"
plt.rcParams.update({
    "font.family": "Helvetica Neue", "font.size": 17, "axes.labelsize": 19,
    "xtick.labelsize": 17, "ytick.labelsize": 17, "axes.edgecolor": MUTED,
    "axes.labelcolor": INK, "xtick.color": MUTED, "ytick.color": MUTED,
    "axes.spines.top": False, "axes.spines.right": False, "axes.linewidth": 1.2,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 1.0, "axes.axisbelow": True,
    "figure.facecolor": BG, "axes.facecolor": BG, "savefig.facecolor": BG,
    "lines.linewidth": 3.2, "legend.frameon": False,
})
DPI = 200


def save_layers(fig, stem, layers, extra_decor=()):
    """layers: list of (suffix, [artists]). Saves the base without any layer artist, then each
    layer alone on a transparent background, then the full chart."""
    fig.canvas.draw()
    fig.set_layout_engine("none")  # freeze positions so every layer lines up
    decor = list(extra_decor)
    for ax in fig.axes:
        decor += [ax.xaxis, ax.yaxis, ax.title, ax._left_title, ax._right_title, *ax.spines.values()]
    decor += fig.legends + [t for t in (fig._supxlabel, fig._supylabel) if t is not None]
    data = [a for _, arts in layers for a in arts]
    fig.savefig(OUT / f"{stem}_full.png", dpi=DPI)
    for a in data:
        a.set_visible(False)
    fig.savefig(OUT / f"{stem}_0_base.png", dpi=DPI)
    for a in decor:
        a.set_visible(False)
    for i, (suffix, arts) in enumerate(layers, 1):
        for a in arts:
            a.set_visible(True)
        fig.savefig(OUT / f"{stem}_{i}{suffix}.png", dpi=DPI, transparent=True)
        for a in arts:
            a.set_visible(False)
    plt.close(fig)


# ---- trade-off scatter (same drawing as make_charts.py) ----
pts = {r["model"]: (float(r["english_forgetting_F"]), float(r["italian_gain_G"]))
       for r in csv.DictReader(open(ROOT / "notes/report/latex/fig_tradeoff.csv"))}
fig, ax = plt.subplots(figsize=(11, 7.2), layout="constrained")
style = {"r0": ("R0  (start)", GREY, "o", True, (14, -4), "left"),
         "b": ("B  (bias only)", GREY, "D", True, (14, 4), "left"),
         "r1": ("R1", BLUE, "o", True, (0, 22), "center"),
         "r2": ("R1+replay", BLUE, "o", False, (0, 22), "center"),
         "t": ("T", VERM, "s", True, (0, -26), "center"),
         "t_replay": ("T+replay", VERM, "s", False, (0, -26), "center")}
arrows = []
for s, e, c, dy in (("r1", "r2", BLUE, 16), ("t", "t_replay", VERM, -18)):
    arrows.append(ax.add_patch(FancyArrowPatch(pts[s], pts[e], arrowstyle="-|>", mutation_scale=26,
                                               lw=2.6, color=c, shrinkA=16, shrinkB=16, zorder=2)))
    mx, my = (pts[s][0] + pts[e][0]) / 2, (pts[s][1] + pts[e][1]) / 2
    arrows.append(ax.annotate("+ 10% English replay", (mx, my), xytext=(0, dy), textcoords="offset points",
                              ha="center", va="center", fontsize=18, color=c, style="italic"))
run_layers = []
for n, (lab, c, m, filled, off, ha) in style.items():
    x, y = pts[n]
    (mark,) = ax.plot(x, y, m, ms=17, mec=c, mew=3, mfc=c if filled else BG, zorder=3)
    text = ax.annotate(lab, (x, y), xytext=off, textcoords="offset points", ha=ha, va="center",
                       fontsize=19, color=INK)
    run_layers.append(("_" + {"r2": "r1_replay"}.get(n, n), [mark, text]))
ax.set_xlim(-0.1, 1.85)
ax.set_ylim(-0.4, 2.7)
ax.set_xlabel("English forgetting  F  (rise in English loss, nats/token)")
ax.set_ylabel("Italian gain  G  (drop in Italian loss)")
hint = ax.text(-0.08, 2.62, "better: up and to the left", fontsize=16, color=MUTED, va="top")
save_layers(fig, "tradeoff", run_layers + [("_arrows", arrows)], extra_decor=[hint])

# ---- token movement grid (same drawing as l2rot_grid in make_charts.py, main version) ----
# Slide 9 and the appendix charts use the 200-token explorer data (80 Italian, 80 English).
D = json.load(open(ROOT / "notes/presentation/token_explorer/data.json"))
RUNS4 = [("R1", "R1: all parameters", BLUE, True), ("R2", "R1+replay", BLUE, False),
         ("T", "T: tables only", VERM, True), ("T+Replay", "T+replay", VERM, False)]
IE = {"Italian": IT_C, "English": EN_C}
BATCHES = 5
sp = D["spaces"]["token_embedding"]
fig, axes = plt.subplots(2, 2, figsize=(11, 7.6), layout="constrained", sharex=True, sharey=True)
dot_layers = [[] for _ in range(BATCHES)]
avg_layer = []
for ax, (run, title, c, _) in zip(axes.flat, RUNS4):
    rd = sp["runs"][run]
    for cat, col in IE.items():
        ids = [i for i, t in enumerate(D["tokens"]) if t["category"] == cat]
        # Same points as make_charts.py, split into batches; the draw order inside each
        # category is kept, so overlaps look the same.
        order = ids[:]
        random.Random(f"{run}-{cat}").shuffle(order)
        batch_of = {i: k * BATCHES // len(order) for k, i in enumerate(order)}
        for b in range(BATCHES):
            sel = [i for i in ids if batch_of[i] == b]
            dot_layers[b].append(ax.scatter([rd["l2"][-1][i] for i in sel], [rd["rot"][-1][i] for i in sel],
                                            s=46, color=col, edgecolor=BG, linewidth=0.6, alpha=0.9, zorder=3))
        mx = sum(rd["l2"][-1][i] for i in ids) / len(ids)
        my = sum(rd["rot"][-1][i] for i in ids) / len(ids)
        avg_layer += ax.plot(mx, my, "X", ms=17, color=col, mec=INK, mew=1.4, zorder=4)
    ax.set_title(title, loc="left", fontsize=19, color=c, pad=8, weight="bold")
    ax.set_xlim(0, 2.65)
    ax.set_ylim(0, 0.7)
fig.supxlabel("how far each token moved (L2 distance from R0)", fontsize=19, color=INK)
fig.supylabel("how much it turned (1 − cos)", fontsize=19, color=INK)
for cat, col in IE.items():
    axes[0, 0].plot([], [], "o", color=col, ms=10, label={"Italian": "Italian tokens", "English": "English tokens"}[cat])
axes[0, 0].plot([], [], "X", color=GREY, mec=INK, ms=13, label="average")
fig.legend(loc="outside upper center", ncol=3, fontsize=17, handletextpad=0.2, columnspacing=1.6)
save_layers(fig, "l2rot_main", [("", d) for d in dot_layers] + [("_avg", avg_layer)])


def mean_last(run, key, cat):
    ids = [i for i, t in enumerate(D["tokens"]) if t["category"] == cat]
    return sum(sp["runs"][run][key][-1][i] for i in ids) / len(ids)


print("token slide numbers:", {c: sum(t["category"] == c for t in D["tokens"]) for c in IE})
for cat in ("English", "Italian"):
    for a, b in (("T", "T+Replay"), ("R1", "R2")):
        ma, mb = mean_last(a, "l2", cat), mean_last(b, "l2", cat)
        print(f"{cat} mean L2 {a} {ma:.3f} -> {b} {mb:.3f} ({100 * (mb / ma - 1):+.0f}%)")
print(f"Italian mean 1-cos: T {mean_last('T', 'rot', 'Italian'):.3f} / "
      f"R1 {mean_last('R1', 'rot', 'Italian'):.3f} = "
      f"{mean_last('T', 'rot', 'Italian') / mean_last('R1', 'rot', 'Italian'):.1f}x")
print("wrote layers to", OUT)
