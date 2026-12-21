"""Charts for the HTML presentation, drawn from the report's committed data.

Inputs: notes/report/latex/fig_curves.csv and fig_tradeoff.csv (report figures),
notes/presentation/token_explorer/data.json (data of the exploratory token analysis),
notes/presentation/data/lr_schedule.csv and lr_pilots.csv (from extract_training_logs.py).
Usage: .venv/bin/python notes/presentation/make_charts.py <output-dir>
Run from the repository root with .venv/bin/python.
"""
import csv, json, sys
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch

ROOT = Path.cwd()
OUT = Path(sys.argv[1])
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


def save(fig, name):
    fig.savefig(OUT / name, dpi=DPI)
    plt.close(fig)


# ---- training curves: English CE and Italian dev, side by side ----
rows = list(csv.DictReader(open(ROOT / "notes/report/latex/fig_curves.csv")))
runs = [("R1", "R1", BLUE, "-"), ("R1+replay", "R1+replay", BLUE, (0, (5, 2.5))),
        ("T", "T", VERM, "-"), ("T+replay (post hoc)", "T+replay", VERM, (0, (5, 2.5)))]
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 6.2), layout="constrained", sharey=True)
for key, label, c, ls in runs:
    r = [x for x in rows if x["run"] == key]
    t = [int(x["tokens"]) / 1e6 for x in r]
    ax1.plot(t, [float(x["dev_ita_loss"]) for x in r], color=c, ls=ls)
    ax2.plot(t, [float(x["val_eng_loss"]) for x in r], color=c, ls=ls)
    dy = {"R1": 12, "T": -12}.get(label, 0)
    ax2.annotate(label, (t[-1], float(r[-1]["val_eng_loss"])), xytext=(10, dy),
                 textcoords="offset points", va="center", fontsize=18, color=INK)
ax2.axhline(2.796, color=GREY, lw=1.4, ls=":")
ax2.text(1010, 2.796, "R0 = 2.80", color=MUTED, fontsize=16, va="center")
ax1.set_ylim(1.7, 5.0)
ax1.set_ylabel("loss (nats per token)")
ax2.tick_params(labelleft=True)
for ax, title, sub in ((ax1, "ITALIAN", "dev loss · lower = better Italian"),
                       (ax2, "ENGLISH", "validation loss · higher = more forgetting")):
    ax.set_xlim(0, 1000)
    ax.set_xlabel("training tokens (millions)")
    ax.set_title(title, loc="left", fontsize=30, color=INK, pad=40, weight="bold")
    ax.text(0, 1.035, sub, transform=ax.transAxes, fontsize=19, color=MUTED, va="bottom")
ax2.set_xlim(0, 1180)
ax2.set_xticks([0, 200, 400, 600, 800, 1000])
save(fig, "curves.png")

# ---- trade-off scatter ----
pts = {r["model"]: (float(r["english_forgetting_F"]), float(r["italian_gain_G"]))
       for r in csv.DictReader(open(ROOT / "notes/report/latex/fig_tradeoff.csv"))}
fig, ax = plt.subplots(figsize=(11, 7.2), layout="constrained")
style = {"r0": ("R0  (start)", GREY, "o", True, (14, -4), "left"),
         "b": ("B  (bias only)", GREY, "D", True, (14, 4), "left"),
         "r1": ("R1", BLUE, "o", True, (0, 22), "center"),
         "r2": ("R1+replay", BLUE, "o", False, (0, 22), "center"),
         "t": ("T", VERM, "s", True, (0, -26), "center"),
         "t_replay": ("T+replay", VERM, "s", False, (0, -26), "center")}
for s, e, c, dy in (("r1", "r2", BLUE, 16), ("t", "t_replay", VERM, -18)):
    ax.add_patch(FancyArrowPatch(pts[s], pts[e], arrowstyle="-|>", mutation_scale=26,
                                 lw=2.6, color=c, shrinkA=16, shrinkB=16, zorder=2))
    mx, my = (pts[s][0] + pts[e][0]) / 2, (pts[s][1] + pts[e][1]) / 2
    ax.annotate("+ 10% English replay", (mx, my), xytext=(0, dy), textcoords="offset points",
                ha="center", va="center", fontsize=18, color=c, style="italic")
for n, (lab, c, m, filled, off, ha) in style.items():
    x, y = pts[n]
    ax.plot(x, y, m, ms=17, mec=c, mew=3, mfc=c if filled else BG, zorder=3)
    ax.annotate(lab, (x, y), xytext=off, textcoords="offset points", ha=ha, va="center",
                fontsize=19, color=INK)
ax.set_xlim(-0.1, 1.85)
ax.set_ylim(-0.4, 2.7)
ax.set_xlabel("English forgetting  F  (rise in English loss, nats/token)")
ax.set_ylabel("Italian gain  G  (drop in Italian loss)")
ax.text(-0.08, 2.62, "better: up and to the left", fontsize=16, color=MUTED, va="top")
save(fig, "tradeoff.png")

# ---- token maps from the exploratory analysis ----
D = json.load(open(ROOT / "notes/presentation/token_explorer/data.json"))
space = D["spaces"]["token_embedding"]
cats = {"Italian": IT_C, "English": EN_C, "Shared / Punct / Num": GREY,
        "Accented / Byte fragments": "#E69F00"}
fig, axes = plt.subplots(1, 2, figsize=(16, 6.6), layout="constrained", sharex=True, sharey=True)
for ax, run, title in ((axes[0], "T", "T: tables only, 100% Italian"),
                       (axes[1], "T+Replay", "T+replay: tables only, 10% replay")):
    xy = space["runs"][run]["xy"]
    for i, tok in enumerate(D["tokens"]):
        c = cats[tok["category"]]
        x0, y0 = xy[0][i]
        x1, y1 = xy[-1][i]
        ax.plot([p[i][0] for p in xy], [p[i][1] for p in xy], color=c, lw=1.4, alpha=0.55)
        ax.plot(x0, y0, "o", ms=6, mfc=BG, mec=c, mew=1.4)
        ax.plot(x1, y1, "o", ms=7, color=c)
    ax.set_title(title, loc="left", fontsize=19, color=INK, pad=10)
    ax.set_xlabel(f"PC1 ({space['explained_variance'][0]:.0f}% of variance)")
axes[0].set_ylabel(f"PC2 ({space['explained_variance'][1]:.0f}%)")
for lab, c in (("Italian tokens", IT_C), ("English tokens", EN_C),
               ("shared / punctuation / numbers", GREY), ("accent byte fragments", "#E69F00")):
    axes[0].plot([], [], "o", color=c, ms=10, label=lab)
fig.legend(loc="outside upper center", ncol=4, fontsize=17, handletextpad=0.2, columnspacing=1.6)
save(fig, "tokens_pca.png")

# ---- false friends: exact 640-d cosines, margin = sim(Italian meaning) - sim(English meaning) ----
ff = [f for f in D["false_friends"] if f["word"] != "\u00b7influenza"]  # also means flu in Italian
order = sorted(ff, key=lambda f: f["runs"]["T"]["y"][0] - f["runs"]["T"]["x"][0])
fig, ax = plt.subplots(figsize=(10.5, 7.0), layout="constrained")
ax.axvline(0, color=GREY, lw=1.4, ls=(0, (5, 3)))
ax.text(0.004, -0.75, "Italian meaning wins \u203a", color=MUTED, fontsize=15)
ax.text(-0.004, -0.75, "\u2039 English meaning wins", color=MUTED, fontsize=15, ha="right")
for k, item in enumerate(order):
    m = {r: v["y"][-1] - v["x"][-1] for r, v in item["runs"].items()}
    m0 = item["runs"]["R1"]["y"][0] - item["runs"]["R1"]["x"][0]
    hi = max(m["R1"], m["T"])
    ax.plot([m0, hi], [k, k], color=GRID, lw=6, solid_capstyle="round", zorder=1)
    ax.plot(m0, k, "o", ms=14, mfc=BG, mec=GREY, mew=2.5, zorder=3)
    ax.plot(m["R1"], k, "o", ms=14, color=BLUE, zorder=4)
    ax.plot(m["T"], k, "s", ms=13, color=VERM, zorder=4)
    w, o, n = (s_.lstrip("\u00b7") for s_ in (item["word"], item["old"], item["new"]))
    ax.text(-0.205, k, f"{w}", ha="right", va="center", fontsize=20, color=INK, weight="bold")
    ax.text(-0.2, k - 0.36, f"en {o}  /  it {n}", ha="right", va="center", fontsize=15, color=MUTED)
ax.set_yticks([])
ax.spines["left"].set_visible(False)
ax.grid(axis="y", visible=False)
ax.set_xlim(-0.2, 0.17)
ax.set_ylim(-0.8, len(order) - 0.4)
ax.set_xlabel("similarity to the Italian meaning minus similarity to the English meaning")
for lab, c, mk, filled in (("R0 (start)", GREY, "o", False), ("R1 (all parameters)", BLUE, "o", True),
                           ("T (tables only)", VERM, "s", True)):
    ax.plot([], [], mk, ms=12, mec=c, mew=2.5, mfc=c if filled else BG, label=lab)
fig.legend(loc="outside upper center", ncol=3, fontsize=17, handletextpad=0.2, columnspacing=1.6)
save(fig, "false_friends.png")
print("ok")

# ================= token-geometry charts (v2) =================
RUNS4 = [("R1", "R1: all parameters", BLUE, True), ("R2", "R1+replay", BLUE, False),
         ("T", "T: tables only", VERM, True), ("T+Replay", "T+replay", VERM, False)]
IE = {"Italian": IT_C, "English": EN_C}


def idx_of(cat):
    return [i for i, t in enumerate(D["tokens"]) if t["category"] == cat]


def l2rot_grid(space_key, cats, name, figsize, xmax, ymax, title_fs=19):
    sp = D["spaces"][space_key]
    fig, axes = plt.subplots(2, 2, figsize=figsize, layout="constrained", sharex=True, sharey=True)
    for ax, (run, title, c, _) in zip(axes.flat, RUNS4):
        rd = sp["runs"][run]
        for cat, col in cats.items():
            ids = idx_of(cat)
            ax.scatter([rd["l2"][-1][i] for i in ids], [rd["rot"][-1][i] for i in ids], s=46,
                       color=col, edgecolor=BG, linewidth=0.6, alpha=0.9, zorder=3)
            mx = sum(rd["l2"][-1][i] for i in ids) / len(ids)
            my = sum(rd["rot"][-1][i] for i in ids) / len(ids)
            ax.plot(mx, my, "X", ms=17, color=col, mec=INK, mew=1.4, zorder=4)
        ax.set_title(title, loc="left", fontsize=title_fs, color=c, pad=8, weight="bold")
        ax.set_xlim(0, xmax)
        ax.set_ylim(0, ymax)
    fig.supxlabel("how far each token moved (L2 distance from R0)", fontsize=19, color=INK)
    fig.supylabel("how much it turned (1 − cos)", fontsize=19, color=INK)
    names = {"Italian": "Italian tokens", "English": "English tokens",
             "Shared / Punct / Num": "shared / punct. / numbers", "Accented / Byte fragments": "accent bytes"}
    for cat, col in cats.items():
        axes[0, 0].plot([], [], "o", color=col, ms=10, label=names[cat])
    axes[0, 0].plot([], [], "X", color=GREY, mec=INK, ms=13, label="average")
    fig.legend(loc="outside upper center", ncol=len(cats) + 1, fontsize=17, handletextpad=0.2,
               columnspacing=1.6)
    save(fig, name)


l2rot_grid("token_embedding", IE, "l2rot_main.png", (11, 7.6), 2.65, 0.7)
l2rot_grid("ple_embedding", cats, "l2rot_ple_all.png", (15.5, 7.2), 14.5, 0.4)
l2rot_grid("token_embedding", cats, "l2rot_tok_all.png", (15.5, 7.2), 2.65, 0.7)

# PCA map, Italian and English only, all four runs
fig, axes = plt.subplots(2, 2, figsize=(15.5, 7.4), layout="constrained", sharex=True, sharey=True)
for ax, (run, title, c, _) in zip(axes.flat, RUNS4):
    xy = space["runs"][run]["xy"]
    for cat, col in IE.items():
        for i in idx_of(cat):
            ax.plot([p[i][0] for p in xy], [p[i][1] for p in xy], color=col, lw=1.4, alpha=0.6)
            ax.plot(xy[0][i][0], xy[0][i][1], "o", ms=6, mfc=BG, mec=col, mew=1.4)
            ax.plot(xy[-1][i][0], xy[-1][i][1], "o", ms=7, color=col)
    ax.set_title(title, loc="left", fontsize=19, color=c, pad=8, weight="bold")
fig.supxlabel(f"PC1 ({space['explained_variance'][0]:.0f}% of variance)", fontsize=19, color=INK)
fig.supylabel(f"PC2 ({space['explained_variance'][1]:.0f}%)", fontsize=19, color=INK)
for lab, col in (("Italian tokens", IT_C), ("English tokens", EN_C)):
    axes[0, 0].plot([], [], "o", color=col, ms=10, label=lab)
axes[0, 0].plot([], [], "o", mfc=BG, mec=GREY, mew=1.4, ms=9, label="start (R0)")
fig.legend(loc="outside upper center", ncol=3, fontsize=17, handletextpad=0.2, columnspacing=1.6)
save(fig, "pca_ie_4runs.png")

# false friends, all four runs
ff7 = [f for f in D["false_friends"] if f["word"] != "·influenza"]
order = sorted(ff7, key=lambda f: f["runs"]["T"]["y"][0] - f["runs"]["T"]["x"][0])
for ff_name, ff_size, ff_cols in (("ff_4runs.png", (15.5, 7.2), 5), ("ff_4runs_main.png", (12.4, 7.8), 5)):
  fig, ax = plt.subplots(figsize=ff_size, layout="constrained")
  ax.axvline(0, color=GREY, lw=1.4, ls=(0, (5, 3)))
  for k, item in enumerate(order):
      m = {r: v["y"][-1] - v["x"][-1] for r, v in item["runs"].items()}
      m0 = item["runs"]["R1"]["y"][0] - item["runs"]["R1"]["x"][0]
      ax.plot([m0, max(m.values())], [k, k], color=GRID, lw=6, solid_capstyle="round", zorder=1)
      ax.plot(m0, k, "o", ms=14, mfc=BG, mec=GREY, mew=2.5, zorder=3)
      for run, (mk, c, filled) in {"R1": ("o", BLUE, True), "R2": ("o", BLUE, False),
                                   "T": ("s", VERM, True), "T+Replay": ("s", VERM, False)}.items():
          ax.plot(m[run], k, mk, ms=14, mec=c, mew=2.5, mfc=c if filled else BG, zorder=4)
      w, o, n = (s_.lstrip("·") for s_ in (item["word"], item["old"], item["new"]))
      ax.text(-0.205, k, f"{w}  (en {o} / it {n})", ha="right", va="center", fontsize=18, color=INK)
  ax.set_yticks([])
  ax.spines["left"].set_visible(False)
  ax.grid(axis="y", visible=False)
  ax.set_xlim(-0.2, 0.17)
  ax.set_xlabel("similarity to the Italian meaning minus similarity to the English meaning")
  for lab, c, mk, filled in (("R0 (start)", GREY, "o", False), ("R1", BLUE, "o", True),
                             ("R1+replay", BLUE, "o", False), ("T", VERM, "s", True),
                             ("T+replay", VERM, "s", False)):
      ax.plot([], [], mk, ms=12, mec=c, mew=2.5, mfc=c if filled else BG, label=lab)
  fig.legend(loc="outside upper center", ncol=ff_cols, fontsize=17, handletextpad=0.2, columnspacing=1.0)
  save(fig, ff_name)
print("v2 ok")

# ---- learning rate: the schedule all runs used, and the pilots that chose its peak ----
# Data: notes/presentation/data/*.csv, written from the run logs by extract_training_logs.py.
sched = list(csv.DictReader(open(ROOT / "notes/presentation/data/lr_schedule.csv")))
pil = list(csv.DictReader(open(ROOT / "notes/presentation/data/lr_pilots.csv")))
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 6.4), layout="constrained",
                               gridspec_kw={"width_ratios": [1.25, 1]})
t = [0] + [int(x["tokens"]) / 1e6 for x in sched]
ax1.plot(t, [0] + [float(x["muon_lr"]) * 1e4 for x in sched], color=BLUE,
         label="Muon: hidden matrices (R1, R1+replay)")
ax1.plot(t, [0] + [float(x["adamw_lr"]) * 1e4 for x in sched], color=INK,
         label="AdamW: token tables and the rest (all runs)")
tot = int(sched[-1]["tokens"]) / 1e6
ax1.axvspan(0.8 * tot, tot, color=GRID, alpha=0.6, lw=0)
ax1.text(0.9 * tot, 9.15, "linear decay\nlast 20%", ha="center", va="top", fontsize=16, color=MUTED)
ax1.text(0.42 * tot, 9.15, "constant peak", ha="center", va="top", fontsize=16, color=MUTED)
ax1.annotate("warm-up: 10M tokens (62 steps)", (12, 7.0), xytext=(45, 7.0), fontsize=16, color=MUTED, va="center",
             arrowprops=dict(arrowstyle="-", color=MUTED, lw=1.2))
ax1.set_xlim(0, tot)
ax1.set_ylim(0, 9.5)
ax1.set_xlabel("training tokens (millions)")
ax1.set_ylabel("learning rate (× 10⁻⁴)")
ax1.legend(loc="lower left", bbox_to_anchor=(0.0, 0.08), fontsize=16)
ax1.set_title("SCHEDULE", loc="left", fontsize=26, color=INK, pad=34, weight="bold")
ax1.text(0, 1.03, "logged values, identical in all four runs", transform=ax1.transAxes,
         fontsize=17, color=MUTED, va="bottom")
for x in pil:
    full = x["train_only"] == "all"
    c, mk = (BLUE, "o") if full else (VERM, "s")
    chosen = x["run"] in ("pilot_f", "tpilot_1x")
    px, py = float(x["dev_ita_loss"]), float(x["val_eng_loss"])
    ax2.plot(px, py, mk, ms=15, color=c, mec=INK if chosen else c, mew=3 if chosen else 0, zorder=3)
    lr = float(x["adamw_lr"])
    lab = f"{float(x['lr_scale']):g}×  ({lr * 1e4:g}e-4)" if lr < 1e-3 else f"{float(x['lr_scale']):g}×  ({lr * 1e3:g}e-3)"
    lab = lab + ("  used" if chosen else "")
    ax2.annotate(lab, (px, py), xytext=(14, 0), textcoords="offset points", va="center",
                 fontsize=16, color=INK, weight="bold" if chosen else "normal")
ax2.plot([], [], "o", ms=13, color=BLUE, label="all parameters")
ax2.plot([], [], "s", ms=13, color=VERM, label="token tables only")
ax2.legend(loc="upper right", fontsize=16)
ax2.set_xlim(2.1, 3.25)
ax2.set_ylim(3.35, 4.55)
ax2.set_xlabel("Italian dev loss (lower = better)")
ax2.set_ylabel("English val loss (higher = more forgetting)")
ax2.set_title("PILOTS", loc="left", fontsize=26, color=INK, pad=34, weight="bold")
ax2.text(0, 1.03, "150M Italian tokens each; label = peak scale (AdamW rate)", transform=ax2.transAxes,
         fontsize=17, color=MUTED, va="bottom")
save(fig, "lr_schedule.png")

# ---- numbers quoted on the token slide (final checkpoints, input token table) ----
tok = D["spaces"]["token_embedding"]["runs"]


def mean_last(run, key, cat):
    ids = idx_of(cat)
    return sum(tok[run][key][-1][i] for i in ids) / len(ids)


for cat in ("English", "Italian"):
    for a, b in (("T", "T+Replay"), ("R1", "R2")):
        ma, mb = mean_last(a, "l2", cat), mean_last(b, "l2", cat)
        print(f"{cat} mean L2 {a} {ma:.3f} -> {b} {mb:.3f} ({100 * (mb / ma - 1):+.0f}%)")
print(f"Italian mean 1-cos: T {mean_last('T', 'rot', 'Italian'):.3f} / "
      f"R1 {mean_last('R1', 'rot', 'Italian'):.3f} = "
      f"{mean_last('T', 'rot', 'Italian') / mean_last('R1', 'rot', 'Italian'):.1f}x")
