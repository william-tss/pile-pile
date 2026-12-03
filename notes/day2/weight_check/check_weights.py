"""Sanity check of the large relative weight change of R1/R2 (not a course script).
For the Muon-trained matrices (attention, MLP, PLE block/context) and the tables, report against R0:
weight RMS before/after, RMS of the change, relative change, cosine(W0, W1); and the distance
between pairs of adapted models (R1 vs R2, pilot_f vs noise)."""
import json, math, sys
from collections import defaultdict
import torch
sys.path.insert(0, "scripts")
from analyze_weight_change import group_of

def load(p):
    return {k: v.float() for k, v in torch.load(p, map_location="cpu", weights_only=False)["model"].items()}

R0 = load("baselines/50b/final_l3_mix.pt")
groups = lambda: defaultdict(lambda: [0.0, 0.0, 0.0, 0.0, 0])  # ||W0||^2, ||W1||^2, ||dW||^2, <W0,W1>, n
def stats(a, b):
    g = groups()
    for k in a:
        if a[k].dim() < 2: continue
        name = group_of(k)
        key = "muon_matrices" if name in ("attention", "mlp", "ple_block", "ple_context") else name
        for kk in (name, key):
            s = g[kk]; x, y = a[k], b[k]
            s[0] += float(x.square().sum()); s[1] += float(y.square().sum()); s[2] += float((y - x).square().sum())
            s[3] += float((x * y).sum()); s[4] += x.numel()
    return {k: {"rms_before": math.sqrt(v[0] / v[4]), "rms_after": math.sqrt(v[1] / v[4]),
                "rms_change": math.sqrt(v[2] / v[4]), "relative_change": math.sqrt(v[2] / v[0]),
                "cosine": v[3] / math.sqrt(v[0] * v[1])} for k, v in g.items()}

out = {}
runs = {"pilot_f (915 steps)": "runs/day2/pilot_f/final.pt", "noise (915)": "runs/day2/noise/final.pt",
        "R1 step 1526": "runs/r1/snapshot_step01526.pt", "R1 step 3052": "runs/r1/snapshot_step03052.pt",
        "R1 step 4577": "runs/r1/snapshot_step04577.pt", "R1 final 6103": "runs/r1/final.pt",
        "R2 final 6103": "runs/r2/final.pt", "T final 6103": "runs/t/final.pt"}
loaded = {}
for label, path in runs.items():
    m = load(path)
    out[f"R0 -> {label}"] = stats(R0, m)
    if label in ("pilot_f (915 steps)", "noise (915)", "R1 final 6103", "R2 final 6103"): loaded[label] = m
    del m
out["pilot_f -> noise"] = stats(loaded["pilot_f (915 steps)"], loaded["noise (915)"])
out["R1 -> R2"] = stats(loaded["R1 final 6103"], loaded["R2 final 6103"])
json.dump(out, open("runs/analysis/weight_check/weight_check.json", "w"), indent=2)
print(f"{'comparison':34s} {'group':14s} {'rms0':>8s} {'rms1':>8s} {'rmsdW':>8s} {'rel':>6s} {'cos':>6s}")
for comp, gs in out.items():
    for gname in ("muon_matrices", "attention", "mlp", "tables"):
        if gname in gs:
            s = gs[gname]
            print(f"{comp:34s} {gname:14s} {s['rms_before']:8.5f} {s['rms_after']:8.5f} {s['rms_change']:8.5f} {s['relative_change']:6.3f} {s['cosine']:6.3f}")
