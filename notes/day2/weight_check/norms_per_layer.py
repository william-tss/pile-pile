"""Per-layer split of R0 -> R1: squared norms of matrices vs vector weights (norms, sinks), and the
relative change of the matrices alone vs all block parameters (the definition used by
scripts/analyze_weight_change.py)."""
import torch, re, math
from collections import defaultdict
L = lambda p: {k: v.float() for k, v in torch.load(p, map_location="cpu", weights_only=False)["model"].items()}
r0 = L("baselines/50b/final_l3_mix.pt"); r1 = L("runs/r1/final.pt")
rows = defaultdict(lambda: {"mat":[0,0], "vec":[0,0], "vec_names":set()})
for k in r0:
    m = re.match(r"blocks\.(\d+)\.(.*)", k)
    if not m: continue
    i = int(m.group(1)); d = float((r1[k]-r0[k]).square().sum()); n = float(r0[k].square().sum())
    key = "mat" if r0[k].dim() >= 2 else "vec"
    rows[i][key][0] += d; rows[i][key][1] += n
    if key == "vec": rows[i]["vec_names"].add(m.group(2))
print("layer  ||W||^2 matrices  ||W||^2 vectors  rel(matrices)  rel(all, as in analyze_weight_change)")
for i in sorted(rows):
    r = rows[i]; dm, nm = r["mat"]; dv, nv = r["vec"]
    print(f"{i:5d}  {nm:16.0f}  {nv:15.0f}  {math.sqrt(dm/nm):13.3f}  {math.sqrt((dm+dv)/(nm+nv)):6.3f}")
print("vector params per layer:", sorted(rows[0]["vec_names"]))
