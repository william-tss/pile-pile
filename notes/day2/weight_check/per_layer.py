"""Per-layer relative change of the Muon matrices: R0->R1, R0->pilot_f, and pilot_f->noise (data-only difference)."""
import math, re, sys
from collections import defaultdict
import torch
sys.path.insert(0, "scripts")
from analyze_weight_change import group_of
L = lambda p: {k: v.float() for k, v in torch.load(p, map_location="cpu", weights_only=False)["model"].items()}
def per_layer(a, b):
    s = defaultdict(lambda: [0.0, 0.0])
    for k in a:
        m = re.match(r"blocks\.(\d+)\.", k)
        if m and a[k].dim() >= 2 and group_of(k) in ("attention", "mlp", "ple_block"):
            s[int(m.group(1))][0] += float((b[k] - a[k]).square().sum()); s[int(m.group(1))][1] += float(a[k].square().sum())
    return {i: math.sqrt(d / n) for i, (d, n) in sorted(s.items())}
r0 = L("baselines/50b/final_l3_mix.pt"); pf = L("runs/day2/pilot_f/final.pt"); no = L("runs/day2/noise/final.pt")
a = per_layer(r0, pf); b = per_layer(pf, no); del no
r1 = L("runs/r1/final.pt"); c = per_layer(r0, r1)
print("layer  R0->R1  R0->pilot_f  pilot_f->noise  ratio(noise/pilot)")
for i in a: print(f"{i:5d}  {c[i]:6.3f}  {a[i]:11.3f}  {b[i]:14.3f}  {b[i]/a[i]:6.2f}")
