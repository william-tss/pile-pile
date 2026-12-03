"""Exploratory robustness check for question 2 (not pre-registered).

For R1: (a) mean and median R0 Italian margin of K and U inside each of the three pre-registered strata,
(b) the K-U difference recomputed with ten margin strata instead of three (no interval).
Run from the repo root: .venv/bin/python notes/results/analysis/unlocking_margin_balance.py
"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, "scripts")
import analyze_unlocking as au  # noqa: E402

for task, (en, it, metric) in au.PAIRS.items():
    e = au.load(Path("runs/eval/r0"), en)
    i = au.load(Path("runs/eval/r0"), it)
    i1 = au.load(Path("runs/eval/r1"), it)
    keys = sorted(e)
    known = {k for k in keys if e[k]["correct"] and not i[k]["correct"]}
    pool = sorted(k for k in keys if not i[k]["correct"])
    print(task)
    for n, s in enumerate(au.thirds(pool, {k: i[k]["margin"] for k in pool})):
        mk = [i[k]["margin"] for k in s if k in known]
        mu = [i[k]["margin"] for k in s if k not in known]
        print(f"  stratum {n}: R0 Italian margin mean K {np.mean(mk):.4f} U {np.mean(mu):.4f} "
              f"(median K {np.median(mk):.4f} U {np.median(mu):.4f})")
    deltas, weights = [], []
    for s in np.array_split(sorted(pool, key=lambda k: (i[k]["margin"], k)), 10):
        k = [x for x in s if x in known]
        u = [x for x in s if x not in known]
        if k and u:
            deltas.append(np.mean([i1[x]["correct"] for x in k]) - np.mean([i1[x]["correct"] for x in u]))
            weights.append(len(s))
    print(f"  K-U difference with 10 margin strata: {100 * np.average(deltas, weights=weights):.2f} points")

# (c) Mirror check: items R0 already answers correctly in Italian can only be lost. Compare how many are
# kept by AFTER when R0 is also right in English (E) or wrong in English (W), with the same three-strata
# weighting on R0's Italian margin. A large E-W gap means "right in English" also marks items that are
# stable under any weight change (easiness), not only knowledge that can move into Italian.
print("mirror check (retention of Italian-right items, E minus W, 3 margin strata)")
for after in ["r1", "r2", "t", "pilot_f", "noise"]:
    parts = []
    for task, (en, it, metric) in au.PAIRS.items():
        e = au.load(Path("runs/eval/r0"), en)
        i = au.load(Path("runs/eval/r0"), it)
        i1 = au.load(Path(f"runs/eval/{after}"), it)
        pool = sorted(k for k in e if i[k]["correct"])
        right_en = {k for k in pool if e[k]["correct"]}
        deltas, weights = [], []
        for s in au.thirds(pool, {k: i[k]["margin"] for k in pool}):
            a = [x for x in s if x in right_en]
            b = [x for x in s if x not in right_en]
            if a and b:
                deltas.append(np.mean([i1[x]["correct"] for x in a]) - np.mean([i1[x]["correct"] for x in b]))
                weights.append(len(s))
        parts.append(f"{task} {100 * np.average(deltas, weights=weights):+.2f}")
    print(f"  {after}: " + ", ".join(parts) + " points")
