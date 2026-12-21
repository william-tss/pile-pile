"""Rebuild the token explorer data from the checkpoints, with more Italian and English tokens.

The original explorer data (120 tokens) came from a script that is not in the repository.
This script recomputes it with the same method and checks itself against the original file:

- every checkpoint's embedding table (token_embedding 640-d, ple_embedding 1152-d) is
  mean-centered over the full vocabulary and aligned onto R0 with an orthogonal Procrustes
  rotation fitted on the full vocabulary;
- l2 = ||e(step) - e(R0)||, cos = cosine(e(step), e(R0)), rot = 1 - cos, on the aligned tables;
- the 2D PCA is fitted on the selected tokens stacked over all runs and all five steps
  (R0, 25%, 50%, 75%, final);
- PCA bounds have a 9% margin, max_l2 and max_rot an 8% margin.

Token selection keeps the original 120 tokens and adds `--extra` (default 40) Italian and
`--extra` English tokens with the original rule: rank tokens by count (Italian dev set
data/ita_v2/dev.bin for Italian, the frozen English validation stream for English) and keep
those whose relative frequency is at least 5x (Italian) or 7x (English) the other language's,
whose text is two or more ASCII letters (an optional leading space allowed) and that are not
already selected. The false-friend data does not depend on the selection and is copied.

Usage (CPU, about 1 minute; needs runs/*/ snapshots and final checkpoints):
    .venv/bin/python notes/presentation/token_explorer/build_data.py --check
    .venv/bin/python notes/presentation/token_explorer/build_data.py --extra 40 \
        --out notes/presentation/token_explorer/data.json
"""

import argparse
import json
import re
import sys
from pathlib import Path

import numpy as np
import torch
from scipy.linalg import orthogonal_procrustes

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
from tokenizer_utils import load_fixed_nanochat_tokenizer  # noqa: E402

ORIGINAL = ROOT / "notes/presentation/data/token_geometry_120.json"
R0 = ROOT / "baselines/50b/final_l3_mix.pt"
RUNS = {"R1": "r1", "R2": "r2", "T": "t", "T+Replay": "t_replay"}
FILES = ["snapshot_step01526.pt", "snapshot_step03052.pt", "snapshot_step04577.pt", "final.pt"]
SPACES = {"token_embedding": "token_embedding.weight", "ple_embedding": "ple_embedding.weight"}
MIN_RATIO = {"Italian": 5.0, "English": 7.0}
WORD = re.compile(r"^ ?[A-Za-z]{2,}$")


def load_tables(path):
    model = torch.load(path, map_location="cpu", weights_only=False, mmap=True)["model"]
    out = {}
    for space, key in SPACES.items():
        w = model[key] if key in model else model["model." + key]
        out[space] = w.float().numpy().astype(np.float64)
    return out


def counts():
    it = np.fromfile(ROOT / "data/ita_v2/dev.bin", dtype=np.uint16)
    en = np.fromfile(ROOT / "baselines/validation/val_l2.bin", dtype=np.uint16)
    return (np.bincount(it, minlength=32768).astype(np.int64),
            np.bincount(en, minlength=32768).astype(np.int64))


def label(tok, i):
    text = tok.decode([i], skip_special_tokens=False)
    return text.replace(" ", "·")


def select_extra(tok, original, c_it, c_en, extra):
    f_it = c_it / c_it.sum()
    f_en = c_en / c_en.sum()
    taken = {t["id"] for t in original}
    added = []
    for cat, c, ratio in [("Italian", c_it, (f_it + 1e-9) / (f_en + 1e-9)),
                          ("English", c_en, (f_en + 1e-9) / (f_it + 1e-9))]:
        n = 0
        for i in np.argsort(-c, kind="stable"):
            i = int(i)
            if n == extra:
                break
            if i in taken or ratio[i] < MIN_RATIO[cat]:
                continue
            if not WORD.match(tok.decode([i], skip_special_tokens=False)):
                continue
            added.append({"id": i, "label": label(tok, i), "category": cat,
                          "c_it": int(c_it[i]), "c_en": int(c_en[i]), "added": True})
            taken.add(i)
            n += 1
        if n < extra:
            raise SystemExit(f"only {n} {cat} tokens pass the rule")
    return added


def r4(a):
    return np.round(np.asarray(a, dtype=np.float64), 4).tolist()


def build(tokens, original):
    ids = np.array([t["id"] for t in tokens])
    base = load_tables(R0)
    centered0 = {s: base[s] - base[s].mean(0) for s in SPACES}
    aligned = {s: {r: [centered0[s][ids]] for r in RUNS} for s in SPACES}
    for r, folder in RUNS.items():
        for fn in FILES:
            tabs = load_tables(ROOT / "runs" / folder / fn)
            for s in SPACES:
                b = tabs[s] - tabs[s].mean(0)
                q, _ = orthogonal_procrustes(b, centered0[s])
                aligned[s][r].append((b @ q)[ids])
            print(f"  aligned {folder}/{fn}", flush=True)
    spaces = {}
    for s in SPACES:
        a0 = aligned[s]["R1"][0]
        stack = np.vstack([x for r in RUNS for x in aligned[s][r]])
        mu = stack.mean(0)
        _, sv, vt = np.linalg.svd(stack - mu, full_matrices=False)
        ev = sv ** 2 / (sv ** 2).sum() * 100
        comps = vt[:2]
        # Keep the original sign convention of each component, when there is one.
        ref = original["spaces"][s]["runs"]["R1"]["xy"][0] if original else None
        runs, allxy, alll2, allrot = {}, [], [], []
        for r in RUNS:
            xy, l2, rot, cos = [], [], [], []
            for x in aligned[s][r]:
                p = (x - mu) @ comps.T
                xy.append(p)
                d = np.linalg.norm(x - a0, axis=1)
                c = (x * a0).sum(1) / np.linalg.norm(x, axis=1) / np.linalg.norm(a0, axis=1)
                l2.append(d)
                cos.append(c)
                rot.append(1 - c)
            runs[r] = {"xy": xy, "l2": l2, "rot": rot, "cos": cos}
        if ref is not None:
            p0 = runs["R1"]["xy"][0][: len(ref)]
            sign = np.sign((p0 * np.array(ref)).sum(0))
        else:
            sign = np.ones(2)
        for r in RUNS:
            runs[r]["xy"] = [p * sign for p in runs[r]["xy"]]
            allxy += runs[r]["xy"]
            alll2 += runs[r]["l2"]
            allrot += runs[r]["rot"]
        allxy = np.vstack(allxy)
        lo, hi = allxy.min(0), allxy.max(0)
        pad = 0.09 * (hi - lo)
        spaces[s] = {
            "explained_variance": np.round(ev[:2], 1).tolist(),
            "bounds": [r4([lo[0] - pad[0], hi[0] + pad[0]]), r4([lo[1] - pad[1], hi[1] + pad[1]])],
            "max_l2": round(float(np.max(alll2)) * 1.08, 4),
            "max_rot": round(float(np.max(allrot)) * 1.08, 4),
            "runs": {r: {k: [r4(v) for v in runs[r][k]] for k in ("xy", "l2", "rot", "cos")}
                     for r in RUNS},
        }
    return spaces


def compare(new, old, tol=2e-4, xy_rel_tol=1e-3):
    """l2, rot and cos must match to rounding. PCA coordinates may differ by up to 0.1% of the
    axis range: the original PLE coordinates differ by up to 0.0038 on a 12-wide axis,
    probably float32 arithmetic in the original script."""
    ok = True
    for s in SPACES:
        a, b = new["spaces"][s], old["spaces"][s]
        for k in ("explained_variance", "bounds", "max_l2", "max_rot"):
            diff = np.abs(np.array(a[k]) - np.array(b[k])).max()
            print(f"  {s} {k}: new {a[k]} old {b[k]} (max diff {diff:.5f})")
        span = min(hi - lo for lo, hi in b["bounds"])
        for k in ("xy", "l2", "rot", "cos"):
            worst = max(float(np.abs(np.array(a["runs"][r][k]) - np.array(b["runs"][r][k])).max())
                        for r in RUNS)
            limit = xy_rel_tol * span if k == "xy" else tol
            print(f"  {s} {k}: largest per-token difference {worst:.6f} (allowed {limit:.6f})")
            ok &= worst <= limit
    return ok


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--extra", type=int, default=40, help="Italian and English tokens to add (each)")
    ap.add_argument("--out", type=Path, help="where to write the new data.json")
    ap.add_argument("--check", action="store_true",
                    help="rebuild only the original 120 tokens and compare with the original file")
    args = ap.parse_args()

    original = json.loads(ORIGINAL.read_text())
    tok, _ = load_fixed_nanochat_tokenizer(ROOT / "baselines/validation")
    c_it, c_en = counts()
    for t in original["tokens"]:
        assert c_it[t["id"]] == t["c_it"] and c_en[t["id"]] == t["c_en"], t
    tokens = [dict(t) for t in original["tokens"]]
    if not args.check:
        added = select_extra(tok, original["tokens"], c_it, c_en, args.extra)
        print("added:", " ".join(t["label"] for t in added))
        tokens += added
    data = {"steps": original["steps"], "run_labels": original["run_labels"],
            "categories": original["categories"], "tokens": tokens,
            "spaces": build(tokens, original), "false_friends": original["false_friends"]}
    if args.check:
        ok = compare(data, original)
        print("CHECK", "PASS" if ok else "FAIL")
        sys.exit(0 if ok else 1)
    if args.out:
        args.out.write_text(json.dumps(data, separators=(",", ":")))
        print(f"wrote {args.out} ({len(tokens)} tokens)")


if __name__ == "__main__":
    main()
