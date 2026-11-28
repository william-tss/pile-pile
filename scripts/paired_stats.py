"""Paired comparisons of two models scored on the same evaluation units (proposal version 3).

Loss windows: the loss of window i of model B minus that of model A, d_i, averaged; the
uncertainty comes from a block bootstrap: the windows are cut into consecutive, non-overlapping
blocks of --block windows (the last block may be shorter), blocks are drawn with replacement, and
the mean of the drawn windows is recomputed --resamples times. Neighbouring windows can come from
the same document, so resampling blocks instead of single windows avoids an over-confident
standard error. The interval covers evaluation noise only (which windows were scored), not
training noise.

The same drawn blocks are used for every array passed together, so ratios of two differences (for
example F(R2) / F(R1)) get a joint interval.

Example (Italian test loss of R1 against R0):
  .venv/bin/python scripts/paired_stats.py runs/eval/r0/loss_ita_test.json runs/eval/r1/loss_ita_test.json
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np

BLOCK = 10
RESAMPLES = 10_000
SEED = 1234


def block_bootstrap_means(arrays: dict[str, np.ndarray], block: int = BLOCK, resamples: int = RESAMPLES,
                          seed: int = SEED) -> dict[str, np.ndarray]:
    """Bootstrap distribution of the mean of each array, drawing the same blocks for all of them."""
    lengths = {len(a) for a in arrays.values()}
    if len(lengths) != 1:
        raise ValueError("all arrays must have the same length (the same windows)")
    n = lengths.pop()
    if n == 0 or block <= 0:
        raise ValueError("need at least one window and a positive block size")
    starts = np.arange(0, n, block)
    sizes = np.minimum(block, n - starts)
    sums = {name: np.add.reduceat(np.asarray(a, dtype=np.float64), starts) for name, a in arrays.items()}
    rng = np.random.default_rng(seed)
    draws = rng.integers(0, len(starts), size=(resamples, len(starts)))
    counts = sizes[draws].sum(axis=1)
    return {name: s[draws].sum(axis=1) / counts for name, s in sums.items()}


def paired_difference(a: np.ndarray, b: np.ndarray, block: int = BLOCK, resamples: int = RESAMPLES,
                      seed: int = SEED) -> dict:
    """Mean of b - a with its block-bootstrap standard error and 95% percentile interval."""
    d = np.asarray(b, dtype=np.float64) - np.asarray(a, dtype=np.float64)
    boot = block_bootstrap_means({"d": d}, block, resamples, seed)["d"]
    return {"mean_difference": float(d.mean()), "se": float(boot.std(ddof=1)),
            "ci95": [float(np.quantile(boot, 0.025)), float(np.quantile(boot, 0.975))],
            "windows": len(d), "block": block, "resamples": resamples, "seed": seed,
            "note": "evaluation noise only (block bootstrap over windows)"}


def load_windows(path: Path) -> tuple[np.ndarray, dict]:
    report = json.loads(path.read_text())
    if "window_losses" not in report:
        raise ValueError(f"{path} has no window_losses; re-run scripts/evaluate_loss_ita.py")
    windows = np.asarray(report["window_losses"], dtype=np.float64)
    if not math.isclose(windows.mean(), report["loss"], rel_tol=0, abs_tol=1e-9):
        raise ValueError(f"{path}: window losses do not average to the reported loss")
    return windows, report


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("reference", type=Path, help="loss report of model A (normally R0)")
    p.add_argument("other", type=Path, help="loss report of model B, same split and windows")
    p.add_argument("--block", type=int, default=BLOCK)
    p.add_argument("--resamples", type=int, default=RESAMPLES)
    args = p.parse_args()
    a, ra = load_windows(args.reference)
    b, rb = load_windows(args.other)
    for key in ("split", "sequences", "sequence_length"):
        if ra[key] != rb[key]:
            raise ValueError(f"the reports differ in {key}: {ra[key]} vs {rb[key]}")
    if ra["source"]["sha256"] != rb["source"]["sha256"]:
        raise ValueError("the reports were computed on different files")
    result = paired_difference(a, b, args.block, args.resamples)
    result.update(split=ra["split"], reference=str(args.reference), other=str(args.other),
                  reference_loss=ra["loss"], other_loss=rb["loss"],
                  reference_device=f"{ra['device']} {ra['dtype']}", other_device=f"{rb['device']} {rb['dtype']}")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
