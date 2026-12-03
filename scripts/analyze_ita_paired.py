"""Paired item-by-item tests on XCOPA-it and ItaCoLA (pre-registered in notes/evaluation_plan.md).

- XCOPA-it accuracy: McNemar's exact test (binomial test with p = 1/2 on the items where exactly
  one of the two models is right).
- ItaCoLA MCC: paired bootstrap over items, 10,000 resamples; each resample draws the same items
  for both models and recomputes MCC(other) - MCC(reference). Two-sided p = 2 * the smaller share
  of resampled differences on either side of 0 (capped at 1); the 95% interval is the percentile
  interval. ItaCoLA accuracy also gets a McNemar test, as context only: a model that always answers
  "Sì" scores the share of acceptable sentences, which is why MCC is the primary metric.
Significant at p < 0.05. Every pair of the given runs is compared (first named = reference); the
tests are not corrected for multiple comparisons, and the intervals cover evaluation noise only
(which items were scored), not training noise.

Inputs are the items_<task>.jsonl files of scripts/evaluate_items_ita.py. The script refuses
files from a --limit run, files whose items differ (keys, gold labels or texts), and, when the run
directory also has the itaeval.json of scripts/evaluate_ita.py, scores that differ from it.

Example:
  .venv/bin/python scripts/analyze_ita_paired.py --runs r0=runs/eval/r0 r1=runs/eval/r1 \\
      r2=runs/eval/r2 t=runs/eval/t --out notes/results/analysis/ita_paired.json
"""
from __future__ import annotations

import argparse
import itertools
import json
import math
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from analyze_replay import mcnemar_exact  # noqa: E402
from evaluate_items_ita import TASKS, mcc  # noqa: E402

RESAMPLES = 10_000
SEED = 1234


def load_run(directory: Path) -> dict[str, list[dict]]:
    summary = json.loads((directory / "items_ita_summary.json").read_text())
    if summary.get("limit") is not None:
        raise ValueError(f"{directory}: items come from a --limit run ({summary['limit']}); not reportable")
    rows = {}
    for task in TASKS:
        with (directory / f"items_{task}.jsonl").open() as f:
            rows[task] = [json.loads(line) for line in f]
        if len(rows[task]) != summary["tasks"][task]["items"]:
            raise ValueError(f"{directory}: {task} has {len(rows[task])} lines, summary says "
                             f"{summary['tasks'][task]['items']}")
    check_itaeval(directory, rows)
    return rows


def check_itaeval(directory: Path, rows: dict[str, list[dict]]) -> None:
    """The per-item rerun must reproduce the scores already reported in itaeval.json."""
    path = directory / "itaeval.json"
    if not path.exists():
        return
    report = json.loads(path.read_text())
    if report.get("limit") is not None:
        return
    for task in TASKS:
        results = report["results"][task]
        if int(results["sample_len"]) != len(rows[task]):
            raise ValueError(f"{directory}: {task} has {len(rows[task])} items, itaeval.json {results['sample_len']}")
        acc = sum(r["correct"] for r in rows[task]) / len(rows[task])
        found = {"acc": acc}
        if task == "itacola_mp":
            found["mcc"] = mcc([r["gold"] for r in rows[task]], [r["pred"] for r in rows[task]])
        for metric, value in found.items():
            if not math.isclose(value, float(results[f"{metric},none"]), abs_tol=1e-9):
                raise ValueError(f"{directory}: {task} {metric} {value} differs from itaeval.json "
                                 f"{results[f'{metric},none']}")


def check_same_items(runs: dict[str, dict[str, list[dict]]], task: str) -> None:
    names = list(runs)
    first = [(r["key"], r["gold"], r["text"]) for r in runs[names[0]][task]]
    for name in names[1:]:
        if [(r["key"], r["gold"], r["text"]) for r in runs[name][task]] != first:
            raise ValueError(f"{task}: items of {name} differ from those of {names[0]}")


def mcc_rows(golds: np.ndarray, preds: np.ndarray) -> np.ndarray:
    """MCC of each row of a (resamples, items) pair of 0/1 arrays; 0 when undefined (as sklearn)."""
    tp = np.sum((golds == 1) & (preds == 1), axis=1).astype(np.float64)
    tn = np.sum((golds == 0) & (preds == 0), axis=1).astype(np.float64)
    fp = np.sum((golds == 0) & (preds == 1), axis=1).astype(np.float64)
    fn = np.sum((golds == 1) & (preds == 0), axis=1).astype(np.float64)
    denominator = np.sqrt((tp + fp) * (tp + fn) * (tn + fp) * (tn + fn))
    with np.errstate(invalid="ignore", divide="ignore"):
        values = (tp * tn - fp * fn) / denominator
    return np.where(denominator == 0, 0.0, values)


def paired_mcc_bootstrap(gold: list[int], reference: list[int], other: list[int],
                         resamples: int = RESAMPLES, seed: int = SEED) -> dict:
    g, a, b = (np.asarray(x, dtype=np.int8) for x in (gold, reference, other))
    draws = np.random.default_rng(seed).integers(0, len(g), size=(resamples, len(g)))
    differences = mcc_rows(g[draws], b[draws]) - mcc_rows(g[draws], a[draws])
    p = min(1.0, 2 * min(float(np.mean(differences <= 0)), float(np.mean(differences >= 0))))
    return {"mcc_reference": mcc(gold, reference), "mcc_other": mcc(gold, other),
            "mcc_difference": mcc(gold, other) - mcc(gold, reference),
            "ci95": [float(np.quantile(differences, 0.025)), float(np.quantile(differences, 0.975))],
            "p_value": p, "significant": p < 0.05, "resamples": resamples, "seed": seed}


def mcnemar(reference: list[bool], other: list[bool]) -> dict:
    result = mcnemar_exact(reference, other)
    result.pop("exploratory")  # pre-registered here (notes/evaluation_plan.md), not exploratory
    return result


def analyze(runs: dict[str, dict[str, list[dict]]], resamples: int = RESAMPLES, seed: int = SEED) -> dict:
    for task in TASKS:
        check_same_items(runs, task)
    report = {"scores": {}, "comparisons": {},
              "note": "one seed per run; evaluation noise only; no correction for multiple comparisons"}
    for name, rows in runs.items():
        cola = rows["itacola_mp"]
        report["scores"][name] = {
            "xcopa_it_acc": float(np.mean([r["correct"] for r in rows["xcopa_it"]])),
            "itacola_acc": float(np.mean([r["correct"] for r in cola])),
            "itacola_mcc": mcc([r["gold"] for r in cola], [r["pred"] for r in cola]),
            "itacola_share_predicted_acceptable": float(np.mean([r["pred"] == 1 for r in cola]))}
    for a, b in itertools.combinations(runs, 2):
        xa, xb = runs[a]["xcopa_it"], runs[b]["xcopa_it"]
        ca, cb = runs[a]["itacola_mp"], runs[b]["itacola_mp"]
        report["comparisons"][f"{b} vs {a}"] = {
            "xcopa_it_acc_mcnemar": mcnemar([r["correct"] for r in xa], [r["correct"] for r in xb]),
            "itacola_mcc_bootstrap": paired_mcc_bootstrap([r["gold"] for r in ca], [r["pred"] for r in ca],
                                                          [r["pred"] for r in cb], resamples, seed),
            "itacola_acc_mcnemar_context": mcnemar([r["correct"] for r in ca], [r["correct"] for r in cb])}
    report["items"] = {task: len(next(iter(runs.values()))[task]) for task in TASKS}
    report["resamples"], report["seed"] = resamples, seed
    return report


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--runs", nargs="+", required=True, help="NAME=DIRECTORY, reference first")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--resamples", type=int, default=RESAMPLES)
    p.add_argument("--seed", type=int, default=SEED)
    args = p.parse_args()
    runs = {}
    for item in args.runs:
        name, sep, directory = item.partition("=")
        if not sep or not name or name in runs:
            p.error(f"--runs expects distinct NAME=DIRECTORY items, got {item!r}")
        runs[name] = load_run(Path(directory))
    if len(runs) < 2:
        p.error("need at least two runs")
    report = analyze(runs, args.resamples, args.seed)
    report["runs"] = {item.partition("=")[0]: item.partition("=")[2] for item in args.runs}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
