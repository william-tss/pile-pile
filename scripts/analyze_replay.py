"""Question 1 of proposal v3 (replay): does 10% English replay (R2) keep most of the Italian gain of
pure Italian training (R1) while removing most of its English forgetting?

Inputs: the final-evaluation directories written by scripts/evaluate_all.sh (CPU fp32): R0, R1, R2,
optionally T, and the two noise pilots (pilot_f and noise: the same configuration on two different
Italian slices), plus the training logs (`metrics.jsonl`) of R1 and R2.

Definitions (notes/proposal.md, "Primary metrics" and "Question 1"):
- Italian gain G(run) = Italian test loss of R0 - that of the run (2,441 windows);
- English forgetting F(run) = English validation loss of the run - that of R0 (128 windows);
- out-of-distribution forgetting F_OOD(run) = change from R0 of the English HellaSwag gold-ending
  loss in nats per byte (total nats over total bytes, the summary definition of
  scripts/evaluate_items.py);
- SE of a loss difference: block bootstrap over consecutive windows (scripts/paired_stats.py: blocks
  of 10, 10,000 resamples, seed 1234); noise floor N = max(2 * SE, 0.05); N_E is the floor of F(R1);
- f = F(R2) / F(R1) and g = G(R2) / G(R1), with 95% percentile intervals from the same block draws
  for numerator and denominator;
- D_E = English validation loss of noise - that of pilot_f (one pair: a rough training-noise
  reference);
- SE of F_OOD(R1) - F_OOD(R2): bootstrap over HellaSwag source clusters (items whose key shares the
  part before "|" come from the same video or article and are resampled together; 10,000 resamples).

Verdict (applied in this order; point estimates decide, intervals are reported):
1. precondition: G(R1) > N and G(R2) > N on the Italian test loss, else no verdict;
2. forgetting measurable: F(R1) >= 3 * N_E, else "no clearly measurable forgetting" and
   F(R1) - F(R2) is reported with its SE instead of ratios;
3. refuted if f > 0.8 or g < 0.8;
4. confirmed if f <= 0.5 and g >= 0.9 and F(R1) - F(R2) > |D_E| and
   F_OOD(R1) - F_OOD(R2) > 2 * its SE;
5. partially supported, in-distribution only, if the first three conditions of 4 hold but not the
   out-of-distribution one;
6. otherwise partially supported.

Reported, not part of the verdict (exploratory): McNemar's exact test (two-sided, on the discordant items) on the
item files (English HellaSwag acc_norm and ARC-Easy acc; Italian HellaSwag and ARC-Easy as well) for
R1 and R2 against R0 and R2 against R1. PIQA has no per-item file, so it is not tested here. And the
Italian-tokens diagnostic: R2 sees about 10% fewer Italian tokens, so R1's Italian dev loss from its
training log is interpolated at R2's final Italian token count and compared with R2's final value
(GPU bf16, 128 dev windows; the learning-rate schedules differ at equal Italian tokens, so this is a
rough diagnostic only).

Input checks: every directory's run_info.json must be a full CPU fp32 run (limit null) of the same
checkpoint as its loss reports; all checkpoints must differ; the Italian test (2,441 windows) and
English validation (128 windows of 2,048 tokens) reports must cover the same windows; the English
loss must agree with the course evaluator's (loss_eng_val_course.json); item files must hold the
same items, gold answers and byte counts, the expected metric and dataset revisions, and reproduce
the summary's gold_nats_per_byte; training logs must be complete.

Example:
  .venv/bin/python scripts/analyze_replay.py --r0 runs/eval/r0 --r1 runs/eval/r1 --r2 runs/eval/r2 \\
      --t runs/eval/t --pilots runs/eval/pilot_f runs/eval/noise \\
      --curves runs/r1/metrics.jsonl runs/r2/metrics.jsonl --out runs/analysis/replay/question1.json
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from paired_stats import BLOCK, RESAMPLES, SEED, block_bootstrap_means, load_windows, paired_difference  # noqa: E402

FLOOR = 0.05
ITALIAN = {"split": "test", "sequences": 2441, "sequence_length": 2048}
ENGLISH = {"split": "eng-val", "sequences": 128, "sequence_length": 2048}
COURSE_TOLERANCE = 1e-3
ITEM_TASKS = {"hellaswag": "acc_norm", "arc_easy": "acc", "hellaswag_ita_mp": "acc_norm", "arc_easy_ita_mp": "acc"}
OOD_TASK = "hellaswag"


# ---------- inputs ----------

def run_checkpoint(directory: Path) -> str:
    """Checkpoint SHA256 of an evaluation directory, after checking it is a full CPU fp32 run."""
    info = json.loads((directory / "run_info.json").read_text())
    if info.get("device") != "cpu" or info.get("dtype") != "fp32" or info.get("limit") is not None:
        raise ValueError(f"{directory}: expected a full CPU fp32 evaluation, run_info says "
                         f"device={info.get('device')} dtype={info.get('dtype')} limit={info.get('limit')}")
    return info["checkpoint_sha256"]


def load_loss(directory: Path, name: str, expected: dict, checkpoint: str) -> tuple[np.ndarray, dict]:
    windows, report = load_windows(directory / name)
    for key, value in expected.items():
        if report[key] != value:
            raise ValueError(f"{directory / name}: {key} is {report[key]}, expected {value}")
    if report.get("checkpoint_sha256") != checkpoint:
        raise ValueError(f"{directory / name} was computed on another checkpoint than run_info.json says")
    return windows, report


def check_course_loss(directory: Path, report: dict) -> None:
    course = json.loads((directory / "loss_eng_val_course.json").read_text())
    if course["checkpoint_sha256"] != report["checkpoint_sha256"]:
        raise ValueError(f"{directory}: loss_eng_val_course.json is from another checkpoint")
    if abs(course["loss"] - report["loss"]) > COURSE_TOLERANCE:
        raise ValueError(f"{directory}: English loss {report['loss']} differs from the course evaluator's {course['loss']}")


def check_same_windows(reports: dict[str, dict]) -> None:
    first_name, first = next(iter(reports.items()))
    for name, report in reports.items():
        if report["source"]["sha256"] != first["source"]["sha256"]:
            raise ValueError(f"{name} and {first_name} were scored on different files")
        if not str(report["dtype"]).endswith("float32") or report["device"] != "cpu":
            raise ValueError(f"{name}: expected the final CPU fp32 evaluation, got {report['device']} {report['dtype']}")


def load_items(directory: Path, task: str) -> tuple[dict[str, dict], dict]:
    summary = json.loads((directory / "items_summary.json").read_text())
    if summary.get("limit") is not None:
        raise ValueError(f"{directory}: items_summary.json has limit={summary['limit']}; use a full run")
    if task not in summary.get("tasks", {}):
        raise ValueError(f"{directory}: items_summary.json has no task {task}")
    if summary["tasks"][task].get("metric") != ITEM_TASKS[task]:
        raise ValueError(f"{directory} {task}: metric {summary['tasks'][task].get('metric')}, expected {ITEM_TASKS[task]}")
    rows: dict[str, dict] = {}
    with (directory / f"items_{task}.jsonl").open() as f:
        for line in f:
            row = json.loads(line)
            if row["key"] in rows:
                raise ValueError(f"{directory} {task}: duplicate item key {row['key']}")
            rows[row["key"]] = row
    expected = summary["tasks"][task]["items"]
    if len(rows) != expected:
        raise ValueError(f"{directory} {task}: {len(rows)} items, summary says {expected}")
    nats = sum(-r["lls"][r["gold"]] for r in rows.values())
    nbytes = sum(r["continuation_bytes"][r["gold"]] for r in rows.values())
    if not math.isclose(nats / nbytes, summary["tasks"][task]["gold_nats_per_byte"], rel_tol=1e-9, abs_tol=1e-12):
        raise ValueError(f"{directory} {task}: item log-likelihoods do not reproduce the summary's gold_nats_per_byte")
    return rows, summary.get("dataset_revisions", {}).get(task)


def check_same_items(files: dict[str, dict[str, dict]], task: str) -> list[str]:
    first_name, first = next(iter(files.items()))
    keys = sorted(first)
    for name, rows in files.items():
        if set(rows) != set(first):
            raise ValueError(f"{task}: {name} and {first_name} contain different items")
        for k in keys:
            if rows[k]["gold"] != first[k]["gold"] or len(rows[k]["lls"]) != len(first[k]["lls"]):
                raise ValueError(f"{task}: item {k} has a different gold or number of choices in {name}")
            if rows[k]["continuation_bytes"] != first[k]["continuation_bytes"]:
                raise ValueError(f"{task}: item {k} has different continuation bytes in {name}")
    return keys


# ---------- statistics ----------

def floor(se: float) -> float:
    return max(2 * se, FLOOR)


def ratio_interval(numerator: dict, denominator: dict, block: int, resamples: int, seed: int) -> dict:
    """Ratio of two paired differences (b - a) / (c - a) with a joint block-bootstrap interval.

    numerator and denominator are {"a": windows, "b": windows} on the same windows."""
    boot = block_bootstrap_means({"na": numerator["a"], "nb": numerator["b"],
                                  "da": denominator["a"], "db": denominator["b"]}, block, resamples, seed)
    value = float((numerator["b"].mean() - numerator["a"].mean()) / (denominator["b"].mean() - denominator["a"].mean()))
    denominators = boot["db"] - boot["da"]
    draws = (boot["nb"] - boot["na"]) / denominators
    return {"value": value, "ci95": [float(np.quantile(draws, 0.025)), float(np.quantile(draws, 0.975))],
            "smallest_bootstrap_denominator": float(np.abs(denominators).min())}


def mcnemar_exact(reference: list[bool], other: list[bool]) -> dict:
    """Two-sided exact McNemar test: binomial test with p = 1/2 on the discordant pairs."""
    lost = sum(1 for a, b in zip(reference, other) if a and not b)
    gained = sum(1 for a, b in zip(reference, other) if b and not a)
    n = lost + gained
    if n == 0:
        p = 1.0
    else:
        tail = sum(math.comb(n, i) for i in range(min(lost, gained) + 1))
        p = min(1.0, 2 * tail / 2 ** n)
    return {"exploratory": True, "reference_right_other_wrong": lost, "reference_wrong_other_right": gained,
            "accuracy_difference": (gained - lost) / len(reference), "p_value": p, "significant": p < 0.05}


def ood_difference(first: dict, second: dict, keys: list[str], resamples: int, seed: int) -> dict:
    """second - first of total gold nats over total gold bytes, with an item bootstrap SE."""
    nats = np.array([[-first[k]["lls"][first[k]["gold"]], -second[k]["lls"][second[k]["gold"]]] for k in keys])
    nbytes = np.array([first[k]["continuation_bytes"][first[k]["gold"]] for k in keys], dtype=np.float64)
    value = float((nats[:, 1].sum() - nats[:, 0].sum()) / nbytes.sum())
    clusters = sorted({k.split("|")[0] for k in keys})
    index = {c: i for i, c in enumerate(clusters)}
    member = np.array([index[k.split("|")[0]] for k in keys])
    diff_sum = np.bincount(member, weights=nats[:, 1] - nats[:, 0], minlength=len(clusters))
    byte_sum = np.bincount(member, weights=nbytes, minlength=len(clusters))
    rng = np.random.default_rng(seed)
    draws = rng.integers(0, len(clusters), size=(resamples, len(clusters)))
    boot = diff_sum[draws].sum(axis=1) / byte_sum[draws].sum(axis=1)
    per_item = nats[:, 1] / nbytes - nats[:, 0] / nbytes
    return {"difference": value, "se": float(boot.std(ddof=1)),
            "ci95": [float(np.quantile(boot, 0.025)), float(np.quantile(boot, 0.975))],
            "unweighted_mean_of_item_differences": float(per_item.mean()), "items": len(keys),
            "clusters": len(clusters), "note": "bootstrap over source clusters (key before '|')"}


def interpolate_at(curve: list[tuple[int, float]], x: float) -> float:
    xs = [p[0] for p in curve]
    if not xs or x < xs[0] or x > xs[-1]:
        raise ValueError(f"{x} is outside the curve's Italian-token range")
    return float(np.interp(x, xs, [p[1] for p in curve]))


def read_curve(path: Path) -> list[tuple[int, float]]:
    """(Italian tokens, dev loss) of the validation events; a resumed run's repeated step keeps its last event."""
    events = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    if not any(e.get("event") == "complete" for e in events):
        raise ValueError(f"{path}: the run has no 'complete' event")
    by_step = {e["step"]: e for e in events if e.get("event") == "validation"}
    points = sorted((int(e["ita_tokens"]), e["dev_ita_loss"]) for e in by_step.values())
    if any(loss is None or not math.isfinite(loss) for _, loss in points):
        raise ValueError(f"{path}: a validation event has no finite Italian dev loss")
    if len({p[0] for p in points}) != len(points):
        raise ValueError(f"{path}: two steps report the same Italian token count")
    final_step = max(by_step)
    if int(by_step[final_step]["ita_tokens"]) != points[-1][0]:
        raise ValueError(f"{path}: the last step is not the one with the most Italian tokens")
    return [(x, float(y)) for x, y in points]


# ---------- verdict ----------

def verdict(precondition: bool, measurable: bool, f: float, g: float, beats_noise: bool, ood_ok: bool) -> str:
    if not precondition:
        return "no verdict: adaptation did not improve Italian"
    if not measurable:
        return "no clearly measurable forgetting"
    if f > 0.8 or g < 0.8:
        return "refuted"
    if f <= 0.5 and g >= 0.9 and beats_noise:
        return "confirmed" if ood_ok else "partially supported, in-distribution only"
    return "partially supported"


# ---------- analysis ----------

def analyze(r0: Path, r1: Path, r2: Path, pilots: list[Path], t: Path | None = None,
            curves: list[Path] | None = None, block: int = BLOCK, resamples: int = RESAMPLES,
            seed: int = SEED) -> dict:
    if len(pilots) != 2:
        raise ValueError("need exactly two noise pilots (pilot_f, then noise)")
    models = {"r0": r0, "r1": r1, "r2": r2}
    if t is not None:
        models["t"] = t
    every = {**models, "pilot_f": pilots[0], "noise": pilots[1]}
    if len({d.resolve() for d in every.values()}) != len(every):
        raise ValueError("two inputs are the same directory")
    checkpoints = {name: run_checkpoint(d) for name, d in every.items()}
    if len(set(checkpoints.values())) != len(checkpoints):
        raise ValueError(f"two inputs evaluate the same checkpoint: {checkpoints}")
    ita, ita_reports, eng, eng_reports = {}, {}, {}, {}
    for name, d in every.items():
        if name in models:
            ita[name], ita_reports[name] = load_loss(d, "loss_ita_test.json", ITALIAN, checkpoints[name])
        eng[name], eng_reports[name] = load_loss(d, "loss_eng_val.json", ENGLISH, checkpoints[name])
        check_course_loss(d, eng_reports[name])
    check_same_windows(ita_reports)
    check_same_windows(eng_reports)

    def diff(a, b):
        return paired_difference(a, b, block, resamples, seed)

    gain = {name: diff(ita[name], ita["r0"]) for name in models if name != "r0"}  # R0 - run
    forget = {name: diff(eng["r0"], eng[name]) for name in models if name != "r0"}  # run - R0
    floors = {"italian": {n: floor(gain[n]["se"]) for n in gain}, "english": {n: floor(forget[n]["se"]) for n in forget}}
    n_e = floors["english"]["r1"]
    precondition = all(gain[n]["mean_difference"] > floors["italian"][n] for n in ("r1", "r2"))
    measurable = forget["r1"]["mean_difference"] >= 3 * n_e
    f = ratio_interval({"a": eng["r0"], "b": eng["r2"]}, {"a": eng["r0"], "b": eng["r1"]}, block, resamples, seed)
    g = ratio_interval({"a": ita["r2"], "b": ita["r0"]}, {"a": ita["r1"], "b": ita["r0"]}, block, resamples, seed)
    saved = diff(eng["r1"], eng["r2"])  # R2 - R1 on English: negative when replay helps
    saved = {**saved, "forgetting_saved": -saved["mean_difference"]}
    d_e = float(eng["noise"].mean() - eng["pilot_f"].mean())
    beats_noise = saved["forgetting_saved"] > abs(d_e)

    items = {}
    for task, metric in ITEM_TASKS.items():
        loaded = {name: load_items(d, task) for name, d in models.items()}
        files = {name: rows for name, (rows, _) in loaded.items()}
        if len({json.dumps(rev) for _, rev in loaded.values()}) != 1:
            raise ValueError(f"{task}: the models were scored on different dataset revisions")
        keys = check_same_items(files, task)
        right = {name: [bool(files[name][k]["correct"]) for k in keys] for name in files}
        comparisons = {f"{b} vs {a}": mcnemar_exact(right[a], right[b])
                       for a, b in [("r0", "r1"), ("r0", "r2"), ("r1", "r2")] + ([("r0", "t")] if t else [])}
        items[task] = {"metric": metric, "items": len(keys),
                       "accuracy": {n: float(np.mean(v)) for n, v in right.items()}, "mcnemar": comparisons}
        if task == OOD_TASK:
            ood_files, ood_keys = files, keys
    ood = {f"{name} - r0": ood_difference(ood_files["r0"], ood_files[name], ood_keys, resamples, seed)
           for name in models if name != "r0"}
    # F_OOD(R1) - F_OOD(R2) = R1's gold loss minus R2's: "second minus first" with first = R2
    ood_saved = ood_difference(ood_files["r2"], ood_files["r1"], ood_keys, resamples, seed)
    ood_ok = ood_saved["difference"] > 2 * ood_saved["se"]

    result = {
        "inputs": {name: {"directory": str(d), "checkpoint_sha256": checkpoints[name]} for name, d in every.items()},
        "interval_note": "evaluation noise only (which windows or items were scored), not training noise",
        "italian_gain": gain, "english_forgetting": forget, "noise_floors": floors,
        "precondition_adaptation_works": precondition,
        "forgetting_measurable": {"F_r1": forget["r1"]["mean_difference"], "three_n_e": 3 * n_e, "holds": measurable},
        "f": f if measurable else None, "g": g if measurable else None,
        "ratios_note": None if measurable else "forgetting not measurable: ratios not computed, see english_r2_minus_r1",
        "english_r2_minus_r1": saved,
        "d_e": {"noise_minus_pilot_f": d_e, "pilots": [d.name for d in pilots]},
        "forgetting_saved_beats_d_e": beats_noise,
        "ood_forgetting": ood, "ood_r1_minus_r2": ood_saved, "ood_condition": ood_ok,
        "benchmarks": items,
        "verdict": verdict(precondition, measurable, f["value"], g["value"], beats_noise, ood_ok),
    }
    if curves:
        if len(curves) != 2:
            raise ValueError("--curves needs R1's and R2's metrics.jsonl, in that order")
        c1, c2 = read_curve(curves[0]), read_curve(curves[1])
        tokens = c2[-1][0]
        r1_at = interpolate_at(c1, tokens)
        result["italian_tokens_diagnostic"] = {
            "r2_final_italian_tokens": tokens, "r2_final_dev_loss": c2[-1][1],
            "r1_dev_loss_at_same_italian_tokens": r1_at, "r1_final_italian_tokens": c1[-1][0],
            "r1_final_dev_loss": c1[-1][1], "r2_minus_r1_at_same_italian_tokens": c2[-1][1] - r1_at,
            "note": "GPU bf16 training-log validation (128 dev windows); schedules differ at equal Italian tokens"}
    return result


def main(argv: list[str] | None = None) -> dict:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--r0", type=Path, required=True)
    p.add_argument("--r1", type=Path, required=True)
    p.add_argument("--r2", type=Path, required=True)
    p.add_argument("--t", type=Path, help="optional: T, reported against R0 (forgetting and McNemar)")
    p.add_argument("--pilots", type=Path, nargs=2, required=True, metavar=("PILOT_F", "NOISE"))
    p.add_argument("--curves", type=Path, nargs=2, metavar=("R1_METRICS", "R2_METRICS"))
    p.add_argument("--block", type=int, default=BLOCK)
    p.add_argument("--resamples", type=int, default=RESAMPLES)
    p.add_argument("--seed", type=int, default=SEED)
    p.add_argument("--out", type=Path)
    args = p.parse_args(argv)
    result = analyze(args.r0, args.r1, args.r2, args.pilots, args.t, args.curves, args.block, args.resamples, args.seed)
    text = json.dumps(result, indent=2)
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(text + "\n")
    print(f"verdict: {result['verdict']}")
    for name in ("f", "g"):
        if result[name] is not None:
            print(f"  {name} = {result[name]['value']:.4f}  95% {result[name]['ci95']}")
    return result


if __name__ == "__main__":
    main()
