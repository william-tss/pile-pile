"""Collect the outputs of scripts/evaluate_all.sh into one summary.json (and print a table).

Usage: .venv/bin/python scripts/summarize_eval.py runs/eval/r0
"""
from __future__ import annotations

import json
from pathlib import Path
import sys

# Primary metric of each task, fixed in notes/evaluation_plan.md.
ITA_TASKS = {"hellaswag_ita_mp": "acc_norm", "arc_easy_ita_mp": "acc", "xcopa_it": "acc", "itacola_mp": "mcc"}
ENG_TASKS = {"hellaswag": "acc_norm", "arc_easy": "acc", "piqa": "acc", "arc_challenge": "acc_norm"}


def load(path: Path):
    return json.loads(path.read_text()) if path.exists() else None


def task_metrics(report, tasks):
    if report is None:
        return None
    out = {}
    for task, metric in tasks.items():
        result = report["results"].get(task)
        if result is not None:
            out[task] = {"metric": metric, "value": result[f"{metric},none"],
                         "stderr": result.get(f"{metric}_stderr,none"), "items": result.get("sample_len")}
    return out


def main(directory: Path):
    info = load(directory / "run_info.json") or {}
    course = load(directory / "loss_eng_val_course.json")
    losses = {split: load(directory / f"loss_{split}.json") for split in ("ita_dev", "ita_test", "eng_val")}
    ita, eng = load(directory / "itaeval.json"), load(directory / "eval_eng.json")
    summary = {
        "label": info.get("label"), "checkpoint": info.get("checkpoint"),
        "checkpoint_sha256": info.get("checkpoint_sha256"), "git_commit": info.get("git_commit"),
        "device": info.get("device"), "benchmark_limit": info.get("limit") or None,
        "reportable": not info.get("limit"),
        "english_val_loss_course_protocol": course["loss"] if course else None,
        "loss": {split: ({"loss": r["loss"], "bits_per_byte": r["bits_per_byte"], "sequences": r["sequences"]}
                         if r else None) for split, r in losses.items()},
        "itaeval": task_metrics(ita, ITA_TASKS),
        "english_benchmarks": task_metrics(eng, ENG_TASKS),
        "fixed_prompts": str(directory / "fixed_prompts.md") if (directory / "fixed_prompts.md").exists() else None,
    }
    (directory / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")

    print(f"\n{summary['label']}  ({summary['checkpoint']}, sha256 {str(summary['checkpoint_sha256'])[:12]}…)")
    if not summary["reportable"]:
        print(f"NOT REPORTABLE: benchmarks limited to {summary['benchmark_limit']} items per task")
    print(f"English validation loss (course protocol): {summary['english_val_loss_course_protocol']}")
    for split, r in summary["loss"].items():
        if r:
            print(f"{split:9s} loss {r['loss']:.4f}  bits/byte {r['bits_per_byte']:.4f}  ({r['sequences']} x 2048)")
    for name in ("itaeval", "english_benchmarks"):
        for task, r in (summary[name] or {}).items():
            stderr = f" ± {r['stderr']:.4f}" if isinstance(r["stderr"], float) else ""
            print(f"{task:18s} {r['metric']:8s} {r['value']:.4f}{stderr}  (n={r['items']})")


if __name__ == "__main__":
    main(Path(sys.argv[1]))
