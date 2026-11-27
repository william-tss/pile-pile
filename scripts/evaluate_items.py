"""Per-item results on the twin tasks (same questions in English and Italian), for research question 2.

Runs ARC-Easy and HellaSwag in English (course revisions, scripts/evaluate.py) and their Italian
translations (ita_benchmarks.py) zero-shot with the course model adapter, and writes one line per
item: a key shared by both languages and whether the model answered correctly with the task's
primary metric (ARC-Easy: acc, HellaSwag: acc_norm, as in notes/evaluation_plan.md).

Output: OUT_DIR/items_<task>.jsonl and OUT_DIR/items_summary.json.

Example:
  .venv/bin/python scripts/evaluate_items.py --checkpoint baselines/50b/final_l3_mix.pt --out-dir runs/eval/r0
"""
from __future__ import annotations

import argparse
import importlib.util
import json
from pathlib import Path
import sys

import torch
from lm_eval import simple_evaluate
from lm_eval.tasks import TaskManager
from lm_eval.tasks._yaml_loader import load_yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from ita_benchmarks import DATASETS as ITALIAN  # noqa: E402

# task -> (language, primary metric); pairs share item keys.
TASKS = {
    "arc_easy": ("en", "acc"), "arc_easy_ita_mp": ("it", "acc"),
    "hellaswag": ("en", "acc_norm"), "hellaswag_ita_mp": ("it", "acc_norm"),
}
PAIRS = {"arc_easy": ("arc_easy", "arc_easy_ita_mp"), "hellaswag": ("hellaswag", "hellaswag_ita_mp")}


def item_key(task: str, doc: dict) -> str:
    if task.startswith("arc_easy"):
        return str(doc["id"])
    return f"{doc['source_id']}|{doc['ind']}"


def course_module():
    """scripts/evaluate.py, imported under a name that cannot shadow the `evaluate` package."""
    spec = importlib.util.spec_from_file_location("miniple_evaluate", ROOT / "scripts/evaluate.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--checkpoint", type=Path, required=True)
    p.add_argument("--out-dir", type=Path, required=True)
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--limit", type=int, help="Quick check only; omit for reported results")
    args = p.parse_args()

    course = course_module()
    revisions = {"arc_easy": course.DATASETS["arc_easy"], "hellaswag": course.DATASETS["hellaswag"],
                 "arc_easy_ita_mp": ITALIAN["arc_easy_ita_mp"], "hellaswag_ita_mp": ITALIAN["hellaswag_ita_mp"]}
    torch.set_float32_matmul_precision("high")
    model = course.MiniPLEHarness(args.checkpoint, ROOT / "baselines/validation", args.batch_size)
    manager = TaskManager(include_path=str(ROOT / "evals/ita_eval"))
    configs = []
    for task in TASKS:
        config = load_yaml(manager.task_index[task].yaml_path, resolve_func=True)
        config["dataset_kwargs"] = {**(config.get("dataset_kwargs") or {}), "revision": revisions[task][1]}
        configs.append(config)
    result = simple_evaluate(model=model, tasks=configs, task_manager=manager, num_fewshot=0,
                             batch_size=args.batch_size, limit=args.limit, log_samples=True,
                             random_seed=0, numpy_random_seed=1234, torch_random_seed=1234,
                             fewshot_random_seed=1234)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    summary = {"checkpoint": str(args.checkpoint), "step": model.step, "limit": args.limit,
               "dataset_revisions": {task: list(rev) for task, rev in revisions.items()}, "tasks": {}}
    for task, (language, metric) in TASKS.items():
        rows = [{"key": item_key(task, s["doc"]), "correct": bool(s[metric]), "acc": s["acc"],
                 "acc_norm": s["acc_norm"]} for s in result["samples"][task]]
        keys = [row["key"] for row in rows]
        if len(keys) != len(set(keys)):
            raise ValueError(f"{task}: item keys are not unique")
        with (args.out_dir / f"items_{task}.jsonl").open("w") as f:
            f.writelines(json.dumps(row) + "\n" for row in rows)
        summary["tasks"][task] = {"language": language, "metric": metric, "items": len(rows),
                                  "score": sum(r["correct"] for r in rows) / len(rows)}
    (args.out_dir / "items_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary["tasks"], indent=2))


if __name__ == "__main__":
    main()
