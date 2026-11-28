"""Per-item results on the twin tasks (same questions in English and Italian), for research question 2.

Runs ARC-Easy and HellaSwag in English (course revisions, scripts/evaluate.py) and their Italian
translations (ita_benchmarks.py) zero-shot with the course model adapter, and writes one line per
item: a key shared by both languages and whether the model answered correctly with the task's
primary metric (ARC-Easy: acc, HellaSwag: acc_norm, as in notes/evaluation_plan.md).

Each line also keeps what proposal version 3 needs (questions 1 and 2):
- `lls`: the log-likelihood of every answer choice given the question (lm-eval's numbers), `gold`
  (index of the correct choice), `choice_chars` (length of each choice in characters, the
  normalisation of lm-eval's acc_norm) and `continuation_bytes` (UTF-8 bytes of each scored
  continuation, including its leading space);
- `margin_acc` = ll[gold] - max_{j != gold} ll[j]; `margin_acc_norm` the same with ll / chars;
  `margin` is the one of the task's primary metric. A positive margin means a correct answer;
- `gold_nats_per_byte` = -ll[gold] / continuation_bytes[gold]: how surprising the correct ending
  is, per byte. On English HellaSwag (WikiHow and ActivityNet text) its mean is the
  out-of-distribution English loss of the proposal (summary: `gold_nats_per_byte`, total nats over
  total bytes).
acc and acc_norm are recomputed from `lls` exactly as lm-eval does (argmax, first index on ties)
and the script stops if they differ from lm-eval's, so the margins match the reported metrics.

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


TARGET_DELIMITER = " "  # lm-eval's default, used by all four task configurations


def item_row(task: str, sample: dict) -> dict:
    """One output line from an lm-eval logged sample of a multiple-choice task."""
    _, metric = TASKS[task]
    lls = [float(r[0]) for r in sample["filtered_resps"]]
    continuations = [args[1] for args in sample["arguments"]]
    if len(lls) != len(continuations) or len(lls) < 2:
        raise ValueError(f"{task}: unexpected sample layout")
    choices = [c[len(TARGET_DELIMITER):] if c.startswith(TARGET_DELIMITER) else c for c in continuations]
    chars = [len(c) for c in choices]
    gold = int(sample["target"])
    norm = [ll / n for ll, n in zip(lls, chars)]

    def argmax(values):  # first index on ties, like np.argmax
        return max(range(len(values)), key=lambda i: (values[i], -i))

    def margin(values):
        return values[gold] - max(v for i, v in enumerate(values) if i != gold)

    acc, acc_norm = float(argmax(lls) == gold), float(argmax(norm) == gold)
    if acc != float(sample["acc"]) or acc_norm != float(sample["acc_norm"]):
        raise ValueError(f"{task} item {item_key(task, sample['doc'])}: recomputed acc/acc_norm "
                         f"({acc}, {acc_norm}) differ from lm-eval ({sample['acc']}, {sample['acc_norm']})")
    margins = {"acc": margin(lls), "acc_norm": margin(norm)}
    nbytes = [len(c.encode("utf-8")) for c in continuations]
    return {"key": item_key(task, sample["doc"]), "correct": bool(sample[metric]), "acc": acc,
            "acc_norm": acc_norm, "gold": gold, "lls": lls, "choice_chars": chars, "continuation_bytes": nbytes,
            "margin_acc": margins["acc"], "margin_acc_norm": margins["acc_norm"], "margin": margins[metric],
            "gold_nats_per_byte": -lls[gold] / nbytes[gold]}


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
        rows = [item_row(task, s) for s in result["samples"][task]]
        keys = [row["key"] for row in rows]
        if len(keys) != len(set(keys)):
            raise ValueError(f"{task}: item keys are not unique")
        with (args.out_dir / f"items_{task}.jsonl").open("w") as f:
            f.writelines(json.dumps(row) + "\n" for row in rows)
        summary["tasks"][task] = {"language": language, "metric": metric, "items": len(rows),
                                  "score": sum(r["correct"] for r in rows) / len(rows),
                                  "gold_nats_per_byte": sum(-r["lls"][r["gold"]] for r in rows)
                                  / sum(r["continuation_bytes"][r["gold"]] for r in rows)}
    (args.out_dir / "items_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary["tasks"], indent=2))


if __name__ == "__main__":
    main()
