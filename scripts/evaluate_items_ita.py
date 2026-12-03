"""Per-item results on XCOPA-it and ItaCoLA, for the paired benchmark tests of the proposal.

scripts/evaluate_ita.py stores only the aggregate scores of the ItaEval subset. The pre-registered
comparisons (notes/evaluation_plan.md, "Significance") need item-level results: McNemar's exact
test on XCOPA-it accuracy and a paired bootstrap over items of ItaCoLA MCC. This script runs the
same two tasks with the same settings as evaluate_ita.py (zero-shot, pinned revisions, seeds,
course model adapter) and writes one line per item:

- `key`: lm-eval's `doc_id` (the item's position in the pinned test split), shared by all models;
- `gold`, `lls` (log-likelihood of every choice), `pred` (argmax of `lls`, first index on ties,
  as lm-eval does) and `correct` (pred == gold);
- `text`: the item's sentence or premise, so the analysis can check that two files hold the
  same items in the same order.

`pred` and `correct` are recomputed from `lls` and the script stops if they differ from lm-eval's
own per-item values; it also checks that the recomputed task accuracy (and ItaCoLA MCC) equal
lm-eval's aggregate. Compare the printed scores with the model's itaeval.json.

Output: OUT_DIR/items_xcopa_it.jsonl, OUT_DIR/items_itacola_mp.jsonl, OUT_DIR/items_ita_summary.json.

Example:
  .venv/bin/python scripts/evaluate_items_ita.py --checkpoint baselines/50b/final_l3_mix.pt --out-dir runs/eval/r0
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import math
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from ita_benchmarks import DATASETS  # noqa: E402

TASKS = {"xcopa_it": "acc", "itacola_mp": "mcc"}  # task -> primary metric (notes/evaluation_plan.md)


def mcc(golds: list[int], preds: list[int]) -> float:
    """Matthews correlation of two binary label lists; 0 when undefined (as sklearn returns)."""
    tp = sum(1 for g, p in zip(golds, preds) if g == 1 and p == 1)
    tn = sum(1 for g, p in zip(golds, preds) if g == 0 and p == 0)
    fp = sum(1 for g, p in zip(golds, preds) if g == 0 and p == 1)
    fn = sum(1 for g, p in zip(golds, preds) if g == 1 and p == 0)
    denominator = math.sqrt((tp + fp) * (tp + fn) * (tn + fp) * (tn + fn))
    return 0.0 if denominator == 0 else (tp * tn - fp * fn) / denominator


def item_text(task: str, doc: dict) -> str:
    return doc["premise"] if task == "xcopa_it" else doc["sentence"]


def item_row(task: str, sample: dict) -> dict:
    """One output line from an lm-eval logged sample of a multiple-choice task."""
    lls = [float(r[0]) for r in sample["filtered_resps"]]
    if len(lls) != 2:
        raise ValueError(f"{task}: expected 2 choices, got {len(lls)}")
    gold = int(sample["target"])
    pred = max(range(len(lls)), key=lambda i: (lls[i], -i))  # first index on ties, like np.argmax
    correct = pred == gold
    if float(correct) != float(sample["acc"]):
        raise ValueError(f"{task} item {sample['doc_id']}: recomputed acc {correct} differs from lm-eval")
    if task == "itacola_mp" and tuple(int(v) for v in sample["mcc"]) != (gold, pred):
        raise ValueError(f"{task} item {sample['doc_id']}: (gold, pred) differs from lm-eval {sample['mcc']}")
    return {"key": str(sample["doc_id"]), "gold": gold, "pred": pred, "correct": correct, "lls": lls,
            "text": item_text(task, sample["doc"])}


def task_scores(task: str, rows: list[dict]) -> dict:
    scores = {"items": len(rows), "acc": sum(r["correct"] for r in rows) / len(rows)}
    if task == "itacola_mp":
        scores["mcc"] = mcc([r["gold"] for r in rows], [r["pred"] for r in rows])
    return scores


def check_against_lm_eval(task: str, scores: dict, results: dict) -> None:
    for metric in ("acc", "mcc"):
        if metric in scores and not math.isclose(scores[metric], float(results[f"{metric},none"]), abs_tol=1e-9):
            raise ValueError(f"{task}: recomputed {metric} {scores[metric]} differs from lm-eval "
                             f"{results[f'{metric},none']}")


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
    if args.batch_size < 1 or (args.limit is not None and args.limit < 1):
        p.error("--batch-size and --limit must be positive")

    import torch
    from lm_eval import simple_evaluate
    from lm_eval.tasks import TaskManager
    from lm_eval.tasks._yaml_loader import load_yaml

    torch.set_float32_matmul_precision("high")
    model = course_module().MiniPLEHarness(args.checkpoint, ROOT / "baselines/validation", args.batch_size)
    manager = TaskManager(include_path=str(ROOT / "evals/ita_eval"))
    configs = []
    for task in TASKS:
        config = load_yaml(manager.task_index[task].yaml_path, resolve_func=True)
        config["dataset_kwargs"] = {**(config.get("dataset_kwargs") or {}), "revision": DATASETS[task][1]}
        configs.append(config)
    # Same call as scripts/evaluate_ita.py, plus log_samples.
    result = simple_evaluate(model=model, tasks=configs, task_manager=manager, num_fewshot=0,
                             batch_size=args.batch_size, limit=args.limit, log_samples=True,
                             random_seed=0, numpy_random_seed=1234, torch_random_seed=1234,
                             fewshot_random_seed=1234)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    summary = {"checkpoint": str(args.checkpoint), "step": model.step, "device": str(model.device),
               "limit": args.limit, "truncated_requests": model.truncated,
               "dataset_revisions": {task: list(DATASETS[task]) for task in TASKS}, "tasks": {}}
    for task, metric in TASKS.items():
        rows = sorted((item_row(task, s) for s in result["samples"][task]), key=lambda r: int(r["key"]))
        if len({r["key"] for r in rows}) != len(rows):
            raise ValueError(f"{task}: item keys are not unique")
        scores = task_scores(task, rows)
        check_against_lm_eval(task, scores, result["results"][task])
        with (args.out_dir / f"items_{task}.jsonl").open("w") as f:
            f.writelines(json.dumps(row, ensure_ascii=False) + "\n" for row in rows)
        summary["tasks"][task] = {"metric": metric, **scores}
    (args.out_dir / "items_ita_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary["tasks"], indent=2))


if __name__ == "__main__":
    main()
