"""Zero-shot Italian evaluation (ItaEval subset) for a MiniPLE checkpoint.

Italian counterpart of scripts/evaluate.py: same model adapter (MiniPLEHarness, imported
from that file, not changed), same zero-shot setting and seeds, pinned dataset revisions.

Tasks (definitions in evals/ita_eval/, copied from RiTA-nlp/ita-eval; xcopa_it from the
pinned harness):
  hellaswag_ita_mp  Italian translation of HellaSwag (4 endings)       pairs with English hellaswag
  arc_easy_ita_mp   Italian translation of ARC-Easy (3-5 answers)      pairs with English arc_easy
  xcopa_it          XCOPA Italian, human translation of COPA (2 choices)
  itacola_mp        ItaCoLA acceptability, native Italian (yes/no)

Examples:
  .venv/bin/python scripts/evaluate_ita.py --limit 20 --out runs/eval_ita_50b_limit20.json
  .venv/bin/python scripts/evaluate_ita.py --checkpoint runs/r1/final.pt --out runs/r1/eval_ita.json
"""
from __future__ import annotations

import argparse
import importlib.util
import json
from pathlib import Path

import torch
from lm_eval import simple_evaluate
from lm_eval.tasks import TaskManager
from lm_eval.tasks._yaml_loader import load_yaml

ROOT = Path(__file__).resolve().parents[1]
TASK_DIR = ROOT / "evals/ita_eval"

# Dataset repository and pinned revision (checked on 2026-11-25).
DATASETS = {
    "hellaswag_ita_mp": ("RiTA-nlp/hellaswag_ita", "dfe58f10e1b4de94ae95fd86b02385027b938ad2"),
    "arc_easy_ita_mp": ("RiTA-nlp/ai2_arc_ita", "e1987bacf2849d530138e6719966af7a1e6d6750"),
    "xcopa_it": ("cambridgeltl/xcopa", "042f78955ba48e6404616762fa6e05e839c3907a"),
    # The main branch only has a loading script, which datasets 5.x refuses to run; this is
    # the Hub's automatic parquet conversion (refs/convert/parquet) of the same data.
    "itacola_mp": ("gsarti/itacola", "e4130d4f2ecf193830785abe0b85b60d6fb44731"),
}


def load_harness_class():
    """Import MiniPLEHarness from scripts/evaluate.py under a name that cannot shadow
    the Hugging Face `evaluate` package used by lm_eval."""
    spec = importlib.util.spec_from_file_location("miniple_evaluate", ROOT / "scripts/evaluate.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.MiniPLEHarness


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--checkpoint", type=Path, default=ROOT / "baselines/50b/final_l3_mix.pt")
    parser.add_argument("--data-dir", type=Path, default=ROOT / "baselines/validation")
    parser.add_argument("--out", type=Path, default=Path("runs/eval_ita.json"))
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--limit", type=int, help="Quick check only; omit for reported scores")
    parser.add_argument("--tasks", nargs="+", choices=DATASETS, default=list(DATASETS))
    args = parser.parse_args()
    if args.batch_size < 1 or (args.limit is not None and args.limit < 1):
        parser.error("--batch-size and --limit must be positive")
    torch.set_float32_matmul_precision("high")
    model = load_harness_class()(args.checkpoint, args.data_dir, args.batch_size)
    manager = TaskManager(include_path=str(TASK_DIR))
    configs = []
    for task in args.tasks:
        config = load_yaml(manager.task_index[task].yaml_path, resolve_func=True)
        config["dataset_kwargs"] = {**(config.get("dataset_kwargs") or {}),
                                    "revision": DATASETS[task][1]}
        configs.append(config)
    result = simple_evaluate(
        model=model, tasks=configs, task_manager=manager, num_fewshot=0,
        batch_size=args.batch_size, limit=args.limit,
        random_seed=0, numpy_random_seed=1234, torch_random_seed=1234,
        fewshot_random_seed=1234,
    )
    report = {
        "checkpoint": str(args.checkpoint),
        "step": model.step,
        "zero_shot": True,
        "limit": args.limit,
        "device": str(model.device),
        "dataset_revisions": {DATASETS[t][0]: DATASETS[t][1] for t in args.tasks},
        "task_source": "evals/ita_eval (RiTA-nlp/ita-eval@1844a8f) + pinned harness xcopa_it",
        "truncated_requests": model.truncated,
        "results": result["results"],
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2, default=str) + "\n")
    print(json.dumps(report, indent=2, default=str))


if __name__ == "__main__":
    main()
