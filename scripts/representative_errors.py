"""Representative errors of R0, R1, R2 and T on the benchmark items, for the report.

Reads the per-item files already written by scripts/evaluate_items.py (items_<task>.jsonl: ARC-Easy
and HellaSwag in English and Italian) and scripts/evaluate_items_ita.py (XCOPA-it, ItaCoLA), joins
them with the item texts of the pinned dataset revisions (local Hugging Face cache, offline), and
writes:

- counts of item transitions between models (for example R0 wrong -> R1 right in Italian, R0 right
  -> R1 wrong in English and whether R2 keeps them), on every item;
- a short-answer check for the `acc` tasks (ARC-Easy, XCOPA): the share of items where the model
  picks the shortest choice, against the share where the gold answer is the shortest. `acc` compares
  summed log-likelihoods, which favours short answers; a model that leans on this picks the
  shortest choice more often than the gold rate;
- ItaCoLA confusion counts (gold acceptable/unacceptable x predicted "Sì"/"No");
- for each transition group, examples drawn at random with a fixed seed (not hand-picked), so the
  examples represent the group rather than its most striking items.

The frozen-prompt generations are deliberately not used: they are under blind grading
(notes/blind_grading/), and a document naming the model of each output would unblind the graders.

Output: OUT.md (for people) and OUT.json (counts and example keys).

Example:
  HF_DATASETS_OFFLINE=1 .venv/bin/python scripts/representative_errors.py --eval-dir runs/eval \
      --out notes/results/analysis/representative_errors
"""
from __future__ import annotations

import argparse
import ast
import importlib.util
import json
from pathlib import Path
import random
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from ita_benchmarks import DATASETS as ITALIAN, EVAL_SPLITS  # noqa: E402

MODELS = ["r0", "r1", "r2", "t"]
LABEL = {"r0": "R0", "r1": "R1", "r2": "R2", "t": "T"}
# task -> (language, metric used for `correct`, dataset source)
TASKS = {
    "arc_easy_ita_mp": ("it", "acc"), "hellaswag_ita_mp": ("it", "acc_norm"),
    "arc_easy": ("en", "acc"), "hellaswag": ("en", "acc_norm"),
    "xcopa_it": ("it", "acc"), "itacola_mp": ("it", "mcc"),
}
EXAMPLES = 3
SEED = 1234
MAX_CHARS = 220


def course_datasets() -> dict:
    spec = importlib.util.spec_from_file_location("miniple_evaluate", ROOT / "scripts/evaluate.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.DATASETS


def load_items(eval_dir: Path, task: str) -> dict[str, dict[str, dict]]:
    out = {}
    for model in MODELS:
        path = eval_dir / model / f"items_{task}.jsonl"
        rows = [json.loads(line) for line in path.open()]
        by_key = {r["key"]: r for r in rows}
        if len(by_key) != len(rows):
            raise ValueError(f"{path}: duplicate keys")
        out[model] = by_key
    keys = set(out["r0"])
    for model in MODELS[1:]:
        if set(out[model]) != keys:
            raise ValueError(f"{task}: {model} has different items from r0")
        if any(out[model][k]["gold"] != out["r0"][k]["gold"] for k in keys):
            raise ValueError(f"{task}: {model} has different gold answers from r0")
    return out


def parse(value):
    return ast.literal_eval(value) if isinstance(value, str) else value


def clean(text: str) -> str:
    text = " ".join(str(text).split())
    return text if len(text) <= MAX_CHARS else text[:MAX_CHARS - 1] + "…"


def load_texts(task: str) -> dict[str, dict]:
    """item key -> {"prompt": ..., "choices": [...]} from the pinned dataset revision."""
    from datasets import load_dataset
    if task in ("arc_easy", "hellaswag"):
        repo, rev = course_datasets()[task]
        config, split = ("ARC-Easy", "test") if task == "arc_easy" else (None, "validation")
        ds = load_dataset(repo, config, split=split, revision=rev)
    else:
        repo, rev = ITALIAN[task]
        config, split, kwargs = EVAL_SPLITS[task]
        ds = load_dataset(repo, config, split=split, revision=rev, **kwargs)
    if task not in ("arc_easy", "hellaswag", "arc_easy_ita_mp", "hellaswag_ita_mp", "xcopa_it"):
        raise ValueError(f"no text loader for {task}")
    texts = {}
    for i, doc in enumerate(ds):
        if task.startswith("arc_easy"):
            texts[str(doc["id"])] = {"prompt": doc["question"], "choices": list(parse(doc["choices"])["text"])}
        elif task.startswith("hellaswag"):
            texts[f"{doc['source_id']}|{doc['ind']}"] = {"prompt": f"{doc['activity_label']}: {doc['ctx']}",
                                                         "choices": list(parse(doc["endings"]))}
        else:  # xcopa_it
            link = "perché" if doc["question"] == "cause" else "quindi"
            texts[str(i)] = {"prompt": f"{doc['premise']} ({link} …)", "choices": [doc["choice1"], doc["choice2"]]}
    return texts


def transitions(items: dict[str, dict[str, dict]], language: str) -> dict[str, list[str]]:
    keys = sorted(items["r0"])
    right = {m: {k for k in keys if items[m][k]["correct"]} for m in MODELS}
    groups = {
        "R0 wrong -> R1 right": [k for k in keys if k not in right["r0"] and k in right["r1"]],
        "R0 right -> R1 wrong": [k for k in keys if k in right["r0"] and k not in right["r1"]],
        "wrong for all four models": [k for k in keys if all(k not in right[m] for m in MODELS)],
    }
    if language == "it":
        groups["R1 right, T wrong"] = [k for k in keys if k in right["r1"] and k not in right["t"]]
    else:
        lost = groups["R0 right -> R1 wrong"]
        groups["R0 right -> R1 wrong, R2 right"] = [k for k in lost if k in right["r2"]]
    return groups


def shortest_choice_rates(items: dict[str, dict[str, dict]], texts: dict[str, dict]) -> dict:
    """Share of items where each model's (and the gold) answer is the uniquely shortest choice."""
    keys = sorted(items["r0"])

    def shortest(k):
        lengths = [len(c) for c in texts[k]["choices"]]
        best = min(lengths)
        return lengths.index(best) if lengths.count(best) == 1 else None

    short = {k: shortest(k) for k in keys}
    usable = [k for k in keys if short[k] is not None]
    out = {"items_with_unique_shortest": len(usable),
           "gold": sum(items["r0"][k]["gold"] == short[k] for k in usable) / len(usable)}
    for m in MODELS:
        picks = [max(range(len(items[m][k]["lls"])), key=lambda i: (items[m][k]["lls"][i], -i)) for k in usable]
        out[LABEL[m]] = sum(p == short[k] for p, k in zip(picks, usable)) / len(usable)
    return out


def pick(items, key, model, metric):
    lls = items[model][key]["lls"]
    if metric == "acc_norm":
        chars = items[model][key]["choice_chars"]
        values = [ll / n for ll, n in zip(lls, chars)]
    else:
        values = lls
    return max(range(len(values)), key=lambda i: (values[i], -i))


def check_choices(task, items, metric) -> None:
    """Every displayed answer is recomputed from `lls`; it must agree with the stored `correct`."""
    for m in MODELS:
        for key, r in items[m].items():
            if (pick(items, key, m, metric) == r["gold"]) != bool(r["correct"]):
                raise ValueError(f"{task} {key} {m}: recomputed choice disagrees with the stored result")


def example(task, key, items, texts, metric) -> dict:
    t = texts[key]
    gold = items["r0"][key]["gold"]
    return {"key": key, "prompt": clean(t["prompt"]), "gold": clean(t["choices"][gold]),
            "answers": {LABEL[m]: clean(t["choices"][pick(items, key, m, metric)]) for m in MODELS}}


def itacola_confusion(items) -> dict:
    out = {}
    for m in MODELS:
        rows = items[m].values()
        out[LABEL[m]] = {f"gold {'acceptable' if g else 'unacceptable'}, says {'Sì' if p else 'No'}":
                         sum(1 for r in rows if r["gold"] == g and r["pred"] == p) for g in (1, 0) for p in (1, 0)}
    return out


def analyze(eval_dir: Path, seed: int = SEED, examples: int = EXAMPLES, text_loader=load_texts) -> dict:
    rng = random.Random(seed)
    report = {"seed": seed, "examples_per_group": examples, "tasks": {}}
    for task, (language, metric) in TASKS.items():
        items = load_items(eval_dir, task)
        check_choices(task, items, metric)
        if task == "itacola_mp":  # the per-item file keeps the sentence; the choices are fixed
            texts = {k: {"prompt": r["text"], "choices": ["No", "Sì"]} for k, r in items["r0"].items()}
        else:
            texts = text_loader(task)
        missing = set(items["r0"]) - set(texts)
        if missing:
            raise ValueError(f"{task}: {len(missing)} item keys not found in the dataset (e.g. {sorted(missing)[:3]})")
        entry = {"language": language, "metric": metric, "items": len(items["r0"]),
                 "accuracy": {LABEL[m]: sum(r["correct"] for r in items[m].values()) / len(items[m]) for m in MODELS}}
        if task == "itacola_mp":
            entry["confusion"] = itacola_confusion(items)
            wrong_r1 = sorted(k for k in items["r1"] if items["r1"][k]["gold"] == 0 and items["r1"][k]["pred"] == 1)
            entry["groups"] = {"unacceptable, R1 says Sì": {
                "count": len(wrong_r1),
                "examples": [example(task, k, items, texts, "acc") for k in rng.sample(wrong_r1, min(examples, len(wrong_r1)))]}}
        else:
            entry["groups"] = {}
            for name, keys in transitions(items, language).items():
                chosen = rng.sample(keys, min(examples, len(keys)))
                entry["groups"][name] = {"count": len(keys),
                                         "examples": [example(task, k, items, texts, metric) for k in chosen]}
            if metric == "acc":
                entry["shortest_choice_rate"] = shortest_choice_rates(items, texts)
        report["tasks"][task] = entry
    return report


def markdown(report: dict, command: str) -> str:
    lines = ["# Representative errors on the benchmark items", "",
             f"Generated by `{command}`. Examples are drawn at random (seed {report['seed']}, "
             f"{report['examples_per_group']} per group) from each group, not hand-picked; counts cover every item. "
             "Zero-shot, Mac CPU fp32 final evaluations. Frozen-prompt generations are not used here "
             "(blind grading in progress).", ""]
    for task, e in report["tasks"].items():
        acc = ", ".join(f"{m} {v:.3f}" for m, v in e["accuracy"].items())
        lines += [f"## {task} ({e['language']}, {e['items']} items)", "", f"Accuracy: {acc}.", ""]
        if "shortest_choice_rate" in e:
            s = e["shortest_choice_rate"]
            rates = ", ".join(f"{m} {s[m]:.3f}" for m in ("R0", "R1", "R2", "T"))
            lines += [f"Shortest-choice rate ({s['items_with_unique_shortest']} items with a unique shortest "
                      f"choice): gold {s['gold']:.3f}; {rates}.", ""]
        if "confusion" in e:
            lines += ["| Model | " + " | ".join(next(iter(e["confusion"].values()))) + " |",
                      "|---|" + "---:|" * 4]
            lines += [f"| {m} | " + " | ".join(str(v) for v in c.values()) + " |" for m, c in e["confusion"].items()]
            lines.append("")
        for name, g in e["groups"].items():
            lines += [f"### {name}: {g['count']} items", ""]
            for ex in g["examples"]:
                answers = "; ".join(f"{m}: {a}" for m, a in ex["answers"].items())
                lines += [f"- `{ex['key']}` — {ex['prompt']}", f"  - gold: {ex['gold']}", f"  - chosen: {answers}"]
            lines.append("")
    return "\n".join(lines)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--eval-dir", type=Path, default=ROOT / "runs/eval")
    p.add_argument("--out", type=Path, required=True, help="output path without extension")
    p.add_argument("--seed", type=int, default=SEED)
    p.add_argument("--examples", type=int, default=EXAMPLES)
    args = p.parse_args()
    report = analyze(args.eval_dir, args.seed, args.examples)
    command = ("HF_DATASETS_OFFLINE=1 .venv/bin/python scripts/representative_errors.py "
               f"--eval-dir {args.eval_dir.relative_to(ROOT) if args.eval_dir.is_absolute() else args.eval_dir} "
               f"--out {args.out}")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.with_suffix(".json").write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n")
    args.out.with_suffix(".md").write_text(markdown(report, command) + "\n")
    print(markdown(report, command))


if __name__ == "__main__":
    main()
