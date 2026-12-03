"""Manual audit of the ARC-Easy-ita translation (proposal v3, "Recommended, no GPU").

ARC-Easy-ita is a machine translation of ARC-Easy. A bad translation can make an item unanswerable
in Italian, which lowers recovery for both K and U items in question 2. This script draws 50 random
items (seed 1234) and writes a sheet with the English original and the Italian translation side by
side; a person tags each item, then `summarize` counts the tags.

Tags (one per item, column `tag`; full rules and examples in notes/arc_ita_audit/README.md):
  answerable         the Italian question makes sense and the gold answer is still the only right one
  translation_error  not answerable in Italian, while the English original is fine (the translation
                     caused the problem)
  ambiguous          not answerable in Italian, and the English original has the same problem
Column `cognate` (yes / no): the key words of the Italian gold answer are recognisably the same as
the English ones (e.g. gravity -> gravità), so a model could match them through English without
understanding Italian. Column `note` is optional.

Model answers are deliberately left out of the sheet, so the person tagging is not influenced by
whether R0 or R1 answered the item correctly.

Sampling: the ids of the English test split at the pinned revision, sorted, then
random.Random(seed).sample(ids, n). Both splits must hold the same ids, gold letters and choice
labels; the script stops otherwise.

Examples:
  HF_DATASETS_OFFLINE=1 .venv/bin/python scripts/arc_ita_audit.py make --out notes/arc_ita_audit/sheet.csv
  .venv/bin/python scripts/arc_ita_audit.py summarize notes/arc_ita_audit/sheet.csv --out notes/arc_ita_audit/summary.json
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
import random
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from ita_benchmarks import DATASETS as ITALIAN  # noqa: E402

ENGLISH = ("allenai/ai2_arc", "210d026faf9955653af8916fad021475a3f00453")  # scripts/evaluate.py DATASETS
SEED, N = 1234, 50
TAGS = ("answerable", "translation_error", "ambiguous")
COGNATE = ("yes", "no")
COLUMNS = ["n", "id", "question_en", "choices_en", "gold_en", "question_it", "choices_it", "gold_it",
           "tag", "cognate", "note"]


def choices_text(row: dict) -> str:
    return " | ".join(f"{label}) {text}" for label, text in zip(row["choices"]["label"], row["choices"]["text"]))


def gold_text(row: dict) -> str:
    labels = list(row["choices"]["label"])
    return f"{row['answerKey']}) {row['choices']['text'][labels.index(row['answerKey'])]}"


def make_rows(english: list[dict], italian: list[dict], n: int = N, seed: int = SEED) -> list[dict]:
    en = {r["id"]: r for r in english}
    it = {r["id"]: r for r in italian}
    if len(en) != len(english) or len(it) != len(italian) or set(en) != set(it):
        raise ValueError("the English and Italian splits do not hold the same unique ids")
    for key in en:
        if en[key]["answerKey"] != it[key]["answerKey"] or list(en[key]["choices"]["label"]) != list(it[key]["choices"]["label"]):
            raise ValueError(f"{key}: gold letter or choice labels differ between English and Italian")
    chosen = random.Random(seed).sample(sorted(en), n)
    return [{"n": i + 1, "id": key, "question_en": en[key]["question"], "choices_en": choices_text(en[key]),
             "gold_en": gold_text(en[key]), "question_it": it[key]["question"], "choices_it": choices_text(it[key]),
             "gold_it": gold_text(it[key]), "tag": "", "cognate": "", "note": ""} for i, key in enumerate(chosen)]


def write_sheet(rows: list[dict], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=COLUMNS)
        writer.writeheader()
        writer.writerows(rows)


def summarize(path: Path, expected: list[str] | None = None) -> dict:
    with path.open(newline="", encoding="utf-8-sig") as f:
        rows = list(csv.DictReader(f))
    if expected is not None and [r["id"] for r in rows] != expected:
        raise ValueError("the sheet's ids differ from the sampled items (rows added, removed or reordered)")
    problems = []
    for r in rows:
        tag, cognate = r["tag"].strip().lower(), r["cognate"].strip().lower()
        if tag not in TAGS:
            problems.append(f"row {r['n']} ({r['id']}): tag {r['tag']!r} not in {TAGS}")
        if cognate not in COGNATE:
            problems.append(f"row {r['n']} ({r['id']}): cognate {r['cognate']!r} not in {COGNATE}")
    if problems:
        raise ValueError("incomplete or invalid sheet:\n" + "\n".join(problems))
    total = len(rows)
    counts = {t: sum(r["tag"].strip().lower() == t for r in rows) for t in TAGS}
    cognates = sum(r["cognate"].strip().lower() == "yes" for r in rows)
    return {"items": total, "counts": counts, "shares": {t: c / total for t, c in counts.items()},
            "cognate_yes": cognates, "cognate_share": cognates / total,
            "not_answerable_ids": [r["id"] for r in rows if r["tag"].strip().lower() != "answerable"],
            "note": "50 random items of 2,376: a rough estimate (one tagger unless stated otherwise)"}


def load_splits() -> tuple[list[dict], list[dict]]:
    from datasets import load_dataset
    english = load_dataset(ENGLISH[0], "ARC-Easy", split="test", revision=ENGLISH[1])
    italian = load_dataset(ITALIAN["arc_easy_ita_mp"][0], "ARC-Easy", split="test", revision=ITALIAN["arc_easy_ita_mp"][1])
    return list(english), list(italian)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="command", required=True)
    m = sub.add_parser("make", help="draw the items and write the empty sheet")
    m.add_argument("--out", type=Path, required=True)
    m.add_argument("--n", type=int, default=N)
    m.add_argument("--seed", type=int, default=SEED)
    s = sub.add_parser("summarize", help="count the tags of a filled sheet")
    s.add_argument("sheet", type=Path)
    s.add_argument("--out", type=Path)
    s.add_argument("--seed", type=int, default=SEED)
    s.add_argument("--no-dataset-check", action="store_true",
                   help="skip re-drawing the sample to check the sheet's ids (no dataset access)")
    args = p.parse_args()
    if args.command == "make":
        english, italian = load_splits()
        rows = make_rows(english, italian, args.n, args.seed)
        write_sheet(rows, args.out)
        print(f"wrote {len(rows)} items to {args.out}")
    else:
        expected = None
        if not args.no_dataset_check:
            english, italian = load_splits()
            with args.sheet.open(newline="", encoding="utf-8-sig") as f:
                n = sum(1 for _ in csv.DictReader(f))
            expected = [r["id"] for r in make_rows(english, italian, n, args.seed)]
        result = summarize(args.sheet, expected)
        if args.out:
            args.out.parent.mkdir(parents=True, exist_ok=True)
            args.out.write_text(json.dumps(result, indent=2) + "\n")
        print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
