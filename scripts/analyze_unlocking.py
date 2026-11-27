"""Research question 2: does Italian adaptation unlock knowledge the model already had in English?

Pre-registered analysis (notes/proposal.md), written before any adapted model exists.
Inputs: two directories from scripts/evaluate_items.py, BEFORE (R0) and AFTER (an adapted run).
For each twin task (ARC-Easy, HellaSwag), on the items present in all four files:

- group K ("known"): correct in English and wrong in Italian BEFORE;
- group U ("unknown"): wrong in English and wrong in Italian BEFORE;
- recovery rate of a group: share of its items answered correctly in Italian AFTER;
- difference d = recovery(K) - recovery(U), standard error sqrt(pK(1-pK)/nK + pU(1-pU)/nU);
- verdict per task: "unlocking" if d > 2 SE, "no difference" if |d| <= 2 SE, else "reverse";
- gap closure C = (Italian AFTER - Italian BEFORE) / (English BEFORE - Italian BEFORE), descriptive.

Overall (proposal): confirmed if "unlocking" on both tasks, refuted if "no difference" on both,
otherwise mixed.

Example:
  .venv/bin/python scripts/analyze_unlocking.py runs/eval/r0 runs/eval/r1 --out runs/eval/r1/unlocking.json
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

PAIRS = {"arc_easy": ("arc_easy", "arc_easy_ita_mp"), "hellaswag": ("hellaswag", "hellaswag_ita_mp")}


def load(directory: Path, task: str) -> dict[str, bool]:
    path = directory / f"items_{task}.jsonl"
    return {row["key"]: row["correct"] for row in map(json.loads, path.read_text().splitlines())}


def analyze_pair(en_before: dict, it_before: dict, it_after: dict) -> dict:
    keys = sorted(set(en_before) & set(it_before) & set(it_after))
    known = [k for k in keys if en_before[k] and not it_before[k]]
    unknown = [k for k in keys if not en_before[k] and not it_before[k]]
    if not known or not unknown:
        raise ValueError("Both groups need at least one item")
    p_known = sum(it_after[k] for k in known) / len(known)
    p_unknown = sum(it_after[k] for k in unknown) / len(unknown)
    se = math.sqrt(p_known * (1 - p_known) / len(known) + p_unknown * (1 - p_unknown) / len(unknown))
    difference = p_known - p_unknown
    if se == 0:
        verdict = "unlocking" if difference > 0 else "no difference" if difference == 0 else "reverse"
    else:
        verdict = "unlocking" if difference > 2 * se else "no difference" if abs(difference) <= 2 * se else "reverse"
    en, before, after = (sum(d[k] for k in keys) / len(keys) for d in (en_before, it_before, it_after))
    return {"items": len(keys), "known": len(known), "unknown": len(unknown),
            "recovery_known": p_known, "recovery_unknown": p_unknown, "difference": difference,
            "standard_error": se, "verdict": verdict,
            "english_before": en, "italian_before": before, "italian_after": after,
            "gap_closure": (after - before) / (en - before) if en != before else None}


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("before", type=Path)
    p.add_argument("after", type=Path)
    p.add_argument("--out", type=Path)
    args = p.parse_args()
    report = {"before": str(args.before), "after": str(args.after), "tasks": {}}
    for name, (english, italian) in PAIRS.items():
        report["tasks"][name] = analyze_pair(load(args.before, english), load(args.before, italian),
                                             load(args.after, italian))
    verdicts = {r["verdict"] for r in report["tasks"].values()}
    report["overall"] = ("confirmed" if verdicts == {"unlocking"} else
                         "refuted" if verdicts == {"no difference"} else "mixed")
    text = json.dumps(report, indent=2)
    if args.out:
        args.out.write_text(text + "\n")
    print(text)


if __name__ == "__main__":
    main()
