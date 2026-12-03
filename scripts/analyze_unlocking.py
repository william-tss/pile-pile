"""Research question 2: does Italian adaptation unlock knowledge the model already had in English?

Pre-registered analysis of the proposal (notes/proposal.md, version 3, "Question 2 (unlocking)").
Inputs: directories written by scripts/evaluate_items.py (`items_<task>.jsonl`): BEFORE (R0) and AFTER
(an adapted run), and optionally the two noise pilots (--noise). Twin tasks: HellaSwag (`acc_norm`,
decides) and ARC-Easy (`acc`, supporting). Only items present in every file used are analysed.

Definitions (from the proposal):
- groups on BEFORE: K ("known") = correct in English, wrong in Italian; U ("unknown") = wrong in both;
- margin = score of the correct answer - best score of a wrong answer, with the task metric's score
  (the `margin` field of evaluate_items.py: summed log-likelihood for acc, divided by the answer length
  in characters for acc_norm);
- strata: K and U items together, split into three by BEFORE's Italian margin (tertiles);
- recovery rate: share of a group's items answered correctly in Italian by AFTER;
- delta = sum over strata of w_s * (recovery_K,s - recovery_U,s), w_s = stratum size / total size;
- intervals: bootstrap over items within strata;
- verdict (HellaSwag decides):
  confirmed            HellaSwag delta >= 5 points and its 95% interval excludes 0,
                       and ARC-Easy delta is not significantly negative;
  refuted, reversed    HellaSwag delta significantly negative;
  refuted              HellaSwag 90% interval within +-5 points;
  inconclusive         otherwise;
- dose-response (supporting): K split into three by BEFORE's English margin; for each third, the same
  stratified comparison with U;
- descriptive: transition table (all four BEFORE groups, Italian correct/wrong BEFORE -> AFTER),
  unadjusted recovery rates, gap closure C = (Italian AFTER - Italian BEFORE) / (English BEFORE -
  Italian BEFORE), share of recovered K items that AFTER still answers correctly in English, and with
  --noise the share of items on which the two noise pilots choose different Italian answers and the
  delta of each pilot.

Safety checks: every directory must be a full evaluation (items_summary.json with limit null), every
file of a task must hold the same items, and files of the same language must agree on each item's
correct answer and number of choices; otherwise the script stops.

Choices the proposal does not spell out, fixed here before running on real results:
1. Tertiles: items sorted by margin (ties broken by item key), then cut into three contiguous parts of
   equal size (sizes differ by at most one; numpy.array_split). The strata are fixed from BEFORE and
   are not re-drawn in the bootstrap.
2. A stratum with no K or no U item cannot give a difference: it is left out, the weights of the other
   strata are renormalised, and the report lists it under `dropped_strata`.
3. Bootstrap: 10,000 resamples, seed 1234; in each stratum K items and U items are resampled with
   replacement separately (sizes kept). Percentile intervals: 95% (2.5-97.5) and 90% (5-95).
4. "Excludes 0" = lower 95% bound > 0. "Significantly negative" = upper 95% bound < 0. The 90%
   interval is "within +-5 points" when both bounds lie in [-0.05, +0.05].
5. Order of the verdict rules: refuted, reversed; then confirmed; then refuted; else inconclusive.
   ("Confirmed" needs delta >= 0.05, so it can never meet "reversed"; "refuted" and "reversed" can both
   hold, and the more specific "reversed" is reported.)
6. Dose-response: the K third and all of U are placed in the main strata (BEFORE's Italian margin);
   w_s counts the K-third and U items of each stratum.
7. The answer a model chooses is the argmax of the metric's score (first index on ties, as lm-eval):
   log-likelihood for acc, log-likelihood / characters for acc_norm.

Example (R1 is the confirmatory run; R2 and T are descriptive):
  .venv/bin/python scripts/analyze_unlocking.py runs/eval/r0 runs/eval/r1 \
      --noise runs/eval/pilot_f runs/eval/noise --out runs/eval/r1/unlocking.json
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

PAIRS = {"hellaswag": ("hellaswag", "hellaswag_ita_mp", "acc_norm"),
         "arc_easy": ("arc_easy", "arc_easy_ita_mp", "acc")}
DECIDING, SUPPORTING = "hellaswag", "arc_easy"
THRESHOLD = 0.05
RESAMPLES, SEED = 10_000, 1234


def load(directory: Path, task: str) -> dict[str, dict]:
    path = directory / f"items_{task}.jsonl"
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    table = {row["key"]: row for row in rows}
    if len(table) != len(rows):
        raise ValueError(f"{path}: {len(rows) - len(table)} duplicate item keys")
    return table


def check_full_run(directory: Path) -> None:
    """Refuse partial evaluations: items_summary.json must exist and say limit null (no --limit)."""
    summary = json.loads((directory / "items_summary.json").read_text())
    if summary.get("limit") is not None:
        raise ValueError(f"{directory}: evaluated with --limit {summary['limit']}; the analysis needs every item")


def check_same_items(files: dict[str, dict], pairs: list[tuple[str, str]]) -> None:
    """Every file must hold the same items; files of the same language must agree on each item's
    correct answer and number of choices (so a key means the same question in both)."""
    names = list(files)
    reference = set(files[names[0]])
    for name in names[1:]:
        if set(files[name]) != reference:
            raise ValueError(f"{name} and {names[0]} hold different items "
                             f"({len(set(files[name]) - reference)} extra, {len(reference - set(files[name]))} missing)")
    for a, b in pairs:
        for key in reference:
            x, y = files[a][key], files[b][key]
            if x["gold"] != y["gold"] or len(x["lls"]) != len(y["lls"]):
                raise ValueError(f"item {key}: {a} and {b} disagree on the correct answer or number of choices")


def choice(row: dict, metric: str) -> int:
    """Answer chosen under the metric: argmax, first index on ties (like lm-eval / np.argmax)."""
    scores = row["lls"] if metric == "acc" else [ll / c for ll, c in zip(row["lls"], row["choice_chars"])]
    return int(np.argmax(scores))


def thirds(keys: list[str], values: dict[str, float]) -> list[list[str]]:
    """Choice 1: sort by value, ties by key, cut into three contiguous parts of equal size."""
    ordered = sorted(keys, key=lambda k: (values[k], k))
    return [list(part) for part in np.array_split(np.array(ordered, dtype=object), 3)]


def stratified(strata: list[list[str]], known: set[str], unknown: set[str], recovered: dict[str, bool],
               rng: np.random.Generator | None, resamples: int) -> dict:
    """Delta = weighted mean over strata of recovery(K) - recovery(U), with a within-stratum bootstrap."""
    used, dropped = [], []
    for index, stratum in enumerate(strata):
        k = np.array([recovered[x] for x in stratum if x in known], dtype=float)
        u = np.array([recovered[x] for x in stratum if x in unknown], dtype=float)
        (used if len(k) and len(u) else dropped).append((index, k, u))
    if not used:
        raise ValueError("No stratum has both K and U items")
    weights = np.array([len(k) + len(u) for _, k, u in used], dtype=float)
    weights /= weights.sum()
    per_stratum = [float(k.mean() - u.mean()) for _, k, u in used]
    delta = float(np.dot(weights, per_stratum))
    report = {"delta": delta, "strata": [
        {"stratum": i, "known": len(k), "unknown": len(u), "recovery_known": float(k.mean()),
         "recovery_unknown": float(u.mean()), "difference": d, "weight": float(w)}
        for (i, k, u), d, w in zip(used, per_stratum, weights)],
        "dropped_strata": [i for i, _, _ in dropped]}
    if rng is not None:
        draws = np.zeros(resamples)
        for (_, k, u), w in zip(used, weights):
            rk = k[rng.integers(0, len(k), size=(resamples, len(k)), dtype=np.int32)].mean(axis=1)
            ru = u[rng.integers(0, len(u), size=(resamples, len(u)), dtype=np.int32)].mean(axis=1)
            draws += w * (rk - ru)
        report["ci95"] = [float(np.percentile(draws, 2.5)), float(np.percentile(draws, 97.5))]
        report["ci90"] = [float(np.percentile(draws, 5.0)), float(np.percentile(draws, 95.0))]
    return report


def analyze_task(en_before: dict, it_before: dict, it_after: dict, en_after: dict | None, metric: str,
                 resamples: int = RESAMPLES, seed: int = SEED) -> dict:
    files = {"English BEFORE": en_before, "Italian BEFORE": it_before, "Italian AFTER": it_after}
    pairs = [("Italian BEFORE", "Italian AFTER")]
    if en_after is not None:
        files["English AFTER"] = en_after
        pairs.append(("English BEFORE", "English AFTER"))
    check_same_items(files, pairs)
    keys = sorted(en_before)
    if not keys:
        raise ValueError("No items")
    en0 = {k: bool(en_before[k]["correct"]) for k in keys}
    it0 = {k: bool(it_before[k]["correct"]) for k in keys}
    it1 = {k: bool(it_after[k]["correct"]) for k in keys}
    known = {k for k in keys if en0[k] and not it0[k]}
    unknown = {k for k in keys if not en0[k] and not it0[k]}
    if not known or not unknown:
        raise ValueError("Both groups need at least one item")
    pool = sorted(known | unknown)
    strata = thirds(pool, {k: it_before[k]["margin"] for k in pool})
    rng = np.random.default_rng(seed)
    main = stratified(strata, known, unknown, it1, rng, resamples)
    dose = []
    for index, third in enumerate(thirds(sorted(known), {k: en_before[k]["margin"] for k in known})):
        if not third:
            continue
        part = set(third)
        result = stratified([[x for x in s if x in part or x in unknown] for s in strata], part, unknown,
                            it1, rng, resamples)
        result.update({"english_margin_third": index, "known": len(part),
                       "english_margin_range": [en_before[third[0]]["margin"], en_before[third[-1]]["margin"]]})
        dose.append(result)
    groups = {"en_right_it_wrong (K)": known, "en_wrong_it_wrong (U)": unknown,
              "en_right_it_right": {k for k in keys if en0[k] and it0[k]},
              "en_wrong_it_right": {k for k in keys if not en0[k] and it0[k]}}
    transitions = {name: {f"{'right' if a else 'wrong'}->{'right' if b else 'wrong'}":
                          sum(1 for k in members if it0[k] == a and it1[k] == b)
                          for a in (True, False) for b in (True, False)}
                   for name, members in groups.items()}
    score = lambda d: sum(d.values()) / len(d)
    en_score, before, after = score(en0), score(it0), score(it1)
    report = {"metric": metric, "items": len(keys), "known": len(known), "unknown": len(unknown),
              **main, "dose_response": dose, "transitions": transitions,
              "recovery_known_unadjusted": sum(it1[k] for k in known) / len(known),
              "recovery_unknown_unadjusted": sum(it1[k] for k in unknown) / len(unknown),
              "english_before": en_score, "italian_before": before, "italian_after": after,
              "gap_closure": (after - before) / (en_score - before) if en_score != before else None}
    if en_after is not None:
        recovered = [k for k in known if it1[k]]
        report["recovered_known"] = len(recovered)
        report["recovered_known_still_right_in_english"] = (
            sum(bool(en_after[k]["correct"]) for k in recovered) / len(recovered) if recovered else None)
        not_recovered = [k for k in known if not it1[k]]
        # Baselines for the share above: all K items, and the K items not recovered in Italian.
        report["known_still_right_in_english"] = sum(bool(en_after[k]["correct"]) for k in known) / len(known)
        report["not_recovered_known_still_right_in_english"] = (
            sum(bool(en_after[k]["correct"]) for k in not_recovered) / len(not_recovered) if not_recovered else None)
    report["gold_differs_between_languages"] = sum(en_before[k]["gold"] != it_before[k]["gold"] for k in keys)
    return report


def verdict(tasks: dict) -> str:
    """Choices 4 and 5 of the module docstring."""
    hs, arc = tasks[DECIDING], tasks[SUPPORTING]
    if hs["ci95"][1] < 0:
        return "refuted, reversed"
    if hs["delta"] >= THRESHOLD and hs["ci95"][0] > 0 and not arc["ci95"][1] < 0:
        return "confirmed"
    if -THRESHOLD <= hs["ci90"][0] and hs["ci90"][1] <= THRESHOLD:
        return "refuted"
    return "inconclusive"


def disagreement(first: dict, second: dict, keys: list[str], metric: str) -> float:
    return sum(choice(first[k], metric) != choice(second[k], metric) for k in keys) / len(keys)


def analyze(before: Path, after: Path, noise: list[Path] | None = None,
            resamples: int = RESAMPLES, seed: int = SEED) -> dict:
    report = {"before": str(before), "after": str(after), "resamples": resamples, "seed": seed,
              "interval_note": "bootstrap over items within fixed strata and groups: evaluation noise only, "
                               "not training noise or uncertainty in the R0 groups", "tasks": {}}
    for directory in [before, after] + list(noise or []):
        check_full_run(directory)
    for name, (english, italian, metric) in PAIRS.items():
        en0, it0 = load(before, english), load(before, italian)
        report["tasks"][name] = analyze_task(en0, it0, load(after, italian), load(after, english), metric,
                                             resamples, seed)
        if noise:
            pilots = [load(d, italian) for d in noise]
            check_same_items({"Italian BEFORE": it0, "pilot A Italian": pilots[0], "pilot B Italian": pilots[1]},
                             [("Italian BEFORE", "pilot A Italian"), ("Italian BEFORE", "pilot B Italian")])
            keys = sorted(it0)
            pool = [k for k in keys if not it0[k]["correct"]]
            report["tasks"][name]["noise"] = {
                "pilots": [str(d) for d in noise],
                "italian_choice_disagreement_all_items": disagreement(*pilots, keys, metric),
                "italian_choice_disagreement_k_and_u": disagreement(*pilots, pool, metric),
                "delta_of_each_pilot": [analyze_task(en0, it0, p, None, metric, resamples, seed)["delta"]
                                        for p in pilots]}
            deltas = report["tasks"][name]["noise"]["delta_of_each_pilot"]
            report["tasks"][name]["noise"]["delta_difference"] = abs(deltas[0] - deltas[1])
    report["verdict"] = verdict(report["tasks"])
    return report


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("before", type=Path, help="evaluate_items.py directory of R0")
    p.add_argument("after", type=Path, help="evaluate_items.py directory of the adapted model")
    p.add_argument("--noise", type=Path, nargs=2, metavar=("PILOT_A", "PILOT_B"),
                   help="the two noise pilots (pilot_f and noise) for the noise references")
    p.add_argument("--resamples", type=int, default=RESAMPLES)
    p.add_argument("--seed", type=int, default=SEED)
    p.add_argument("--out", type=Path)
    args = p.parse_args()
    report = analyze(args.before, args.after, args.noise, args.resamples, args.seed)
    text = json.dumps(report, indent=2)
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(text + "\n")
    for name, t in report["tasks"].items():
        print(f"{name:10s} items {t['items']:6,d}  K {t['known']:5,d}  U {t['unknown']:5,d}  "
              f"delta {100 * t['delta']:+6.2f} pts  95% [{100 * t['ci95'][0]:+.2f}, {100 * t['ci95'][1]:+.2f}]  "
              f"90% [{100 * t['ci90'][0]:+.2f}, {100 * t['ci90'][1]:+.2f}]")
    print(f"verdict (HellaSwag decides): {report['verdict']}")


if __name__ == "__main__":
    main()
