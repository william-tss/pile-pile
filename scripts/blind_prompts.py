"""Blind grading of the frozen prompts (notes/grading_rubric.md, "Procedure (blind)").

Three steps, each a subcommand:

  make   Pool the outputs of scripts/fixed_prompts.py for several models, give every output a random
         item code, shuffle the outputs of each prompt across models, and write one blank sheet per
         grader (the same rows, without model names) plus a separate key (item -> model), written to
         --key-out, which must be outside the folder given to the graders. The shuffling seed is
         random unless --seed is given and is stored only in the key, so the sheets cannot be
         re-derived from the outputs. The key's SHA256 is printed so it can be recorded before
         grading; graders must not open the key.
  merge  Read the two graders' sheets, check every value against the rubric, and write an agreed
         sheet: rows where both graders agree are filled in; the others are left blank, with both
         original values kept, to be settled by discussion.
  score  Read the agreed sheet (every row filled) and the key, and report per model and language
         the number of outputs and the counts and shares of language = yes, grammar = yes, loop = yes,
         and the mean coherence, plus the agreement between graders before discussion.

Safety checks: every output file must come from the frozen prompt file (same SHA256 and settings)
on CPU fp32, with exactly one output per prompt, variant and seed; models must differ; merge and
score refuse sheets whose rows, texts or item codes differ from the key, and values outside the
rubric. The rubric's rule "if language is no, grammar is no" is enforced; in the agreed sheet, a
value on which both graders agreed cannot differ from theirs. Sheets edited in a spreadsheet are
accepted with a byte-order mark, CRLF line ends, extra spaces, upper case ("Yes"), numbers written
as "2.0", reordered rows and trailing empty rows; the language and the model always come from the key.

Example:
  .venv/bin/python scripts/blind_prompts.py make --models R0=runs/eval/r0 R1=runs/eval/r1 \\
      R2=runs/eval/r2 T=runs/eval/t --out runs/blind/sheets --key-out runs/blind_key/key.json
  .venv/bin/python scripts/blind_prompts.py merge runs/blind/sheets/sheet_grader1.csv \\
      runs/blind/sheets/sheet_grader2.csv --key runs/blind_key/key.json --out runs/blind/agreed.csv
  .venv/bin/python scripts/blind_prompts.py score runs/blind/agreed.csv --key runs/blind_key/key.json \\
      --out runs/blind/scores.json
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import random
import secrets
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PROMPTS = ROOT / "notes" / "fixed_prompts.json"
GRADES = ("language", "grammar", "coherence", "loop")
ALLOWED = {"language": {"yes", "no"}, "grammar": {"yes", "no"}, "coherence": {"1", "2", "3"}, "loop": {"yes", "no"}}
SHEET = ["item", "prompt_id", "lang", "prompt", "variant", "seed", "continuation", *GRADES, "note"]


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


# ---------- make ----------

def load_outputs(directory: Path, prompts: dict, prompts_sha: str) -> tuple[dict, list[dict]]:
    report = json.loads((directory / "fixed_prompts.json").read_text())
    meta = report["meta"]
    if meta["prompts_sha256"] != prompts_sha:
        raise ValueError(f"{directory}: outputs come from another prompt file")
    if meta["settings"] != prompts["settings"] or meta["device"] != "cpu" or meta["dtype"] != "fp32":
        raise ValueError(f"{directory}: outputs were not produced with the frozen settings on CPU fp32")
    expected = {(p["id"], v["name"], s) for p in prompts["prompts"] for v in prompts["settings"]["variants"]
                for s in v["seeds"]}
    got = [(r["id"], r["variant"], r["seed"]) for r in report["results"]]
    if len(got) != len(set(got)) or set(got) != expected:
        raise ValueError(f"{directory}: expected exactly one output per prompt, variant and seed")
    return meta, report["results"]


def text_hash(text: str) -> str:
    """Hash of a continuation as a spreadsheet keeps it (CRLF -> LF, outer spaces removed)."""
    return hashlib.sha256(text.replace("\r\n", "\n").strip().encode()).hexdigest()


def make(models: dict[str, Path], seed: int, out: Path, key_out: Path, prompts_path: Path = PROMPTS) -> str:
    if key_out.resolve().parent == out.resolve() or out.resolve() in key_out.resolve().parents:
        raise ValueError("the key must be written outside the folder given to the graders")
    prompts = json.loads(prompts_path.read_text())
    prompts_sha = sha256_file(prompts_path)
    texts = {p["id"]: p for p in prompts["prompts"]}
    loaded = {name: load_outputs(d, prompts, prompts_sha) for name, d in models.items()}
    shas = [meta["checkpoint_sha256"] for meta, _ in loaded.values()]
    if len(set(shas)) != len(shas):
        raise ValueError("two models have the same checkpoint")
    rng = random.Random(seed)
    rows, key = [], {}
    codes = rng.sample(range(1000, 10000), sum(len(r) for _, r in loaded.values()))
    for prompt in prompts["prompts"]:
        group = [(name, r) for name, (_, results) in loaded.items() for r in results if r["id"] == prompt["id"]]
        rng.shuffle(group)
        for name, r in group:
            code = f"B{codes.pop()}"
            rows.append({"item": code, "prompt_id": r["id"], "lang": r["lang"], "prompt": texts[r["id"]]["text"],
                         "variant": r["variant"], "seed": r["seed"], "continuation": r["continuation"],
                         **{g: "" for g in GRADES}, "note": ""})
            key[code] = {"model": name, "prompt_id": r["id"], "lang": r["lang"], "variant": r["variant"],
                         "seed": r["seed"], "continuation_sha256": text_hash(r["continuation"])}
    out.mkdir(parents=True, exist_ok=True)
    for grader in (1, 2):
        write_sheet(out / f"sheet_grader{grader}.csv", rows)
    key_doc = {"seed": seed, "prompts_sha256": prompts_sha,
               "models": {name: {"directory": str(d), "checkpoint_sha256": loaded[name][0]["checkpoint_sha256"]}
                          for name, d in models.items()},
               "items": key}
    key_out.parent.mkdir(parents=True, exist_ok=True)
    key_out.write_text(json.dumps(key_doc, indent=2) + "\n")
    return sha256_file(key_out)


def write_sheet(path: Path, rows: list[dict], fields: list[str] = SHEET) -> None:
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


# ---------- merge / score ----------

def same_number(a: str, b) -> bool:
    try:
        return float(str(a).strip()) == float(b)
    except ValueError:
        return False


def read_sheet(path: Path, key: dict) -> dict[str, dict]:
    with path.open(newline="", encoding="utf-8-sig") as f:
        rows = [r for r in csv.DictReader(f) if any((v or "").strip() for v in r.values())]
    by_item = {}
    for row in rows:
        row["item"] = row["item"].strip()
        if row["item"] in by_item:
            raise ValueError(f"{path}: item {row['item']} appears twice")
        by_item[row["item"]] = row
    if set(by_item) != set(key["items"]):
        raise ValueError(f"{path}: the items differ from the key")
    for code, row in by_item.items():
        entry = key["items"][code]
        if (row["prompt_id"].strip() != entry["prompt_id"] or row["variant"].strip() != entry["variant"]
                or row["lang"].strip() != entry["lang"] or not same_number(row["seed"], entry["seed"])
                or text_hash(row["continuation"]) != entry["continuation_sha256"]):
            raise ValueError(f"{path}: item {code} does not match the key (prompt, language, variant, seed or text changed)")
    return by_item


def clean(value: str) -> str:
    value = (value or "").strip().lower()
    try:
        number = float(value)
    except ValueError:
        return value
    return str(int(number)) if number.is_integer() else value


def check_grades(path: Path, code: str, row: dict, allow_blank: bool) -> None:
    values = {g: clean(row[g]) for g in GRADES}
    if allow_blank and all(v == "" for v in values.values()):
        return
    for g, v in values.items():
        if v not in ALLOWED[g]:
            raise ValueError(f"{path}: item {code} has {g} = {row[g]!r}; allowed: {sorted(ALLOWED[g])}")
    if values["language"] == "no" and values["grammar"] != "no":
        raise ValueError(f"{path}: item {code} has language = no but grammar = {values['grammar']} (rubric: no)")


def merge(first: Path, second: Path, key_path: Path, out: Path) -> dict:
    if first.resolve() == second.resolve() or first.read_bytes() == second.read_bytes():
        raise ValueError("the two grader sheets are the same file or identical; each grader needs their own sheet")
    key = json.loads(key_path.read_text())
    sheets = [read_sheet(first, key), read_sheet(second, key)]
    rows, agreed = [], {g: 0 for g in GRADES}
    for code in sheets[0]:
        a, b = sheets[0][code], sheets[1][code]
        for path, row in ((first, a), (second, b)):
            check_grades(path, code, row, allow_blank=False)
        row = {k: a[k] for k in SHEET if k not in GRADES and k != "note"}
        for g in GRADES:
            va, vb = clean(a[g]), clean(b[g])
            row[f"{g}_grader1"], row[f"{g}_grader2"] = va, vb
            row[g] = va if va == vb else ""
            agreed[g] += va == vb
        row["note"] = " | ".join(n for n in (a["note"].strip(), b["note"].strip()) if n)
        rows.append(row)
    fields = [k for k in SHEET if k not in GRADES and k != "note"] + \
        [f"{g}_grader{i}" for g in GRADES for i in (1, 2)] + list(GRADES) + ["note"]
    write_sheet(out, rows, fields)
    total = len(rows)
    return {"items": total, "agreement": {g: agreed[g] / total for g in GRADES},
            "to_discuss": sum(1 for r in rows if any(r[g] == "" for g in GRADES))}


def score(agreed_path: Path, key_path: Path) -> dict:
    key = json.loads(key_path.read_text())
    rows = read_sheet(agreed_path, key)
    groups: dict[tuple[str, str], list[dict]] = {}
    agreement = {g: 0 for g in GRADES}
    for code, row in rows.items():
        check_grades(agreed_path, code, row, allow_blank=False)
        for g in GRADES:
            g1, g2 = clean(row[f"{g}_grader1"]), clean(row[f"{g}_grader2"])
            agreement[g] += g1 == g2
            if g1 == g2 and clean(row[g]) != g1:
                raise ValueError(f"{agreed_path}: item {code} has agreed {g} = {row[g]!r} but both graders gave {g1!r}")
        entry = key["items"][code]
        groups.setdefault((entry["model"], entry["lang"]), []).append(row)
    result = {}
    for (model, lang), items in sorted(groups.items()):
        n = len(items)
        yes = {g: sum(clean(r[g]) == "yes" for r in items) for g in ("language", "grammar", "loop")}
        result.setdefault(model, {})[lang] = {
            "outputs": n, **{f"{g}_yes": yes[g] for g in yes}, **{f"{g}_yes_share": yes[g] / n for g in yes},
            "coherence_mean": sum(int(clean(r["coherence"])) for r in items) / n,
            "coherence_counts": {c: sum(clean(r["coherence"]) == c for r in items) for c in ("1", "2", "3")}}
    return {"models": key["models"], "scores": result,
            "agreement_before_discussion": {g: agreement[g] / len(rows) for g in GRADES},
            "note": "qualitative check; few outputs per cell, so small differences are not meaningful"}


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="command", required=True)
    m = sub.add_parser("make")
    m.add_argument("--models", nargs="+", required=True, metavar="NAME=DIR")
    m.add_argument("--seed", type=int, help="shuffling seed; random by default (stored only in the key)")
    m.add_argument("--out", type=Path, required=True, help="folder for the two grader sheets")
    m.add_argument("--key-out", type=Path, required=True, help="key file, outside --out")
    g = sub.add_parser("merge")
    g.add_argument("first", type=Path)
    g.add_argument("second", type=Path)
    g.add_argument("--key", type=Path, required=True)
    g.add_argument("--out", type=Path, required=True)
    s = sub.add_parser("score")
    s.add_argument("agreed", type=Path)
    s.add_argument("--key", type=Path, required=True)
    s.add_argument("--out", type=Path)
    args = p.parse_args(argv)
    if args.command == "make":
        models = {}
        for spec in args.models:
            name, _, directory = spec.partition("=")
            if not name or not directory or name in models:
                p.error(f"bad or repeated model spec {spec!r}; use NAME=DIR")
            models[name] = Path(directory)
        if args.key_out.exists():
            p.error(f"{args.key_out} already exists; never regenerate a key once grading started")
        seed = args.seed if args.seed is not None else secrets.randbelow(2 ** 32)
        digest = make(models, seed, args.out, args.key_out, PROMPTS)
        print(f"Wrote {args.out}/sheet_grader1.csv, sheet_grader2.csv and {args.key_out} (SHA256 {digest}).")
        print("Record the key's SHA256 now; graders must not open key.json.")
    elif args.command == "merge":
        summary = merge(args.first, args.second, args.key, args.out)
        print(json.dumps(summary, indent=2))
    else:
        result = score(args.agreed, args.key)
        text = json.dumps(result, indent=2)
        if args.out:
            args.out.write_text(text + "\n")
        print(text)


if __name__ == "__main__":
    main()
