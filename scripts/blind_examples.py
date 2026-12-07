"""Draw example generations for the report from the scored blind grading (no hand-picking).

Run only after `scripts/blind_prompts.py score`, when the key may be opened. Prompts are drawn at
random (seed 1234 by default) from the sorted prompt ids of each language; for each drawn prompt the
greedy output of every model is shown, with the agreed grades, in the key's model order. Greedy is
used because it is the one deterministic output per prompt and model; sampled outputs are not shown.

Example:
  .venv/bin/python scripts/blind_examples.py notes/blind_grading/agreed.csv --key notes/blind_grading/key.json \\
      --it 2 --en 1 --out notes/blind_grading/examples.md
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import random
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
from blind_prompts import GRADES, check_grades, clean, read_sheet  # noqa: E402

SEED = 1234


def draw(agreed: Path, key_path: Path, n_it: int, n_en: int, seed: int = SEED) -> list[dict]:
    key = json.loads(key_path.read_text())
    rows = read_sheet(agreed, key)  # checks items, prompts and texts against the key
    models = list(key["models"])
    by_prompt: dict[str, dict[str, dict]] = {}
    for code, row in rows.items():
        check_grades(agreed, code, row, allow_blank=False)
        entry = key["items"][code]
        if entry["variant"] == "greedy":
            if entry["model"] in by_prompt.setdefault(entry["prompt_id"], {}):
                raise ValueError(f"two greedy outputs of {entry['model']} for {entry['prompt_id']}")
            by_prompt[entry["prompt_id"]][entry["model"]] = {"item": code, **row}
    rng = random.Random(seed)
    chosen = []
    for lang, n in (("it", n_it), ("en", n_en)):
        ids = sorted(p for p, outs in by_prompt.items() if next(iter(outs.values()))["lang"].strip() == lang)
        chosen += rng.sample(ids, n)
    examples = []
    for prompt_id in chosen:
        outs = by_prompt[prompt_id]
        if set(outs) != set(models):
            raise ValueError(f"{prompt_id}: greedy outputs missing for {set(models) - set(outs)}")
        first = next(iter(outs.values()))
        examples.append({"prompt_id": prompt_id, "lang": first["lang"].strip(), "prompt": first["prompt"],
                         "outputs": [{"model": m, "item": outs[m]["item"], "continuation": outs[m]["continuation"],
                                      **{g: clean(outs[m][g]) for g in GRADES}} for m in models]})
    return examples


def to_markdown(examples: list[dict], command: str) -> str:
    lines = ["# Example generations (blind grading)", "",
             "Prompts drawn at random, not hand-picked; greedy output of every model, with the agreed grades",
             "(language / grammar / coherence / loop, `notes/grading_rubric.md`). Made with:", "",
             f"```bash\n{command}\n```", ""]
    for ex in examples:
        lines += [f"## {ex['prompt_id']} ({ex['lang']})", "", f"**Prompt:** {ex['prompt'].strip()}", "",
                  "| Model | Continuation | Lang. | Gram. | Coh. | Loop |", "|---|---|---|---|---|---|"]
        for o in ex["outputs"]:
            text = " ".join(o["continuation"].split()).replace("|", "\\|")
            lines.append(f"| {o['model']} | {text} | {o['language']} | {o['grammar']} | {o['coherence']} | {o['loop']} |")
        lines.append("")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("agreed", type=Path)
    p.add_argument("--key", type=Path, required=True)
    p.add_argument("--it", type=int, default=2, help="number of Italian prompts to draw")
    p.add_argument("--en", type=int, default=1, help="number of English prompts to draw")
    p.add_argument("--seed", type=int, default=SEED)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args(argv)
    examples = draw(args.agreed, args.key, args.it, args.en, args.seed)
    command = " ".join([".venv/bin/python scripts/blind_examples.py", str(args.agreed), "--key", str(args.key),
                        "--it", str(args.it), "--en", str(args.en), "--seed", str(args.seed), "--out", str(args.out)])
    args.out.write_text(to_markdown(examples, command))
    print(f"wrote {len(examples)} prompts to {args.out}")


if __name__ == "__main__":
    main()
