"""Checks for scripts/representative_errors.py on synthetic per-item files (no dataset download)."""
import json
from pathlib import Path
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import representative_errors as re_  # noqa: E402


def row(key, gold, pick, n=2, chars=None):
    lls = [-5.0] * n
    lls[pick] = -1.0
    r = {"key": key, "gold": gold, "lls": lls, "correct": pick == gold}
    if chars:
        r["choice_chars"] = chars
    if n == 2:
        r["pred"] = pick
    return r


def write(directory: Path, picks: dict[str, dict[str, list[int]]], golds: list[int]):
    for model, tasks in picks.items():
        d = directory / model
        d.mkdir(parents=True, exist_ok=True)
        for task, chosen in tasks.items():
            n = 4 if task in ("arc_easy", "arc_easy_ita_mp", "hellaswag", "hellaswag_ita_mp") else 2
            rows = []
            for i, (g, p) in enumerate(zip(golds, chosen)):
                r = row(str(i), g % n, p % n, n, [10] * n if "hellaswag" in task else None)
                if task == "itacola_mp":
                    r["text"] = f"frase {i}"
                rows.append(r)
            (d / f"items_{task}.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))


def fake_texts(task):
    n = 4 if task in ("arc_easy", "arc_easy_ita_mp", "hellaswag", "hellaswag_ita_mp") else 2
    return {str(i): {"prompt": f"q{i}", "choices": ["a" * (j + 1) for j in range(n)]} for i in range(6)}


class RepresentativeErrorsTest(unittest.TestCase):
    def setUp(self):
        golds = [1, 1, 0, 0, 1, 0]
        base = {"r0": [0, 1, 0, 1, 0, 0], "r1": [1, 0, 0, 1, 1, 0], "r2": [1, 1, 0, 1, 0, 0], "t": [0, 0, 0, 1, 0, 0]}
        self.tmp = tempfile.TemporaryDirectory()
        self.dir = Path(self.tmp.name)
        write(self.dir, {m: {t: p for t in re_.TASKS} for m, p in base.items()}, golds)

    def tearDown(self):
        self.tmp.cleanup()

    def test_groups_counts_and_examples(self):
        report = re_.analyze(self.dir, examples=2, text_loader=fake_texts)
        g = report["tasks"]["arc_easy_ita_mp"]["groups"]
        self.assertEqual(g["R0 wrong -> R1 right"]["count"], 2)  # items 0 and 4
        self.assertEqual(g["R0 right -> R1 wrong"]["count"], 1)  # item 1
        self.assertEqual(g["wrong for all four models"]["count"], 1)  # item 3
        self.assertEqual(g["R1 right, T wrong"]["count"], 2)  # items 0 and 4
        en = report["tasks"]["arc_easy"]["groups"]
        self.assertEqual(en["R0 right -> R1 wrong, R2 right"]["count"], 1)
        for ex in g["R0 wrong -> R1 right"]["examples"]:
            self.assertEqual(ex["answers"]["R1"], ex["gold"])
            self.assertNotEqual(ex["answers"]["R0"], ex["gold"])
        self.assertIn("confusion", report["tasks"]["itacola_mp"])
        self.assertIn("shortest_choice_rate", report["tasks"]["xcopa_it"])

    def test_same_seed_same_examples(self):
        a = re_.analyze(self.dir, seed=7, examples=1, text_loader=fake_texts)
        b = re_.analyze(self.dir, seed=7, examples=1, text_loader=fake_texts)
        self.assertEqual(a, b)

    def test_inconsistent_items_are_refused(self):
        path = self.dir / "r1" / "items_arc_easy.jsonl"
        rows = [json.loads(line) for line in path.open()]
        rows[0]["correct"] = not rows[0]["correct"]
        path.write_text("".join(json.dumps(r) + "\n" for r in rows))
        with self.assertRaises(ValueError):
            re_.analyze(self.dir, examples=6, text_loader=fake_texts)
        rows[0]["correct"] = not rows[0]["correct"]
        rows[0]["gold"] = (rows[0]["gold"] + 1) % 4
        path.write_text("".join(json.dumps(r) + "\n" for r in rows))
        with self.assertRaises(ValueError):
            re_.analyze(self.dir, examples=2, text_loader=fake_texts)


if __name__ == "__main__":
    unittest.main()
