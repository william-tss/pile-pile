"""Checks for scripts/blind_prompts.py on synthetic prompt outputs (no model)."""
import csv
import json
from pathlib import Path
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import blind_prompts as bp  # noqa: E402

SETTINGS = {"max_new_tokens": 5, "device": "cpu", "dtype": "fp32",
            "variants": [{"name": "greedy", "temperature": 0, "top_k": 0, "top_p": 1.0, "seeds": [0]},
                         {"name": "sampled", "temperature": 0.7, "top_k": 0, "top_p": 0.9, "seeds": [1, 2]}]}
PROMPTS = [{"id": "it01", "lang": "it", "text": "La capitale"}, {"id": "en01", "lang": "en", "text": "The capital"}]
VARIANTS = [("greedy", 0), ("sampled", 1), ("sampled", 2)]


def read(path: Path) -> list[dict]:
    with path.open(newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def write(path: Path, rows: list[dict]) -> None:
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


class BlindTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.prompts = self.root / "fixed_prompts.json"
        self.prompts.write_text(json.dumps({"settings": SETTINGS, "prompts": PROMPTS}))
        self.models = {}
        for name in ("R0", "R1"):
            self.write_outputs(name)

    def write_outputs(self, name, results=None, **meta_override):
        d = self.root / name
        d.mkdir(exist_ok=True)
        meta = {"prompts_sha256": bp.sha256_file(self.prompts), "settings": SETTINGS, "device": "cpu",
                "dtype": "fp32", "checkpoint_sha256": name * 32} | meta_override
        if results is None:
            results = [{"id": p["id"], "lang": p["lang"], "variant": v, "seed": s,
                        "continuation": f" {name} says {p['id']} {v} {s}"} for p in PROMPTS for v, s in VARIANTS]
        (d / "fixed_prompts.json").write_text(json.dumps({"meta": meta, "results": results}))
        self.models[name] = d

    def make(self, seed=7, out="blind"):
        return bp.make(self.models, seed, self.root / out, self.key(out), self.prompts)

    def key(self, out="blind"):
        return self.root / "keys" / f"{out}.json"

    def grade(self, sheet: Path, rule) -> None:
        rows = read(sheet)
        for row in rows:
            row.update(rule(row))
        write(sheet, rows)

    def test_sheets_are_blind_shuffled_and_reproducible(self):
        digest = self.make()
        out = self.root / "blind"
        sheet = read(out / "sheet_grader1.csv")
        self.assertEqual(len(sheet), 2 * len(PROMPTS) * len(VARIANTS))
        self.assertEqual(read(out / "sheet_grader2.csv"), sheet)
        self.assertNotIn("model", sheet[0])
        self.assertNotIn("R0" * 32, (out / "sheet_grader1.csv").read_text())
        self.assertFalse((out / "key.json").exists())  # the key is not in the graders folder
        key = json.loads(self.key().read_text())
        self.assertEqual({k["model"] for k in key["items"].values()}, {"R0", "R1"})
        # rows grouped by prompt, models mixed within a prompt
        self.assertEqual([r["prompt_id"] for r in sheet[:6]], ["it01"] * 6)
        self.assertEqual(digest, self.make(out="blind_again"))
        # models are mixed within each prompt: over several seeds, the order is not always R0 then R1
        orders = set()
        for seed in range(5):
            self.make(seed=seed, out=f"order_{seed}")
            k = json.loads(self.key(f"order_{seed}").read_text())["items"]
            first = read(self.root / f"order_{seed}" / "sheet_grader1.csv")[:6]
            orders.add(tuple(k[r["item"]]["model"] for r in first))
        self.assertGreater(len(orders), 1)  # without shuffling every seed gives R0, R0, R0, R1, R1, R1
        self.assertNotEqual(read(self.root / "blind_other" / "sheet_grader1.csv") if self.make(seed=8, out="blind_other") else None,
                            sheet)

    def test_refuses_wrong_outputs(self):
        cases = [
            ({"prompts_sha256": "0" * 64}, None, "another prompt file"),
            ({"device": "mps"}, None, "frozen settings"),
            ({}, [], "exactly one output"),
            ({"checkpoint_sha256": "R0" * 32}, None, "same checkpoint"),
        ]
        for meta, results, message in cases:
            with self.subTest(message=message):
                self.write_outputs("R1", results, **meta)
                with self.assertRaisesRegex(ValueError, message):
                    self.make(out=f"bad_{len(message)}")
        self.write_outputs("R1")

    def test_merge_and_score(self):
        self.make()
        out = self.root / "blind"
        key = json.loads(self.key().read_text())
        model = lambda row: key["items"][row["item"]]["model"]  # noqa: E731
        # Grader 1: R1 writes the target language, R0 does not. Grader 2 agrees except on R0's coherence.
        good = {"language": "yes", "grammar": "yes", "coherence": "3", "loop": "no"}
        bad = {"language": "no", "grammar": "no", "coherence": "1", "loop": "yes"}
        self.grade(out / "sheet_grader1.csv", lambda r: good if model(r) == "R1" else bad)
        self.grade(out / "sheet_grader2.csv", lambda r: good if model(r) == "R1" else bad | {"coherence": "2"})
        summary = bp.merge(out / "sheet_grader1.csv", out / "sheet_grader2.csv", self.key(), out / "agreed.csv")
        self.assertEqual(summary["to_discuss"], 6)
        self.assertAlmostEqual(summary["agreement"]["coherence"], 0.5)
        agreed = read(out / "agreed.csv")
        with self.assertRaisesRegex(ValueError, "coherence"):
            bp.score(out / "agreed.csv", self.key())  # blanks not settled yet
        for row in agreed:
            if row["coherence"] == "":
                row["coherence"] = "1"  # settled by discussion
        write(out / "agreed.csv", agreed)
        result = bp.score(out / "agreed.csv", self.key())
        r1_it, r0_it = result["scores"]["R1"]["it"], result["scores"]["R0"]["it"]
        self.assertEqual((r1_it["outputs"], r1_it["language_yes"], r1_it["coherence_mean"]), (3, 3, 3.0))
        self.assertEqual((r0_it["language_yes"], r0_it["loop_yes"], r0_it["coherence_counts"]["1"]), (0, 3, 3))
        self.assertAlmostEqual(result["agreement_before_discussion"]["coherence"], 0.5)

    def test_merge_refuses_tampered_or_invalid_sheets(self):
        self.make()
        out = self.root / "blind"
        fill = {"language": "yes", "grammar": "yes", "coherence": "2", "loop": "no"}
        for sheet in ("sheet_grader1.csv", "sheet_grader2.csv"):
            self.grade(out / sheet, lambda r: fill)
        original = read(out / "sheet_grader2.csv")
        cases = [
            (lambda rows: rows[0].update(continuation=rows[0]["continuation"] + "!"), "does not match the key"),
            (lambda rows: rows.pop(), "items differ"),
            (lambda rows: rows.append(dict(rows[0])), "appears twice"),
            (lambda rows: rows[0].update(coherence="4"), "allowed"),
            (lambda rows: rows[0].update(language="no", grammar="yes"), "grammar"),
        ]
        for change, message in cases:
            with self.subTest(message=message):
                rows = [dict(r) for r in original]
                change(rows)
                write(out / "sheet_grader2.csv", rows)
                with self.assertRaisesRegex(ValueError, message):
                    bp.merge(out / "sheet_grader1.csv", out / "sheet_grader2.csv", self.key(), out / "a.csv")

    def test_cli_refuses_to_overwrite_a_key(self):
        args = ["make", "--models", f"R0={self.models['R0']}", f"R1={self.models['R1']}",
                "--out", str(self.root / "cli"), "--key-out", str(self.root / "cli_key" / "key.json")]
        bp.PROMPTS = self.prompts
        self.addCleanup(setattr, bp, "PROMPTS", ROOT / "notes" / "fixed_prompts.json")
        bp.main(args)
        key = json.loads((self.root / "cli_key" / "key.json").read_text())
        self.assertIsInstance(key["seed"], int)  # random seed, kept only in the key
        with self.assertRaises(SystemExit):
            bp.main(args)
        with self.assertRaisesRegex(ValueError, "outside"):
            bp.make(self.models, 1, self.root / "inside", self.root / "inside" / "key.json", self.prompts)


class SpreadsheetTests(BlindTests):
    """Sheets saved by Excel or Google Sheets, and tampering that must not mis-attribute grades."""

    def graded(self):
        self.make()
        out = self.root / "blind"
        fill = {"language": "Yes ", "grammar": "YES", "coherence": "2.0", "loop": "no"}
        self.grade(out / "sheet_grader1.csv", lambda r: fill)
        self.grade(out / "sheet_grader2.csv", lambda r: fill | {"note": "checked"})
        return out

    def test_spreadsheet_formatting_is_accepted(self):
        out = self.graded()
        rows = read(out / "sheet_grader2.csv")
        rows.reverse()  # reordered rows
        for r in rows:
            r["seed"] = f"{int(r['seed'])}.0"
            r["continuation"] = r["continuation"].strip().replace("\n", "\r\n")
        write(out / "sheet_grader2.csv", rows)
        text = (out / "sheet_grader2.csv").read_text(encoding="utf-8")
        (out / "sheet_grader2.csv").write_text("\ufeff" + text.replace("\n", "\r\n") + ",,,,,,,,,,,\r\n",
                                                encoding="utf-8")
        summary = bp.merge(out / "sheet_grader1.csv", out / "sheet_grader2.csv", self.key(), out / "agreed.csv")
        self.assertEqual(summary["to_discuss"], 0)
        result = bp.score(out / "agreed.csv", self.key())
        self.assertEqual(result["scores"]["R1"]["it"]["language_yes"], 3)
        self.assertEqual(result["scores"]["R1"]["it"]["coherence_mean"], 2.0)

    def test_language_comes_from_the_key(self):
        out = self.graded()
        rows = read(out / "sheet_grader2.csv")
        for r in rows:
            r["lang"] = "it"
        write(out / "sheet_grader2.csv", rows)
        with self.assertRaisesRegex(ValueError, "does not match the key"):
            bp.merge(out / "sheet_grader1.csv", out / "sheet_grader2.csv", self.key(), out / "agreed.csv")

    def test_merge_refuses_the_same_sheet_twice(self):
        out = self.graded()
        with self.assertRaisesRegex(ValueError, "same file or identical"):
            bp.merge(out / "sheet_grader1.csv", out / "sheet_grader1.csv", self.key(), out / "agreed.csv")

    def test_score_refuses_a_changed_agreed_value(self):
        out = self.graded()
        bp.merge(out / "sheet_grader1.csv", out / "sheet_grader2.csv", self.key(), out / "agreed.csv")
        rows = read(out / "agreed.csv")
        rows[0]["coherence"] = "3"  # both graders said 2
        write(out / "agreed.csv", rows)
        with self.assertRaisesRegex(ValueError, "both graders gave"):
            bp.score(out / "agreed.csv", self.key())


if __name__ == "__main__":
    unittest.main()
