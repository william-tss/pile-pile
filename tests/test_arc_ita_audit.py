"""Checks for scripts/arc_ita_audit.py on synthetic items (no dataset download)."""
import csv
from pathlib import Path
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import arc_ita_audit as audit  # noqa: E402


def items(language: str, n: int = 120) -> list[dict]:
    return [{"id": f"Q{i:03d}", "question": f"{language} question {i}", "answerKey": "B",
             "choices": {"label": ["A", "B", "C"], "text": [f"{language} a{i}", f"{language} b{i}", f"{language} c{i}"]}}
            for i in range(n)]


class AuditTests(unittest.TestCase):
    def test_sample_is_reproducible_and_paired(self):
        a = audit.make_rows(items("en"), items("it"))
        b = audit.make_rows(list(reversed(items("en"))), items("it"))  # input order does not matter
        self.assertEqual([r["id"] for r in a], [r["id"] for r in b])
        self.assertEqual(len({r["id"] for r in a}), audit.N)
        row = a[0]
        self.assertEqual(row["gold_en"], f"B) en b{int(row['id'][1:])}")
        self.assertEqual(row["gold_it"], f"B) it b{int(row['id'][1:])}")
        self.assertNotEqual([r["id"] for r in a], [r["id"] for r in audit.make_rows(items("en"), items("it"), seed=7)])

    def test_mismatched_splits_are_refused(self):
        it = items("it")
        it[5]["answerKey"] = "C"
        with self.assertRaises(ValueError):
            audit.make_rows(items("en"), it)
        with self.assertRaises(ValueError):
            audit.make_rows(items("en"), items("it")[:-1])

    def test_summarize_counts_and_refuses_bad_sheets(self):
        rows = audit.make_rows(items("en"), items("it"))
        expected = [r["id"] for r in rows]
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "sheet.csv"
            audit.write_sheet(rows, path)
            with self.assertRaises(ValueError):  # empty sheet
                audit.summarize(path, expected)
            for i, r in enumerate(rows):
                r["tag"] = "answerable" if i < 40 else ("Translation_Error" if i < 45 else "ambiguous")
                r["cognate"] = "yes" if i % 5 == 0 else "no"
            audit.write_sheet(rows, path)
            result = audit.summarize(path, expected)
            self.assertEqual(result["counts"], {"answerable": 40, "translation_error": 5, "ambiguous": 5})
            self.assertEqual(result["cognate_yes"], 10)
            self.assertEqual(len(result["not_answerable_ids"]), 10)
            with self.assertRaises(ValueError):  # reordered rows
                audit.summarize(path, list(reversed(expected)))
            rows[3]["tag"] = "fine"
            audit.write_sheet(rows, path)
            with self.assertRaises(ValueError):
                audit.summarize(path, expected)

    def test_sheet_round_trips_utf8(self):
        rows = audit.make_rows(items("en"), items("it"))
        rows[0]["question_it"] = "Perché l'anidride carbonica è più disponibile?"
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "sheet.csv"
            audit.write_sheet(rows, path)
            with path.open(newline="", encoding="utf-8") as f:
                self.assertEqual(next(csv.DictReader(f))["question_it"], rows[0]["question_it"])


if __name__ == "__main__":
    unittest.main()
