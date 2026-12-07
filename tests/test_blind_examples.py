"""Checks for scripts/blind_examples.py on a synthetic blind-grading run (no model)."""
import csv
from pathlib import Path
import sys
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "tests"))
import blind_examples as be  # noqa: E402
import blind_prompts as bp  # noqa: E402
import test_blind_prompts as tbp  # noqa: E402
from test_blind_prompts import read, write  # noqa: E402


class ExampleTests(unittest.TestCase):
    # reuse the synthetic setup of test_blind_prompts without re-running its tests
    setUp, write_outputs, make, key = tbp.BlindTests.setUp, tbp.BlindTests.write_outputs, tbp.BlindTests.make, tbp.BlindTests.key

    def agreed(self) -> Path:
        self.make()
        sheet = read(self.root / "blind" / "sheet_grader1.csv")
        for r in sheet:
            r.update(language="yes", grammar="yes", coherence="3", loop="no")
        path = self.root / "agreed.csv"
        bp.write_sheet(path, [{**r, **{f"{g}_grader{i}": r[g] for g in bp.GRADES for i in (1, 2)}} for r in sheet],
                       [k for k in bp.SHEET if k not in bp.GRADES and k != "note"]
                       + [f"{g}_grader{i}" for g in bp.GRADES for i in (1, 2)] + list(bp.GRADES) + ["note"])
        return path

    def test_greedy_outputs_of_every_model_with_the_right_text(self):
        examples = be.draw(self.agreed(), self.key(), 1, 1)
        self.assertEqual([e["prompt_id"] for e in examples], ["it01", "en01"])
        for e in examples:
            self.assertEqual([o["model"] for o in e["outputs"]], ["R0", "R1"])
            for o in e["outputs"]:  # each text belongs to the model the key names
                self.assertEqual(o["continuation"], f" {o['model']} says {e['prompt_id']} greedy 0")
                self.assertEqual(o["coherence"], "3")
        self.assertIn("| R1 | R1 says it01 greedy 0 |", be.to_markdown(examples, "cmd"))

    def test_blank_grade_is_refused(self):
        path = self.agreed()
        rows = read(path)
        rows[0]["coherence"] = ""
        write(path, rows)
        with self.assertRaises(ValueError):
            be.draw(path, self.key(), 1, 1)


if __name__ == "__main__":
    unittest.main()
