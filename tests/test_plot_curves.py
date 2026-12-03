"""Checks for scripts/plot_curves.py on synthetic training logs (CPU, no model)."""
import csv
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "scripts" / "plot_curves.py"


def write_run(directory: Path, replay: float, ita: bool = True) -> None:
    directory.mkdir(parents=True)
    per_step, steps = 100, 10
    total = per_step * steps
    ita_share = 0.0 if not ita else 1.0 - replay
    schedule = {"tokens_per_step": per_step, "warmup_steps": 1, "stage1_steps": 8,
                "total_scheduled_tokens": total, "ita_tokens": int(total * ita_share)}
    events = [{"event": "start", "step": 0, "schedule": schedule}]
    for step in (0, 5, 5, 10):  # step 5 twice (the first is 0.01 higher): a resumed run repeats a step, the last event wins
        events.append({"event": "validation", "step": step, "tokens": step * per_step,
                       "ita_tokens": int(step * per_step * ita_share), "eng_tokens": int(step * per_step * (1 - ita_share)),
                       "dev_ita_loss": 4.0 - 0.1 * step + (0.01 if len(events) == 2 else 0), "val_eng_loss": 2.8 + 0.1 * step})
    (directory / "metrics.jsonl").write_text("\n".join(json.dumps(e) for e in events))


class PlotCurvesTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        write_run(self.root / "r1", 0.0)
        write_run(self.root / "r2", 0.1)
        write_run(self.root / "rewarm", 1.0, ita=False)

    def run_script(self, *args):
        return subprocess.run([sys.executable, str(SCRIPT), *args], capture_output=True, text=True)

    def read_csv(self, out: Path):
        with out.with_suffix(".csv").open() as f:
            return list(csv.DictReader(f))

    def test_total_tokens_axis_dedupes_repeated_steps(self):
        out = self.root / "plots" / "curves"
        result = self.run_script(str(self.root / "r1"), str(self.root / "r2"), str(self.root / "rewarm"),
                                 "--out", str(out))
        self.assertEqual(result.returncode, 0, result.stderr)
        rows = self.read_csv(out)
        self.assertEqual(len(rows), 9)  # 3 runs x steps 0, 5, 10
        step5 = [r for r in rows if r["run"] == "r1" and r["step"] == "5"]
        self.assertEqual(len(step5), 1)
        self.assertAlmostEqual(float(step5[0]["dev_ita_loss"]), 3.5)  # the later (resumed) event
        self.assertTrue(out.with_suffix(".png").stat().st_size > 0)

    def test_italian_tokens_axis(self):
        out = self.root / "curves_ita"
        result = self.run_script(str(self.root / "r1"), str(self.root / "r2"), "--x", "ita_tokens", "--out", str(out))
        self.assertEqual(result.returncode, 0, result.stderr)
        rows = {(r["run"], r["step"]): r for r in self.read_csv(out)}
        self.assertEqual(rows[("r2", "10")]["ita_tokens"], "900")
        self.assertEqual(rows[("r1", "10")]["ita_tokens"], "1000")

    def test_italian_axis_refuses_a_run_without_italian(self):
        result = self.run_script(str(self.root / "r1"), str(self.root / "rewarm"), "--x", "ita_tokens",
                                 "--out", str(self.root / "bad"))
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("no Italian tokens", result.stderr)


if __name__ == "__main__":
    unittest.main()
