"""Checks for the standard-library GPU-session helpers: verify_data.py and summarize_runs.py."""
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]


class VerifyDataTests(unittest.TestCase):
    def run_verify(self, manifest: Path, *extra: str):
        return subprocess.run([sys.executable, str(ROOT / "scripts/verify_data.py"), "--manifest", str(manifest), *extra],
                              capture_output=True, text=True)

    def test_pass_and_fail(self):
        with tempfile.TemporaryDirectory(dir=ROOT / "tests") as directory:
            path = Path(directory) / "sample.bin"
            path.write_bytes(b"frozen bytes")
            name = str(path.relative_to(ROOT))
            manifest = Path(directory) / "manifest.json"
            manifest.write_text(json.dumps({"files": {name: {
                "bytes": path.stat().st_size, "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}}}))
            self.assertEqual(self.run_verify(manifest).returncode, 0)
            self.assertNotEqual(self.run_verify(manifest, "--only", "data/none").returncode, 0)
            path.write_bytes(b"frozen bytez")
            result = self.run_verify(manifest)
            self.assertNotEqual(result.returncode, 0)
            self.assertIn("SHA256", result.stdout)


def write_run(directory: Path, dev: float, eng: float, status: str = "complete"):
    directory.mkdir()
    events = [{"event": "start", "schedule": {"total_steps": 2}},
              {"event": "validation", "step": 0, "dev_ita_loss": 4.2, "val_eng_loss": 2.8},
              {"event": "train", "step": 1, "ita_tokens": 10, "eng_tokens": 0, "grad_norm": 1.0, "tokens_per_second": 5.0},
              {"event": "train", "step": 2, "ita_tokens": 20, "eng_tokens": 0, "grad_norm": 2.0, "tokens_per_second": 6.0},
              {"event": "validation", "step": 2, "dev_ita_loss": dev, "val_eng_loss": eng}]
    (directory / "metrics.jsonl").write_text("".join(json.dumps(e) + "\n" for e in events))
    (directory / "status").write_text(status + "\n")


class PilotSelectionTests(unittest.TestCase):
    def select(self, *runs):
        with tempfile.TemporaryDirectory() as directory:
            paths = []
            for name, dev, eng, *status in runs:
                write_run(Path(directory) / name, dev, eng, *status)
                paths.append(str(Path(directory) / name))
            result = subprocess.run([sys.executable, str(ROOT / "scripts/summarize_runs.py"), *paths, "--pilots"],
                                    capture_output=True, text=True, check=True)
            return result.stdout.strip().splitlines()[-1]

    def test_lowest_dev_loss_wins(self):
        self.assertIn("-> b ", self.select(("a", 3.50, 3.0), ("b", 3.40, 3.1), ("c", 3.60, 2.9)))

    def test_tie_within_001_prefers_lower_english_loss(self):
        self.assertIn("-> a ", self.select(("a", 3.405, 3.0), ("b", 3.400, 3.1)))

    def test_incomplete_pilots_are_not_selected(self):
        self.assertIn("no selection", self.select(("a", 3.4, 3.0), ("b", 3.3, 3.0, "training")))


if __name__ == "__main__":
    unittest.main()
