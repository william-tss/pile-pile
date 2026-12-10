"""Checks the launcher presets of scripts/run_adapt.sh with DRY_RUN=1 (nothing is trained)."""
import os
from pathlib import Path
import shlex
import subprocess
import unittest

ROOT = Path(__file__).resolve().parents[1]


def options(name: str) -> dict[str, str]:
    env = {k: v for k, v in os.environ.items() if k not in ("RESUME", "TOTAL_TOKENS", "PILOT_TOKENS")}
    out = subprocess.run(["bash", str(ROOT / "scripts/run_adapt.sh"), name], check=True, text=True,
                         capture_output=True, env={**env, "DRY_RUN": "1", "LR_SCALE": "1.0"}).stdout
    words = shlex.split(out)
    return {w: (words[i + 1] if i + 1 < len(words) and not words[i + 1].startswith("--") else "")
            for i, w in enumerate(words) if w.startswith("--")}


class PresetTests(unittest.TestCase):
    def test_t_replay_changes_one_factor_from_t_and_from_r2(self):
        t, r2, new = options("t"), options("r2"), options("t_replay")
        changed = lambda a: {k for k in a.keys() | new.keys() if a.get(k) != new.get(k)}
        self.assertEqual(changed(t), {"--replay", "--out-dir"})
        self.assertEqual(changed(r2), {"--train-only", "--out-dir"})
        self.assertEqual((new["--replay"], new["--train-only"], new["--out-dir"]),
                         ("0.1", "tables", "runs/t_replay"))
        self.assertNotIn("--resume", new)


if __name__ == "__main__":
    unittest.main()
