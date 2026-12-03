"""Checks for scripts/analyze_question3.py (question 3) on synthetic evaluation directories."""
import json
from pathlib import Path
import shutil
import sys
import tempfile
import unittest

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "tests"))
import analyze_question3 as q3  # noqa: E402
from test_analyze_replay import item, sha_of, write_items, write_loss, write_run_info  # noqa: E402

N_ITA, N_ENG, N_DEV = q3.ITALIAN["sequences"], q3.ENGLISH["sequences"], q3.DEV["sequences"]
BIAS_SHA = "b" * 64


class Question3Tests(unittest.TestCase):
    def build(self, t_gain: float, b_gain: float, r1_gain: float = 2.0, pilot_gap: float = 0.1,
              noise: float = 0.05) -> dict:
        tmp = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, tmp)
        rng = np.random.default_rng(0)
        base_ita, base_eng = rng.normal(4.2, 0.3, N_ITA), rng.normal(2.8, 0.2, N_ENG)
        gains = {"r0": 0.0, "r1": r1_gain, "r2": r1_gain * 0.98, "t": t_gain}
        forget = {"r0": 0.0, "r1": 1.6, "r2": 0.5, "t": 1.6}
        dirs = {}
        for name in gains:
            d = tmp / name
            sha = sha_of(name)
            write_run_info(d, sha)
            write_loss(d, "loss_ita_test.json", base_ita - gains[name] + rng.normal(0, noise, N_ITA), q3.ITALIAN, sha)
            write_loss(d, "loss_eng_val.json", base_eng + forget[name] + rng.normal(0, noise, N_ENG), q3.ENGLISH, sha, "c" * 64)
            write_items(d, {"hellaswag": [item(f"s{i}|0", True, -10.0 - forget[name]) for i in range(40)]})
            dirs[name] = d
        b = tmp / "b"
        b.mkdir()
        for fname, spec, w, src in (("loss_ita_test.json", q3.ITALIAN, base_ita - b_gain, "a" * 64),
                                    ("loss_eng_val.json", q3.ENGLISH, base_eng + 0.1, "c" * 64)):
            (b / fname).write_text(json.dumps({**spec, "source": {"sha256": src}, "checkpoint_sha256": sha_of("r0"),
                                               "bias_sha256": BIAS_SHA, "device": "cpu", "dtype": "torch.float32",
                                               "loss": float(np.mean(w)), "window_losses": w.tolist()}))
        fit = tmp / "fit.json"
        fit.write_text(json.dumps({"bias": {"sha256_file": BIAS_SHA}}))
        base_dev = rng.normal(2.9, 0.3, N_DEV)
        pilots = []
        for name, shift in (("tpilot_1x", 0.0), ("tpilot_2x", -pilot_gap)):
            d = tmp / name
            d.mkdir()
            w = base_dev + shift + rng.normal(0, noise, N_DEV)
            (d / "loss_ita_dev.json").write_text(json.dumps({**q3.DEV, "source": {"sha256": "d" * 64},
                                                             "checkpoint_sha256": sha_of(name), "device": "cpu",
                                                             "dtype": "torch.float32", "loss": float(np.mean(w)),
                                                             "window_losses": w.tolist()}))
            pilots.append(d)
        return {"dirs": dirs, "b": b, "fit": fit, "pilots": pilots}

    def run_q3(self, s, **kw):
        d = s["dirs"]
        return q3.analyze(d["r0"], d["r1"], d["r2"], d["t"], s["b"], s["fit"], s["pilots"], resamples=300, **kw)

    def test_verdicts_follow_the_rule(self):
        self.assertEqual(self.run_q3(self.build(t_gain=1.6, b_gain=0.1))["verdict"], "mostly lexical")
        self.assertEqual(self.run_q3(self.build(t_gain=1.0, b_gain=0.1))["verdict"], "intermediate")
        self.assertEqual(self.run_q3(self.build(t_gain=0.4, b_gain=0.1))["verdict"], "needs the transformer")
        # T above 0.7 of R1 but no better than the frequency control: not lexical
        self.assertEqual(self.run_q3(self.build(t_gain=1.6, b_gain=1.6))["verdict"], "intermediate")
        self.assertEqual(self.run_q3(self.build(t_gain=0.0, b_gain=0.0, r1_gain=0.0))["verdict"],
                         "no verdict: adaptation did not improve Italian")

    def test_numbers_and_learning_rate_note(self):
        r = self.run_q3(self.build(t_gain=1.6, b_gain=0.1, pilot_gap=0.1))
        self.assertAlmostEqual(r["ratio_t_over_r1"]["value"], 0.8, delta=0.01)
        self.assertAlmostEqual(r["t_minus_b"]["mean_difference"], 1.5, delta=0.02)
        self.assertTrue(r["t_pilots"]["two_x_clearly_better"])
        self.assertIn("not tuned", r["learning_rate_qualifier"])
        r = self.run_q3(self.build(t_gain=1.6, b_gain=0.1, pilot_gap=0.0))
        self.assertFalse(r["t_pilots"]["two_x_clearly_better"])
        self.assertIn("F(T) - F(R1)", r["t_forgetting_vs_full_training"])
        s = self.build(t_gain=1.6, b_gain=0.1)
        d = s["dirs"]
        r = q3.analyze(d["r0"], d["r1"], d["r2"], d["t"], s["b"], s["fit"], s["pilots"], resamples=300,
                       noise_pilots=s["pilots"])
        ref = r["training_noise_reference"]
        self.assertAlmostEqual(ref["abs_d_i"], 0.1, delta=0.01)
        self.assertAlmostEqual(ref["verdict_margin_nats"], 0.2, delta=0.02)  # (0.8 - 0.7) * 2.0
        self.assertTrue(ref["margin_larger_than_abs_d_i"])

    def test_inputs_are_checked(self):
        s = self.build(t_gain=1.6, b_gain=0.1)
        s["fit"].write_text(json.dumps({"bias": {"sha256_file": "e" * 64}}))
        with self.assertRaises(ValueError):
            self.run_q3(s)
        s = self.build(t_gain=1.6, b_gain=0.1)
        write_run_info(s["dirs"]["t"], sha_of("t"), device="mps")
        with self.assertRaises(ValueError):
            self.run_q3(s)


if __name__ == "__main__":
    unittest.main()
