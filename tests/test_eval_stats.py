"""Checks for per-window losses, the paired block bootstrap and per-item margins (proposal version 3)."""
import json
from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "tests"))
from evaluate_items import item_row  # noqa: E402
from evaluate_loss_ita import window_losses  # noqa: E402
from paired_stats import block_bootstrap_means, load_windows, paired_difference  # noqa: E402
from test_init_weights import tiny_model  # noqa: E402
from train import MemmapTokenLoader, evaluate  # noqa: E402


class WindowLossTests(unittest.TestCase):
    def test_window_losses_average_to_the_course_evaluation(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "tokens.bin"
            np.random.default_rng(0).integers(0, 32_768, 7 * 32 + 1, dtype=np.uint16).tofile(path)
            model, cpu = tiny_model(0), torch.device("cpu")
            loader = MemmapTokenLoader(path, 3, 32, cpu, seed=0)  # 7 windows in batches of 3, 3, 1
            windows = window_losses(model, loader, 7, cpu, torch.float32)
            expected = evaluate(model, MemmapTokenLoader(path, 3, 32, cpu, seed=0), 7, cpu, torch.float32)
            single = [evaluate(model, MemmapTokenLoader(path, 1, 32, cpu, seed=0), i + 1, cpu, torch.float32)
                      for i in range(2)]
        self.assertEqual(len(windows), 7)
        self.assertAlmostEqual(float(np.mean(windows)), expected, places=5)
        self.assertAlmostEqual(windows[0], single[0], places=5)
        self.assertAlmostEqual(windows[1], 2 * single[1] - single[0], places=4)


class BlockBootstrapTests(unittest.TestCase):
    def test_constant_difference_has_zero_error(self):
        result = paired_difference(np.zeros(50), np.full(50, 0.3))
        self.assertAlmostEqual(result["mean_difference"], 0.3)
        self.assertAlmostEqual(result["se"], 0.0)

    def test_independent_windows_match_the_textbook_standard_error(self):
        d = np.random.default_rng(1).normal(0, 1, 2_000)
        se = paired_difference(np.zeros_like(d), d, block=1)["se"]
        self.assertAlmostEqual(se, d.std(ddof=1) / np.sqrt(len(d)), delta=0.1 * se)

    def test_blocks_see_correlation_between_neighbours(self):
        # each value repeated 10 times: 200 independent values, not 2,000
        d = np.repeat(np.random.default_rng(2).normal(0, 1, 200), 10)
        naive = paired_difference(np.zeros_like(d), d, block=1)["se"]
        blocked = paired_difference(np.zeros_like(d), d, block=10)["se"]
        self.assertGreater(blocked, 2.5 * naive)

    def test_same_blocks_for_every_array(self):
        x = np.random.default_rng(3).normal(1, 0.2, 101)  # last block shorter
        boot = block_bootstrap_means({"a": x, "b": 2 * x}, resamples=500)
        np.testing.assert_allclose(boot["b"] / boot["a"], 2.0)

    def test_load_windows_checks_the_mean(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "r.json"
            path.write_text(json.dumps({"loss": 1.5, "window_losses": [1.0, 2.0]}))
            self.assertEqual(load_windows(path)[0].tolist(), [1.0, 2.0])
            path.write_text(json.dumps({"loss": 1.6, "window_losses": [1.0, 2.0]}))
            with self.assertRaisesRegex(ValueError, "average"):
                load_windows(path)


def sample(lls, continuations, target, acc, acc_norm):
    return {"doc": {"source_id": "s", "ind": 1}, "target": target, "arguments": [("ctx", c) for c in continuations],
            "filtered_resps": [[ll, False] for ll in lls], "acc": acc, "acc_norm": acc_norm}


class ItemRowTests(unittest.TestCase):
    def test_margins_follow_lm_eval_scores(self):
        # raw log-likelihood prefers the short choice 0; per character the long gold choice 1 wins
        s = sample([-4.0, -6.0, -9.0], [" ab", " abcdefghij", " xyz"], 1, acc=0.0, acc_norm=1.0)
        row = item_row("hellaswag", s)
        self.assertEqual(row["choice_chars"], [2, 10, 3])
        self.assertEqual(row["continuation_bytes"], [3, 11, 4])
        self.assertEqual((row["acc"], row["acc_norm"], row["correct"]), (0.0, 1.0, True))
        self.assertAlmostEqual(row["margin_acc"], -6.0 - -4.0)
        self.assertAlmostEqual(row["margin_acc_norm"], -0.6 - -2.0)
        self.assertEqual(row["margin"], row["margin_acc_norm"])  # HellaSwag uses acc_norm
        self.assertAlmostEqual(row["gold_nats_per_byte"], 6.0 / 11)
        self.assertEqual(item_row("arc_easy", {**s, "doc": {"id": "q1"}})["margin"], row["margin_acc"])

    def test_ties_go_to_the_first_choice_like_numpy(self):
        row = item_row("arc_easy", {**sample([-2.0, -2.0], [" a", " b"], 1, 0.0, 0.0), "doc": {"id": "q"}})
        self.assertEqual((row["acc"], row["margin_acc"]), (0.0, 0.0))

    def test_mismatch_with_lm_eval_stops(self):
        s = sample([-4.0, -6.0], [" ab", " abcdefghij"], 1, acc=1.0, acc_norm=1.0)
        with self.assertRaisesRegex(ValueError, "differ from lm-eval"):
            item_row("hellaswag", s)


if __name__ == "__main__":
    unittest.main()
