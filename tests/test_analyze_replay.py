"""Checks for scripts/analyze_replay.py (question 1) on synthetic evaluation directories."""
import json
import math
from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import analyze_replay as ar  # noqa: E402

try:
    from scipy.stats import binomtest
except ImportError:  # pragma: no cover
    binomtest = None


def write_loss(directory: Path, name: str, windows: np.ndarray, split: str, sha: str = "a" * 64,
               device: str = "cpu", dtype: str = "torch.float32") -> None:
    directory.mkdir(parents=True, exist_ok=True)
    (directory / name).write_text(json.dumps({
        "split": split, "sequences": len(windows), "sequence_length": 2048, "source": {"sha256": sha},
        "device": device, "dtype": dtype, "loss": float(np.mean(windows)), "window_losses": windows.tolist()}))


def write_items(directory: Path, rows: dict[str, list[dict]], limit=None) -> None:
    directory.mkdir(parents=True, exist_ok=True)
    summary = {"limit": limit, "tasks": {}}
    for task, items in rows.items():
        with (directory / f"items_{task}.jsonl").open("w") as f:
            for r in items:
                f.write(json.dumps(r) + "\n")
        summary["tasks"][task] = {"items": len(items)}
    (directory / "items_summary.json").write_text(json.dumps(summary))


def item(key: str, correct: bool, gold_ll: float, nbytes: int = 10, gold: int = 0) -> dict:
    return {"key": key, "correct": correct, "gold": gold, "lls": [gold_ll, -50.0, -50.0, -50.0],
            "continuation_bytes": [nbytes, 10, 10, 10]}


class StatisticsTests(unittest.TestCase):
    def test_ratio_interval_is_exact_for_proportional_differences(self):
        rng = np.random.default_rng(0)
        a = rng.normal(3, 0.3, 128)
        d = rng.normal(1, 0.2, 128)
        result = ar.ratio_interval({"a": a, "b": a + 0.3 * d}, {"a": a, "b": a + d}, 10, 2000, 1)
        self.assertAlmostEqual(result["value"], 0.3, places=12)
        self.assertAlmostEqual(result["ci95"][0], 0.3, places=9)
        self.assertAlmostEqual(result["ci95"][1], 0.3, places=9)

    def test_ratio_interval_widens_with_noise_and_contains_value(self):
        rng = np.random.default_rng(1)
        a = rng.normal(3, 0.3, 128)
        result = ar.ratio_interval({"a": a, "b": a + 0.3 + rng.normal(0, 0.3, 128)},
                                   {"a": a, "b": a + 1 + rng.normal(0, 0.3, 128)}, 10, 2000, 1)
        lo, hi = result["ci95"]
        self.assertTrue(lo < result["value"] < hi)
        self.assertGreater(hi - lo, 0.05)

    def test_mcnemar_known_values(self):
        reference = [True] * 1 + [False] * 9 + [True] * 50
        other = [False] * 1 + [True] * 9 + [True] * 50
        result = ar.mcnemar_exact(reference, other)
        self.assertEqual((result["reference_right_other_wrong"], result["reference_wrong_other_right"]), (1, 9))
        self.assertAlmostEqual(result["p_value"], 2 * (1 + 10) / 1024, places=12)
        self.assertAlmostEqual(result["accuracy_difference"], 8 / 60)
        self.assertEqual(ar.mcnemar_exact([True, False], [True, False])["p_value"], 1.0)
        self.assertEqual(ar.mcnemar_exact([True], [False])["p_value"], 1.0)

    @unittest.skipIf(binomtest is None, "scipy not installed")
    def test_mcnemar_matches_scipy_on_large_counts(self):
        rng = np.random.default_rng(2)
        reference = (rng.random(10_000) < 0.39).tolist()
        other = [r if rng.random() < 0.7 else not r for r in reference]
        result = ar.mcnemar_exact(reference, other)
        k, n = result["reference_right_other_wrong"], result["reference_right_other_wrong"] + result["reference_wrong_other_right"]
        self.assertAlmostEqual(result["p_value"], binomtest(k, n, 0.5).pvalue, places=10)

    def test_ood_difference_is_byte_weighted(self):
        first = {"a": item("a", True, -10.0, 10), "b": item("b", True, -10.0, 90)}
        second = {"a": item("a", True, -20.0, 10), "b": item("b", True, -10.0, 90)}
        result = ar.ood_difference(first, second, ["a", "b"], 500, 0)
        self.assertAlmostEqual(result["difference"], 10 / 100)  # total nats over total bytes
        self.assertAlmostEqual(result["unweighted_mean_of_item_differences"], (1.0 + 0.0) / 2)

    def test_interpolation_and_range(self):
        curve = [(0, 4.0), (100, 2.0), (200, 1.0)]
        self.assertAlmostEqual(ar.interpolate_at(curve, 150), 1.5)
        with self.assertRaises(ValueError):
            ar.interpolate_at(curve, 250)

    def test_verdict_branches(self):
        self.assertTrue(ar.verdict(False, True, 0.3, 1.0, True, True).startswith("no verdict"))
        self.assertEqual(ar.verdict(True, False, 0.3, 1.0, True, True), "no clearly measurable forgetting")
        self.assertEqual(ar.verdict(True, True, 0.81, 1.0, True, True), "refuted")
        self.assertEqual(ar.verdict(True, True, 0.3, 0.79, True, True), "refuted")
        self.assertEqual(ar.verdict(True, True, 0.5, 0.9, True, True), "confirmed")  # boundaries included
        self.assertEqual(ar.verdict(True, True, 0.3, 0.95, True, False), "partially supported, in-distribution only")
        self.assertEqual(ar.verdict(True, True, 0.3, 0.95, False, True), "partially supported")
        self.assertEqual(ar.verdict(True, True, 0.6, 0.95, True, True), "partially supported")
        self.assertEqual(ar.verdict(True, True, 0.8, 0.8, True, True), "partially supported")


class EndToEndTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        rng = np.random.default_rng(3)
        base_ita, base_eng = rng.normal(4.2, 0.3, 300), rng.normal(2.8, 0.3, 128)
        noise = lambda n, s=0.02: rng.normal(0, s, n)  # noqa: E731
        self.dirs = {}
        specs = {"r0": (0.0, 0.0), "r1": (-2.3, 1.6), "r2": (-2.28, 0.5), "t": (-1.6, 1.6)}
        for name, (dita, deng) in specs.items():
            d = self.root / name
            write_loss(d, "loss_ita_test.json", base_ita + dita + (noise(300) if name != "r0" else 0), "test")
            write_loss(d, "loss_eng_val.json", base_eng + deng + (noise(128) if name != "r0" else 0), "eng-val")
            self.dirs[name] = d
        for name, shift in (("pilot_f", 1.4), ("noise", 1.43)):
            write_loss(self.root / name, "loss_eng_val.json", base_eng + shift, "eng-val")
        self.write_all_items(ood_shift={"r0": 0.0, "r1": 0.5, "r2": 0.1, "t": 0.5})
        for name, final in (("r1", 1.94), ("r2", 1.96)):
            lines = [{"event": "validation", "ita_tokens": 0, "dev_ita_loss": 4.19}]
            ita_final = 1_000 if name == "r1" else 900
            lines.append({"event": "validation", "ita_tokens": ita_final // 2, "dev_ita_loss": 2.5})
            lines.append({"event": "validation", "ita_tokens": ita_final, "dev_ita_loss": final})
            lines.append({"event": "train", "ita_tokens": 5})
            (self.root / f"{name}.jsonl").write_text("\n".join(json.dumps(x) for x in lines))

    def write_all_items(self, ood_shift, limit=None, gold_change=False):
        rng = np.random.default_rng(4)
        n = 400
        right0 = rng.random(n) < 0.4
        for name, shift in ood_shift.items():
            flip = rng.random(n) < (0.0 if name == "r0" else 0.3)
            right = np.where(flip, ~right0, right0)
            rows = {}
            for task in ar.ITEM_TASKS:
                rows[task] = [item(f"{task}{i}", bool(right[i]), -10.0 * (1 + shift), 10,
                                   gold=1 if (gold_change and name == "r2" and i == 0) else 0) for i in range(n)]
            write_items(self.dirs[name], rows, limit=limit if name == "r1" else None)

    def run_analysis(self, **kw):
        return ar.analyze(self.dirs["r0"], self.dirs["r1"], self.dirs["r2"],
                          [self.root / "pilot_f", self.root / "noise"], self.dirs["t"],
                          [self.root / "r1.jsonl", self.root / "r2.jsonl"], resamples=1000, **kw)

    def test_confirmed_and_values(self):
        result = self.run_analysis()
        self.assertEqual(result["verdict"], "confirmed")
        self.assertAlmostEqual(result["f"]["value"], 0.5 / 1.6, delta=0.01)
        self.assertAlmostEqual(result["g"]["value"], 2.28 / 2.3, delta=0.01)
        self.assertAlmostEqual(result["d_e"]["noise_minus_pilot_f"], 0.03, places=9)
        self.assertAlmostEqual(result["ood_r1_minus_r2"]["difference"], 0.4, places=9)
        self.assertAlmostEqual(result["english_r2_minus_r1"]["forgetting_saved"], 1.1, delta=0.01)
        diag = result["italian_tokens_diagnostic"]
        self.assertAlmostEqual(diag["r1_dev_loss_at_same_italian_tokens"], 2.5 + (900 - 500) / 500 * (1.94 - 2.5))
        self.assertIn("t vs r0", result["benchmarks"]["hellaswag"]["mcnemar"])

    def test_partial_in_distribution_when_ood_not_protected(self):
        self.write_all_items(ood_shift={"r0": 0.0, "r1": 0.5, "r2": 0.5, "t": 0.5})
        self.assertEqual(self.run_analysis()["verdict"], "partially supported, in-distribution only")

    def test_no_verdict_without_italian_gain(self):
        base = np.asarray(json.loads((self.dirs["r0"] / "loss_ita_test.json").read_text())["window_losses"])
        write_loss(self.dirs["r2"], "loss_ita_test.json", base - 0.01, "test")  # gain 0.01 < floor 0.05
        result = self.run_analysis()
        self.assertFalse(result["precondition_adaptation_works"])
        self.assertTrue(result["verdict"].startswith("no verdict"))

    def test_tiny_forgetting_is_not_measurable(self):
        base = np.asarray(json.loads((self.dirs["r0"] / "loss_eng_val.json").read_text())["window_losses"])
        write_loss(self.dirs["r1"], "loss_eng_val.json", base + 0.1, "eng-val")  # 0.1 < 3 * 0.05
        result = self.run_analysis()
        self.assertFalse(result["forgetting_measurable"]["holds"])
        self.assertAlmostEqual(result["forgetting_measurable"]["three_n_e"], 0.15)
        self.assertEqual(result["verdict"], "no clearly measurable forgetting")

    def test_partial_when_saving_is_within_pilot_noise(self):
        base = np.asarray(json.loads((self.root / "pilot_f" / "loss_eng_val.json").read_text())["window_losses"])
        write_loss(self.root / "noise", "loss_eng_val.json", base + 1.2, "eng-val")  # |D_E| = 1.2 > 1.1 saved
        result = self.run_analysis()
        self.assertFalse(result["forgetting_saved_beats_d_e"])
        self.assertEqual(result["verdict"], "partially supported")

    def test_refuses_limited_runs_mismatched_gold_and_other_windows(self):
        self.write_all_items(ood_shift={"r0": 0, "r1": 0, "r2": 0, "t": 0}, limit=20)
        with self.assertRaisesRegex(ValueError, "limit"):
            self.run_analysis()
        self.write_all_items(ood_shift={"r0": 0, "r1": 0, "r2": 0, "t": 0}, gold_change=True)
        with self.assertRaisesRegex(ValueError, "different gold"):
            self.run_analysis()
        self.write_all_items(ood_shift={"r0": 0, "r1": 0, "r2": 0, "t": 0})
        write_loss(self.dirs["r2"], "loss_eng_val.json", np.full(128, 3.0), "eng-val", sha="b" * 64)
        with self.assertRaisesRegex(ValueError, "different files"):
            self.run_analysis()

    def test_refuses_gpu_evaluation(self):
        write_loss(self.dirs["r2"], "loss_ita_test.json", np.full(300, 2.0), "test", device="cuda",
                   dtype="torch.bfloat16")
        with self.assertRaisesRegex(ValueError, "CPU fp32"):
            self.run_analysis()

    def test_cli_writes_reproducible_output(self):
        args = ["--r0", str(self.dirs["r0"]), "--r1", str(self.dirs["r1"]), "--r2", str(self.dirs["r2"]),
                "--pilots", str(self.root / "pilot_f"), str(self.root / "noise"), "--resamples", "300"]
        ar.main(args + ["--out", str(self.root / "a.json")])
        ar.main(args + ["--out", str(self.root / "b.json")])
        self.assertEqual((self.root / "a.json").read_bytes(), (self.root / "b.json").read_bytes())
        self.assertTrue(math.isfinite(json.loads((self.root / "a.json").read_text())["f"]["value"]))


if __name__ == "__main__":
    unittest.main()
