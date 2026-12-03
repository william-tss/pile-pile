"""Checks for scripts/analyze_replay.py (question 1) on synthetic evaluation directories."""
import json
import math
from pathlib import Path
import shutil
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

N_ITA, N_ENG, N_ITEMS = ar.ITALIAN["sequences"], ar.ENGLISH["sequences"], 400


def sha_of(name: str) -> str:
    return (name.encode().hex() * 64)[:64]


def write_loss(directory: Path, name: str, windows: np.ndarray, spec: dict, checkpoint: str, sha: str = "a" * 64) -> None:
    directory.mkdir(parents=True, exist_ok=True)
    (directory / name).write_text(json.dumps({
        **spec, "source": {"sha256": sha}, "checkpoint_sha256": checkpoint, "device": "cpu",
        "dtype": "torch.float32", "loss": float(np.mean(windows)), "window_losses": np.asarray(windows).tolist()}))
    if name == "loss_eng_val.json":
        (directory / "loss_eng_val_course.json").write_text(json.dumps(
            {"checkpoint_sha256": checkpoint, "loss": float(np.mean(windows))}))


def write_run_info(directory: Path, checkpoint: str, **override) -> None:
    directory.mkdir(parents=True, exist_ok=True)
    info = {"checkpoint_sha256": checkpoint, "device": "cpu", "dtype": "fp32", "limit": None} | override
    (directory / "run_info.json").write_text(json.dumps(info))


def item(key: str, correct: bool, gold_ll: float, nbytes: int = 10, gold: int = 0) -> dict:
    return {"key": key, "correct": correct, "gold": gold, "lls": [gold_ll, -50.0, -50.0, -50.0],
            "continuation_bytes": [nbytes, 10, 10, 10]}


def write_items(directory: Path, rows: dict[str, list[dict]], limit=None, summary_override=None) -> None:
    directory.mkdir(parents=True, exist_ok=True)
    summary = {"limit": limit, "tasks": {}, "dataset_revisions": {t: ["ds", "rev1"] for t in rows}}
    for task, items in rows.items():
        with (directory / f"items_{task}.jsonl").open("w") as f:
            for r in items:
                f.write(json.dumps(r) + "\n")
        nats = sum(-r["lls"][r["gold"]] for r in items)
        nbytes = sum(r["continuation_bytes"][r["gold"]] for r in items)
        summary["tasks"][task] = {"items": len(items), "metric": ar.ITEM_TASKS[task], "gold_nats_per_byte": nats / nbytes}
    if summary_override:
        summary_override(summary)
    (directory / "items_summary.json").write_text(json.dumps(summary))


class StatisticsTests(unittest.TestCase):
    def test_ratio_interval_is_exact_for_proportional_differences(self):
        rng = np.random.default_rng(0)
        a = rng.normal(3, 0.3, 128)
        d = rng.normal(1, 0.2, 128)
        result = ar.ratio_interval({"a": a, "b": a + 0.3 * d}, {"a": a, "b": a + d}, 10, 2000, 1)
        self.assertAlmostEqual(result["value"], 0.3, places=12)
        self.assertAlmostEqual(result["ci95"][0], 0.3, places=9)
        self.assertAlmostEqual(result["ci95"][1], 0.3, places=9)
        self.assertGreater(result["smallest_bootstrap_denominator"], 0.5)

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
        for flip in (0.3, 0.5, 0.9):
            reference = (rng.random(10_042) < 0.39).tolist()
            other = [r if rng.random() > flip else not r for r in reference]
            result = ar.mcnemar_exact(reference, other)
            k = result["reference_right_other_wrong"]
            n = k + result["reference_wrong_other_right"]
            self.assertTrue(math.isclose(result["p_value"], binomtest(k, n, 0.5).pvalue, rel_tol=1e-9, abs_tol=1e-300))
        balanced = [True] * 5_000 + [False] * 5_000
        self.assertEqual(ar.mcnemar_exact(balanced, [not x for x in balanced])["p_value"], 1.0)

    def test_ood_difference_is_byte_weighted(self):
        first = {"a|0": item("a|0", True, -10.0, 10), "b|0": item("b|0", True, -10.0, 90)}
        second = {"a|0": item("a|0", True, -20.0, 10), "b|0": item("b|0", True, -10.0, 90)}
        result = ar.ood_difference(first, second, ["a|0", "b|0"], 500, 0)
        self.assertAlmostEqual(result["difference"], 10 / 100)  # total nats over total bytes
        self.assertAlmostEqual(result["unweighted_mean_of_item_differences"], (1.0 + 0.0) / 2)

    def test_ood_bootstrap_resamples_source_clusters(self):
        # Ten sources with ten identical items each: the cluster SE must equal the SE of ten values,
        # not of a hundred (independent items would make it about sqrt(10) times smaller).
        rng = np.random.default_rng(5)
        effect = rng.normal(0.0, 1.0, 10)
        keys = [f"s{c}|{i}" for c in range(10) for i in range(10)]
        first = {k: item(k, True, -10.0) for k in keys}
        second = {k: item(k, True, -10.0 - 10 * effect[int(k[1:].split("|")[0])]) for k in keys}
        result = ar.ood_difference(first, second, keys, 4000, 0)
        self.assertEqual(result["clusters"], 10)
        self.assertAlmostEqual(result["se"], effect.std(ddof=0) / math.sqrt(10), delta=0.06)

    def test_interpolation_and_range(self):
        curve = [(0, 4.0), (100, 2.0), (200, 1.0)]
        self.assertAlmostEqual(ar.interpolate_at(curve, 150), 1.5)
        with self.assertRaises(ValueError):
            ar.interpolate_at(curve, 250)

    def test_read_curve_dedupes_resumed_steps_and_refuses_bad_logs(self):
        tmp = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, tmp)
        events = [{"event": "validation", "step": 0, "ita_tokens": 0, "dev_ita_loss": 4.0},
                  {"event": "validation", "step": 5, "ita_tokens": 50, "dev_ita_loss": 3.0},
                  {"event": "validation", "step": 5, "ita_tokens": 50, "dev_ita_loss": 2.9},  # resumed
                  {"event": "validation", "step": 10, "ita_tokens": 100, "dev_ita_loss": 2.0},
                  {"event": "complete", "step": 10}]
        path = tmp / "m.jsonl"
        path.write_text("\n".join(json.dumps(e) for e in events))
        self.assertEqual(ar.read_curve(path), [(0, 4.0), (50, 2.9), (100, 2.0)])
        path.write_text("\n".join(json.dumps(e) for e in events[:-1]))
        with self.assertRaisesRegex(ValueError, "complete"):
            ar.read_curve(path)
        events[3]["dev_ita_loss"] = None
        path.write_text("\n".join(json.dumps(e) for e in events))
        with self.assertRaisesRegex(ValueError, "finite"):
            ar.read_curve(path)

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
        self.base_ita, self.base_eng = rng.normal(4.2, 0.3, N_ITA), rng.normal(2.8, 0.3, N_ENG)
        self.dirs = {}
        specs = {"r0": (0.0, 0.0), "r1": (-2.3, 1.6), "r2": (-2.28, 0.5), "t": (-1.6, 1.6),
                 "pilot_f": (None, 1.4), "noise": (None, 1.43)}
        for name, (dita, deng) in specs.items():
            d = self.root / name
            write_run_info(d, sha_of(name))
            jitter = 0 if name in ("r0", "pilot_f", "noise") else 1
            if dita is not None:
                write_loss(d, "loss_ita_test.json", self.base_ita + dita + jitter * rng.normal(0, 0.02, N_ITA),
                           ar.ITALIAN, sha_of(name))
            write_loss(d, "loss_eng_val.json", self.base_eng + deng + jitter * rng.normal(0, 0.02, N_ENG),
                       ar.ENGLISH, sha_of(name))
            self.dirs[name] = d
        self.write_all_items(ood_shift={"r0": 0.0, "r1": 0.5, "r2": 0.1, "t": 0.5})
        for name, final in (("r1", 1.94), ("r2", 1.96)):
            ita_final = 1_000 if name == "r1" else 900
            lines = [{"event": "validation", "step": 0, "ita_tokens": 0, "dev_ita_loss": 4.19},
                     {"event": "validation", "step": 5, "ita_tokens": ita_final // 2, "dev_ita_loss": 2.5},
                     {"event": "train", "step": 6, "ita_tokens": 5},
                     {"event": "validation", "step": 10, "ita_tokens": ita_final, "dev_ita_loss": final},
                     {"event": "complete", "step": 10}]
            (self.root / f"{name}.jsonl").write_text("\n".join(json.dumps(x) for x in lines))

    def write_all_items(self, ood_shift, limit=None, gold_change=False, ood_noise=0.0, override=None):
        rng = np.random.default_rng(4)
        right0 = rng.random(N_ITEMS) < 0.4
        cluster_noise = rng.normal(0, 1, N_ITEMS // 4)
        cluster_noise -= cluster_noise.mean()  # the noise moves the SE, not the mean difference
        for name, shift in ood_shift.items():
            flip = rng.random(N_ITEMS) < (0.0 if name == "r0" else 0.3)
            right = np.where(flip, ~right0, right0)
            rows = {}
            for task in ar.ITEM_TASKS:
                rows[task] = [item(f"{task}{i // 4}|{i % 4}", bool(right[i]),
                                   -10.0 * (1 + shift + ood_noise * (name == "r1") * cluster_noise[i // 4]), 10,
                                   gold=1 if (gold_change and name == "r2" and i == 0) else 0) for i in range(N_ITEMS)]
            write_items(self.dirs[name], rows, limit=limit if name == "r1" else None,
                        summary_override=override if name == "r2" else None)

    def run_analysis(self, pilots=None, **kw):
        pilots = pilots or [self.dirs["pilot_f"], self.dirs["noise"]]
        return ar.analyze(self.dirs["r0"], self.dirs["r1"], self.dirs["r2"], pilots, self.dirs["t"],
                          [self.root / "r1.jsonl", self.root / "r2.jsonl"], resamples=1000, **kw)

    def replace_eng(self, name, windows):
        write_loss(self.dirs[name], "loss_eng_val.json", windows, ar.ENGLISH, sha_of(name))

    def test_confirmed_and_values(self):
        result = self.run_analysis()
        self.assertEqual(result["verdict"], "confirmed")
        self.assertAlmostEqual(result["f"]["value"], 0.5 / 1.6, delta=0.01)
        self.assertAlmostEqual(result["g"]["value"], 2.28 / 2.3, delta=0.01)
        self.assertAlmostEqual(result["d_e"]["noise_minus_pilot_f"], 0.03, places=9)
        self.assertAlmostEqual(result["ood_r1_minus_r2"]["difference"], 0.4, places=9)  # sign: R1 worse than R2
        self.assertAlmostEqual(result["english_r2_minus_r1"]["forgetting_saved"], 1.1, delta=0.01)
        diag = result["italian_tokens_diagnostic"]
        self.assertAlmostEqual(diag["r1_dev_loss_at_same_italian_tokens"], 2.5 + (900 - 500) / 500 * (1.94 - 2.5))
        self.assertIn("t vs r0", result["benchmarks"]["hellaswag"]["mcnemar"])
        self.assertEqual(result["inputs"]["noise"]["checkpoint_sha256"], sha_of("noise"))

    def test_refuted_when_replay_does_not_help(self):
        self.replace_eng("r2", self.base_eng + 1.5)  # f = 1.5 / 1.6 > 0.8
        self.assertEqual(self.run_analysis()["verdict"], "refuted")

    def test_partial_in_distribution_when_ood_not_protected(self):
        self.write_all_items(ood_shift={"r0": 0.0, "r1": 0.5, "r2": 0.5, "t": 0.5})
        self.assertEqual(self.run_analysis()["verdict"], "partially supported, in-distribution only")

    def test_ood_condition_uses_its_standard_error(self):
        # R1 is worse than R2 out of distribution on average (0.02 nats/byte), but with large
        # per-source noise the difference is below 2 SE.
        self.write_all_items(ood_shift={"r0": 0.0, "r1": 0.12, "r2": 0.1, "t": 0.5}, ood_noise=0.5)
        result = self.run_analysis()
        self.assertAlmostEqual(result["ood_r1_minus_r2"]["difference"], 0.02, places=9)
        self.assertGreater(result["ood_r1_minus_r2"]["se"], 0.01)
        self.assertFalse(result["ood_condition"])
        self.assertEqual(result["verdict"], "partially supported, in-distribution only")

    def test_no_verdict_without_italian_gain(self):
        write_loss(self.dirs["r2"], "loss_ita_test.json", self.base_ita - 0.01, ar.ITALIAN, sha_of("r2"))
        result = self.run_analysis()
        self.assertFalse(result["precondition_adaptation_works"])
        self.assertTrue(result["verdict"].startswith("no verdict"))

    def test_tiny_forgetting_is_not_measurable(self):
        self.replace_eng("r1", self.base_eng + 0.1)  # 0.1 < 3 * 0.05
        result = self.run_analysis()
        self.assertFalse(result["forgetting_measurable"]["holds"])
        self.assertAlmostEqual(result["forgetting_measurable"]["three_n_e"], 0.15)
        self.assertEqual(result["verdict"], "no clearly measurable forgetting")
        self.assertIsNone(result["f"])
        self.assertIsNone(result["g"])

    def test_measurability_threshold_sits_at_three_floors(self):
        # Constant shifts give SE 0, so N_E = 0.05 and the threshold is 0.15 (float rounding makes
        # an exact 0.15 untestable: check just above and just below).
        self.replace_eng("r2", self.base_eng + 0.03)
        for shift, holds in ((0.1501, True), (0.1499, False)):
            with self.subTest(shift=shift):
                self.replace_eng("r1", self.base_eng + shift)
                self.assertEqual(self.run_analysis()["forgetting_measurable"]["holds"], holds)

    def test_partial_when_saving_is_within_pilot_noise(self):
        self.replace_eng("noise", self.base_eng + 1.4 + 1.2)  # |D_E| = 1.2 > 1.1 saved
        result = self.run_analysis()
        self.assertFalse(result["forgetting_saved_beats_d_e"])
        self.assertEqual(result["verdict"], "partially supported")

    def test_refuses_the_same_pilot_twice_or_the_same_checkpoint(self):
        with self.assertRaisesRegex(ValueError, "same directory"):
            self.run_analysis(pilots=[self.dirs["pilot_f"], self.dirs["pilot_f"]])
        copy = self.root / "other" / "pilot_f"
        shutil.copytree(self.dirs["pilot_f"], copy)  # same basename, same checkpoint
        with self.assertRaisesRegex(ValueError, "same checkpoint"):
            self.run_analysis(pilots=[self.dirs["pilot_f"], copy])

    def test_refuses_files_from_another_checkpoint_or_partial_runs(self):
        write_run_info(self.dirs["r2"], sha_of("r2"), limit=20)
        with self.assertRaisesRegex(ValueError, "full CPU fp32"):
            self.run_analysis()
        write_run_info(self.dirs["r2"], sha_of("r2"), dtype="bf16", device="mps")
        with self.assertRaisesRegex(ValueError, "full CPU fp32"):
            self.run_analysis()
        write_run_info(self.dirs["r2"], sha_of("r2x"))
        with self.assertRaisesRegex(ValueError, "another checkpoint"):
            self.run_analysis()

    def test_refuses_wrong_windows(self):
        write_loss(self.dirs["r2"], "loss_ita_test.json", self.base_ita[:-1], ar.ITALIAN | {"sequences": N_ITA - 1},
                   sha_of("r2"))
        with self.assertRaisesRegex(ValueError, "sequences"):
            self.run_analysis()
        write_loss(self.dirs["r2"], "loss_ita_test.json", self.base_ita, ar.ITALIAN | {"split": "dev"}, sha_of("r2"))
        with self.assertRaisesRegex(ValueError, "split"):
            self.run_analysis()
        write_loss(self.dirs["r2"], "loss_ita_test.json", self.base_ita, ar.ITALIAN, sha_of("r2"), sha="b" * 64)
        with self.assertRaisesRegex(ValueError, "different files"):
            self.run_analysis()

    def test_refuses_english_loss_that_disagrees_with_the_course_evaluator(self):
        course = self.dirs["r2"] / "loss_eng_val_course.json"
        report = json.loads(course.read_text())
        course.write_text(json.dumps(report | {"loss": report["loss"] + 0.01}))
        with self.assertRaisesRegex(ValueError, "course evaluator"):
            self.run_analysis()

    def test_refuses_bad_item_files(self):
        self.write_all_items(ood_shift={"r0": 0, "r1": 0, "r2": 0, "t": 0}, limit=20)
        with self.assertRaisesRegex(ValueError, "limit"):
            self.run_analysis()
        self.write_all_items(ood_shift={"r0": 0, "r1": 0, "r2": 0, "t": 0}, gold_change=True)
        with self.assertRaisesRegex(ValueError, "different gold"):
            self.run_analysis()
        cases = [
            (lambda s: s["tasks"]["hellaswag"].update(metric="acc"), "metric"),
            (lambda s: s["tasks"].pop("arc_easy"), "no task"),
            (lambda s: s["tasks"]["hellaswag"].update(gold_nats_per_byte=9.0), "reproduce"),
            (lambda s: s["tasks"]["hellaswag"].update(items=N_ITEMS + 1), "summary says"),
            (lambda s: s["dataset_revisions"].update(hellaswag=["ds", "rev2"]), "dataset revisions"),
        ]
        for override, message in cases:
            with self.subTest(message=message):
                self.write_all_items(ood_shift={"r0": 0, "r1": 0, "r2": 0, "t": 0}, override=override)
                with self.assertRaisesRegex(ValueError, message):
                    self.run_analysis()

    def test_refuses_different_items_duplicates_and_bytes(self):
        self.write_all_items(ood_shift={"r0": 0, "r1": 0, "r2": 0, "t": 0})
        path = self.dirs["r2"] / "items_arc_easy.jsonl"
        original = path.read_text().splitlines()
        changes = [
            ([original[0].replace('"key": "arc_easy0|0"', '"key": "arc_easyX|0"')] + original[1:], "different items"),
            (original[:-1] + [original[0]], "duplicate"),
            ([original[0].replace('"continuation_bytes": [10,', '"continuation_bytes": [11,')] + original[1:], "bytes"),
        ]
        for lines, message in changes:
            with self.subTest(message=message):
                path.write_text("\n".join(lines) + "\n")
                summary = json.loads((self.dirs["r2"] / "items_summary.json").read_text())
                rows = [json.loads(x) for x in lines]
                summary["tasks"]["arc_easy"]["gold_nats_per_byte"] = (
                    sum(-r["lls"][r["gold"]] for r in rows) / sum(r["continuation_bytes"][r["gold"]] for r in rows))
                (self.dirs["r2"] / "items_summary.json").write_text(json.dumps(summary))
                with self.assertRaisesRegex(ValueError, message):
                    self.run_analysis()

    def test_cli_writes_reproducible_output(self):
        args = ["--r0", str(self.dirs["r0"]), "--r1", str(self.dirs["r1"]), "--r2", str(self.dirs["r2"]),
                "--pilots", str(self.dirs["pilot_f"]), str(self.dirs["noise"]), "--resamples", "300"]
        ar.main(args + ["--out", str(self.root / "a.json")])
        ar.main(args + ["--out", str(self.root / "b.json")])
        self.assertEqual((self.root / "a.json").read_bytes(), (self.root / "b.json").read_bytes())
        self.assertTrue(math.isfinite(json.loads((self.root / "a.json").read_text())["f"]["value"]))


if __name__ == "__main__":
    unittest.main()
