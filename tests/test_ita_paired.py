"""Checks for scripts/evaluate_items_ita.py and scripts/analyze_ita_paired.py on synthetic items."""
import json
from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import analyze_ita_paired as ap  # noqa: E402
import evaluate_items_ita as ei  # noqa: E402

try:
    from sklearn.metrics import matthews_corrcoef
except ImportError:  # pragma: no cover
    matthews_corrcoef = None


def sample(doc_id, gold, lls, task="itacola_mp"):
    pred = int(np.argmax(lls))
    doc = {"sentence": f"s{doc_id}"} if task == "itacola_mp" else {"premise": f"p{doc_id}"}
    s = {"doc_id": doc_id, "target": gold, "filtered_resps": [[ll, False] for ll in lls],
         "acc": float(pred == gold), "doc": doc}
    if task == "itacola_mp":
        s["mcc"] = (gold, pred)
    return s


def rows_for(task, golds, preds):
    return [{"key": str(i), "gold": g, "pred": p, "correct": g == p, "lls": [0.0, 0.0],
             "text": f"t{i}"} for i, (g, p) in enumerate(zip(golds, preds))]


class ItemRowTest(unittest.TestCase):
    def test_pred_is_argmax_first_on_ties(self):
        self.assertEqual(ei.item_row("itacola_mp", sample(0, 1, [-1.0, -2.0]))["pred"], 0)
        self.assertEqual(ei.item_row("itacola_mp", sample(1, 0, [-1.0, -1.0]))["pred"], 0)
        row = ei.item_row("xcopa_it", sample(2, 1, [-3.0, -2.0], "xcopa_it"))
        self.assertEqual((row["pred"], row["correct"], row["text"]), (1, True, "p2"))

    def test_disagreement_with_lm_eval_is_refused(self):
        bad = sample(0, 1, [-1.0, -2.0])
        bad["acc"] = 1.0
        with self.assertRaises(ValueError):
            ei.item_row("itacola_mp", bad)
        bad = sample(0, 1, [-1.0, -2.0])
        bad["mcc"] = (1, 1)
        with self.assertRaises(ValueError):
            ei.item_row("itacola_mp", bad)

    @unittest.skipIf(matthews_corrcoef is None, "scikit-learn not installed")
    def test_mcc_matches_sklearn(self):
        rng = np.random.default_rng(0)
        for _ in range(50):
            g, p = rng.integers(0, 2, 40).tolist(), rng.integers(0, 2, 40).tolist()
            self.assertAlmostEqual(ei.mcc(g, p), matthews_corrcoef(g, p), places=12)
            many = ap.mcc_rows(np.array([g]), np.array([p]))[0]
            self.assertAlmostEqual(many, matthews_corrcoef(g, p), places=12)
        self.assertEqual(ei.mcc([0, 1, 1], [1, 1, 1]), 0.0)  # constant prediction: undefined -> 0
        self.assertEqual(matthews_corrcoef([0, 1, 1], [1, 1, 1]), 0.0)


class PairedTest(unittest.TestCase):
    def test_identical_models_give_no_difference(self):
        rng = np.random.default_rng(1)
        g, p = rng.integers(0, 2, 300).tolist(), rng.integers(0, 2, 300).tolist()
        r = ap.paired_mcc_bootstrap(g, p, p, resamples=500)
        self.assertEqual(r["mcc_difference"], 0.0)
        self.assertEqual(r["ci95"], [0.0, 0.0])
        self.assertFalse(r["significant"])

    def test_clear_improvement_is_significant_and_noise_is_not(self):
        rng = np.random.default_rng(2)
        g = rng.integers(0, 2, 600)
        always_yes = np.ones_like(g)
        good = np.where(rng.random(600) < 0.8, g, 1 - g)
        r = ap.paired_mcc_bootstrap(g.tolist(), always_yes.tolist(), good.tolist(), resamples=2000)
        self.assertGreater(r["mcc_difference"], 0.4)
        self.assertTrue(r["significant"])
        self.assertLess(r["ci95"][0], r["mcc_difference"])
        self.assertGreater(r["ci95"][1], r["mcc_difference"])
        noise_a, noise_b = rng.integers(0, 2, 600), rng.integers(0, 2, 600)
        r = ap.paired_mcc_bootstrap(g.tolist(), noise_a.tolist(), noise_b.tolist(), resamples=2000)
        self.assertGreater(r["p_value"], 0.01)

    def test_same_draws_for_both_models(self):
        # Swapping reference and other must flip the sign of every quantity, which only holds if
        # both models are scored on the same resampled items.
        rng = np.random.default_rng(3)
        g, a, b = (rng.integers(0, 2, 200).tolist() for _ in range(3))
        x = ap.paired_mcc_bootstrap(g, a, b, resamples=1000, seed=7)
        y = ap.paired_mcc_bootstrap(g, b, a, resamples=1000, seed=7)
        self.assertAlmostEqual(x["mcc_difference"], -y["mcc_difference"], places=12)
        self.assertAlmostEqual(x["ci95"][0], -y["ci95"][1], places=12)
        self.assertEqual(x["p_value"], y["p_value"])

    def test_analyze_checks_items_and_compares_every_pair(self):
        g = [0, 1, 1, 0, 1, 1]
        runs = {name: {"xcopa_it": rows_for("xcopa_it", g, p), "itacola_mp": rows_for("itacola_mp", g, p)}
                for name, p in {"r0": [1] * 6, "r1": g, "r2": [0, 1, 0, 0, 1, 1]}.items()}
        report = ap.analyze(runs, resamples=200)
        self.assertEqual(set(report["comparisons"]), {"r1 vs r0", "r2 vs r0", "r2 vs r1"})
        self.assertEqual(report["scores"]["r0"]["itacola_share_predicted_acceptable"], 1.0)
        self.assertNotIn("exploratory", report["comparisons"]["r1 vs r0"]["xcopa_it_acc_mcnemar"])
        runs["r2"]["itacola_mp"][0]["gold"] = 1
        with self.assertRaises(ValueError):
            ap.analyze(runs, resamples=200)

    def test_load_run_refuses_limit_and_score_mismatch(self):
        g, p = [0, 1, 1, 0], [0, 1, 0, 0]
        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp)
            for task in ei.TASKS:
                (d / f"items_{task}.jsonl").write_text(
                    "".join(json.dumps(r) + "\n" for r in rows_for(task, g, p)))
            summary = {"limit": None, "tasks": {t: {"items": 4} for t in ei.TASKS}}
            (d / "items_ita_summary.json").write_text(json.dumps(summary))
            results = {"xcopa_it": {"sample_len": 4, "acc,none": 0.75},
                       "itacola_mp": {"sample_len": 4, "acc,none": 0.75, "mcc,none": ei.mcc(g, p)}}
            (d / "itaeval.json").write_text(json.dumps({"limit": None, "results": results}))
            self.assertEqual(len(ap.load_run(d)["xcopa_it"]), 4)
            results["xcopa_it"]["acc,none"] = 0.5
            (d / "itaeval.json").write_text(json.dumps({"limit": None, "results": results}))
            with self.assertRaises(ValueError):
                ap.load_run(d)
            summary["limit"] = 20
            (d / "items_ita_summary.json").write_text(json.dumps(summary))
            with self.assertRaises(ValueError):
                ap.load_run(d)


if __name__ == "__main__":
    unittest.main()
