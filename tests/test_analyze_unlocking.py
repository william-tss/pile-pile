"""Checks for the pre-registered unlocking analysis (scripts/analyze_unlocking.py), on synthetic items."""
import json
from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import analyze_unlocking as au  # noqa: E402


def row(correct: bool, margin: float = 0.0, lls=(0.0, -1.0), chars=(1, 1)) -> dict:
    return {"correct": bool(correct), "margin": float(margin), "lls": list(lls), "choice_chars": list(chars)}


def table(rows: dict) -> dict:
    return {k: {"key": k, **v} for k, v in rows.items()}


class ThirdsTests(unittest.TestCase):
    def test_equal_contiguous_thirds_with_ties_broken_by_key(self):
        values = {"a": 0.0, "b": 0.0, "c": -1.0, "d": 2.0, "e": 1.0, "f": 0.0, "g": 5.0}
        parts = au.thirds(sorted(values), values)
        self.assertEqual(parts, [["c", "a", "b"], ["f", "e"], ["d", "g"]])
        self.assertEqual(sorted(len(p) for p in au.thirds([str(i) for i in range(10)], {str(i): i for i in range(10)})),
                         [3, 3, 4])


class StratifiedTests(unittest.TestCase):
    def test_delta_is_the_size_weighted_mean_of_stratum_differences(self):
        strata = [["k1", "k2", "u1", "u2"], ["k3", "u3", "u4", "u5", "u6", "u7"]]
        known, unknown = {"k1", "k2", "k3"}, {"u1", "u2", "u3", "u4", "u5", "u6", "u7"}
        rec = {"k1": True, "k2": False, "u1": False, "u2": False,   # stratum 0: 0.5 - 0.0
               "k3": True, "u3": True, "u4": False, "u5": False, "u6": False, "u7": False}  # 1.0 - 0.2
        r = au.stratified(strata, known, unknown, rec, None, 0)
        self.assertAlmostEqual(r["delta"], 0.4 * 0.5 + 0.6 * 0.8)
        self.assertEqual(r["dropped_strata"], [])

    def test_stratum_without_k_or_u_is_dropped_and_weights_renormalised(self):
        strata = [["k1", "u1"], ["u2", "u3"], ["k2", "u4"]]
        rec = {"k1": True, "u1": False, "u2": True, "u3": True, "k2": False, "u4": False}
        r = au.stratified(strata, {"k1", "k2"}, {"u1", "u2", "u3", "u4"}, rec, None, 0)
        self.assertEqual(r["dropped_strata"], [1])
        self.assertAlmostEqual(r["delta"], 0.5 * 1.0 + 0.5 * 0.0)
        self.assertAlmostEqual(sum(s["weight"] for s in r["strata"]), 1.0)

    def test_bootstrap_interval_is_reproducible_and_covers_a_clear_effect(self):
        rng_data = np.random.default_rng(0)
        keys = [f"i{n}" for n in range(1200)]
        known = set(keys[:600])
        rec = {k: bool(rng_data.random() < (0.6 if k in known else 0.3)) for k in keys}
        strata = [keys[0:200] + keys[600:800], keys[200:400] + keys[800:1000], keys[400:600] + keys[1000:1200]]
        a = au.stratified(strata, known, set(keys) - known, rec, np.random.default_rng(1234), 2000)
        b = au.stratified(strata, known, set(keys) - known, rec, np.random.default_rng(1234), 2000)
        self.assertEqual(a["ci95"], b["ci95"])
        self.assertTrue(a["ci95"][0] > 0.2 and a["ci95"][1] < 0.4)
        self.assertTrue(a["ci95"][0] <= a["ci90"][0] <= a["delta"] <= a["ci90"][1] <= a["ci95"][1])


def task_files(n_strata_items: int = 300):
    """K items sit in the high-margin third, U items spread over all thirds; recovery depends only on
    the Italian margin third (0%, 30%, 90%), so the unadjusted K-U difference is large but the
    stratified delta is 0: the confound the proposal's stratification removes."""
    en0, it0, it1, en1 = {}, {}, {}, {}
    rate = {0: 0.0, 1: 0.3, 2: 0.9}
    n = 0
    for third, (n_k, n_u) in enumerate([(0, 100), (10, 90), (80, 20)]):
        margin = [-3.0, -2.0, -1.0][third]
        for j in range(n_k + n_u):
            key = f"{third}-{j:03d}"
            is_k = j < n_k
            recovered_in_group = j < round(rate[third] * n_k) if is_k else (j - n_k) < round(rate[third] * n_u)
            en0[key] = row(is_k, margin=1.0 + j / 1000 if is_k else -1.0)
            it0[key] = row(False, margin=margin)
            it1[key] = row(recovered_in_group)
            en1[key] = row(is_k and j % 2 == 0)
            n += 1
    # items right in Italian at R0: one stays right, one becomes wrong
    en0["z1"], it0["z1"], it1["z1"], en1["z1"] = row(True), row(True, 1.0), row(True), row(True)
    en0["z2"], it0["z2"], it1["z2"], en1["z2"] = row(False), row(True, 1.0), row(False), row(False)
    return table(en0), table(it0), table(it1), table(en1)


class AnalyzeTaskTests(unittest.TestCase):
    def setUp(self):
        self.en0, self.it0, self.it1, self.en1 = task_files()
        self.r = au.analyze_task(self.en0, self.it0, self.it1, self.en1, "acc", resamples=500, seed=1)

    def test_groups_and_unadjusted_rates(self):
        self.assertEqual((self.r["known"], self.r["unknown"]), (90, 210))
        self.assertAlmostEqual(self.r["recovery_known_unadjusted"], (3 + 72) / 90)
        self.assertAlmostEqual(self.r["recovery_unknown_unadjusted"], (27 + 18) / 210)

    def test_stratification_removes_the_margin_confound(self):
        self.assertAlmostEqual(self.r["delta"], 0.0, places=12)
        self.assertEqual(self.r["dropped_strata"], [0])  # the lowest third has no K item
        self.assertGreater(self.r["recovery_known_unadjusted"] - self.r["recovery_unknown_unadjusted"], 0.5)

    def test_transitions_gap_closure_and_transfer(self):
        t = self.r["transitions"]
        self.assertEqual(t["en_right_it_right"], {"right->right": 1, "right->wrong": 0, "wrong->right": 0,
                                                  "wrong->wrong": 0})
        self.assertEqual(t["en_wrong_it_right"]["right->wrong"], 1)
        self.assertEqual(t["en_right_it_wrong (K)"]["wrong->right"], 75)
        self.assertEqual(sum(sum(g.values()) for g in t.values()), self.r["items"])
        en, before, after = 91 / 302, 2 / 302, (75 + 45 + 1) / 302
        self.assertAlmostEqual(self.r["gap_closure"], (after - before) / (en - before))
        recovered = [k for k in self.en0 if self.en0[k]["correct"] and not self.it0[k]["correct"]
                     and self.it1[k]["correct"]]
        self.assertEqual(self.r["recovered_known"], len(recovered))
        self.assertAlmostEqual(self.r["recovered_known_still_right_in_english"],
                               sum(self.en1[k]["correct"] for k in recovered) / len(recovered))

    def test_dose_response_uses_english_margin_thirds_of_k(self):
        dose = self.r["dose_response"]
        self.assertEqual([d["known"] for d in dose], [30, 30, 30])
        self.assertLessEqual(dose[0]["english_margin_range"][1], dose[1]["english_margin_range"][0])

    def test_only_items_present_in_every_file_are_used(self):
        it1 = dict(self.it1)
        del it1["2-000"]
        r = au.analyze_task(self.en0, self.it0, it1, self.en1, "acc", resamples=10, seed=1)
        self.assertEqual(r["items"], self.r["items"] - 1)


class VerdictTests(unittest.TestCase):
    @staticmethod
    def tasks(hs, arc=(0.0, -0.01, 0.01)):
        make = lambda d, lo, hi: {"delta": d, "ci95": [lo, hi], "ci90": [lo + 0.002, hi - 0.002]}
        return {"hellaswag": make(*hs), "arc_easy": make(*arc)}

    def test_each_branch(self):
        self.assertEqual(au.verdict(self.tasks((0.08, 0.03, 0.13))), "confirmed")
        self.assertEqual(au.verdict(self.tasks((0.05, 0.001, 0.10))), "confirmed")  # exactly 5 points
        self.assertEqual(au.verdict(self.tasks((0.08, 0.03, 0.13), arc=(-0.1, -0.2, -0.01))), "inconclusive")
        self.assertEqual(au.verdict(self.tasks((0.04, 0.01, 0.07))), "inconclusive")  # below 5 points
        self.assertEqual(au.verdict(self.tasks((0.06, -0.01, 0.13))), "inconclusive")  # interval has 0
        self.assertEqual(au.verdict(self.tasks((0.0, -0.03, 0.03))), "refuted")
        self.assertEqual(au.verdict(self.tasks((-0.10, -0.15, -0.05))), "refuted, reversed")
        self.assertEqual(au.verdict(self.tasks((-0.02, -0.04, -0.005))), "refuted, reversed")  # beats "refuted"


class ChoiceAndEndToEndTests(unittest.TestCase):
    def test_choice_uses_the_metric_score_and_first_index_on_ties(self):
        r = row(True, lls=(-10.0, -6.0, -6.0), chars=(10, 2, 3))
        self.assertEqual(au.choice(r, "acc"), 1)
        self.assertEqual(au.choice(r, "acc_norm"), 0)  # scores per character: -1.0, -3.0, -2.0

    def test_end_to_end_with_noise_pilots(self):
        en0, it0, it1, en1 = task_files()
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            dirs = {name: root / name for name in ("r0", "r1", "pa", "pb")}
            for path in dirs.values():
                path.mkdir()
            write = lambda path, task, rows: (path / f"items_{task}.jsonl").write_text(
                "\n".join(json.dumps(v) for v in rows.values()) + "\n")
            pb = {k: dict(v, lls=[-1.0, 0.0]) if k.startswith("2-") else v for k, v in it1.items()}
            for task in ("hellaswag", "arc_easy"):
                write(dirs["r0"], task, en0), write(dirs["r1"], task, en1)
                write(dirs["pa"], task, en1), write(dirs["pb"], task, en1)
            for task in ("hellaswag_ita_mp", "arc_easy_ita_mp"):
                write(dirs["r0"], task, it0), write(dirs["r1"], task, it1)
                write(dirs["pa"], task, it1), write(dirs["pb"], task, pb)
            report = au.analyze(dirs["r0"], dirs["r1"], [dirs["pa"], dirs["pb"]], resamples=200, seed=3)
        hs = report["tasks"]["hellaswag"]
        self.assertEqual(hs["metric"], "acc_norm")
        self.assertAlmostEqual(hs["noise"]["italian_choice_disagreement_all_items"], 100 / 302)
        self.assertAlmostEqual(hs["noise"]["italian_choice_disagreement_k_and_u"], 100 / 300)
        self.assertEqual(len(hs["noise"]["delta_of_each_pilot"]), 2)
        self.assertIn(report["verdict"], {"confirmed", "refuted", "refuted, reversed", "inconclusive"})


if __name__ == "__main__":
    unittest.main()
