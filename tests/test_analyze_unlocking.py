"""Checks for the pre-registered unlocking analysis (scripts/analyze_unlocking.py)."""
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from analyze_unlocking import analyze_pair  # noqa: E402


def items(pattern: str) -> dict:
    return {str(i): c == "1" for i, c in enumerate(pattern)}


class UnlockingTests(unittest.TestCase):
    def test_groups_rates_and_gap_closure(self):
        # 10 items: 0-3 known (en right, it wrong), 4-7 unknown (both wrong), 8-9 right in both.
        en_before = items("1111000011")
        it_before = items("0000000011")
        it_after = items("1110100011")  # recovers 3/4 known, 1/4 unknown
        r = analyze_pair(en_before, it_before, it_after)
        self.assertEqual((r["known"], r["unknown"]), (4, 4))
        self.assertAlmostEqual(r["recovery_known"], 0.75)
        self.assertAlmostEqual(r["recovery_unknown"], 0.25)
        self.assertAlmostEqual(r["gap_closure"], (0.6 - 0.2) / (0.6 - 0.2))

    def test_large_clear_difference_is_unlocking(self):
        n = 400
        en_before = {str(i): i < n // 2 for i in range(n)}
        it_before = {str(i): False for i in range(n)}
        it_after = {str(i): (i < n // 2 and i % 2 == 0) or (i >= n // 2 and i % 10 == 0) for i in range(n)}
        self.assertEqual(analyze_pair(en_before, it_before, it_after)["verdict"], "unlocking")

    def test_equal_recovery_is_no_difference(self):
        n = 400
        en_before = {str(i): i < n // 2 for i in range(n)}
        it_before = {str(i): False for i in range(n)}
        it_after = {str(i): i % 4 == 0 for i in range(n)}
        self.assertEqual(analyze_pair(en_before, it_before, it_after)["verdict"], "no difference")

    def test_only_shared_items_are_used(self):
        r = analyze_pair(items("1100"), items("0000"), {"0": True, "2": False, "9": True})
        self.assertEqual(r["items"], 2)


if __name__ == "__main__":
    unittest.main()
