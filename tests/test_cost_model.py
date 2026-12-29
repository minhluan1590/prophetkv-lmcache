"""Tests for bench/cost_model.py (analytic token-row and attention-pair counts)."""

import io
import sys
import unittest
from contextlib import redirect_stdout
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from bench import cost_model as cm  # noqa: E402


class TestFullAndNaive(unittest.TestCase):
    def test_full_cost(self):
        c = cm.full_cost(3, 16, 5)
        self.assertEqual(c["rows"], 3 * 21)
        self.assertEqual(c["pairs"], 3 * (21 * 22 // 2))

    def test_naive_cost(self):
        c = cm.naive_cost(3, 16, 5)
        self.assertEqual(c["rows"], 3 * 5)
        self.assertEqual(c["pairs"], 3 * (5 * 16 + 5 * 6 // 2))

    def test_relative_full_is_one(self):
        f = cm.full_cost(4, 10, 3)
        r = cm.relative(f, f)
        self.assertEqual(r, {"rows_frac": 1.0, "pairs_frac": 1.0})


class TestProphetKV(unittest.TestCase):
    def test_p1_equals_full_pairs_plus_query_pass(self):
        L, C, Q = 3, 16, 5
        full = cm.full_cost(L, C, Q)
        c = cm.prophetkv_cost(L, C, Q, 1.0)
        self.assertEqual(c["rows"], full["rows"] + L * Q)
        self.assertEqual(c["pairs"], full["pairs"] + L * (Q * C + Q * (Q + 1) // 2))

    def test_p0_is_two_query_passes(self):
        c = cm.prophetkv_cost(3, 16, 5, 0.0)
        n = cm.naive_cost(3, 16, 5)
        self.assertEqual(c["rows"], 2 * n["rows"])
        self.assertEqual(c["pairs"], 2 * n["pairs"])

    def test_uniform_assumption_matches_hand_calculation(self):
        # C=16, p=0.25 -> n=4; mean pairs per selected row = (C+1)/2 = 8.5
        c = cm.prophetkv_cost(3, 16, 5, 0.25)
        self.assertEqual(c["rows"], 3 * (5 + 4 + 5))
        self.assertEqual(c["pairs"], 3 * (95 + 4 * 17 / 2 + 95))

    def test_selected_explicit(self):
        # C=10, Q=2, L=1, p=0.2 -> n=2, selected [0, 1]: pairs 1 + 2 = 3
        c = cm.prophetkv_cost(1, 10, 2, 0.2, selected=[0, 1])
        self.assertEqual(c["stage1_rows"], 2)
        self.assertEqual(c["stage2_rows"], 4)
        self.assertEqual(c["rows"], 6)
        self.assertEqual(c["pairs"], 23 + (3 + 23))  # stage1 + stage2

    def test_selected_validation(self):
        with self.assertRaises(ValueError):
            cm.prophetkv_cost(1, 10, 2, 0.2, selected=[0, 1, 2])
        with self.assertRaises(ValueError):
            cm.prophetkv_cost(1, 10, 2, 0.2, selected=[0, 10])
        with self.assertRaises(ValueError):
            cm.prophetkv_cost(1, 10, 2, 0.2, selected=[-1, 0])

    def test_mean_pos_selected_pairs(self):
        # C=16, p=0.25 -> n=4; mean selected index 8.0 -> 4 * 9 = 36 pairs
        c = cm.prophetkv_cost(3, 16, 5, 0.25, mean_pos=8.0)
        self.assertEqual(c["pairs"], 3 * (95 + 4 * 9.0 + 95))
        c2 = cm.cacheblend_cost(3, 16, 5, 0.25, check_layer=1, mean_pos=8.0)
        self.assertEqual(c2["pairs"], 231 + 2 * (4 * 9.0 + 95))
        # mean_pos = (C - 1) / 2 reproduces the uniform-spread assumption
        self.assertAlmostEqual(cm._selected_pairs(16, 4, mean_pos=7.5),
                               cm._selected_pairs(16, 4))

    def test_mean_pos_validation_and_exclusivity(self):
        with self.assertRaises(ValueError):
            cm.prophetkv_cost(1, 10, 2, 0.2, selected=[0, 1], mean_pos=5.0)
        for bad in (-0.5, 10.0, float("nan")):
            with self.assertRaises(ValueError):
                cm.prophetkv_cost(1, 10, 2, 0.2, mean_pos=bad)
        with self.assertRaises(ValueError):
            cm.cacheblend_cost(1, 10, 2, 0.2, check_layer=0, mean_pos=-1.0)

    def test_rows_monotone_in_p(self):
        rows = [cm.prophetkv_cost(4, 100, 5, p)["rows"] for p in (0.0, 0.1, 0.2, 0.5, 1.0)]
        self.assertEqual(rows, sorted(rows))
        self.assertEqual(len(set(rows)), len(rows))


class TestCacheBlend(unittest.TestCase):
    def test_hand_computed_check_layer_one(self):
        # L=3, C=16, Q=5, ratio 0.25 -> n=4, check_layer=1
        c = cm.cacheblend_cost(3, 16, 5, 0.25, check_layer=1)
        self.assertEqual(c["rows"], 21 + 2 * 9)
        self.assertEqual(c["pairs"], 231 + 2 * (34 + 95))

    def test_check_layer_zero_and_last(self):
        c0 = cm.cacheblend_cost(3, 16, 5, 0.25, check_layer=0)
        self.assertEqual(c0["rows"], 3 * 9)
        cl = cm.cacheblend_cost(3, 16, 5, 0.25, check_layer=2)
        self.assertEqual(cl["rows"], 2 * 21 + 9)

    def test_check_layer_out_of_range(self):
        with self.assertRaises(ValueError):
            cm.cacheblend_cost(3, 16, 5, 0.25, check_layer=3)
        with self.assertRaises(ValueError):
            cm.cacheblend_cost(3, 16, 5, 0.25, check_layer=-1)

    def test_ratio_one_is_full_prompt_rows_all_layers(self):
        c = cm.cacheblend_cost(3, 16, 5, 1.0, check_layer=1)
        self.assertEqual(c["rows"], 3 * 21)


class Test3BSizedExample(unittest.TestCase):
    """The shape of the benchmark (L=36, C=5954, Q=45, p=0.2, cl=1):
    ProphetKV's token-rows and attention pairs are both below CacheBlend's,
    and both sit near the 20 % recompute budget rather than near zero (a
    selected row attends to every earlier column)."""

    def test_ordering_and_fractions(self):
        L, C, Q, p = 36, 5954, 45, 0.2
        full = cm.full_cost(L, C, Q)
        pkv = cm.prophetkv_cost(L, C, Q, p)
        cb = cm.cacheblend_cost(L, C, Q, p, check_layer=1)
        self.assertLess(pkv["rows"], cb["rows"])
        self.assertLess(cb["rows"], full["rows"])
        self.assertLess(pkv["pairs"], cb["pairs"])
        self.assertLess(cb["pairs"], full["pairs"])
        self.assertLess(pkv["rows"] / full["rows"], 0.25)
        self.assertLess(pkv["pairs"] / full["pairs"], 0.30)
        # ... and both are far below a full prefill
        self.assertGreater(pkv["pairs"] / full["pairs"], 0.15)


class TestCli(unittest.TestCase):
    def test_main_prints_table(self):
        buf = io.StringIO()
        with redirect_stdout(buf):
            rc = cm.main(["--L", "4", "--C", "100", "--Q", "10", "--p", "0.2"])
        self.assertEqual(rc, 0)
        out = buf.getvalue()
        self.assertIn("| full prefill |", out)
        self.assertIn("| ProphetKV |", out)
        self.assertIn("| CacheBlend |", out)
        self.assertIn("%", out)


if __name__ == "__main__":
    unittest.main()
