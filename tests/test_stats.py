"""Tests for bench/stats.py and bench/analyze.py (pure CPU, stdlib)."""

from __future__ import annotations

import io
import json
import math
import pathlib
import sys
import tempfile
import unittest
from contextlib import redirect_stdout

ROOT = pathlib.Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from bench import analyze, stats  # noqa: E402


class TestPairedStats(unittest.TestCase):
    def test_paired_diffs(self):
        self.assertEqual(stats.paired_diffs([3, 5, 4], [1, 1, 2]), [2.0, 4.0, 2.0])

    def test_paired_diffs_length_mismatch_raises(self):
        with self.assertRaises(ValueError):
            stats.paired_diffs([1.0, 2.0], [1.0])

    def test_paired_diffs_empty_raises(self):
        with self.assertRaises(ValueError):
            stats.paired_diffs([], [])

    def test_summarize_known_values(self):
        s = stats.summarize([1.0, 2.0, 3.0])
        self.assertEqual(s["n"], 3)
        self.assertAlmostEqual(s["mean"], 2.0)
        # sample variance = ((1)^2 + 0 + 1)/2 = 1; SE = sqrt(1/3)
        self.assertAlmostEqual(s["se"], math.sqrt(1 / 3))
        self.assertAlmostEqual(s["t"], 2.0 / math.sqrt(1 / 3))
        self.assertAlmostEqual(s["p"], math.erfc(abs(s["t"]) / math.sqrt(2)))

    def test_summarize_n_one(self):
        s = stats.summarize([0.5])
        self.assertEqual(s["n"], 1)
        self.assertEqual(s["mean"], 0.5)
        self.assertIsNone(s["se"])
        self.assertIsNone(s["t"])
        self.assertIsNone(s["p"])

    def test_summarize_constant_differences(self):
        s = stats.summarize([0.1, 0.1, 0.1])
        self.assertEqual(s["se"], 0.0)
        self.assertIsNone(s["t"])
        self.assertIsNone(s["p"])

    def test_summarize_empty_raises(self):
        with self.assertRaises(ValueError):
            stats.summarize([])

    def test_normal_two_sided_p(self):
        self.assertAlmostEqual(stats.normal_two_sided_p(0.0), 1.0)
        self.assertAlmostEqual(stats.normal_two_sided_p(1.959963984540054), 0.05, places=6)
        self.assertAlmostEqual(stats.normal_two_sided_p(-2.0), stats.normal_two_sided_p(2.0))

    def test_bootstrap_is_deterministic_for_a_seed(self):
        d = [0.1, -0.2, 0.4, 0.0, 0.3, 0.2, -0.1, 0.05]
        a = stats.bootstrap_ci(d, n_boot=300, seed=7)
        b = stats.bootstrap_ci(d, n_boot=300, seed=7)
        c = stats.bootstrap_ci(d, n_boot=300, seed=8)
        self.assertEqual(a, b)
        self.assertNotEqual(a, c)

    def test_bootstrap_interval_ordered_and_brackets_mean(self):
        d = [0.1, 0.2, 0.0, 0.3, 0.15, -0.05, 0.25, 0.12]
        lo, hi = stats.bootstrap_ci(d, n_boot=2000, seed=0)
        self.assertLess(lo, hi)
        self.assertLessEqual(lo, stats.mean(d))
        self.assertGreaterEqual(hi, stats.mean(d))

    def test_bootstrap_constant_sample_is_a_point(self):
        lo, hi = stats.bootstrap_ci([0.25] * 10, n_boot=50)
        self.assertAlmostEqual(lo, 0.25)
        self.assertAlmostEqual(hi, 0.25)

    def test_bootstrap_invalid_args(self):
        with self.assertRaises(ValueError):
            stats.bootstrap_ci([])
        with self.assertRaises(ValueError):
            stats.bootstrap_ci([1.0], n_boot=0)
        with self.assertRaises(ValueError):
            stats.bootstrap_ci([1.0], alpha=1.0)

    def test_compare_contains_summary_and_ci(self):
        r = stats.compare([1.0, 2.0, 3.0, 4.0], [0.5, 2.0, 2.5, 3.0], n_boot=200, seed=1)
        self.assertEqual(r["n"], 4)
        self.assertAlmostEqual(r["mean"], 0.5)
        self.assertIn("ci_low", r)
        self.assertIn("ci_high", r)
        self.assertLessEqual(r["ci_low"], r["mean"])
        self.assertGreaterEqual(r["ci_high"], r["mean"])


def _example(i: int, f1s: dict, ems: dict) -> dict:
    modes = {}
    for m, v in f1s.items():
        modes[m] = {"f1": v, "em": ems.get(m, v), "text": "", "sec_mode": 0.0,
                    "sec_gen": 0.0, "selected": (10 if m in ("cacheblend", "prophetkv") else None)}
    return {"C": 100, "Q": 10, "index": i, "modes": modes}


class TestSignTest(unittest.TestCase):
    def test_outcomes_counts(self):
        self.assertEqual(stats.outcomes([0.1, -0.2, 0.0, 0.0, 0.3]),
                         {"wins": 2, "losses": 1, "ties": 2})
        with self.assertRaises(ValueError):
            stats.outcomes([])

    def test_sign_test_known_values(self):
        self.assertEqual(stats.sign_test(0, 0), 1.0)
        self.assertAlmostEqual(stats.sign_test(5, 5), 1.0)
        self.assertAlmostEqual(stats.sign_test(10, 0), 2.0 / 2 ** 10)
        self.assertAlmostEqual(stats.sign_test(0, 10), 2.0 / 2 ** 10)
        # symmetric in wins/losses
        self.assertEqual(stats.sign_test(33, 10), stats.sign_test(10, 33))
        # 33 vs 10 of 43: clearly not balanced
        self.assertLess(stats.sign_test(33, 10), 0.001)
        # one win vs one loss is as balanced as it gets
        self.assertEqual(stats.sign_test(1, 1), 1.0)

    def test_sign_test_invalid(self):
        with self.assertRaises(ValueError):
            stats.sign_test(-1, 2)
        with self.assertRaises(ValueError):
            stats.sign_test(2, -1)

    def test_compare_includes_outcomes(self):
        r = stats.compare([0.5, 0.5, 0.0, 1.0], [0.0, 0.5, 0.0, 0.0], n_boot=50)
        self.assertEqual((r["wins"], r["losses"], r["ties"]), (2, 0, 2))
        self.assertAlmostEqual(r["sign_p"], 2.0 / 2 ** 2)


class TestHolm(unittest.TestCase):
    def test_known_adjustment(self):
        # sorted: 0.01 (x3 = 0.03), 0.03 (x2 = 0.06), 0.04 (x1 = 0.04 -> step-down 0.06)
        self.assertEqual(stats.holm([0.01, 0.04, 0.03]), [0.03, 0.06, 0.06])

    def test_caps_at_one(self):
        self.assertEqual(stats.holm([0.6, 0.9]), [1.0, 1.0])

    def test_single_and_empty(self):
        self.assertEqual(stats.holm([0.04]), [0.04])
        self.assertEqual(stats.holm([]), [])

    def test_none_passes_through_and_is_not_counted(self):
        # family is the two real p-values: 0.01 x2 = 0.02; 0.02 x1 = 0.02
        self.assertEqual(stats.holm([0.02, None, 0.01]), [0.02, None, 0.02])

    def test_monotone_and_never_below_raw(self):
        ps = [0.031, 0.004, 0.25, 0.0041, 0.9, 0.0005, 0.048, 0.12]
        adj = stats.holm(ps)
        # in input order; adjusted is non-decreasing in the raw p-value
        by_raw = [a for _, a in sorted(zip(ps, adj))]
        self.assertEqual(by_raw, sorted(by_raw))
        for a, p in zip(adj, ps):
            self.assertGreaterEqual(a, p)
            self.assertLessEqual(a, 1.0)

    def test_matches_bonferroni_for_the_smallest(self):
        ps = [0.018, 0.096, 0.216, 0.224, 0.233, 0.237, 0.281, 0.62]
        adj = stats.holm(ps)
        self.assertAlmostEqual(adj[0], 8 * 0.018, places=12)  # smallest gets m * p

    def test_tied_p_values(self):
        # every member of a tied block gets the largest multiplier of the block
        # (step-down keeps the running maximum), ties never split a block
        self.assertEqual(stats.holm([0.01, 0.01, 0.01, 0.5]), [0.04, 0.04, 0.04, 0.5])
        self.assertEqual(stats.holm([0.5, 0.5, 0.125]), [1.0, 1.0, 0.375])
        self.assertEqual(stats.holm([0.3, 0.3]), [0.6, 0.6])


class TestAnalyze(unittest.TestCase):
    def setUp(self):
        # 3 examples, two modes only
        self.examples = [
            _example(0, {"full": 0.2, "prophetkv": 0.4}, {"full": 0.0, "prophetkv": 1.0}),
            _example(1, {"full": 0.4, "prophetkv": 0.5}, {"full": 1.0, "prophetkv": 1.0}),
            _example(2, {"full": 0.1, "prophetkv": 0.3}, {"full": 0.0, "prophetkv": 0.0}),
        ]

    def test_summarize_modes(self):
        rows = analyze.summarize_modes(self.examples)
        self.assertEqual([r["mode"] for r in rows], ["full", "prophetkv"])
        pk = next(r for r in rows if r["mode"] == "prophetkv")
        self.assertEqual(pk["n"], 3)
        self.assertAlmostEqual(pk["f1"], (0.4 + 0.5 + 0.3) / 3)
        self.assertAlmostEqual(pk["em"], 2 / 3)
        self.assertEqual(pk["selected"], 10)
        full = next(r for r in rows if r["mode"] == "full")
        self.assertIsNone(full["selected"])

    def test_paired_table_only_complete_pairs(self):
        rows = analyze.paired_table(self.examples, "f1", n_boot=50)
        self.assertEqual(len(rows), 1)
        self.assertEqual((rows[0]["a"], rows[0]["b"]), ("prophetkv", "full"))
        self.assertAlmostEqual(rows[0]["mean"], (0.2 + 0.1 + 0.2) / 3)

    def test_paired_table_drops_rows_missing_a_mode(self):
        partial = {"C": 5, "Q": 1, "index": 9,
                   "modes": {"full": {"f1": 0.5, "em": 0.0}}}
        rows = analyze.paired_table(self.examples + [partial], "f1", n_boot=50)
        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0]["n"], 3)   # only the 3 complete rows

    def test_em_metric_used(self):
        rows = analyze.paired_table(self.examples, "em", n_boot=50)
        # differences: 1.0, 0.0, 0.0 -> mean 1/3
        self.assertAlmostEqual(rows[0]["mean"], 1 / 3)

    def test_main_prints_tables_and_writes_json(self):
        payload = {
            "model": "toy/model", "dataset": "toy.json", "n": 3, "p": 0.2,
            "check_layer": 1, "max_new_tokens": 4, "examples": self.examples,
        }
        with tempfile.TemporaryDirectory() as td:
            src = pathlib.Path(td) / "res.json"
            out = pathlib.Path(td) / "tables.json"
            src.write_text(json.dumps(payload))
            buf = io.StringIO()
            with redirect_stdout(buf):
                rc = analyze.main([str(src), "--n-boot", "50", "--json", str(out)])
            self.assertEqual(rc, 0)
            text = buf.getvalue()
            self.assertIn("| full |", text)
            self.assertIn("prophetkv − full", text)
            self.assertIn("| W/L/T | sign p |", text)
            tables = json.loads(out.read_text())
            self.assertEqual(tables["meta"]["n"], 3)
            self.assertEqual(len(tables["paired"]), 1)

    def test_main_rejects_empty_examples(self):
        with tempfile.TemporaryDirectory() as td:
            src = pathlib.Path(td) / "res.json"
            src.write_text(json.dumps({"examples": []}))
            with self.assertRaises(SystemExit):
                analyze.main([str(src)])


if __name__ == "__main__":
    unittest.main()
