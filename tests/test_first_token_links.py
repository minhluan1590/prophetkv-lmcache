"""CPU tests for bench/first_token_links.py."""

import io
import json
import pathlib
import tempfile
import unittest
from contextlib import redirect_stdout

from bench.first_token_links import (
    main,
    pair_rows,
    pearson,
    print_report,
    spearman,
    summarize_pair,
    table,
)


def _probe(idx, top1_full, top1_pkv, gold_full, gold_pkv):
    return {"index": idx, "modes": {
        "full": {"top1": top1_full, "gold_prob": gold_full},
        "prophetkv": {"top1": top1_pkv, "gold_prob": gold_pkv}}}


def _eval(idx, f1_full, f1_pkv):
    return {"index": idx, "modes": {
        "full": {"f1": f1_full}, "prophetkv": {"f1": f1_pkv}}}


class TestCorrelations(unittest.TestCase):
    def test_pearson_perfect_positive_and_negative(self):
        self.assertAlmostEqual(pearson([1, 2, 3], [2, 4, 6]), 1.0)
        self.assertAlmostEqual(pearson([1, 2, 3], [6, 4, 2]), -1.0)

    def test_pearson_zero_variance_is_none(self):
        self.assertIsNone(pearson([1, 1, 1], [1, 2, 3]))
        self.assertIsNone(pearson([1], [1]))

    def test_spearman_monotone_nonlinear_is_one(self):
        self.assertAlmostEqual(spearman([1, 2, 3, 4], [1, 4, 9, 16]), 1.0)

    def test_spearman_with_ties(self):
        r = spearman([1, 1, 2, 3], [1, 2, 3, 4])
        self.assertGreater(r, 0.8)
        self.assertLessEqual(r, 1.0)


class TestRowsAndSummary(unittest.TestCase):
    def test_pair_rows_skip_missing_and_index_mismatch(self):
        probe = [_probe(0, 1, 1, 0.5, 0.4), _probe(1, 2, 3, 0.2, 0.6), _probe(2, 1, 1, None, 0.3)]
        ev = [_eval(0, 0.5, 0.5), _eval(1, 0.0, 1.0), _eval(5, 1.0, 0.0)]
        rows = pair_rows(probe, ev, "full", "prophetkv")
        self.assertEqual(len(rows), 2)
        self.assertAlmostEqual(rows[0]["dF1"], 0.0)
        self.assertAlmostEqual(rows[1]["dF1"], -1.0)
        self.assertAlmostEqual(rows[1]["dgold"], -0.4)
        self.assertTrue(rows[0]["agree"])
        self.assertFalse(rows[1]["agree"])

    def test_summarize_splits_by_agreement(self):
        rows = [
            {"dF1": 0.0, "dgold": 0.1, "agree": True},
            {"dF1": 1.0, "dgold": 0.4, "agree": False},
            {"dF1": -1.0, "dgold": -0.2, "agree": False},
        ]
        s = summarize_pair(rows)
        self.assertEqual(s["n"], 3)
        self.assertEqual(s["n_agree"], 1)
        self.assertAlmostEqual(s["mean_dF1_top1_agree"], 0.0)
        self.assertEqual(s["n_differ"], 2)
        self.assertAlmostEqual(s["mean_dF1_top1_differ"], 0.0)

    def test_table_has_pairs_and_rounded_values(self):
        probe = [_probe(i, 1, 1 if i % 2 else 2, 0.1 * i, 0.2 * i) for i in range(4)]
        ev = [_eval(i, 0.1 * i, 0.1 * i + 0.05 * i) for i in range(4)]
        t = table(probe, ev)
        self.assertIn("prophetkv vs full", t)
        self.assertNotIn("cacheblend vs full", t)
        v = t["prophetkv vs full"]
        self.assertEqual(v["n"], 4)
        self.assertIsNotNone(v["pearson_dF1_dgold"])


class TestCLI(unittest.TestCase):
    def test_main_writes_json(self):
        probe = {"examples": [_probe(i, 1, 1, 0.1 * i, 0.3 * i) for i in range(5)]}
        ev = {"examples": [_eval(i, 0.0, 0.1 * i) for i in range(5)]}
        with tempfile.TemporaryDirectory() as d:
            pp = pathlib.Path(d) / "probe.json"
            ep = pathlib.Path(d) / "eval.json"
            out = pathlib.Path(d) / "links.json"
            pp.write_text(json.dumps(probe))
            ep.write_text(json.dumps(ev))
            with redirect_stdout(io.StringIO()):
                rc = main(["--probe", str(pp), "--eval", str(ep), "--out", str(out)])
            self.assertEqual(rc, 0)
            r = json.loads(out.read_text())
            self.assertEqual(r["n"], 5)
            self.assertAlmostEqual(r["pairs"]["prophetkv vs full"]["pearson_dF1_dgold"], 1.0)

    def test_print_report_runs(self):
        buf = io.StringIO()
        with redirect_stdout(buf):
            print_report({"prophetkv vs full": {
                "n": 2, "pearson_dF1_dgold": 0.5, "spearman_dF1_dgold": 0.5,
                "mean_dF1": 0.0, "n_agree": 1, "mean_dF1_top1_agree": 0.0,
                "n_differ": 1, "mean_dF1_top1_differ": 0.0}})
        self.assertIn("pearson(dF1, dgold)", buf.getvalue())


if __name__ == "__main__":
    unittest.main()
