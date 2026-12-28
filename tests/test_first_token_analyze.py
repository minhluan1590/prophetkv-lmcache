"""CPU tests for bench/first_token_analyze.py: paired metric comparisons on
first-token probe records."""

import json
import pathlib
import tempfile
import unittest
from contextlib import redirect_stdout
import io

from bench.first_token_analyze import main, paired_metric, print_report, table


def _rec(gp_full, gp_pkv, top1_full=7, top1_pkv=7):
    return {
        "gold_ids": [7],
        "modes": {
            "full": {"top1": top1_full, "top1_prob": 0.6, "entropy": 1.0,
                     "gold_prob": gp_full, "gold_rank": 0},
            "prophetkv": {"top1": top1_pkv, "top1_prob": 0.4, "entropy": 1.5,
                          "gold_prob": gp_pkv, "gold_rank": 0},
        },
    }


class TestPairedMetric(unittest.TestCase):
    def test_mean_difference_and_counts(self):
        recs = [_rec(0.5, 0.4), _rec(0.2, 0.6), _rec(0.3, 0.3)]
        res = paired_metric(recs, "prophetkv", "full", "gold_prob", n_boot=200)
        self.assertEqual(res["n"], 3)
        self.assertAlmostEqual(res["mean"], ((0.4 - 0.5) + (0.6 - 0.2) + 0) / 3, places=6)
        self.assertEqual((res["wins"], res["losses"], res["ties"]), (1, 1, 1))
        self.assertIn("sign_p", res)

    def test_missing_values_are_skipped(self):
        recs = [_rec(0.5, 0.4), _rec(None, 0.6), _rec(0.3, None)]
        res = paired_metric(recs, "prophetkv", "full", "gold_prob", n_boot=200)
        self.assertEqual(res["n"], 1)
        self.assertAlmostEqual(res["mean"], -0.1, places=6)

    def test_no_shared_values_returns_none(self):
        recs = [_rec(None, 0.6)]
        self.assertIsNone(paired_metric(recs, "prophetkv", "full", "gold_prob", n_boot=100))


class TestTableAndMain(unittest.TestCase):
    def test_table_has_three_metrics_and_summary(self):
        recs = [_rec(0.5, 0.4), _rec(0.2, 0.6), _rec(0.3, 0.3)]
        t = table(recs, n_boot=100)
        self.assertEqual(set(t["metrics"]), {"gold_prob", "top1_prob", "entropy"})
        gp = t["metrics"]["gold_prob"]
        self.assertEqual(len(gp), 1)
        self.assertEqual((gp[0]["a"], gp[0]["b"]), ("prophetkv", "full"))
        self.assertEqual(t["summary"]["n"], 3)

    def test_entropy_difference_sign(self):
        recs = [_rec(0.5, 0.4)]
        res = paired_metric(recs, "prophetkv", "full", "entropy", n_boot=50)
        self.assertAlmostEqual(res["mean"], 0.5, places=6)

    def test_print_report_and_json_output(self):
        recs = [_rec(0.5, 0.4), _rec(0.2, 0.6), _rec(0.3, 0.3), _rec(0.1, 0.2)]
        buf = io.StringIO()
        with redirect_stdout(buf):
            print_report(recs, n_boot=100)
        out = buf.getvalue()
        self.assertIn("first-token probe — n=4", out)
        self.assertIn("gold_prob", out)
        self.assertIn("prophetkv − full", out)
        with tempfile.TemporaryDirectory() as d:
            p = pathlib.Path(d) / "probe.json"
            p.write_text(json.dumps({"examples": recs}))
            j = pathlib.Path(d) / "tables.json"
            with redirect_stdout(io.StringIO()):
                rc = main([str(p), "--n-boot", "50", "--json", str(j)])
            self.assertEqual(rc, 0)
            t = json.loads(j.read_text())
            self.assertEqual(t["summary"]["n"], 4)


class TestFindingsRow(unittest.TestCase):
    def test_signs_rounding_and_labels(self):
        from bench.first_token_analyze import findings_row
        res = {"mean": -0.031345666, "se": 0.0086215, "t": 3.2982, "p": 0.0009728,
               "ci_low": -0.047838, "ci_high": 0.015319, "wins": 58, "losses": 92,
               "ties": 0, "sign_p": 0.000277}
        cells = findings_row("cacheblend", "full", "gold_prob", res)
        self.assertEqual(cells, ["CacheBlend \u2212 full", "gold prob", "\u22120.0313",
                                 "0.0086", "3.30", "0.001",
                                 "[\u22120.0478, +0.0153]", "58/92/0", "<0.001"])

    def test_negative_t_uses_minus_sign(self):
        from bench.first_token_analyze import findings_row
        res = {"mean": 0.005, "se": 0.004, "t": -1.234, "p": 0.5,
               "ci_low": -0.001, "ci_high": 0.011, "wins": 1, "losses": 2,
               "ties": 3, "sign_p": 0.75}
        cells = findings_row("prophetkv", "cacheblend", "entropy", res)
        self.assertEqual(cells[0], "ProphetKV \u2212 CacheBlend")
        self.assertEqual(cells[1], "entropy")
        self.assertEqual(cells[2], "+0.0050")
        self.assertEqual(cells[4], "\u22121.23")
        self.assertEqual(cells[6], "[\u22120.0010, +0.0110]")
        self.assertEqual(cells[7], "1/2/3")


if __name__ == "__main__":
    unittest.main()
