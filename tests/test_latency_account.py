"""Unit tests for bench/latency.py: latency accounting from stored sec_mode fields."""

import contextlib
import io
import json
import pathlib
import tempfile
import unittest

from bench.latency import account, main, percentile


def synthetic(rows=None, with_chunks=True):
    """rows: list of (full, naive, cacheblend, prophetkv, chunks_sec)."""
    if rows is None:
        rows = [(0.5, 0.1, 0.3, 0.25, 1.0), (0.6, 0.2, 0.4, 0.35, 1.2)]
    ex = []
    for full, naive, cb, pkv, ch in rows:
        rec = {"C": 100, "Q": 10, "modes": {
            "full": {"sec_mode": full, "sec_gen": 0.1},
            "naive": {"sec_mode": naive, "sec_gen": 0.2},
            "cacheblend": {"sec_mode": cb, "sec_gen": 0.3},
            "prophetkv": {"sec_mode": pkv, "sec_gen": 0.4},
        }}
        if with_chunks:
            rec["chunks_sec"] = ch
        ex.append(rec)
    return {"model": "toy", "n": len(ex), "examples": ex}


class TestPercentile(unittest.TestCase):
    def test_linear_interpolation(self):
        xs = [4, 1, 3, 2]
        self.assertEqual(percentile(xs, 0.0), 1.0)
        self.assertEqual(percentile(xs, 1.0), 4.0)
        self.assertEqual(percentile(xs, 0.5), 2.5)
        self.assertAlmostEqual(percentile([1, 2, 3, 4, 5], 0.9), 4.6)
        self.assertEqual(percentile([7.0], 0.9), 7.0)

    def test_invalid(self):
        with self.assertRaises(ValueError):
            percentile([], 0.5)
        with self.assertRaises(ValueError):
            percentile([1.0], 1.5)
        with self.assertRaises(ValueError):
            percentile([1.0], -0.1)


class TestAccount(unittest.TestCase):
    def test_means_medians_ratios(self):
        acc = account(synthetic(), warmup=0)
        self.assertEqual(acc["model"], "toy")
        self.assertEqual(acc["n"], 2)
        by = {r["mode"]: r for r in acc["modes"]}
        self.assertEqual([r["mode"] for r in acc["modes"]],
                         ["full", "naive", "cacheblend", "prophetkv"])
        self.assertAlmostEqual(by["full"]["sec_mode_mean"], 0.55)
        self.assertAlmostEqual(by["full"]["sec_mode_median"], 0.55)
        self.assertAlmostEqual(by["full"]["sec_mode_p90"], 0.59)
        self.assertAlmostEqual(by["naive"]["sec_mode_mean"], 0.15)
        self.assertAlmostEqual(by["cacheblend"]["sec_mode_mean"], 0.35)
        self.assertAlmostEqual(by["prophetkv"]["sec_mode_mean"], 0.30)
        self.assertAlmostEqual(by["full"]["ratio_to_full"], 1.0)
        self.assertAlmostEqual(by["naive"]["ratio_to_full"], 0.15 / 0.55)
        self.assertAlmostEqual(by["prophetkv"]["ratio_to_full"], 0.30 / 0.55)
        self.assertAlmostEqual(by["prophetkv"]["sec_gen_mean"], 0.4)
        self.assertAlmostEqual(by["prophetkv"]["sec_total_mean"], 0.70)
        self.assertAlmostEqual(by["prophetkv"]["mode_share_of_total"], 0.30 / 0.70)

    def test_chunks_and_breakeven(self):
        acc = account(synthetic(), warmup=0)
        ch = acc["chunks"]
        self.assertEqual(ch["n"], 2)
        self.assertAlmostEqual(ch["mean"], 1.1)
        self.assertAlmostEqual(ch["median"], 1.1)
        self.assertAlmostEqual(ch["p90"], 1.18)
        self.assertAlmostEqual(ch["ratio_to_full_sec_mode"], 1.1 / 0.55)
        be = acc["breakeven_queries"]
        self.assertAlmostEqual(be["naive"], 1.1 / 0.4)
        self.assertAlmostEqual(be["cacheblend"], 1.1 / 0.2)
        self.assertAlmostEqual(be["prophetkv"], 1.1 / 0.25)

    def test_mode_slower_than_full_has_no_breakeven(self):
        rows = [(0.5, 0.1, 0.3, 0.7, 1.0), (0.6, 0.2, 0.4, 0.8, 1.2)]
        be = account(synthetic(rows), warmup=0)["breakeven_queries"]
        self.assertIsNone(be["prophetkv"])
        self.assertAlmostEqual(be["cacheblend"], 1.1 / 0.2)

    def test_missing_full_mode_leaves_ratios_none(self):
        data = {"model": "toy", "examples": [
            {"C": 10, "Q": 5, "chunks_sec": 0.5,
             "modes": {"prophetkv": {"sec_mode": 0.2, "sec_gen": 0.1}}},
        ]}
        acc = account(data, warmup=0)
        self.assertEqual([r["mode"] for r in acc["modes"]], ["prophetkv"])
        self.assertIsNone(acc["modes"][0]["ratio_to_full"])
        self.assertIsNone(acc["chunks"]["ratio_to_full_sec_mode"])
        self.assertEqual(acc["breakeven_queries"], {})

    def test_missing_chunks_leaves_chunks_none(self):
        acc = account(synthetic(with_chunks=False), warmup=0)
        self.assertIsNone(acc["chunks"])
        self.assertEqual(acc["breakeven_queries"], {})

    def test_no_timing_fields_raises(self):
        data = {"model": "toy", "examples": [
            {"modes": {"full": {"f1": 0.5}}},
        ]}
        with self.assertRaisesRegex(ValueError, "no sec_mode"):
            account(data, warmup=0)

    def test_no_examples_raises(self):
        with self.assertRaises(ValueError):
            account({"examples": []})

    def test_main_prints_and_writes_json(self):
        with tempfile.TemporaryDirectory() as td:
            src = pathlib.Path(td) / "result.json"
            out = pathlib.Path(td) / "acc.json"
            src.write_text(json.dumps(synthetic()))
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                rc = main([str(src), "--json", str(out), "--warmup", "0"])
            self.assertEqual(rc, 0)
            text = buf.getvalue()
            self.assertIn("Latency accounting — toy, n=2", text)
            self.assertIn("Break-even queries per document set", text)
            self.assertEqual(json.loads(out.read_text()), account(synthetic(), warmup=0))


class TestWarmup(unittest.TestCase):
    def test_default_skips_first_example(self):
        acc = account(synthetic())  # default warmup=1
        self.assertEqual(acc["n"], 1)
        self.assertEqual(acc["warmup_skipped"], 1)
        by = {r["mode"]: r for r in acc["modes"]}
        self.assertAlmostEqual(by["full"]["sec_mode_mean"], 0.6)
        self.assertAlmostEqual(by["naive"]["sec_mode_mean"], 0.2)
        self.assertAlmostEqual(by["prophetkv"]["sec_mode_mean"], 0.35)
        self.assertAlmostEqual(acc["chunks"]["mean"], 1.2)

    def test_warmup_zero_keeps_everything(self):
        acc = account(synthetic(), warmup=0)
        self.assertEqual(acc["n"], 2)
        self.assertEqual(acc["warmup_skipped"], 0)
        self.assertAlmostEqual(acc["modes"][0]["sec_mode_mean"], 0.55)

    def test_warmup_bounds(self):
        with self.assertRaisesRegex(ValueError, "warmup must be >= 0"):
            account(synthetic(), warmup=-1)
        with self.assertRaisesRegex(ValueError, "leaves no examples"):
            account(synthetic(), warmup=2)

    def test_cli_warmup_flag(self):
        with tempfile.TemporaryDirectory() as td:
            src = pathlib.Path(td) / "result.json"
            out = pathlib.Path(td) / "acc.json"
            src.write_text(json.dumps(synthetic()))
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                rc = main([str(src), "--json", str(out), "--warmup", "0"])
            self.assertEqual(rc, 0)
            self.assertIn("n=2", buf.getvalue())
            self.assertEqual(json.loads(out.read_text())["warmup_skipped"], 0)
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                main([str(src)])
            self.assertIn("skipped first 1 example", buf.getvalue())
            self.assertIn("n=1", buf.getvalue())


if __name__ == "__main__":
    unittest.main()
