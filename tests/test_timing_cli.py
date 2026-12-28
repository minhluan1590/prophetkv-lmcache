"""CLI parsing and sample statistics of bench/timing.py (no CUDA needed)."""

import contextlib
import io
import unittest

from bench.timing import MODES, parse_args, sample_stats


class TestTimingCli(unittest.TestCase):
    def test_defaults(self):
        a = parse_args(["--dataset", "d.json"])
        self.assertEqual(a.modes, ",".join(MODES))
        self.assertEqual(a.p, 0.2)
        self.assertEqual(a.check_layer, 1)
        self.assertEqual(a.n, 3)
        self.assertEqual(a.warmups, 1)
        self.assertEqual(a.repeats, 1)

    def test_overrides(self):
        a = parse_args(["--dataset", "d.json", "--n", "5", "--p", "0.3",
                        "--modes", "prophetkv,full", "--start", "10"])
        self.assertEqual(a.n, 5)
        self.assertEqual(a.p, 0.3)
        self.assertEqual(a.modes, "prophetkv,full")
        self.assertEqual(a.start, 10)

    def test_warmups_and_repeats_overrides(self):
        a = parse_args(["--dataset", "d.json", "--warmups", "2", "--repeats", "20"])
        self.assertEqual((a.warmups, a.repeats), (2, 20))
        a = parse_args(["--dataset", "d.json", "--warmups", "0"])
        self.assertEqual(a.warmups, 0)

    def test_invalid_repeats_or_warmups_exit(self):
        for bad in (["--repeats", "0"], ["--repeats", "-3"], ["--warmups", "-1"]):
            with contextlib.redirect_stderr(io.StringIO()):
                with self.assertRaises(SystemExit) as cm:
                    parse_args(["--dataset", "d.json", *bad])
            self.assertEqual(cm.exception.code, 2, bad)


class TestSampleStats(unittest.TestCase):
    def test_single_sample_is_mean_median_p90(self):
        st = sample_stats([12.5])
        self.assertEqual((st["mean"], st["median"], st["p90"]), (12.5, 12.5, 12.5))

    def test_mean_median_and_linear_p90(self):
        xs = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0]
        st = sample_stats(xs)
        self.assertAlmostEqual(st["mean"], 5.5)
        self.assertAlmostEqual(st["median"], 5.5)
        # linear interpolation between the 9th and 10th of 10 samples (numpy default)
        self.assertAlmostEqual(st["p90"], 9.1)

    def test_empty_raises(self):
        with self.assertRaises(ValueError):
            sample_stats([])


if __name__ == "__main__":
    unittest.main()
