"""CPU tests for bench/stage_profile.py (parser and summary, no CUDA)."""

import contextlib
import io
import unittest

from bench.stage_profile import STAGES, parse_args, stage_summary


class TestStageProfileCli(unittest.TestCase):
    def test_defaults(self):
        a = parse_args(["--dataset", "d.json"])
        self.assertEqual((a.index, a.p, a.check_layer, a.warmups, a.repeats),
                         (0, 0.2, 1, 2, 10))
        self.assertEqual(a.model, "Qwen/Qwen2.5-3B-Instruct")

    def test_overrides(self):
        a = parse_args(["--dataset", "d.json", "--index", "2", "--warmups", "0",
                        "--repeats", "5", "--p", "0.3"])
        self.assertEqual((a.index, a.warmups, a.repeats, a.p), (2, 0, 5, 0.3))

    def test_invalid_repeats_or_warmups_exit(self):
        for bad in (["--repeats", "0"], ["--warmups", "-1"]):
            with contextlib.redirect_stderr(io.StringIO()):
                with self.assertRaises(SystemExit) as cm:
                    parse_args(["--dataset", "d.json", *bad])
            self.assertEqual(cm.exception.code, 2, bad)


class TestStageSummary(unittest.TestCase):
    def test_mean_median_p90_per_stage(self):
        samples = {k: [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0] for k in STAGES}
        samples["stage2"] = [10.0, 10.0, 10.0]
        s = stage_summary(samples)
        self.assertEqual(sorted(s), sorted(STAGES))
        self.assertEqual(s["query_pass"], {"mean_ms": 5.5, "median_ms": 5.5, "p90_ms": 9.1})
        self.assertEqual(s["stage2"], {"mean_ms": 10.0, "median_ms": 10.0, "p90_ms": 10.0})

    def test_empty_stage_raises(self):
        samples = {k: [1.0] for k in STAGES}
        samples["select"] = []
        with self.assertRaises(ValueError):
            stage_summary(samples)


if __name__ == "__main__":
    unittest.main()
