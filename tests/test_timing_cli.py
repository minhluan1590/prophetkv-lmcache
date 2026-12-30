"""CLI parsing and sample statistics of bench/timing.py (no CUDA needed)."""

import contextlib
import io
import unittest
from types import SimpleNamespace

from bench.timing import MODES, parse_args, run_metadata, sample_stats
from bench.timing_sync_check import mean_clocks
from bench.timing_sync_check import parse_args as sync_parse


class TestTimingCli(unittest.TestCase):
    def test_defaults(self):
        a = parse_args(["--dataset", "d.json"])
        self.assertEqual(a.modes, ",".join(MODES))
        self.assertEqual(a.p, 0.2)
        self.assertEqual(a.check_layer, 1)
        self.assertEqual(a.n, 3)
        self.assertEqual(a.warmups, 1)
        self.assertEqual(a.repeats, 1)
        self.assertEqual(a.masked_attention, "auto")
        self.assertEqual(a.stage1_attention, "dense")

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

    def test_invalid_start_n_or_modes_exit(self):
        # a negative start sliced from the tail and --n -1 ran all but the
        # last example; unknown or repeated modes ran or overwrote silently
        for bad in (["--start", "-1"], ["--n", "0"], ["--n", "-1"],
                    ["--modes", "full,bogus"], ["--modes", "full,full"], ["--modes", " "]):
            with contextlib.redirect_stderr(io.StringIO()) as err:
                with self.assertRaises(SystemExit) as cm:
                    parse_args(["--dataset", "d.json", *bad])
            self.assertEqual(cm.exception.code, 2, bad)
            self.assertNotEqual(err.getvalue(), "", bad)

    def test_masked_attention_override_and_invalid(self):
        a = parse_args(["--dataset", "d.json", "--masked-attention", "default"])
        self.assertEqual(a.masked_attention, "default")
        a = parse_args(["--dataset", "d.json", "--masked-attention", "auto"])
        self.assertEqual(a.masked_attention, "auto")
        a = parse_args(["--dataset", "d.json", "--masked-attention", "cudnn"])
        self.assertEqual(a.masked_attention, "cudnn")
        with contextlib.redirect_stderr(io.StringIO()):
            with self.assertRaises(SystemExit) as cm:
                parse_args(["--dataset", "d.json", "--masked-attention", "CUDA"])
        self.assertEqual(cm.exception.code, 2)

    def test_invalid_p_or_check_layer_exit(self):
        # the engine raises only when the mode that uses the value runs; the
        # CLI refuses out-of-range values whatever the mode subset
        for bad in (["--p", "-0.1"], ["--p", "1.5"], ["--check-layer", "-1"]):
            with contextlib.redirect_stderr(io.StringIO()) as err:
                with self.assertRaises(SystemExit) as cm:
                    parse_args(["--dataset", "d.json", *bad])
            self.assertEqual(cm.exception.code, 2, bad)
            self.assertNotEqual(err.getvalue(), "", bad)
        for ok in (["--p", "0"], ["--p", "1"], ["--check-layer", "0"]):
            parse_args(["--dataset", "d.json", *ok])

    def test_stage1_attention_override_and_invalid(self):
        self.assertEqual(parse_args(["--dataset", "d.json", "--stage1-attention",
                                     "bf16"]).stage1_attention, "bf16")
        with contextlib.redirect_stderr(io.StringIO()):
            with self.assertRaises(SystemExit) as cm:
                parse_args(["--dataset", "d.json", "--stage1-attention", "fp8"])
        self.assertEqual(cm.exception.code, 2)

    def test_run_metadata_records_cudnn_state_clock_and_load(self):
        # the run-level JSON fields: the option, what became of the cuDNN
        # kernel (None = not tried, True = used, False = rejected), the
        # wall-clock start and the load average at the start.
        eng = SimpleNamespace(masked_attention="cudnn", _cudnn_masked=True)
        self.assertEqual(run_metadata(eng, "2026-12-29T21:30:00+07:00", (5.999, 6.0, 0.251)),
                         {"masked_attention": "cudnn", "cudnn_masked": True,
                          "timestamp": "2026-12-29T21:30:00+07:00",
                          "loadavg": [6.0, 6.0, 0.25]})
        for state in (None, True, False):
            eng = SimpleNamespace(masked_attention="auto", _cudnn_masked=state)
            self.assertIs(run_metadata(eng, "t", (0, 0, 0))["cudnn_masked"], state)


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


class TestSyncCheck(unittest.TestCase):
    def test_mean_clocks(self):
        s = [{"event_ms": 10.0, "call_only_ms": 2.0, "call_plus_sync_ms": 11.0},
             {"event_ms": 12.0, "call_only_ms": 4.0, "call_plus_sync_ms": 13.0}]
        self.assertEqual(mean_clocks(s), {"event_ms": 11.0, "call_only_ms": 3.0,
                                          "call_plus_sync_ms": 12.0})

    def test_defaults_and_repeat_validation(self):
        a = sync_parse(["--dataset", "d.json"])
        self.assertEqual((a.index, a.repeat, a.p, a.check_layer, a.warmups),
                         (0, 5, 0.2, 1, 2))
        for bad in (["--repeat", "0"], ["--warmups", "-1"]):
            with contextlib.redirect_stderr(io.StringIO()):
                with self.assertRaises(SystemExit):
                    sync_parse(["--dataset", "d.json", *bad])


if __name__ == "__main__":
    unittest.main()
