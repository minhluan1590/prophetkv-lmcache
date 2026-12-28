"""CPU tests for bench/stage1_breakdown.py (parser and summary, no CUDA)."""

import contextlib
import io
import unittest

from bench.stage1_breakdown import SEGMENTS, parse_args, segment_summary


class TestStage1BreakdownCli(unittest.TestCase):
    def test_defaults(self):
        a = parse_args(["--dataset", "d.json"])
        self.assertEqual((a.index, a.warmups, a.repeats), (0, 2, 10))
        self.assertEqual(a.model, "Qwen/Qwen2.5-3B-Instruct")

    def test_segments_list(self):
        self.assertEqual(SEGMENTS, ("setup", "qkv_rope", "kv_cat", "attention",
                                    "alpha", "o_proj", "mlp", "lm_head"))

    def test_overrides(self):
        a = parse_args(["--dataset", "d.json", "--index", "2", "--warmups", "0",
                        "--repeats", "5"])
        self.assertEqual((a.index, a.warmups, a.repeats), (2, 0, 5))

    def test_invalid_repeats_or_warmups_exit(self):
        for bad in (["--repeats", "0"], ["--warmups", "-1"]):
            with contextlib.redirect_stderr(io.StringIO()):
                with self.assertRaises(SystemExit) as cm:
                    parse_args(["--dataset", "d.json", *bad])
            self.assertEqual(cm.exception.code, 2, bad)


class TestSegmentSummary(unittest.TestCase):
    def test_mean_median_p90_per_segment(self):
        samples = {k: [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0] for k in SEGMENTS}
        samples["attention"] = [10.0, 10.0, 10.0]
        s = segment_summary(samples)
        self.assertEqual(sorted(s), sorted(SEGMENTS))
        self.assertEqual(s["alpha"], {"mean_ms": 5.5, "median_ms": 5.5, "p90_ms": 9.1})
        self.assertEqual(s["attention"], {"mean_ms": 10.0, "median_ms": 10.0, "p90_ms": 10.0})

    def test_event_marks_six_per_layer_plus_three(self):
        """The event-record count claimed in FINDINGS: 6 marks per layer
        plus the first, the post-setup and the post-lm_head mark = 6L + 3
        per call (6L + 2 after the first)."""
        import inspect
        import re
        from bench.stage1_breakdown import timed_query_pass
        src = inspect.getsource(timed_query_pass)
        marks = re.findall(r"^\s*mark\(\)\s*$", src, re.M)
        self.assertEqual(len(marks), 9)  # 6 in the layer loop + 3 outside
        self.assertEqual(src.count("for l, layer in enumerate"), 1)

    def test_empty_segment_raises(self):
        samples = {k: [1.0] for k in SEGMENTS}
        samples["lm_head"] = []
        with self.assertRaises(ValueError):
            segment_summary(samples)


if __name__ == "__main__":
    unittest.main()
