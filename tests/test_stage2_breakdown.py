"""CPU tests for bench/stage2_breakdown.py (parser and summary, no CUDA)."""

import contextlib
import inspect
import io
import unittest
from unittest import mock

import bench.stage2_breakdown as s2b
from bench.stage2_breakdown import SEGMENTS, parse_args, segment_summary


class TestStage2BreakdownCli(unittest.TestCase):
    def test_defaults(self):
        a = parse_args(["--dataset", "d.json"])
        self.assertEqual((a.index, a.p, a.warmups, a.repeats), (0, 0.2, 2, 10))
        self.assertEqual(a.model, "Qwen/Qwen2.5-3B-Instruct")

    def test_segments_list(self):
        self.assertEqual(SEGMENTS, ("setup", "qkv_rope", "kv_scatter", "attention",
                                    "o_proj", "mlp", "lm_head"))

    def test_overrides(self):
        a = parse_args(["--dataset", "d.json", "--index", "2", "--warmups", "0",
                        "--repeats", "5", "--p", "0.3"])
        self.assertEqual((a.index, a.warmups, a.repeats, a.p), (2, 0, 5, 0.3))

    def test_masked_attention_option(self):
        a = parse_args(["--dataset", "d.json"])
        self.assertEqual(a.masked_attention, "auto")
        b = parse_args(["--dataset", "d.json", "--masked-attention", "cudnn"])
        self.assertEqual(b.masked_attention, "cudnn")
        c = parse_args(["--dataset", "d.json", "--masked-attention", "default"])
        self.assertEqual(c.masked_attention, "default")
        with contextlib.redirect_stderr(io.StringIO()):
            with self.assertRaises(SystemExit) as cm:
                parse_args(["--dataset", "d.json", "--masked-attention", "bogus"])
        self.assertEqual(cm.exception.code, 2)

    def test_masked_attention_reaches_blend_engine(self):
        calls = []

        class FakeEngine:
            def __init__(self, model, **kw):
                calls.append((model, kw))

        with mock.patch.object(s2b, "BlendEngine", FakeEngine):
            for choice in ("auto", "cudnn", "default"):
                a = parse_args(["--dataset", "d.json", "--masked-attention", choice])
                s2b.engine_for("m", a.masked_attention)
        self.assertEqual(calls, [("m", {"masked_attention": "auto"}),
                                 ("m", {"masked_attention": "cudnn"}),
                                 ("m", {"masked_attention": "default"})])
        # run() builds the engine only through engine_for(model, args.masked_attention):
        # parse the call so a keyword call or a line wrap still passes, while a
        # revert to BlendEngine(...) or a call that drops the setting fails.
        import ast
        src = inspect.getsource(s2b.run)
        calls = [n for n in ast.walk(ast.parse(src)) if isinstance(n, ast.Call)
                 and isinstance(n.func, ast.Name) and n.func.id == "engine_for"]
        self.assertEqual(len(calls), 1)
        vals = [ast.unparse(a) for a in calls[0].args] + [ast.unparse(k.value) for k in calls[0].keywords]
        self.assertIn("args.masked_attention", vals)
        self.assertNotIn("BlendEngine(", src)

    def test_run_metadata_rounds_loadavg(self):
        m = s2b.run_metadata("2027-01-01T03:20:00+07:00", (3.14159, 4, 5.678))
        self.assertEqual(m, {"timestamp": "2027-01-01T03:20:00+07:00",
                             "loadavg": [3.14, 4.0, 5.68]})
        # run() records the wall-clock start before the model load and stores
        # the two fields in its result: the started and loadavg assignments
        # precede the first from_pretrained call, and the single
        # run_metadata(started, loadavg) call is evaluated in the result dict
        # literal after inference (its **-unpacking sits there)
        import ast
        src = inspect.getsource(s2b.run)
        tree = ast.parse(src)
        calls = [n for n in ast.walk(tree) if isinstance(n, ast.Call)
                 and isinstance(n.func, ast.Name) and n.func.id == "run_metadata"]
        self.assertEqual(len(calls), 1)
        self.assertEqual([ast.unparse(x) for x in calls[0].args], ["started", "loadavg"])
        first_load = min(n.lineno for n in ast.walk(tree) if isinstance(n, ast.Call)
                         and isinstance(n.func, ast.Attribute) and n.func.attr == "from_pretrained")
        assigns = {t.id: n for n in ast.walk(tree) if isinstance(n, ast.Assign)
                   and len(n.targets) == 1 and isinstance(n.targets[0], ast.Name)
                   for t in n.targets}
        self.assertIn("datetime.datetime.now().astimezone().isoformat(timespec='seconds')",
                      ast.unparse(assigns["started"].value))
        self.assertEqual(ast.unparse(assigns["loadavg"].value), "os.getloadavg()")
        self.assertLess(assigns["started"].lineno, first_load)
        self.assertLess(assigns["loadavg"].lineno, first_load)
        self.assertIn("**run_metadata(started, loadavg)", src)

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
        self.assertEqual(s["mlp"], {"mean_ms": 5.5, "median_ms": 5.5, "p90_ms": 9.1})
        self.assertEqual(s["attention"], {"mean_ms": 10.0, "median_ms": 10.0, "p90_ms": 10.0})

    def test_empty_segment_raises(self):
        samples = {k: [1.0] for k in SEGMENTS}
        samples["lm_head"] = []
        with self.assertRaises(ValueError):
            segment_summary(samples)


if __name__ == "__main__":
    unittest.main()
