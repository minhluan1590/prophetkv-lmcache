"""bench/normal_kernel_pairs.py: rebuild from the stored files, validation, stats."""

import contextlib
import io
import json
import pathlib
import tempfile
import unittest

from bench.normal_kernel_pairs import (MODEL, PS, ROUNDS, _pair_stats, _same_p, build,
                                       parse_args)

ROOT = pathlib.Path(__file__).resolve().parents[1]
RES = ROOT / "bench" / "results"


def _order(i):
    # r1 and r3 run cudnn first, r2 runs default first
    return ("cudnn", "default") if i != 2 else ("default", "cudnn")


def _timing(p, kernel, rnd, cb, pkv, median_cb=None, median_pkv=None, ts="2027-01-01T00:00:00+07:00",
            **over):
    d = {
        "model": MODEL, "dataset": "ds.json", "n": 1, "start": 0, "p": p,
        "check_layer": 1, "warmups": 2, "repeats": 20, "layout": "raw",
        "softmax_domain": "context", "masked_attention": kernel,
        "cudnn_masked": True if kernel == "cudnn" else None,
        "timestamp": ts, "loadavg": [9.0, 9.0, 9.0],
        "torch": "stub", "gpu": "FAKE GPU",
        "summary": {"full": {"mean_ms": 120.0 + rnd},
                    "cacheblend": {"mean_ms": cb}, "prophetkv": {"mean_ms": pkv}},
        "examples": [{"index": 0, "C": 6005, "Q": 45,
                      "modes": {"cacheblend": {"median_ms": cb if median_cb is None else median_cb},
                                "prophetkv": {"median_ms": pkv if median_pkv is None else median_pkv}}}],
    }
    d.update(over)
    return d


def _write_fixture(td: pathlib.Path, mutate=None, suffix="normalpair"):
    """A minimal valid res_dir: the 18 pair files (timestamps in the planned
    run order), the earlier files the comparison reads, and the probe with
    num_layers."""
    files = {}
    n = 0
    for p in PS:
        for i in ROUNDS:
            for k in _order(i):
                ts = f"2027-01-01T00:{n:02d}:00+07:00"
                n += 1
                files[f"timing_0.5b_n1_p{p:g}_{suffix}_{k}_r{i}.json"] = _timing(
                    p, k, i,
                    30.0 if k == "cudnn" else 28.0, 33.0 if k == "cudnn" else 31.0,
                    29.5 if k == "cudnn" else 27.0, 32.5 if k == "cudnn" else 30.0, ts=ts)
        for name, ma in (("auto", "auto"), ("default_attn", "default")):
            files[f"timing_0.5b_n1_p{p:g}_{name}.json"] = {
                "masked_attention": ma,
                "summary": {"full": {"mean_ms": 150.0}, "cacheblend": {"mean_ms": 20.0},
                            "prophetkv": {"mean_ms": 25.0}},
            }
    files["lowp_kernel_pairs_0.5b.json"] = {
        "paired_differences": {f"{p:g}": {"cacheblend": {"default_minus_cudnn_ms": -1.0},
                                          "prophetkv": {"default_minus_cudnn_ms": -0.5}}
                               for p in PS}}
    probe = {"dataset": "ds.json", "query": 45,
             "models": {"m": {"model": MODEL, "num_layers": 24}}}
    if mutate:
        mutate(files, probe)
    for name, obj in files.items():
        (td / name).write_text(json.dumps(obj))
    (td / "probe.json").write_text(json.dumps(probe))
    return td / "probe.json"


class TestNormalKernelPairs(unittest.TestCase):
    def test_cli_defaults(self):
        a = parse_args([])
        self.assertTrue(a.res_dir.endswith("bench/results"))
        self.assertEqual(a.check_layer, 1)
        self.assertEqual(a.suffix, "normalpair")
        self.assertEqual(a.out, "")
        self.assertEqual(parse_args(["--suffix", "normalspeed"]).suffix, "normalspeed")

    def test_build_on_a_synthetic_fixture(self):
        with tempfile.TemporaryDirectory() as td:
            probe = _write_fixture(pathlib.Path(td))
            res = build(pathlib.Path(td), probe, 1)
        self.assertEqual((res["C"], res["Q"], res["num_layers"], res["check_layer"],
                          res["suffix"]), (6005, 45, 24, 1, "normalpair"))
        self.assertEqual(len(res["files"]), 18)
        self.assertEqual(len(res["points"]), 18)
        # r1 order cudnn,default; r2 default,cudnn; r3 cudnn,default; timestamps ascending
        self.assertEqual([res["pairs"]["0.02"][i]["order"] for i in range(3)],
                         ["cudnn,default", "default,cudnn", "cudnn,default"])
        stamps = [pt["timestamp"] for pt in res["points"]]
        self.assertEqual(stamps, sorted(stamps))
        # every default run is 2 ms faster on CacheBlend and ProphetKV
        for p in PS:
            q = res["paired"][f"{p:g}"]
            self.assertEqual(q["selected"], {0.02: 120, 0.05: 300, 0.1: 600}[p])
            for r in ("cacheblend", "prophetkv"):
                self.assertEqual(q[r]["diffs_ms"], [-2.0, -2.0, -2.0])
                self.assertEqual(q[r]["mean_ms"], -2.0)
                self.assertTrue(q[r]["all_negative"])
                self.assertFalse(q[r]["all_positive"])
                self.assertEqual(q[r]["median_diffs_ms"], [-2.5, -2.5, -2.5])
                self.assertEqual(q[r]["median_mean_ms"], -2.5)
        self.assertEqual(res["session"]["full_ms_min"], 121.0)
        self.assertEqual(res["session"]["full_ms_max"], 123.0)
        self.assertEqual((res["session"]["loadavg_min"], res["session"]["loadavg_max"]),
                         (9.0, 9.0))
        self.assertEqual(res["session"]["first_timestamp"], "2027-01-01T00:00:00+07:00")
        self.assertEqual(res["session"]["last_timestamp"], "2027-01-01T00:17:00+07:00")
        self.assertEqual(res["earlier"]["round54_loaded_default_minus_cudnn_ms"]["0.02"],
                         {"cacheblend": -1.0, "prophetkv": -0.5})
        self.assertEqual(res["earlier"]["round35_36_pre_switch_default_minus_auto_ms"]["0.05"],
                         {"cacheblend": 0.0, "prophetkv": 0.0,
                          "full_auto_ms": 150.0, "full_default_ms": 150.0})

    def test_validation_refuses_inconsistent_files(self):
        def wrong_ma(files, probe):
            files["timing_0.5b_n1_p0.05_normalpair_default_r2.json"]["masked_attention"] = "auto"
        with tempfile.TemporaryDirectory() as td:
            probe = _write_fixture(pathlib.Path(td), wrong_ma)
            with self.assertRaisesRegex(ValueError, "expected .*got"):
                build(pathlib.Path(td), probe, 1)

        def wrong_cudnn(files, probe):
            files["timing_0.5b_n1_p0.1_normalpair_cudnn_r3.json"]["cudnn_masked"] = None
        with tempfile.TemporaryDirectory() as td:
            probe = _write_fixture(pathlib.Path(td), wrong_cudnn)
            with self.assertRaisesRegex(ValueError, "cudnn_masked None != True"):
                build(pathlib.Path(td), probe, 1)

        def wrong_p(files, probe):
            files["timing_0.5b_n1_p0.02_normalpair_cudnn_r1.json"]["p"] = 0.05
        with tempfile.TemporaryDirectory() as td:
            probe = _write_fixture(pathlib.Path(td), wrong_p)
            with self.assertRaisesRegex(ValueError, "p 0.05 != 0.02"):
                build(pathlib.Path(td), probe, 1)

        def bool_p(files, probe):
            files["timing_0.5b_n1_p0.02_normalpair_cudnn_r1.json"]["p"] = True
        with tempfile.TemporaryDirectory() as td:
            probe = _write_fixture(pathlib.Path(td), bool_p)
            with self.assertRaisesRegex(ValueError, "p True != 0.02"):
                build(pathlib.Path(td), probe, 1)

        def bad_probe(files, probe):
            probe["query"] = 46
        with tempfile.TemporaryDirectory() as td:
            probe = _write_fixture(pathlib.Path(td), bad_probe)
            with self.assertRaisesRegex(ValueError, "probe query 46 != timing Q 45"):
                build(pathlib.Path(td), probe, 1)

        def drop_one(files, probe):
            del files["timing_0.5b_n1_p0.05_normalpair_cudnn_r2.json"]
        with tempfile.TemporaryDirectory() as td:
            probe = _write_fixture(pathlib.Path(td), drop_one)
            with self.assertRaisesRegex(FileNotFoundError, "missing input file"):
                build(pathlib.Path(td), probe, 1)

        # r2's files swapped in timestamp order (default/cudnn labels reversed)
        def swapped(files, probe):
            a = files["timing_0.5b_n1_p0.02_normalpair_default_r2.json"]
            b = files["timing_0.5b_n1_p0.02_normalpair_cudnn_r2.json"]
            a["timestamp"], b["timestamp"] = b["timestamp"], a["timestamp"]
        with tempfile.TemporaryDirectory() as td:
            probe = _write_fixture(pathlib.Path(td), swapped)
            with self.assertRaisesRegex(ValueError, "stored timestamps do not follow the planned run order"):
                build(pathlib.Path(td), probe, 1)

        def other_gpu(files, probe):
            files["timing_0.5b_n1_p0.1_normalpair_default_r3.json"]["gpu"] = "OTHER GPU"
        with tempfile.TemporaryDirectory() as td:
            probe = _write_fixture(pathlib.Path(td), other_gpu)
            with self.assertRaisesRegex(ValueError, "runs disagree on torch / gpu"):
                build(pathlib.Path(td), probe, 1)

        # a duplicate stored timestamp is refused (ties would hide an order swap)
        def dup_ts(files, probe):
            a = files["timing_0.5b_n1_p0.02_normalpair_cudnn_r1.json"]
            b = files["timing_0.5b_n1_p0.02_normalpair_default_r2.json"]
            b["timestamp"] = a["timestamp"]
        with tempfile.TemporaryDirectory() as td:
            probe = _write_fixture(pathlib.Path(td), dup_ts)
            with self.assertRaisesRegex(ValueError, "stored timestamps are missing or not distinct"):
                build(pathlib.Path(td), probe, 1)

        # a missing (None) timestamp is refused
        def no_ts(files, probe):
            files["timing_0.5b_n1_p0.02_normalpair_default_r1.json"]["timestamp"] = None
        with tempfile.TemporaryDirectory() as td:
            probe = _write_fixture(pathlib.Path(td), no_ts)
            with self.assertRaisesRegex(ValueError, "stored timestamps are missing or not distinct"):
                build(pathlib.Path(td), probe, 1)

        # every run missing gpu is refused, not treated as platform agreement
        def no_gpu(files, probe):
            for f in files.values():
                if "gpu" in f:
                    f["gpu"] = None
        with tempfile.TemporaryDirectory() as td:
            probe = _write_fixture(pathlib.Path(td), no_gpu)
            with self.assertRaisesRegex(ValueError, "runs missing torch / gpu"):
                build(pathlib.Path(td), probe, 1)

        # a suffix that is not a plain word is refused before any file is read,
        # and by the CLI parser
        for bad in ("../up", "a/b", "", "with space", None):
            with self.assertRaisesRegex(ValueError, "invalid suffix"):
                build(pathlib.Path("/nonexistent"), pathlib.Path("/nonexistent/p.json"), 1, bad)
        for bad in ("../up", "a/b", ""):
            with contextlib.redirect_stderr(io.StringIO()):
                with self.assertRaises(SystemExit) as cm:
                    parse_args(["--suffix", bad])
            self.assertEqual(cm.exception.code, 2)

        # --check-layer 2 against files recorded at check_layer 1 is refused
        with tempfile.TemporaryDirectory() as td:
            probe = _write_fixture(pathlib.Path(td))
            with self.assertRaisesRegex(ValueError, "expected .*got"):
                build(pathlib.Path(td), probe, 2)

        # a different suffix is looked up under that file-name tag
        with tempfile.TemporaryDirectory() as td:
            probe = _write_fixture(pathlib.Path(td), suffix="normalspeed")
            self.assertEqual(build(pathlib.Path(td), probe, 1, "normalspeed")["suffix"],
                             "normalspeed")
            with self.assertRaisesRegex(FileNotFoundError, "missing input file"):
                build(pathlib.Path(td), probe, 1)

    def test_pair_stats(self):
        self.assertEqual(_pair_stats([-1.0, 2.0], [1.0, 0.9]),
                         {"diffs_ms": [-1.0, 2.0], "mean_ms": 0.5, "min_ms": -1.0,
                          "max_ms": 2.0, "all_negative": False, "all_positive": False,
                          "ratios_cudnn_default": [1.0, 0.9]})
        self.assertTrue(_pair_stats([1.0, 2.0], [0.9, 0.9])["all_positive"])
        self.assertFalse(_pair_stats([1.0, 2.0], [0.9, 0.9])["all_negative"])
        # the sign flags are read from the unrounded values: -0.004 rounds to -0.0
        # in the listed copy but is still a negative difference
        tiny = _pair_stats([-0.004], [1.0])
        self.assertEqual(tiny["diffs_ms"], [-0.0])
        self.assertTrue(tiny["all_negative"])
        self.assertEqual(tiny["mean_ms"], -0.0)

    def test_same_p_is_strict(self):
        self.assertTrue(_same_p(0.02, 0.02))
        self.assertTrue(_same_p(2, 2.0))
        for bad in (True, False, "0.02", None):
            self.assertFalse(_same_p(bad, 0.02), bad)
        self.assertFalse(_same_p(True, 1.0))
        self.assertFalse(_same_p(False, 0.0))

    def test_stored_reports_rebuild_from_the_stored_files(self):
        res = json.loads((RES / "normal_kernel_pairs_0.5b.json").read_text())
        self.assertEqual(res["suffix"], "normalpair")
        self.assertEqual(res["paired"]["0.02"]["cacheblend"]["mean_ms"], -6.81)
        self.assertEqual(res["paired"]["0.1"]["cacheblend"]["all_negative"], False)
        self.assertEqual(res["paired"]["0.1"]["prophetkv"]["all_positive"], True)
        self.assertEqual(build(RES, RES / "masked_attn_scaling.json", 1), res)
        ns = json.loads((RES / "normal_kernel_pairs_0.5b_normalspeed.json").read_text())
        self.assertEqual(ns["suffix"], "normalspeed")
        self.assertEqual((ns["session"]["full_ms_min"], ns["session"]["full_ms_max"]),
                         (113.15, 116.05))
        for p in PS:
            for r in ("cacheblend", "prophetkv"):
                cell = ns["paired"][f"{p:g}"][r]
                self.assertEqual(cell["all_negative"] != cell["all_positive"], True)
        self.assertEqual(ns["paired"]["0.02"]["cacheblend"]["mean_ms"], -3.46)
        self.assertEqual(ns["paired"]["0.02"]["prophetkv"]["mean_ms"], -3.7)
        self.assertEqual(ns["paired"]["0.05"]["cacheblend"]["mean_ms"], -1.4)
        self.assertEqual(ns["paired"]["0.05"]["prophetkv"]["mean_ms"], -1.35)
        self.assertEqual(ns["paired"]["0.1"]["cacheblend"]["mean_ms"], 2.16)
        self.assertEqual(ns["paired"]["0.1"]["prophetkv"]["mean_ms"], 2.58)
        self.assertEqual(build(RES, RES / "masked_attn_scaling.json", 1, "normalspeed"), ns)


if __name__ == "__main__":
    unittest.main()
