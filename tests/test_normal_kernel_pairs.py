"""bench/normal_kernel_pairs.py: rebuild from the stored files, validation, stats."""

import json
import pathlib
import tempfile
import unittest

from bench.normal_kernel_pairs import MODEL, PS, ROUNDS, _pair_stats, build, parse_args

ROOT = pathlib.Path(__file__).resolve().parents[1]
RES = ROOT / "bench" / "results"


def _timing(p, kernel, rnd, cb, pkv, median_cb=None, median_pkv=None, **over):
    d = {
        "model": MODEL, "dataset": "ds.json", "n": 1, "start": 0, "p": p,
        "check_layer": 1, "warmups": 2, "repeats": 20, "layout": "raw",
        "softmax_domain": "context", "masked_attention": kernel,
        "cudnn_masked": True if kernel == "cudnn" else None,
        "timestamp": f"2027-01-01T00:{rnd:02d}:00+07:00", "loadavg": [9.0, 9.0, 9.0],
        "torch": "stub", "gpu": "FAKE GPU",
        "summary": {"full": {"mean_ms": 120.0 + rnd},
                    "cacheblend": {"mean_ms": cb}, "prophetkv": {"mean_ms": pkv}},
        "examples": [{"index": 0, "C": 6005, "Q": 45,
                      "modes": {"cacheblend": {"median_ms": cb if median_cb is None else median_cb},
                                "prophetkv": {"median_ms": pkv if median_pkv is None else median_pkv}}}],
    }
    d.update(over)
    return d


def _write_fixture(td: pathlib.Path, mutate=None):
    """A minimal valid res_dir: the 18 pair files, the earlier files the
    comparison reads, and the probe with num_layers."""
    files = {}
    for p in PS:
        for i in ROUNDS:
            files[f"timing_0.5b_n1_p{p:g}_normalpair_cudnn_r{i}.json"] = _timing(
                p, "cudnn", i, 30.0, 33.0, 29.5, 32.5)
            files[f"timing_0.5b_n1_p{p:g}_normalpair_default_r{i}.json"] = _timing(
                p, "default", i, 28.0, 31.0, 27.0, 30.0)
        for suffix, ma in (("auto", "auto"), ("default_attn", "default")):
            files[f"timing_0.5b_n1_p{p:g}_{suffix}.json"] = {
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
        self.assertEqual(a.out, "")

    def test_build_on_a_synthetic_fixture(self):
        with tempfile.TemporaryDirectory() as td:
            probe = _write_fixture(pathlib.Path(td))
            res = build(pathlib.Path(td), probe, 1)
        self.assertEqual((res["C"], res["Q"], res["num_layers"], res["check_layer"]),
                         (6005, 45, 24, 1))
        self.assertEqual(len(res["files"]), 18)
        self.assertEqual(len(res["points"]), 18)
        # r1 order cudnn,default; r2 default,cudnn; r3 cudnn,default
        self.assertEqual([res["pairs"]["0.02"][i]["order"] for i in range(3)],
                         ["cudnn,default", "default,cudnn", "cudnn,default"])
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
        self.assertEqual(res["session"]["first_timestamp"], "2027-01-01T00:01:00+07:00")
        self.assertEqual(res["session"]["last_timestamp"], "2027-01-01T00:03:00+07:00")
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

    def test_pair_stats(self):
        self.assertEqual(_pair_stats([-1.0, 2.0], [1.0, 0.9]),
                         {"diffs_ms": [-1.0, 2.0], "mean_ms": 0.5, "min_ms": -1.0,
                          "max_ms": 2.0, "all_negative": False, "all_positive": False,
                          "ratios_cudnn_default": [1.0, 0.9]})
        self.assertTrue(_pair_stats([1.0, 2.0], [0.9, 0.9])["all_positive"])
        self.assertFalse(_pair_stats([1.0, 2.0], [0.9, 0.9])["all_negative"])

    def test_stored_report_rebuilds_from_the_stored_files(self):
        res = json.loads((RES / "normal_kernel_pairs_0.5b.json").read_text())
        self.assertEqual(res["paired"]["0.02"]["cacheblend"]["mean_ms"], -6.81)
        self.assertEqual(res["paired"]["0.1"]["cacheblend"]["all_negative"], False)
        self.assertEqual(res["paired"]["0.1"]["prophetkv"]["all_positive"], True)
        again = build(RES, RES / "masked_attn_scaling.json", 1)
        self.assertEqual(again, res)


if __name__ == "__main__":
    unittest.main()
