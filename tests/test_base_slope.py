"""CPU tests for the input checks of bench/base_slope.py (no GPU).

Each test copies the stored normal-speed breakdown and timing files (the
0.5B/1.5B/3B forced-cuDNN series, the 0.5B auto series, the eighteen
six-point normal-speed sweep files and slope_decomp.json) to a temporary
directory, mutates one field, and checks that build() refuses it with a
ValueError / FileNotFoundError.
"""

import json
import pathlib
import shutil
import tempfile
import unittest

from bench import base_slope as bs

ROOT = pathlib.Path(__file__).resolve().parents[1]
RES = ROOT / "bench" / "results"
SWEEP = [f"timing_{tag}_n1_p{p:g}.json" for tag in ("0.5b", "1.5b", "3b") for p in bs.PS6]
DECOMP = "slope_decomp.json"


def _bd_names():
    return [f"stage2_breakdown_{cfg['tag']}_example0_p{p:g}_{cfg['suffix']}.json"
            for cfg in bs.SERIES.values() for p in cfg["ps"]]


def _tm_names():
    return [f"timing_{cfg['tag']}_n1_p{p:g}_{cfg['suffix']}.json"
            for cfg in bs.SERIES.values() for p in cfg["ps"]]


class TestBaseSlopeValidation(unittest.TestCase):
    def _copy(self, dst):
        for n in _bd_names() + _tm_names() + SWEEP + [DECOMP]:
            shutil.copy(RES / n, dst)

    def _value_error(self, fn_name, fn, contains):
        with tempfile.TemporaryDirectory() as td:
            td = pathlib.Path(td)
            self._copy(td)
            p = td / fn_name
            d = json.loads(p.read_text())
            fn(d)
            p.write_text(json.dumps(d))
            with self.assertRaises(ValueError) as cm:
                bs.build(td)
            self.assertIn(contains, str(cm.exception))

    def test_clean_copy_passes(self):
        with tempfile.TemporaryDirectory() as td:
            td = pathlib.Path(td)
            self._copy(td)
            res = bs.build(td)
        self.assertEqual(res["tool"], "bench/base_slope.py")
        self.assertEqual(list(res["series"]), list(bs.SERIES))
        for name, cfg in bs.SERIES.items():
            s = res["series"][name]
            self.assertEqual([pt["p"] for pt in s["points"]], list(cfg["ps"]))
            self.assertEqual((s["model"], s["layers"], s["C"], s["Q"]),
                             (cfg["model"], cfg["layers"], 6005, 45))
        self.assertEqual(res["series"]["0.5B cuDNN"]["rows_price_ms_per_1000"],
                         {"cacheblend": 18.11, "prophetkv": 18.9})
        self.assertEqual(res["series"]["3B cuDNN"]["mean_full_ms"], 668.86)
        self.assertIn("inferred", res["series"]["1.5B cuDNN"])
        self.assertNotIn("inferred", res["series"]["0.5B auto"])
        self.assertEqual(res["same_p_auto_minus_cudnn"]["0.02"],
                         {"base_ms": -0.07, "base_se_ms": 0.03, "base_t": -2.59, "replica_total_ms": -3.68,
                          "attention_ms": -3.61})
        self.assertEqual(res["auto_minus_cudnn_base"],
                         {"low": {"diff": 0.08, "se": 0.38, "t": 0.22},
                          "high": {"diff": 0.06, "se": 0.49, "t": 0.11},
                          "jump": {"diff": -0.03, "se": 0.74, "t": -0.04}})

    def test_breakdown_metadata(self):
        fn = "stage2_breakdown_1.5b_example0_p0.2_cudnn_normal.json"
        self._value_error(fn, lambda d: d.__setitem__("p", 0.3), "p 0.3 != 0.2")
        self._value_error(fn, lambda d: d.__setitem__("p", True), "p True != 0.2")
        self._value_error(fn, lambda d: d.__setitem__("masked_attention", "auto"), "unexpected metadata")
        self._value_error(fn, lambda d: d.__setitem__("warmups", 4), "unexpected metadata")
        self._value_error(fn, lambda d: d.__setitem__("repeats", 10), "unexpected metadata")
        self._value_error(fn, lambda d: d.__setitem__("model", "other"), "unexpected metadata")
        self._value_error(fn, lambda d: d.__setitem__("index", 1), "unexpected metadata")
        self._value_error(fn, lambda d: d.__setitem__("n_layers", 24), "n_layers 24 != 28")
        self._value_error(fn, lambda d: d.__setitem__("n_selected", 1), "n_selected")
        self._value_error(fn, lambda d: d.__setitem__("C", 6004), "C/Q")
        self._value_error(fn, lambda d: d.__setitem__("replica_logits_equal", False),
                          "replica logits not equal")
        self._value_error(fn, lambda d: d.__setitem__("replica_max_abs_diff", 0.001),
                          "replica logits not equal")
        self._value_error(fn, lambda d: d.pop("timestamp"), "carries no timestamp/loadavg")
        self._value_error(fn, lambda d: d.__setitem__("loadavg", None), "carries no timestamp/loadavg")
        self._value_error(fn, lambda d: d.__setitem__("replica_total_samples_ms", d["replica_total_samples_ms"][:19]),
                          "19 replica_total samples != 20")
        self._value_error(fn, lambda d: d["samples_ms"].__setitem__("attention", d["samples_ms"]["attention"][:19]),
                          "stage attention does not carry 20 samples")
        self._value_error(fn, lambda d: d.__setitem__("index", False), "unexpected metadata")
        self._value_error(fn, lambda d: d.__setitem__("index", True), "unexpected metadata")
        self._value_error(fn, lambda d: d.__setitem__("softmax_domain", "softmax"), "unexpected metadata")
        self._value_error(fn, lambda d: d.__setitem__("replica_logits_equal", 1), "replica logits not equal")
        self._value_error(fn, lambda d: d.__setitem__("replica_logits_equal", "yes"), "replica logits not equal")
        self._value_error(fn, lambda d: d.__setitem__("replica_max_abs_diff", False), "replica logits not equal")
        self._value_error(fn, lambda d: d.__setitem__("loadavg", []), "carries no timestamp/loadavg")
        self._value_error(fn, lambda d: d.__setitem__("loadavg", ["x"]), "carries no timestamp/loadavg")
        self._value_error(fn, lambda d: d.__setitem__("timestamp", 5), "carries no timestamp/loadavg")
        self._value_error(fn, lambda d: d.__setitem__("replica_total_samples_ms", None),
                          "None replica_total samples != 20")
        self._value_error(fn, lambda d: d.__setitem__("samples_ms", None),
                          "stage setup does not carry 20 samples")
        self._value_error(fn, lambda d: d.__setitem__("samples_ms", {"attention": d["samples_ms"]["attention"]}),
                          "stage setup does not carry 20 samples")

    def test_breakdown_dataset_and_order(self):
        fn = "stage2_breakdown_0.5b_example0_p0.2_cudnn_normal.json"
        self._value_error(fn, lambda d: d.__setitem__("dataset", "../other.json"),
                          "name different datasets")
        with tempfile.TemporaryDirectory() as td:
            td = pathlib.Path(td)
            self._copy(td)
            a = json.loads((td / fn).read_text())
            b = json.loads((td / "stage2_breakdown_0.5b_example0_p0.5_cudnn_normal.json").read_text())
            a["timestamp"], b["timestamp"] = b["timestamp"], a["timestamp"]
            (td / fn).write_text(json.dumps(a))
            (td / "stage2_breakdown_0.5b_example0_p0.5_cudnn_normal.json").write_text(json.dumps(b))
            with self.assertRaisesRegex(ValueError, "breakdown runs not in forward p order"):
                bs.build(td)

    def test_timing_metadata_and_kernel(self):
        fn = "timing_0.5b_n1_p0.1_auto_normal.json"
        self._value_error(fn, lambda d: d.__setitem__("p", 0.2), "p 0.2 != 0.1")
        self._value_error(fn, lambda d: d.__setitem__("masked_attention", "cudnn"), "unexpected metadata")
        self._value_error(fn, lambda d: d.__setitem__("warmups", 4), "unexpected metadata")
        self._value_error(fn, lambda d: d.__setitem__("check_layer", 2), "unexpected metadata")
        self._value_error(fn, lambda d: d.__setitem__("n", 2), "unexpected metadata")
        self._value_error(fn, lambda d: d.__setitem__("model", "other"), "unexpected metadata")
        self._value_error(fn, lambda d: d.__setitem__("cudnn_masked", None),
                          "cudnn_masked None, expected True")
        fn0 = "timing_0.5b_n1_p0.02_auto_normal.json"
        self._value_error(fn0, lambda d: d.__setitem__("cudnn_masked", True),
                          "cudnn_masked True, expected None")
        fnc = "timing_3b_n1_p0.2_cudnn_normal.json"
        self._value_error(fnc, lambda d: d.__setitem__("cudnn_masked", None),
                          "cudnn_masked None, expected True")
        self._value_error(fnc, lambda d: d.__setitem__("dataset", "../other.json"), "dataset")
        self._value_error(fnc, lambda d: d["examples"][0].__setitem__("index", 1), "expected example 0 only")
        self._value_error(fnc, lambda d: d["examples"][0].__setitem__("index", False), "expected example 0 only")
        self._value_error(fn0, lambda d: d["examples"][0].__setitem__("index", False), "expected example 0 only")
        self._value_error(fnc, lambda d: d.__setitem__("examples", []), "expected example 0 only")
        self._value_error(fnc, lambda d: d["examples"][0].__setitem__("Q", 46), "C/Q")
        self._value_error(fnc, lambda d: d.__setitem__("timestamp", None), "missing timestamp/loadavg")
        self._value_error(fnc, lambda d: d.__setitem__("timestamp", 5), "missing timestamp/loadavg")
        self._value_error(fnc, lambda d: d.__setitem__("timestamp", ""), "missing timestamp/loadavg")
        self._value_error(fnc, lambda d: d.__setitem__("loadavg", []), "missing timestamp/loadavg")
        self._value_error(fnc, lambda d: d.__setitem__("loadavg", [1.0, "x"]), "missing timestamp/loadavg")
        self._value_error(fnc, lambda d: d.__setitem__("examples", None), "expected example 0 only")
        self._value_error(fn0, lambda d: d.__setitem__("timestamp", "2027-01-01T05:00:00+07:00"),
                          "breakdown timestamps do not precede the timing timestamps")

    def test_timing_order(self):
        fn = "timing_1.5b_n1_p0.02_cudnn_normal.json"
        with tempfile.TemporaryDirectory() as td:
            td = pathlib.Path(td)
            self._copy(td)
            a = json.loads((td / fn).read_text())
            b = json.loads((td / "timing_1.5b_n1_p0.2_cudnn_normal.json").read_text())
            a["timestamp"], b["timestamp"] = b["timestamp"], a["timestamp"]
            (td / fn).write_text(json.dumps(a))
            (td / "timing_1.5b_n1_p0.2_cudnn_normal.json").write_text(json.dumps(b))
            with self.assertRaisesRegex(ValueError, "timing runs not in forward p order"):
                bs.build(td)

    def test_sweep_metadata(self):
        fn = "timing_0.5b_n1_p0.2.json"  # p = 0.2 of the six-point normal-speed sweep
        self._value_error(fn, lambda d: d.__setitem__("p", 0.15), "p 0.15 != 0.2")
        self._value_error(fn, lambda d: d.__setitem__("masked_attention", "cudnn"), "unexpected metadata")
        self._value_error(fn, lambda d: d.__setitem__("repeats", 10), "unexpected metadata")
        self._value_error(fn, lambda d: d.__setitem__("dataset", "../other.json"), "dataset")
        self._value_error(fn, lambda d: d["examples"][0].__setitem__("index", 1), "expected example 0 only")
        self._value_error(fn, lambda d: d["examples"][0].__setitem__("index", False), "expected example 0 only")
        self._value_error(fn, lambda d: d["examples"][0].__setitem__("C", 6004), "C/Q")

    def test_decomp_cross_checks(self):
        fn = DECOMP
        self._value_error(fn, lambda d: d["models"]["0.5B"]["timing"].__setitem__("mean_full_ms", 1.0),
                          "0.5B cuDNN: mean full 1.0 != 114.35")
        self._value_error(fn, lambda d: d["models"]["0.5B"]["timing"].__setitem__(
            "rows_price_ms_per_1000", {"cacheblend": 1.0, "prophetkv": 1.0}),
            "0.5B cuDNN: rows price")

    def test_missing_files_are_named(self):
        for name in ("slope_decomp.json", "timing_0.5b_n1_p0.05_auto_normal.json",
                     "timing_1.5b_n1_p0.3.json"):
            with tempfile.TemporaryDirectory() as td:
                td = pathlib.Path(td)
                self._copy(td)
                (td / name).unlink()
                with self.assertRaises(FileNotFoundError) as cm:
                    bs.build(td)
                self.assertIn("missing input file", str(cm.exception))
                self.assertIn(name, str(cm.exception))


if __name__ == "__main__":
    unittest.main()
