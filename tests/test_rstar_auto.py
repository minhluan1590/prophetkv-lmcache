"""CPU tests for the input checks of bench/rstar_auto.py (no GPU).

Each test copies the stored timing files (the five auto_normal runs, the
three cudnn_normal runs, the three pre-switch cuDNN p-sweep runs and the six
round-43 default/cuDNN pair runs) to a temporary directory, mutates one
field, and checks that build() refuses it with a ValueError (or
FileNotFoundError for a missing file).
"""

import json
import pathlib
import shutil
import tempfile
import unittest

from bench import rstar_auto as ra

ROOT = pathlib.Path(__file__).resolve().parents[1]
RES = ROOT / "bench" / "results"
RESULT = "rstar_auto_0.5b.json"


def _names():
    out = [f"timing_0.5b_n1_p{p:g}_auto_normal.json" for p in ra.PS]
    out += [f"timing_0.5b_n1_p{p:g}_cudnn_normal.json" for p in ra.REF_PS]
    out += [f"timing_0.5b_n1_p{p:g}.json" for p in ra.PRIOR_SWEEP_PS]
    out += [f"timing_0.5b_n1_p{p:g}_auto.json" for p in ra.PRIOR_PAIR_PS]
    out += [f"timing_0.5b_n1_p{p:g}_default_attn.json" for p in ra.PRIOR_PAIR_PS]
    return out


class TestRstarAutoValidation(unittest.TestCase):
    def _copy(self, dst):
        for n in _names():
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
                ra.build(td)
            self.assertIn(contains, str(cm.exception))

    def test_clean_copy_passes(self):
        stored = json.loads((RES / RESULT).read_text())
        with tempfile.TemporaryDirectory() as td:
            td = pathlib.Path(td)
            self._copy(td)
            res = ra.build(td)
        self.assertEqual(res, stored)
        self.assertEqual(res["tool"], "bench/rstar_auto.py")
        self.assertEqual((res["model"], res["layers"], res["C"], res["Q"]),
                         ("Qwen/Qwen2.5-0.5B-Instruct", 24, 6005, 45))
        self.assertEqual([pt["p"] for pt in res["auto"]["points"]], list(ra.PS))
        self.assertEqual([pt["kernel"] for pt in res["auto"]["points"]],
                         ["default", "default", "cuDNN", "cuDNN", "cuDNN"])
        self.assertEqual([pt["rows"] for pt in res["auto"]["points"]], [165, 345, 645, 1246, 3047])
        self.assertEqual([pt["p"] for pt in res["cudnn_normal"]["points"]], list(ra.REF_PS))
        self.assertEqual(set(res["auto_minus_cudnn"]), {"0.02", "0.2", "0.5"})
        self.assertEqual(set(res["prior_psweep"]["auto_minus_prior"]), {"0.1", "0.2", "0.5"})
        self.assertEqual(set(res["prior_default_pair"]), {"0.02", "0.05", "0.1"})

    def test_auto_metadata(self):
        fn = "timing_0.5b_n1_p0.1_auto_normal.json"
        self._value_error(fn, lambda d: d.__setitem__("model", "Qwen/Qwen2.5-1.5B-Instruct"),
                          "unexpected metadata")
        self._value_error(fn, lambda d: d.__setitem__("n", 2), "unexpected metadata")
        self._value_error(fn, lambda d: d.__setitem__("start", 1), "unexpected metadata")
        self._value_error(fn, lambda d: d.__setitem__("layout", "padded"), "unexpected metadata")
        self._value_error(fn, lambda d: d.__setitem__("softmax_domain", "softmax"), "unexpected metadata")
        self._value_error(fn, lambda d: d.__setitem__("masked_attention", "default"), "unexpected metadata")
        self._value_error(fn, lambda d: d.__setitem__("check_layer", 2), "unexpected metadata")
        self._value_error(fn, lambda d: d.__setitem__("warmups", 4), "unexpected metadata")
        self._value_error(fn, lambda d: d.__setitem__("repeats", 10), "unexpected metadata")
        self._value_error(fn, lambda d: d.__setitem__("stage1_attention", "sparse"),
                          "stage1_attention 'sparse' != 'dense'")
        self._value_error(fn, lambda d: d.__setitem__("cudnn_masked", None),
                          "cudnn_masked None, expected True")
        self._value_error(fn, lambda d: d.__setitem__("timestamp", None), "missing timestamp/loadavg")
        self._value_error(fn, lambda d: d.__setitem__("timestamp", ""), "missing timestamp/loadavg")
        self._value_error(fn, lambda d: d.__setitem__("timestamp", 5), "missing timestamp/loadavg")
        self._value_error(fn, lambda d: d.__setitem__("loadavg", None), "missing timestamp/loadavg")
        self._value_error(fn, lambda d: d.__setitem__("loadavg", []), "missing timestamp/loadavg")
        self._value_error(fn, lambda d: d.__setitem__("dataset", "../other.json"), "dataset")
        for bad in (None, "", 5):
            self._value_error(fn, lambda d, bad=bad: d.__setitem__("dataset", bad),
                              "dataset")  # not a non-empty string
        self._value_error(fn, lambda d: d.pop("dataset"), "dataset")  # missing on a later file
        self._value_error("timing_0.5b_n1_p0.02_auto_normal.json",
                          lambda d: d.__setitem__("dataset", None), "dataset")  # first auto file
        self._value_error("timing_0.5b_n1_p0.02_auto_normal.json",
                          lambda d: d.pop("dataset"), "dataset")
        self._value_error(fn, lambda d: d.__setitem__("p", 0.3), "p 0.3 != 0.1")
        self._value_error(fn, lambda d: d.__setitem__("p", True), "p True != 0.1")
        fn02 = "timing_0.5b_n1_p0.02_auto_normal.json"
        self._value_error(fn02, lambda d: d.__setitem__("cudnn_masked", True),
                          "cudnn_masked True, expected None")
        self._value_error(fn02, lambda d: d.__setitem__("cudnn_masked", False),
                          "cudnn_masked False, expected None")

    def test_auto_shape_samples_summary(self):
        fn = "timing_0.5b_n1_p0.1_auto_normal.json"
        self._value_error(fn, lambda d: d.__setitem__("examples", []), "expected example 0 only")
        self._value_error(fn, lambda d: d.__setitem__("examples", None), "expected example 0 only")
        self._value_error(fn, lambda d: d.__setitem__("examples", ["x"]), "expected example 0 only")
        self._value_error(fn, lambda d: d["examples"].append(dict(d["examples"][0])),
                          "expected example 0 only")
        self._value_error(fn, lambda d: d["examples"][0].__setitem__("index", 1),
                          "expected example 0 only")
        self._value_error(fn, lambda d: d["examples"][0].__setitem__("index", False),
                          "expected example 0 only")
        self._value_error(fn, lambda d: d["examples"][0].__setitem__("index", 0.0),
                          "expected example 0 only")
        self._value_error(fn, lambda d: d["examples"][0].pop("index"),
                          "expected example 0 only")
        self._value_error(fn, lambda d: d["examples"][0].__setitem__("C", 6004), "C/Q")
        self._value_error(fn, lambda d: d["examples"][0].__setitem__("Q", 46), "C/Q")
        self._value_error(fn, lambda d: d["examples"][0]["chunks_samples_ms"].pop(),
                          "chunks samples length != 20")
        self._value_error(fn, lambda d: d["examples"][0]["modes"]["full"]["samples_ms"].pop(),
                          "full samples length != 20")
        self._value_error(fn, lambda d: d["examples"][0]["modes"]["prophetkv"]["samples_ms"].pop(),
                          "prophetkv samples length != 20")
        self._value_error(fn, lambda d: d["summary"].pop("chunks"), "summary chunks n_samples != 20")
        self._value_error(fn, lambda d: d["summary"]["chunks"].__setitem__("n_samples", 19),
                          "summary chunks n_samples != 20")
        self._value_error(fn, lambda d: d["summary"]["chunks"].__setitem__(
            "mean_ms", round(d["summary"]["chunks"]["mean_ms"] + 0.01, 2)),
            "summary chunks mean_ms")
        self._value_error(fn, lambda d: d["summary"]["cacheblend"].__setitem__(
            "mean_ms", round(d["summary"]["cacheblend"]["mean_ms"] + 0.01, 2)),
            "summary cacheblend mean_ms")
        self._value_error(fn, lambda d: d["summary"]["prophetkv"].__setitem__(
            "median_ms", round(d["summary"]["prophetkv"]["median_ms"] + 0.01, 2)),
            "summary prophetkv median_ms")

    def test_cudnn_normal_metadata(self):
        fn = "timing_0.5b_n1_p0.2_cudnn_normal.json"
        self._value_error(fn, lambda d: d.__setitem__("cudnn_masked", None),
                          "cudnn_masked None, expected True")
        self._value_error(fn, lambda d: d.__setitem__("cudnn_masked", False),
                          "cudnn_masked False, expected True")
        self._value_error(fn, lambda d: d.__setitem__("masked_attention", "auto"), "unexpected metadata")
        self._value_error(fn, lambda d: d.__setitem__("stage1_attention", "sparse"),
                          "stage1_attention 'sparse' != 'dense'")
        self._value_error(fn, lambda d: d["examples"][0]["modes"]["full"]["samples_ms"].pop(),
                          "full samples length != 20")
        with tempfile.TemporaryDirectory() as td:
            td = pathlib.Path(td)
            self._copy(td)
            a = json.loads((td / "timing_0.5b_n1_p0.02_cudnn_normal.json").read_text())
            b = json.loads((td / "timing_0.5b_n1_p0.5_cudnn_normal.json").read_text())
            a["timestamp"], b["timestamp"] = b["timestamp"], a["timestamp"]
            (td / "timing_0.5b_n1_p0.02_cudnn_normal.json").write_text(json.dumps(a))
            (td / "timing_0.5b_n1_p0.5_cudnn_normal.json").write_text(json.dumps(b))
            with self.assertRaisesRegex(ValueError, "cudnn_normal timing runs not in forward p order"):
                ra.build(td)

    def test_auto_timestamp_order(self):
        with tempfile.TemporaryDirectory() as td:
            td = pathlib.Path(td)
            self._copy(td)
            a = json.loads((td / "timing_0.5b_n1_p0.02_auto_normal.json").read_text())
            b = json.loads((td / "timing_0.5b_n1_p0.05_auto_normal.json").read_text())
            a["timestamp"], b["timestamp"] = b["timestamp"], a["timestamp"]
            (td / "timing_0.5b_n1_p0.02_auto_normal.json").write_text(json.dumps(a))
            (td / "timing_0.5b_n1_p0.05_auto_normal.json").write_text(json.dumps(b))
            with self.assertRaisesRegex(ValueError, "auto_normal timing runs not in forward p order"):
                ra.build(td)

    def test_prior_files_light_checks(self):
        fn = "timing_0.5b_n1_p0.2.json"
        self._value_error(fn, lambda d: d.__setitem__("masked_attention", "default"), "unexpected metadata")
        self._value_error(fn, lambda d: d.__setitem__("dataset", "../other.json"), "dataset")
        self._value_error(fn, lambda d: d.__setitem__("dataset", None), "dataset")
        self._value_error(fn, lambda d: d.__setitem__("p", 0.3), "p 0.3 != 0.2")
        self._value_error(fn, lambda d: d["examples"][0]["chunks_samples_ms"].pop(),
                          "chunks samples length != 20")
        self._value_error(fn, lambda d: d["summary"]["chunks"].__setitem__(
            "mean_ms", round(d["summary"]["chunks"]["mean_ms"] + 0.01, 2)),
            "summary chunks mean_ms")
        fa = "timing_0.5b_n1_p0.05_auto.json"
        self._value_error(fa, lambda d: d.__setitem__("masked_attention", "default"), "unexpected metadata")
        fd = "timing_0.5b_n1_p0.05_default_attn.json"
        self._value_error(fd, lambda d: d.__setitem__("masked_attention", "auto"), "unexpected metadata")
        self._value_error(fd, lambda d: d["examples"][0]["modes"]["cacheblend"]["samples_ms"].pop(),
                          "cacheblend samples length != 20")

    def test_missing_file_is_named(self):
        for name in ("timing_0.5b_n1_p0.05_auto_normal.json", "timing_0.5b_n1_p0.2_cudnn_normal.json",
                     "timing_0.5b_n1_p0.2.json", "timing_0.5b_n1_p0.05_default_attn.json"):
            with tempfile.TemporaryDirectory() as td:
                td = pathlib.Path(td)
                self._copy(td)
                (td / name).unlink()
                with self.assertRaises(FileNotFoundError) as cm:
                    ra.build(td)
                self.assertIn("missing input file", str(cm.exception))
                self.assertIn(name, str(cm.exception))


if __name__ == "__main__":
    unittest.main()
