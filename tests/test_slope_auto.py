"""CPU tests for the input checks of bench/slope_auto.py (no GPU).

Each test copies the stored normal-speed 0.5B auto files (five breakdown runs
and five timing runs), the three raw forced-cuDNN reference breakdown runs
and three reference timing runs, and slope_normal.json to a temporary
directory, mutates one field, and checks that the script refuses it with a
ValueError / FileNotFoundError.
"""

import json
import pathlib
import shutil
import tempfile
import unittest

from bench import slope_auto as sa

ROOT = pathlib.Path(__file__).resolve().parents[1]
RES = ROOT / "bench" / "results"
REF = "slope_normal.json"


def _bd_names():
    return [f"stage2_breakdown_0.5b_example0_p{p:g}_auto_normal.json" for p in sa.PS]


def _tm_names():
    return [f"timing_0.5b_n1_p{p:g}_auto_normal.json" for p in sa.PS]


def _ref_bd_names():
    return [f"stage2_breakdown_0.5b_example0_p{p:g}_cudnn_normal.json" for p in sa.REF_PS]


def _ref_tm_names():
    return [f"timing_0.5b_n1_p{p:g}_cudnn_normal.json" for p in sa.REF_PS]


class TestSlopeAutoValidation(unittest.TestCase):
    def _copy(self, dst):
        for n in _bd_names() + _tm_names() + _ref_bd_names() + _ref_tm_names() + [REF]:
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
                sa.build(td)
            self.assertIn(contains, str(cm.exception))

    def test_clean_copy_passes(self):
        with tempfile.TemporaryDirectory() as td:
            td = pathlib.Path(td)
            self._copy(td)
            res = sa.build(td)
        self.assertEqual(res["tool"], "bench/slope_auto.py")
        self.assertEqual((res["C"], res["Q"], res["layers"], res["masked_attention"]),
                         (6005, 45, 24, "auto"))
        self.assertEqual([pt["p"] for pt in res["points"]], list(sa.PS))
        self.assertEqual([pt["selected"] for pt in res["points"]], [120, 300, 600, 1201, 3002])
        self.assertEqual([pt["rows"] for pt in res["points"]], [165, 345, 645, 1246, 3047])
        self.assertEqual([pt["kernel"] for pt in res["points"]],
                         ["default", "default", "cudnn", "cudnn", "cudnn"])
        self.assertEqual([pt["selected_cudnn_masked"] for pt in res["points"]],
                         [None, None, True, True, True])

    def test_kernel_read_back_per_p(self):
        bd, tm = _bd_names(), _tm_names()
        fn = tm[0]  # p = 0.02: default kernel only -> cudnn_masked None
        self._value_error(fn, lambda d: d.__setitem__("cudnn_masked", True),
                          "cudnn_masked True, expected None")
        fn = tm[2]  # p = 0.1: cuDNN -> True
        self._value_error(fn, lambda d: d.__setitem__("cudnn_masked", None),
                          "cudnn_masked None, expected True")
        fn = tm[1]  # p = 0.05
        self._value_error(fn, lambda d: d.__setitem__("cudnn_masked", False),
                          "cudnn_masked False, expected None")

    def test_timing_metadata(self):
        tm = _tm_names()
        fn = tm[2]  # p = 0.1
        self._value_error(fn, lambda d: d.__setitem__("p", 0.3), "p 0.3 != 0.1")
        self._value_error(fn, lambda d: d.__setitem__("p", True), "p True != 0.1")
        self._value_error(fn, lambda d: d.__setitem__("masked_attention", "cudnn"), "unexpected metadata")
        self._value_error(fn, lambda d: d.__setitem__("warmups", 4), "unexpected metadata")
        self._value_error(fn, lambda d: d.__setitem__("repeats", 10), "unexpected metadata")
        self._value_error(fn, lambda d: d.__setitem__("check_layer", 2), "unexpected metadata")
        self._value_error(fn, lambda d: d.__setitem__("n", 2), "unexpected metadata")
        self._value_error(fn, lambda d: d.__setitem__("start", 1), "unexpected metadata")
        self._value_error(fn, lambda d: d.__setitem__("layout", "padded"), "unexpected metadata")
        self._value_error(fn, lambda d: d.__setitem__("softmax_domain", "softmax"), "unexpected metadata")
        self._value_error(fn, lambda d: d.__setitem__("model", "Qwen/Qwen2.5-1.5B-Instruct"),
                          "unexpected metadata")
        self._value_error(fn, lambda d: d["examples"][0].__setitem__("Q", 46), "C/Q")
        self._value_error(fn, lambda d: d["examples"][0].__setitem__("C", 6004), "C/Q")
        self._value_error(fn, lambda d: d.__setitem__("dataset", "../other.json"), "dataset")
        self._value_error(fn, lambda d: d.__setitem__("timestamp", None), "missing timestamp/loadavg")
        self._value_error(fn, lambda d: d.__setitem__("loadavg", None), "missing timestamp/loadavg")
        self._value_error(fn, lambda d: d.__setitem__("loadavg", []), "missing timestamp/loadavg")
        self._value_error(fn, lambda d: d.__setitem__("timestamp", 5), "missing timestamp/loadavg")
        self._value_error(fn, lambda d: d.__setitem__("timestamp", ""), "missing timestamp/loadavg")
        self._value_error(fn, lambda d: d.__setitem__("examples", []), "expected example 0 only")
        self._value_error(fn, lambda d: d.__setitem__("examples", None), "expected example 0 only")
        self._value_error(fn, lambda d: d.__setitem__("examples", ["x"]), "expected example 0 only")
        self._value_error(fn, lambda d: d["examples"][0].__setitem__("index", 1),
                          "expected example 0 only")
        self._value_error(fn, lambda d: d["examples"][0].__setitem__("index", False),
                          "expected example 0 only")

    def test_forced_cudnn_reference_checks(self):
        rb, rt = _ref_bd_names(), _ref_tm_names()
        self._value_error(rb[0], lambda d: d.__setitem__("masked_attention", "auto"), "unexpected metadata")
        self._value_error(rb[0], lambda d: d.__setitem__("softmax_domain", "softmax"), "unexpected metadata")
        self._value_error(rb[0], lambda d: d.__setitem__("n_selected", 1), "n_selected")
        self._value_error(rb[0], lambda d: d["samples_ms"]["mlp"].pop(),
                          "segment mlp samples length != 20")
        self._value_error(rb[1], lambda d: d.__setitem__("p", 0.3), "p 0.3 != 0.2")
        self._value_error(rt[0], lambda d: d.__setitem__("cudnn_masked", None),
                          "cudnn_masked None, expected True")
        self._value_error(rt[0], lambda d: d.__setitem__("cudnn_masked", False),
                          "cudnn_masked False, expected True")
        self._value_error(rt[0], lambda d: d.__setitem__("masked_attention", "auto"), "unexpected metadata")
        self._value_error(rt[0], lambda d: d.__setitem__("examples", []), "expected example 0 only")
        self._value_error(rt[0], lambda d: d.__setitem__("examples", ["x"]), "expected example 0 only")
        self._value_error(rt[0], lambda d: d["examples"][0].__setitem__("index", 1),
                          "expected example 0 only")
        self._value_error(rt[0], lambda d: d["examples"][0].__setitem__("index", False),
                          "expected example 0 only")
        self._value_error(rt[2], lambda d: d.__setitem__("p", True), "p True != 0.5")
        self._value_error(rb[2], lambda d: d.__setitem__("dataset", "../other.json"), "dataset")
        for bad in (None, "", 5):
            self._value_error(rb[2], lambda d, bad=bad: d.__setitem__("dataset", bad), "dataset")
        self._value_error(rb[2], lambda d: d.__setitem__("timestamp", None), "missing timestamp/loadavg")
        self._value_error(rb[2], lambda d: d.__setitem__("timestamp", ""), "missing timestamp/loadavg")
        self._value_error(rb[2], lambda d: d.__setitem__("loadavg", []), "missing timestamp/loadavg")
        self._value_error(rt[2], lambda d: d.__setitem__("dataset", "../other.json"), "dataset")
        for bad in (None, "", 5):
            self._value_error(rt[2], lambda d, bad=bad: d.__setitem__("dataset", bad), "dataset")
        self._value_error(rt[2], lambda d: d.__setitem__("timestamp", None), "missing timestamp/loadavg")
        self._value_error(rt[2], lambda d: d.__setitem__("timestamp", ""), "missing timestamp/loadavg")
        self._value_error(rt[2], lambda d: d.__setitem__("loadavg", []), "missing timestamp/loadavg")
        self._value_error(rt[2], lambda d: d.__setitem__("loadavg", [None]), "missing timestamp/loadavg")
        for names, suffix in ((rb, "breakdown"), (rt, "timing")):
            with tempfile.TemporaryDirectory() as td:
                td = pathlib.Path(td)
                self._copy(td)
                a = json.loads((td / names[0]).read_text())
                b = json.loads((td / names[2]).read_text())
                a["timestamp"], b["timestamp"] = b["timestamp"], a["timestamp"]
                (td / names[0]).write_text(json.dumps(a))
                (td / names[2]).write_text(json.dumps(b))
                with self.assertRaisesRegex(
                        ValueError, f"cudnn reference {suffix} runs not in forward p order"):
                    sa.build(td)
        with tempfile.TemporaryDirectory() as td:
            td = pathlib.Path(td)
            self._copy(td)
            (td / rt[1]).unlink()
            with self.assertRaises(FileNotFoundError) as cm:
                sa.build(td)
            self.assertIn("missing input file", str(cm.exception))
            self.assertIn(rt[1], str(cm.exception))

    def test_timing_index_and_order(self):
        tm = _tm_names()
        self._value_error(tm[0], lambda d: d["examples"][0].__setitem__("index", 1),
                          "expected example 0 only")
        self._value_error(tm[0], lambda d: d["examples"][0].__setitem__("index", False),
                          "expected example 0 only")
        with tempfile.TemporaryDirectory() as td:
            td = pathlib.Path(td)
            self._copy(td)
            a = json.loads((td / tm[0]).read_text())
            b = json.loads((td / tm[1]).read_text())
            a["timestamp"], b["timestamp"] = b["timestamp"], a["timestamp"]
            (td / tm[0]).write_text(json.dumps(a))
            (td / tm[1]).write_text(json.dumps(b))
            with self.assertRaisesRegex(ValueError, "timing runs not in forward p order"):
                sa.build(td)
        self._value_error(tm[0], lambda d: d.__setitem__("timestamp", "2027-01-01T05:00:00+07:00"),
                          "breakdown timestamps do not precede the timing timestamps")

    def test_breakdown_checks(self):
        bd = _bd_names()
        self._value_error(bd[1], lambda d: d.__setitem__("dataset", "../other.json"),
                          "name different datasets")
        self._value_error(bd[0], lambda d: d.pop("timestamp"), "carries no timestamp/loadavg")
        self._value_error(bd[0], lambda d: d.__setitem__("timestamp", ""), "carries no timestamp/loadavg")
        self._value_error(bd[0], lambda d: d.__setitem__("timestamp", 5), "carries no timestamp/loadavg")
        self._value_error(bd[0], lambda d: d.__setitem__("loadavg", None), "carries no timestamp/loadavg")
        self._value_error(bd[2], lambda d: d.__setitem__("repeats", 10), "unexpected metadata")
        self._value_error(bd[2], lambda d: d.__setitem__("masked_attention", "cudnn"), "unexpected metadata")
        self._value_error(bd[2], lambda d: d.__setitem__("model", "Qwen/Qwen2.5-1.5B-Instruct"),
                          "unexpected metadata")
        self._value_error(bd[2], lambda d: d.__setitem__("n_layers", 28), "n_layers 28 != 24")
        self._value_error(bd[0], lambda d: d.__setitem__("n_selected", 1), "n_selected")
        self._value_error(bd[0], lambda d: d.__setitem__("replica_logits_equal", False),
                          "replica logits not equal")
        self._value_error(bd[0], lambda d: d.__setitem__("replica_max_abs_diff", 0.001),
                          "replica logits not equal")
        self._value_error(bd[0], lambda d: d.__setitem__("C", 6004), "C/Q 6004/45 != 6005/45")
        self._value_error(bd[0], lambda d: d.__setitem__("index", True), "unexpected metadata")
        self._value_error(bd[0], lambda d: d.__setitem__("index", 1), "unexpected metadata")
        self._value_error(bd[0], lambda d: d.__setitem__("softmax_domain", "softmax"), "unexpected metadata")
        self._value_error(bd[2], lambda d: d.__setitem__("p", 0.3), "p 0.3 != 0.1")
        self._value_error(bd[2], lambda d: d.__setitem__("p", True), "p True != 0.1")
        self._value_error(bd[0], lambda d: d.__setitem__("replica_max_abs_diff", False),
                          "replica logits not equal")
        self._value_error(bd[0], lambda d: d.__setitem__("replica_logits_equal", 1),
                          "replica logits not equal")
        self._value_error(bd[0], lambda d: d["replica_total_samples_ms"].pop(),
                          "replica_total samples length != 20")
        self._value_error(bd[0], lambda d: d["engine_partial_samples_ms"].pop(),
                          "engine_partial samples length != 20")
        self._value_error(bd[0], lambda d: d["samples_ms"].__setitem__("attention", [1.0]),
                          "segment attention samples length != 20")
        self._value_error(bd[0], lambda d: d["samples_ms"].pop("setup"),
                          "segment setup samples length != 20")
        self._value_error(bd[0], lambda d: d.__setitem__("loadavg", []), "carries no timestamp/loadavg")
        self._value_error(bd[0], lambda d: d.__setitem__("loadavg", ["5.0"]), "carries no timestamp/loadavg")
        with tempfile.TemporaryDirectory() as td:
            td = pathlib.Path(td)
            self._copy(td)
            a = json.loads((td / bd[0]).read_text())
            b = json.loads((td / bd[2]).read_text())
            a["timestamp"], b["timestamp"] = b["timestamp"], a["timestamp"]
            (td / bd[0]).write_text(json.dumps(a))
            (td / bd[2]).write_text(json.dumps(b))
            with self.assertRaisesRegex(ValueError, "breakdown runs not in forward p order"):
                sa.build(td)

    def test_reference_missing_is_named(self):
        with tempfile.TemporaryDirectory() as td:
            td = pathlib.Path(td)
            self._copy(td)
            (td / REF).unlink()
            with self.assertRaises(FileNotFoundError) as cm:
                sa.build(td)
            self.assertIn("missing input file", str(cm.exception))
            self.assertIn(REF, str(cm.exception))


if __name__ == "__main__":
    unittest.main()
