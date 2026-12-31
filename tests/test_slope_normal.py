"""CPU tests for the input checks of bench/slope_normal.py (no GPU).

Each test copies the stored normal-speed 0.5B and 1.5B files (three breakdown
runs and three same-session timing runs per model, the six normal-speed sweep
timing files per model and slope_decomp.json) to a temporary directory,
mutates one field, and checks that the script refuses it with a ValueError /
FileNotFoundError.
"""

import json
import pathlib
import shutil
import tempfile
import unittest

from bench import slope_normal as sn

ROOT = pathlib.Path(__file__).resolve().parents[1]
RES = ROOT / "bench" / "results"
LOADED = "slope_decomp.json"


def _names(tag):
    bd = [f"stage2_breakdown_{tag}_example0_p{p:g}_cudnn_normal.json" for p in sn.PBREAK]
    tm = [f"timing_{tag}_n1_p{p:g}_cudnn_normal.json" for p in sn.PBREAK]
    sw = [f"timing_{tag}_n1_p{p:g}.json" for p in sn.PS6]
    return bd, tm, sw


class TestSlopeNormalValidation(unittest.TestCase):
    def _copy(self, dst):
        for tag in ("0.5b", "1.5b"):
            for n in sum(_names(tag), []):
                shutil.copy(RES / n, dst)
        shutil.copy(RES / LOADED, dst)

    def _value_error(self, fn_name, fn, contains):
        with tempfile.TemporaryDirectory() as td:
            td = pathlib.Path(td)
            self._copy(td)
            p = td / fn_name
            d = json.loads(p.read_text())
            fn(d)
            p.write_text(json.dumps(d))
            with self.assertRaises(ValueError) as cm:
                sn.build(td)
            self.assertIn(contains, str(cm.exception))

    def test_clean_copy_passes(self):
        with tempfile.TemporaryDirectory() as td:
            td = pathlib.Path(td)
            self._copy(td)
            res = sn.build(td)
        self.assertEqual(res["tool"], "bench/slope_normal.py")
        self.assertEqual(list(res["models"]), ["0.5B", "1.5B"])
        for label, layers in (("0.5B", 24), ("1.5B", 28)):
            m = res["models"][label]
            self.assertEqual((m["layers"], m["C"], m["Q"]), (layers, 6005, 45))
            self.assertEqual(len(m["breakdown_provenance"]), 3)
            self.assertEqual(len(m["timing"]["points"]), 3)
            self.assertEqual([pathlib.Path(x).name for x in m["normal"]["files"]],
                             _names(m["tag"])[0])

    def test_timing_metadata(self):
        bd, tm, _ = _names("1.5b")
        fn = tm[1]  # p = 0.2
        self._value_error(fn, lambda d: d.__setitem__("p", 0.3), "p 0.3 != 0.2")
        self._value_error(fn, lambda d: d.__setitem__("p", True), "p True != 0.2")
        self._value_error(fn, lambda d: d.__setitem__("masked_attention", "auto"), "unexpected metadata")
        self._value_error(fn, lambda d: d.__setitem__("warmups", 4), "unexpected metadata")
        self._value_error(fn, lambda d: d.__setitem__("repeats", 10), "unexpected metadata")
        self._value_error(fn, lambda d: d.__setitem__("check_layer", 2), "unexpected metadata")
        self._value_error(fn, lambda d: d.__setitem__("n", 2), "unexpected metadata")
        self._value_error(fn, lambda d: d.__setitem__("model", "Qwen/Qwen2.5-0.5B-Instruct"),
                          "unexpected metadata")
        self._value_error(fn, lambda d: d.__setitem__("cudnn_masked", None), "cudnn_masked None")
        self._value_error(fn, lambda d: d["examples"][0].__setitem__("Q", 46), "C/Q")
        self._value_error(fn, lambda d: d.__setitem__("dataset", "../other.json"), "dataset")
        self._value_error(fn, lambda d: d.__setitem__("timestamp", None), "missing timestamp/loadavg")
        self._value_error(fn, lambda d: d.__setitem__("loadavg", None), "missing timestamp/loadavg")
        self._value_error(fn, lambda d: d.__setitem__("examples", d["examples"] * 2), "expected 1 example")
        self._value_error(fn, lambda d: d.__setitem__("examples", []), "expected 1 example")

    def test_sweep_metadata(self):
        _, _, sw = _names("0.5b")
        fn = sw[3]  # p = 0.2 of the six-point normal-speed sweep
        self._value_error(fn, lambda d: d.__setitem__("p", 0.15), "p 0.15 != 0.2")
        self._value_error(fn, lambda d: d.__setitem__("masked_attention", "cudnn"), "unexpected metadata")
        self._value_error(fn, lambda d: d.__setitem__("repeats", 10), "unexpected metadata")
        self._value_error(fn, lambda d: d.__setitem__("model", "other"), "unexpected metadata")
        self._value_error(fn, lambda d: d.__setitem__("dataset", "../other.json"), "dataset")
        self._value_error(fn, lambda d: d["examples"][0].__setitem__("index", 1),
                          "expected example 0 only")
        self._value_error(fn, lambda d: d.__setitem__("examples", d["examples"] * 2), "expected 1 example")

    def test_timing_index_and_order(self):
        _, tm, _ = _names("1.5b")
        self._value_error(tm[0], lambda d: d["examples"][0].__setitem__("index", 1),
                          "expected example 0 only")
        with tempfile.TemporaryDirectory() as td:
            td = pathlib.Path(td)
            self._copy(td)
            a = json.loads((td / tm[0]).read_text())
            b = json.loads((td / tm[2]).read_text())
            a["timestamp"], b["timestamp"] = b["timestamp"], a["timestamp"]
            (td / tm[0]).write_text(json.dumps(a))
            (td / tm[2]).write_text(json.dumps(b))
            with self.assertRaisesRegex(ValueError, "1.5b: timing runs not in forward p order"):
                sn.build(td)
        bd, _, _ = _names("0.5b")
        with tempfile.TemporaryDirectory() as td:
            td = pathlib.Path(td)
            self._copy(td)
            a = json.loads((td / bd[0]).read_text())
            b = json.loads((td / bd[2]).read_text())
            a["timestamp"], b["timestamp"] = b["timestamp"], a["timestamp"]
            (td / bd[0]).write_text(json.dumps(a))
            (td / bd[2]).write_text(json.dumps(b))
            with self.assertRaisesRegex(ValueError, "0.5b: breakdown runs not in forward p order"):
                sn.build(td)
        self._value_error(bd[2], lambda d: d.__setitem__("timestamp", "2027-01-01T04:10:00+07:00"),
                          "0.5b: breakdown timestamps do not precede the timing timestamps")

    def test_sweep_c_q_checked(self):
        _, _, sw = _names("0.5b")
        self._value_error(sw[0], lambda d: d["examples"][0].__setitem__("C", 6004), "C/Q")
        self._value_error(sw[0], lambda d: d["examples"][0].__setitem__("Q", 46), "C/Q")

    def test_breakdown_checks(self):
        bd, _, _ = _names("0.5b")
        self._value_error(bd[1], lambda d: d.__setitem__("dataset", "../other.json"),
                          "name different datasets")
        self._value_error(bd[0], lambda d: d.pop("timestamp"), "carries no timestamp/loadavg")
        self._value_error(bd[0], lambda d: d.__setitem__("loadavg", None), "carries no timestamp/loadavg")
        self._value_error(bd[2], lambda d: d.__setitem__("repeats", 10), "unexpected metadata")
        self._value_error(bd[2], lambda d: d.__setitem__("n_layers", 28), "n_layers 28 != 24")
        self._value_error(bd[0], lambda d: d.__setitem__("n_selected", 1), "n_selected")
        self._value_error(bd[0], lambda d: d.__setitem__("replica_logits_equal", False),
                          "replica logits not equal")
        self._value_error(bd[0], lambda d: d.__setitem__("replica_max_abs_diff", 0.001),
                          "replica logits not equal")
        self._value_error(bd[0], lambda d: d.__setitem__("index", 1), "unexpected metadata")

    def test_loaded_source_missing_is_named(self):
        with tempfile.TemporaryDirectory() as td:
            td = pathlib.Path(td)
            self._copy(td)
            (td / LOADED).unlink()
            with self.assertRaises(FileNotFoundError) as cm:
                sn.build(td)
            self.assertIn("missing input file", str(cm.exception))
            self.assertIn(LOADED, str(cm.exception))


if __name__ == "__main__":
    unittest.main()
