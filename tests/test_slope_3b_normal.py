"""CPU tests for the input checks of bench/slope_3b_normal.py (no GPU).

Each test copies the stored normal-speed 3B files (three breakdown runs,
three same-session timing runs, the six normal-speed sweep timing files and
the loaded reference slope_3b_redo.json) to a temporary directory, mutates
one field, and checks that timing_normal(), sweep_normal() or build() refuses
it with a ValueError / FileNotFoundError.
"""

import json
import pathlib
import shutil
import tempfile
import unittest

from bench import slope_3b_normal as s3n

ROOT = pathlib.Path(__file__).resolve().parents[1]
RES = ROOT / "bench" / "results"
BD = [f"stage2_breakdown_3b_example0_p{p:g}_cudnn_normal.json" for p in s3n.PBREAK]
TM = [f"timing_3b_n1_p{p:g}_cudnn_normal.json" for p in s3n.PBREAK]
SW = [f"timing_3b_n1_p{p:g}.json" for p in s3n.PS6]
LOADED = "slope_3b_redo.json"


class TestSlope3bNormalValidation(unittest.TestCase):
    def _copy(self, dst):
        for n in BD + TM + SW + [LOADED]:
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
                s3n.build(td)
            self.assertIn(contains, str(cm.exception))

    def test_clean_copy_passes(self):
        with tempfile.TemporaryDirectory() as td:
            td = pathlib.Path(td)
            self._copy(td)
            res = s3n.build(td)
        self.assertEqual((res["tool"], res["model"], res["layers"], res["C"], res["Q"]),
                         ("bench/slope_3b_normal.py", "Qwen/Qwen2.5-3B-Instruct", 36, 6005, 45))
        self.assertEqual([pathlib.Path(x).name for x in res["normal"]["files"]], BD)
        self.assertEqual([pt["p"] for pt in res["timing"]["points"]], [0.02, 0.2, 0.5])
        self.assertEqual(len(res["breakdown_provenance"]), 3)
        self.assertEqual(len(res["timing"]["points"]), 3)

    def test_timing_metadata(self):
        fn = TM[1]  # p = 0.2
        self._value_error(fn, lambda d: d.__setitem__("p", 0.3), "p 0.3 != 0.2")
        self._value_error(fn, lambda d: d.__setitem__("p", True), "p True != 0.2")
        self._value_error(fn, lambda d: d.__setitem__("masked_attention", "auto"), "unexpected metadata")
        self._value_error(fn, lambda d: d.__setitem__("warmups", 4), "unexpected metadata")
        self._value_error(fn, lambda d: d.__setitem__("repeats", 10), "unexpected metadata")
        self._value_error(fn, lambda d: d.__setitem__("check_layer", 2), "unexpected metadata")
        self._value_error(fn, lambda d: d.__setitem__("n", 2), "unexpected metadata")
        self._value_error(fn, lambda d: d.__setitem__("model", "other"), "unexpected metadata")
        self._value_error(fn, lambda d: d.__setitem__("cudnn_masked", None), "cudnn_masked None")
        self._value_error(fn, lambda d: d["examples"][0].__setitem__("Q", 46), "C/Q")
        self._value_error(fn, lambda d: d.__setitem__("dataset", "../other.json"), "dataset")
        self._value_error(fn, lambda d: d.__setitem__("timestamp", None), "missing timestamp/loadavg")
        self._value_error(fn, lambda d: d.__setitem__("loadavg", None), "missing timestamp/loadavg")
        self._value_error(fn, lambda d: d.__setitem__("examples", d["examples"] * 2), "expected 1 example")

    def test_sweep_metadata(self):
        fn = SW[3]  # p = 0.2 of the six-point normal-speed sweep
        self._value_error(fn, lambda d: d.__setitem__("p", 0.15), "p 0.15 != 0.2")
        self._value_error(fn, lambda d: d.__setitem__("dataset", "../other.json"), "dataset")
        self._value_error(fn, lambda d: d.__setitem__("masked_attention", "cudnn"), "unexpected metadata")
        self._value_error(fn, lambda d: d.__setitem__("repeats", 10), "unexpected metadata")
        self._value_error(fn, lambda d: d.__setitem__("model", "other"), "unexpected metadata")
        self._value_error(fn, lambda d: d["examples"][0].__setitem__("index", 1),
                          "expected example 0 only")
        self._value_error(fn, lambda d: d.__setitem__("examples", d["examples"] * 2), "expected 1 example")

    def test_timing_index_and_order(self):
        self._value_error(TM[0], lambda d: d["examples"][0].__setitem__("index", 1),
                          "expected example 0 only")
        with tempfile.TemporaryDirectory() as td:
            td = pathlib.Path(td)
            self._copy(td)
            a = json.loads((td / TM[0]).read_text())
            b = json.loads((td / TM[2]).read_text())
            a["timestamp"], b["timestamp"] = b["timestamp"], a["timestamp"]
            (td / TM[0]).write_text(json.dumps(a))
            (td / TM[2]).write_text(json.dumps(b))
            with self.assertRaisesRegex(ValueError, "timing runs not in forward p order"):
                s3n.build(td)
        with tempfile.TemporaryDirectory() as td:
            td = pathlib.Path(td)
            self._copy(td)
            a = json.loads((td / BD[0]).read_text())
            b = json.loads((td / BD[2]).read_text())
            a["timestamp"], b["timestamp"] = b["timestamp"], a["timestamp"]
            (td / BD[0]).write_text(json.dumps(a))
            (td / BD[2]).write_text(json.dumps(b))
            with self.assertRaisesRegex(ValueError, "breakdown runs not in forward p order"):
                s3n.build(td)
        # a breakdown timestamp after the first timing run is refused
        self._value_error(BD[2], lambda d: d.__setitem__("timestamp", "2027-01-01T03:20:00+07:00"),
                          "breakdown timestamps do not precede the timing timestamps")

    def test_sweep_c_q_checked(self):
        self._value_error(SW[0], lambda d: d["examples"][0].__setitem__("C", 6004), "C/Q")
        self._value_error(SW[0], lambda d: d["examples"][0].__setitem__("Q", 46), "C/Q")

    def test_breakdown_dataset_agreement(self):
        self._value_error(BD[1], lambda d: d.__setitem__("dataset", "../other.json"),
                          "name different datasets")

    def test_breakdown_provenance_required(self):
        fn = BD[0]
        self._value_error(fn, lambda d: d.pop("timestamp"), "carries no timestamp/loadavg")
        self._value_error(fn, lambda d: d.__setitem__("loadavg", None), "carries no timestamp/loadavg")

    def test_breakdown_metadata_comes_from_analyze_series(self):
        fn = BD[2]
        self._value_error(fn, lambda d: d.__setitem__("repeats", 10), "unexpected metadata")
        self._value_error(fn, lambda d: d.__setitem__("n_selected", 1), "n_selected")
        self._value_error(fn, lambda d: d.__setitem__("index", 1), "unexpected metadata")
        self._value_error(fn, lambda d: d.__setitem__("replica_max_abs_diff", 0.001),
                          "replica logits not equal")

    def test_loaded_source_missing_is_named(self):
        with tempfile.TemporaryDirectory() as td:
            td = pathlib.Path(td)
            self._copy(td)
            (td / LOADED).unlink()
            with self.assertRaises(FileNotFoundError) as cm:
                s3n.build(td)
            self.assertIn("missing input file", str(cm.exception))
            self.assertIn(LOADED, str(cm.exception))


if __name__ == "__main__":
    unittest.main()
