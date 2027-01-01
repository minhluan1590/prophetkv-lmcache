"""CPU tests for the input checks of bench/slope_3b_redo.py (no GPU).

Each test copies the three stored r20 breakdown files to a temporary
directory, mutates one field of one file, and checks that series_points()
refuses it with a ValueError (or FileNotFoundError for a missing file).
The n_selected check runs in analyze_series(), and _same_p() is tested
directly for non-numeric values.
"""

import json
import math
import pathlib
import shutil
import tempfile
import unittest

from bench import slope_3b_redo as s3

ROOT = pathlib.Path(__file__).resolve().parents[1]
RES = ROOT / "bench" / "results"
SUFFIX, WARMUPS, REPEATS = "cudnn_r20", 4, 20
NAMES = [f"stage2_breakdown_3b_example0_p{p:g}_cudnn_r20.json" for p in s3.PBREAK]


class TestSlope3bRedoValidation(unittest.TestCase):
    def _copy(self, dst):
        for n in NAMES:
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
                s3.series_points(td, SUFFIX, WARMUPS, REPEATS)
            self.assertIn(contains, str(cm.exception))

    def test_clean_copy_passes(self):
        with tempfile.TemporaryDirectory() as td:
            td = pathlib.Path(td)
            self._copy(td)
            pts = s3.series_points(td, SUFFIX, WARMUPS, REPEATS)
        self.assertEqual([p for p, _, _ in pts], list(s3.PBREAK))

    def test_same_p_rejects_non_numeric(self):
        self.assertTrue(s3._same_p(0.2, 0.2))
        for bad in (None, "0.2", True, False, [0.2]):
            self.assertFalse(s3._same_p(bad, 0.2))

    def test_p_and_metadata(self):
        fn = NAMES[1]  # p = 0.2
        self._value_error(fn, lambda d: d.__setitem__("p", None), "p None != 0.2")
        self._value_error(fn, lambda d: d.__setitem__("p", "0.2"), "p '0.2' != 0.2")
        self._value_error(fn, lambda d: d.__setitem__("p", True), "p True != 0.2")
        self._value_error(fn, lambda d: d.__setitem__("repeats", 10), "unexpected metadata")
        self._value_error(fn, lambda d: d.__setitem__("warmups", 2), "unexpected metadata")
        self._value_error(fn, lambda d: d.__setitem__("masked_attention", "default"), "unexpected metadata")
        self._value_error(fn, lambda d: d.__setitem__("model", "other"), "unexpected metadata")
        self._value_error(fn, lambda d: d.__setitem__("index", 1), "unexpected metadata")

    def test_logits_layers_and_shape(self):
        fn = NAMES[0]
        self._value_error(fn, lambda d: d.__setitem__("replica_logits_equal", False),
                          "replica logits not equal")
        self._value_error(fn, lambda d: d.__setitem__("replica_max_abs_diff", 0.01),
                          "replica logits not equal")
        self._value_error(fn, lambda d: d.__setitem__("n_layers", 24), "n_layers 24 != 36")
        self._value_error(fn, lambda d: d.__setitem__("C", d["C"] + 1), "differ in C/Q")
        self._value_error(fn, lambda d: d.__setitem__("Q", d["Q"] + 1), "differ in C/Q")
        self._value_error(fn, lambda d: d.__setitem__("dataset", "../other.json"),
                          "different datasets")

    def test_missing_file_is_named(self):
        with tempfile.TemporaryDirectory() as td:
            td = pathlib.Path(td)
            self._copy(td)
            (td / NAMES[2]).unlink()
            with self.assertRaises(FileNotFoundError) as cm:
                s3.series_points(td, SUFFIX, WARMUPS, REPEATS)
            self.assertIn("missing input file", str(cm.exception))
            self.assertIn(NAMES[2], str(cm.exception))

    def test_replica_jump_se_unrounded(self):
        # The raw helper agrees with analyze_series's rounded jump SE and keeps
        # the digits that a quadrature combination needs.
        for name, cfg in s3.SERIES.items():
            res = s3.analyze_series(RES, cfg["suffix"], cfg["warmups"], cfg["repeats"])
            raw = s3.replica_jump_se(RES, cfg["suffix"], cfg["warmups"], cfg["repeats"])
            self.assertEqual(f"{raw:.2f}", f"{res['jump_se']['replica_total']:.2f}", name)
        r15 = s3.replica_jump_se(RES, "cudnn_normal", 2, 20, model="Qwen/Qwen2.5-1.5B-Instruct",
                                 tag="1.5b", layers=28)
        r3b = s3.replica_jump_se(RES, "cudnn_normal", 2, 20)
        self.assertEqual((f"{r15:.4f}", f"{r3b:.4f}"), ("1.4255", "3.4661"))
        # squaring the rounded 2-dp values instead moves the combined SE by 0.01
        self.assertEqual(f"{math.sqrt(2.7232 ** 2 + 1.43 ** 2):.4f}", "3.0758")
        self.assertEqual(f"{math.sqrt(2.7232 ** 2 + r15 ** 2):.4f}", "3.0737")

    def test_n_selected_checked(self):
        with tempfile.TemporaryDirectory() as td:
            td = pathlib.Path(td)
            self._copy(td)
            p = td / NAMES[0]
            d = json.loads(p.read_text())
            d["n_selected"] = d["n_selected"] + 1
            p.write_text(json.dumps(d))
            with self.assertRaises(ValueError) as cm:
                s3.analyze_series(td, SUFFIX, WARMUPS, REPEATS)
            self.assertIn("n_selected", str(cm.exception))

    def test_replica_jump_se_checks_n_selected(self):
        with tempfile.TemporaryDirectory() as td:
            td = pathlib.Path(td)
            self._copy(td)
            for p in s3.PBREAK:
                fn = td / f"stage2_breakdown_3b_example0_p{p:g}_cudnn_r20.json"
                d = json.loads(fn.read_text())
                good = d["n_selected"]
                for bad in (good + 1, True, str(good)):
                    d["n_selected"] = bad
                    fn.write_text(json.dumps(d))
                    with self.assertRaises(ValueError) as cm:
                        s3.replica_jump_se(td, SUFFIX, WARMUPS, REPEATS)
                    self.assertIn(f"p={p}: n_selected {bad} !=", str(cm.exception))
                d["n_selected"] = good
                fn.write_text(json.dumps(d))
            self.assertAlmostEqual(s3.replica_jump_se(td, SUFFIX, WARMUPS, REPEATS),
                                   s3.replica_jump_se(RES, SUFFIX, WARMUPS, REPEATS), places=9)


if __name__ == "__main__":
    unittest.main()
