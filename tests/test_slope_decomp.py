"""CPU tests for the input checks of bench/slope_decomp.py (no GPU).

Each test copies the stored inputs to a temporary directory, mutates one
field of one file, and checks that build() refuses it with a ValueError (or
FileNotFoundError for a missing file) naming the problem.
"""

import json
import pathlib
import shutil
import tempfile
import unittest

from bench import slope_decomp as sd

ROOT = pathlib.Path(__file__).resolve().parents[1]
RES = ROOT / "bench" / "results"


def _copy_inputs(dst):
    for tag in ("0.5b", "1.5b", "3b"):
        for p in sd.PBREAK:
            shutil.copy(RES / f"stage2_breakdown_{tag}_example0_p{p:g}_cudnn_sweep.json", dst)
        for p in sd.PS6:
            shutil.copy(RES / f"timing_{tag}_n1_p{p:g}.json", dst)
        for p in sd.PBREAK:
            shutil.copy(RES / f"timing_{tag}_n1_p{p:g}_cudnn_sweep.json", dst)
    shutil.copy(RES / "masked_attn_scaling.json", dst)


def _mutate_json(path, fn):
    d = json.loads(path.read_text())
    fn(d)
    path.write_text(json.dumps(d))


class TestSlopeDecompValidation(unittest.TestCase):
    def _build_with(self, edits=None, remove=None):
        """Copy inputs, apply edits [(filename, mutator)], remove a file, build."""
        with tempfile.TemporaryDirectory() as td:
            td = pathlib.Path(td)
            _copy_inputs(td)
            for fn, mut in (edits or []):
                _mutate_json(td / fn, mut)
            if remove:
                (td / remove).unlink()
            return sd.build(td, td / "masked_attn_scaling.json")

    def _value_error(self, edits=None, remove=None, contains=None):
        with self.assertRaises(ValueError) as cm:
            self._build_with(edits, remove)
        if contains:
            self.assertIn(contains, str(cm.exception))
        return str(cm.exception)

    def test_unmodified_copy_matches_stored_json(self):
        built = self._build_with()
        stored = json.loads((RES / "slope_decomp.json").read_text())
        # Paths of the temporary copies are absolute (outside the repo): check
        # their file names and compare every number against the stored JSON.
        for l in ("0.5B", "1.5B", "3B"):
            b, s = built["models"][l], stored["models"][l]
            for k in ("breakdown_files", "timing_files"):
                self.assertEqual([pathlib.Path(x).name for x in b[k]],
                                 [pathlib.Path(x).name for x in s[k]])
                b[k] = s[k]
            self.assertEqual([pathlib.Path(x).name for x in b["session_timing"]["files"]],
                             [pathlib.Path(x).name for x in s["session_timing"]["files"]])
            b["session_timing"]["files"] = s["session_timing"]["files"]
        self.assertEqual(pathlib.Path(built["probe"]).name, "masked_attn_scaling.json")
        self.assertEqual(stored["probe"], "bench/results/masked_attn_scaling.json")
        built["probe"] = stored["probe"]
        self.assertEqual(built, stored)

    def test_breakdown_metadata_and_p(self):
        fn = "stage2_breakdown_0.5b_example0_p0.2_cudnn_sweep.json"
        self._value_error([(fn, lambda d: d.__setitem__("p", 0.3))], contains="p 0.3 != 0.2")
        # a null p is refused as a bad value, not raised as a TypeError
        self._value_error([(fn, lambda d: d.__setitem__("p", None))], contains="p None != 0.2")
        self._value_error([(fn, lambda d: d.__setitem__("masked_attention", "auto"))],
                          contains="unexpected metadata")
        self._value_error([(fn, lambda d: d.__setitem__("replica_logits_equal", False))],
                          contains="replica logits not equal")

    def test_normal_timing_metadata_and_p(self):
        fn = "timing_0.5b_n1_p0.2.json"
        self._value_error([(fn, lambda d: d.__setitem__("warmups", 1))], contains="unexpected metadata")
        self._value_error([(fn, lambda d: d.__setitem__("repeats", 10))], contains="unexpected metadata")
        self._value_error([(fn, lambda d: d.__setitem__("p", 0.3))], contains="p 0.3 != 0.2")
        self._value_error([(fn, lambda d: d.__setitem__("p", "0.2"))], contains="p '0.2' != 0.2")

    def test_session_timing_metadata_and_p(self):
        fn = "timing_1.5b_n1_p0.2_cudnn_sweep.json"
        self._value_error([(fn, lambda d: d.__setitem__("repeats", 10))], contains="unexpected metadata")
        self._value_error([(fn, lambda d: d.__setitem__("cudnn_masked", False))],
                          contains="cudnn_masked False")
        self._value_error([(fn, lambda d: d.__setitem__("p", 0.5))], contains="p 0.5 != 0.2")

    def test_probe_query_layers_and_n_selected(self):
        fn = "masked_attn_scaling.json"
        self._value_error([(fn, lambda d: d.__setitem__("query", 44))], contains="probe query/layers")

        def layers(d):
            d["models"]["1.5B"]["num_layers"] = 24

        self._value_error([(fn, layers)], contains="probe query/layers")

        def nsel(d):
            for sh in d["models"]["0.5B"]["shapes"]:
                if sh["C"] == 6005 and sh["rows"] == 165:
                    sh["n_selected"] = 121

        self._value_error([(fn, nsel)], contains="n_selected 121 != 120")

    def test_missing_file_is_named(self):
        with self.assertRaises(FileNotFoundError) as cm:
            self._build_with(remove="timing_0.5b_n1_p0.05.json")
        self.assertIn("missing input file", str(cm.exception))
        self.assertIn("timing_0.5b_n1_p0.05.json", str(cm.exception))


if __name__ == "__main__":
    unittest.main()
