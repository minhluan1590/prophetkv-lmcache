"""CPU tests for the input checks of bench/lowp_kernel_pairs.py (no GPU).

Each test copies the stored inputs to a temporary directory, mutates one
field of one file, and checks that build() refuses it with a ValueError (or
FileNotFoundError for a missing file).
"""

import json
import pathlib
import shutil
import tempfile
import unittest

from bench import lowp_kernel_pairs as lkp

ROOT = pathlib.Path(__file__).resolve().parents[1]
RES = ROOT / "bench" / "results"


def _copy_inputs(dst):
    for p in lkp.PS:
        for k in lkp.KERNELS:
            shutil.copy(RES / f"timing_0.5b_n1_p{p:g}_lowp_{k}.json", dst)
        shutil.copy(RES / f"timing_0.5b_n1_p{p:g}.json", dst)
    shutil.copy(RES / "masked_attn_scaling.json", dst)


def _mutate_json(path, fn):
    d = json.loads(path.read_text())
    fn(d)
    path.write_text(json.dumps(d))


class TestLowpKernelPairsValidation(unittest.TestCase):
    def _build_with(self, edits=None, remove=None):
        with tempfile.TemporaryDirectory() as td:
            td = pathlib.Path(td)
            _copy_inputs(td)
            for fn, mut in (edits or []):
                _mutate_json(td / fn, mut)
            if remove:
                (td / remove).unlink()
            return lkp.build(td, td / "masked_attn_scaling.json", 1)

    def _value_error(self, edits=None, contains=None):
        with self.assertRaises(ValueError) as cm:
            self._build_with(edits)
        if contains:
            self.assertIn(contains, str(cm.exception))
        return str(cm.exception)

    def test_unmodified_copy_matches_stored_json(self):
        built = self._build_with()
        stored = json.loads((RES / "lowp_kernel_pairs_0.5b.json").read_text())
        self.assertEqual([pathlib.Path(x).name for x in built["files"]],
                         [pathlib.Path(x).name for x in stored["files"]])
        self.assertEqual([pathlib.Path(x).name for x in built["auto_files"]],
                         [pathlib.Path(x).name for x in stored["auto_files"]])
        built["files"] = stored["files"]
        built["auto_files"] = stored["auto_files"]
        self.assertEqual(pathlib.Path(built["probe"]).name, "masked_attn_scaling.json")
        built["probe"] = stored["probe"]
        self.assertEqual(built, stored)

    def test_output_paths_point_into_res_dir(self):
        """files / auto_files / probe are derived from --res-dir and --probe
        (with the default res-dir they read bench/results/...), not
        hard-coded to bench/results."""
        with tempfile.TemporaryDirectory() as td:
            td = pathlib.Path(td)
            _copy_inputs(td)
            built = lkp.build(td, td / "masked_attn_scaling.json", 1)
        for key, n in (("files", 6), ("auto_files", 3)):
            self.assertEqual(len(built[key]), n)
            for x in built[key]:
                self.assertEqual(pathlib.Path(x).parent, td, x)
        self.assertEqual(pathlib.Path(built["probe"]).parent, td)

    def test_pair_file_metadata_p_and_kernel(self):
        fn = "timing_0.5b_n1_p0.02_lowp_cudnn.json"
        self._value_error([(fn, lambda d: d.__setitem__("warmups", 1))], contains="expected")
        self._value_error([(fn, lambda d: d.__setitem__("p", 0.05))], contains="p 0.05 != 0.02")
        self._value_error([(fn, lambda d: d.__setitem__("p", None))], contains="p None != 0.02")
        self._value_error([(fn, lambda d: d.__setitem__("cudnn_masked", None))],
                          contains="cudnn_masked None != True")
        fn2 = "timing_0.5b_n1_p0.1_lowp_default.json"
        self._value_error([(fn2, lambda d: d.__setitem__("cudnn_masked", True))],
                          contains="cudnn_masked True != None")

    def test_auto_reference_file_metadata(self):
        fn = "timing_0.5b_n1_p0.05.json"
        self._value_error([(fn, lambda d: d.__setitem__("repeats", 10))], contains="expected")
        self._value_error([(fn, lambda d: d.__setitem__("masked_attention", "cudnn"))],
                          contains="expected")
        self._value_error([(fn, lambda d: d.__setitem__("p", 0.1))], contains="p 0.1 != 0.05")

    def test_probe_query_and_n_selected(self):
        fn = "masked_attn_scaling.json"
        self._value_error([(fn, lambda d: d.__setitem__("query", 44))], contains="probe query")
        self._value_error([(fn, lambda d: d["models"]["0.5B"].__setitem__("num_layers", None))],
                          contains="probe query")

        def nsel(d):
            for sh in d["models"]["0.5B"]["shapes"]:
                if sh["C"] == 6005 and sh["rows"] == 165:
                    sh["n_selected"] = 121

        self._value_error([(fn, nsel)], contains="n_selected 121 != 120")
        self._value_error([(fn, lambda d: d["models"]["0.5B"].__setitem__("model", "other"))],
                          contains="not found in probe")

    def test_missing_file_is_named(self):
        with self.assertRaises(FileNotFoundError) as cm:
            self._build_with(remove="timing_0.5b_n1_p0.05_lowp_default.json")
        self.assertIn("missing input file", str(cm.exception))
        self.assertIn("timing_0.5b_n1_p0.05_lowp_default.json", str(cm.exception))

    def test_example_index_and_dataset(self):
        fn = "timing_0.5b_n1_p0.02_lowp_cudnn.json"
        self._value_error([(fn, lambda d: d["examples"][0].__setitem__("index", 1))],
                          contains="example index 1 != 0")
        fn2 = "timing_0.5b_n1_p0.05.json"
        self._value_error([(fn2, lambda d: d["examples"][0].__setitem__("index", None))],
                          contains="example index None != 0")
        self._value_error([(fn, lambda d: d.__setitem__("dataset", "../other.json"))],
                          contains="timing files differ in dataset")
        self._value_error([("masked_attn_scaling.json", lambda d: d.__setitem__("dataset", "../other.json"))],
                          contains="probe dataset '../other.json' != timing dataset")

    def test_cli_prints_selected_count_per_p(self):
        import contextlib
        import io
        with tempfile.TemporaryDirectory() as td:
            td = pathlib.Path(td)
            _copy_inputs(td)
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                rc = lkp.main(["--res-dir", str(td), "--probe", str(td / "masked_attn_scaling.json")])
        self.assertEqual(rc, 0)
        out = buf.getvalue()
        self.assertIn("p=0.02 n=120 ", out)
        self.assertIn("p=0.05 n=300 ", out)
        self.assertIn("p=0.1 n=600 ", out)


if __name__ == "__main__":
    unittest.main()
