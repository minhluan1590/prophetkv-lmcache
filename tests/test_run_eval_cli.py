"""CLI options of bench/run_eval.py (parsing only; no model is loaded)."""

import io
import sys
import unittest
from contextlib import redirect_stderr
from unittest.mock import patch

from bench.run_eval import MODES, first_token_id, parse_args


class TestRunEvalCli(unittest.TestCase):
    def _parse(self, *argv):
        with patch.object(sys, "argv", ["run_eval.py", "--dataset", "d.json", *argv]):
            return parse_args()

    def test_defaults(self):
        a = self._parse()
        self.assertEqual(a.softmax_domain, "context")
        self.assertEqual(a.modes, ",".join(MODES))
        self.assertEqual(a.p, 0.2)
        self.assertEqual(a.check_layer, 1)
        self.assertEqual(a.start, 0)

    def test_softmax_domain_override(self):
        a = self._parse("--softmax-domain", "full")
        self.assertEqual(a.softmax_domain, "full")

    def test_softmax_domain_rejects_unknown(self):
        with redirect_stderr(io.StringIO()):
            with self.assertRaises(SystemExit):
                self._parse("--softmax-domain", "bogus")

    def test_stage1_attention_option(self):
        self.assertEqual(self._parse().stage1_attention, "dense")
        self.assertEqual(self._parse("--stage1-attention", "bf16").stage1_attention, "bf16")
        with redirect_stderr(io.StringIO()):
            with self.assertRaises(SystemExit):
                self._parse("--stage1-attention", "bogus")

    def test_modes_subset_passthrough(self):
        a = self._parse("--modes", "prophetkv")
        self.assertEqual(a.modes, "prophetkv")

    def test_store_indices_flag(self):
        self.assertFalse(self._parse().store_indices)
        self.assertTrue(self._parse("--store-indices").store_indices)

    def test_start_and_n_passthrough(self):
        a = self._parse("--start", "50", "--n", "30")
        self.assertEqual((a.start, a.n), (50, 30))

    def test_require_cuda_flag(self):
        self.assertFalse(self._parse().require_cuda)
        self.assertTrue(self._parse("--require-cuda").require_cuda)

    def test_layout_option(self):
        self.assertEqual(self._parse().layout, "raw")
        self.assertEqual(self._parse("--layout", "chat").layout, "chat")
        with redirect_stderr(io.StringIO()):
            with self.assertRaises(SystemExit):
                self._parse("--layout", "bogus")

    def test_start_n_and_modes_validation(self):
        # a negative start used to slice from the tail (and label the rows
        # with negative indices), and an unknown or repeated mode ran or
        # overwrote silently
        for bad in (["--start", "-1"], ["--n", "0"], ["--n", "-5"],
                    ["--modes", "full,bogus"], ["--modes", "full,full"], ["--modes", ","]):
            with redirect_stderr(io.StringIO()) as err:
                with self.assertRaises(SystemExit) as cm:
                    self._parse(*bad)
            self.assertEqual(cm.exception.code, 2, bad)
            self.assertNotEqual(err.getvalue(), "", bad)

    def test_p_check_layer_and_max_new_tokens_validation(self):
        # the engine raises only when the mode that uses the value runs; the
        # CLI refuses out-of-range values whatever the mode subset
        for bad in (["--p", "-0.1"], ["--p", "1.5"], ["--check-layer", "-1"],
                    ["--max-new-tokens", "0"], ["--max-new-tokens", "-3"]):
            with redirect_stderr(io.StringIO()) as err:
                with self.assertRaises(SystemExit) as cm:
                    self._parse(*bad)
            self.assertEqual(cm.exception.code, 2, bad)
            self.assertNotEqual(err.getvalue(), "", bad)
        for ok in (["--p", "0"], ["--p", "1"], ["--check-layer", "0"],
                   ["--max-new-tokens", "1"]):
            self._parse(*ok)


class TestRunEvalEmptyWindow(unittest.TestCase):
    def test_start_past_end_exits_before_loading_a_model(self):
        # used to write an all-zero summary with exit 0 (after loading the
        # model); now main() reads the dataset first and exits with a message
        import json
        import pathlib
        import tempfile
        from unittest import mock

        import bench.run_eval as re_mod
        with tempfile.TemporaryDirectory() as td:
            ds = pathlib.Path(td) / "d.json"
            ds.write_text(json.dumps([{"question": "q", "answers": ["a"], "ctxs": []}]))
            boom = mock.Mock(side_effect=AssertionError("model must not be loaded"))
            with patch.object(sys, "argv", ["run_eval.py", "--dataset", str(ds),
                                            "--start", "5", "--n", "1"]), \
                    patch.object(re_mod, "AutoTokenizer", boom), \
                    patch.object(re_mod, "AutoModelForCausalLM", boom):
                with self.assertRaises(SystemExit) as cm:
                    re_mod.main()
        self.assertIn("--start 5 is past the end of the dataset (1 examples)",
                      str(cm.exception))


class TestRequireCuda(unittest.TestCase):
    def test_refuses_cpu_before_loading_a_model(self):
        import json
        import pathlib
        import tempfile
        from unittest import mock

        import bench.run_eval as re_mod
        with tempfile.TemporaryDirectory() as td:
            ds = pathlib.Path(td) / "d.json"
            ds.write_text(json.dumps([{"question": "q", "answers": ["a"], "ctxs": []}]))
            boom = mock.Mock(side_effect=AssertionError("model must not be loaded"))
            with patch.object(sys, "argv", ["run_eval.py", "--dataset", str(ds), "--n", "1", "--require-cuda"]), \
                    patch.object(re_mod.torch.cuda, "is_available", return_value=False), \
                    patch.object(re_mod, "AutoTokenizer", boom), \
                    patch.object(re_mod, "AutoModelForCausalLM", boom):
                with self.assertRaises(SystemExit) as cm:
                    re_mod.main()
        self.assertIn("--require-cuda", str(cm.exception))


class TestFirstTokenId(unittest.TestCase):
    def test_list_of_ints(self):
        self.assertEqual(first_token_id([327, 5]), 327)

    def test_empty_is_none(self):
        self.assertIsNone(first_token_id([]))


if __name__ == "__main__":
    unittest.main()
