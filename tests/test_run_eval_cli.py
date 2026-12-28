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

    def test_layout_option(self):
        self.assertEqual(self._parse().layout, "raw")
        self.assertEqual(self._parse("--layout", "chat").layout, "chat")
        with redirect_stderr(io.StringIO()):
            with self.assertRaises(SystemExit):
                self._parse("--layout", "bogus")


class TestFirstTokenId(unittest.TestCase):
    def test_list_of_ints(self):
        self.assertEqual(first_token_id([327, 5]), 327)

    def test_empty_is_none(self):
        self.assertIsNone(first_token_id([]))


if __name__ == "__main__":
    unittest.main()
