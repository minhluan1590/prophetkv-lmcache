"""bench/full_vs_hf.py: CLI, comparison on a tiny CPU model, stored GPU check."""

import json
import pathlib
import unittest
from types import SimpleNamespace

from bench.full_vs_hf import compare_full_to_plain, parse_args
from tests.test_engine_small import make_model

ROOT = pathlib.Path(__file__).resolve().parents[1]
RES = ROOT / "bench" / "results"


class _Tok:
    """Deterministic stand-in tokenizer: 12 ids per piece from the text length."""

    def __call__(self, text, add_special_tokens=False):
        return SimpleNamespace(input_ids=[1 + (i % 40) for i in range(min(len(text), 12))])


class TestFullVsHf(unittest.TestCase):
    def test_cli_defaults(self):
        a = parse_args(["--dataset", "d.json"])
        self.assertEqual(a.index, 0)
        self.assertIn("Qwen/Qwen2.5-0.5B-Instruct", a.models)
        self.assertIn("Qwen/Qwen2.5-1.5B-Instruct", a.models)

    def test_compare_on_tiny_model_is_bitwise(self):
        m = make_model(seed=3)
        ex = {"question": "Who?", "answers": ["x"],
              "ctxs": [{"title": "a", "text": "alpha beta"},
                       {"title": "b", "text": "gamma delta"}]}
        rec = compare_full_to_plain(m, _Tok(), ex, 0)
        self.assertTrue(rec["logits_equal_bitwise"])
        self.assertEqual(rec["logits_max_abs_diff"], 0.0)
        self.assertTrue(rec["top1_equal"])
        self.assertTrue(rec["kv_equal_bitwise"])
        self.assertEqual(rec["kv_max_abs_diff"], 0.0)
        self.assertEqual(rec["n_layers"], 3)
        self.assertEqual(rec["index"], 0)

    def test_stored_gpu_check_is_bitwise_for_three_models(self):
        d = json.loads((RES / "full_vs_hf_example0.json").read_text())
        self.assertEqual(d["device"], "cuda")
        self.assertEqual([r["model"] for r in d["runs"]],
                         ["Qwen/Qwen2.5-0.5B-Instruct", "Qwen/Qwen2.5-1.5B-Instruct",
                          "Qwen/Qwen2.5-3B-Instruct"])
        for r in d["runs"]:
            self.assertTrue(r["logits_equal_bitwise"], r["model"])
            self.assertTrue(r["kv_equal_bitwise"], r["model"])
            self.assertTrue(r["top1_equal"], r["model"])
            self.assertEqual(r["logits_max_abs_diff"], 0.0)
            self.assertEqual(r["kv_max_abs_diff"], 0.0)
            self.assertEqual(r["dtype"], "torch.bfloat16")
            self.assertEqual(r["attn_implementation"], "sdpa")


if __name__ == "__main__":
    unittest.main()
