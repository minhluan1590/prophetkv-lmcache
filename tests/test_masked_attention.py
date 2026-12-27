"""Unit tests for the masked_attention option of BlendEngine (CPU)."""

import unittest

import torch

from prophetkv.hf_engine import BlendEngine
from tests.test_engine_small import make_model


class TestMaskedAttentionOption(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.model = make_model()
        cls.engine = BlendEngine(cls.model)
        cls.ctx_ids = torch.arange(1, 17)
        cls.query_ids = torch.arange(20, 25)
        states = [
            cls.engine.chunk_kv(c)
            for c in (torch.arange(1, 9), torch.arange(9, 17))
        ]
        cls.ctx_k, cls.ctx_v = cls.engine.assemble_context(states)

    def test_invalid_value_raises(self):
        for bad in ("cudnn", "efficient", ""):
            with self.assertRaisesRegex(ValueError, "masked_attention"):
                BlendEngine(self.model, masked_attention=bad)

    def test_default_option_runs_and_matches_auto(self):
        self.assertEqual(self.engine.masked_attention, "auto")
        eng_default = BlendEngine(self.model, masked_attention="default")
        self.assertEqual(eng_default.masked_attention, "default")
        a = self.engine.prophetkv(
            self.ctx_k, self.ctx_v, self.ctx_ids, self.query_ids, p=0.25
        )
        b = eng_default.prophetkv(
            self.ctx_k, self.ctx_v, self.ctx_ids, self.query_ids, p=0.25
        )
        self.assertTrue(torch.allclose(a["logits"], b["logits"], atol=1e-6))
        self.assertEqual(a["selected"].tolist(), b["selected"].tolist())

    def test_masked_attention_helper_on_cpu(self):
        # On CPU the helper must take the default kernel path and return
        # [H, R, d] attention output.
        h, r, s, d = 4, 5, 9, 16
        q = torch.randn(h, r, d)
        k = torch.randn(h, s, d)
        v = torch.randn(h, s, d)
        allow = torch.ones(r, s, dtype=torch.bool).tril_()
        out = self.engine._masked_attention(q, k, v, allow)
        self.assertEqual(tuple(out.shape), (h, r, d))
        self.assertIsNone(self.engine._cudnn_masked)  # not tried on CPU


if __name__ == "__main__":
    unittest.main()
