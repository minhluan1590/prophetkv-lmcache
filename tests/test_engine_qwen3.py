"""Qwen3-style attention (q_norm / k_norm on the head projections) on a tiny
random model: the engine's identities must still hold when the projections
are normalised before RoPE."""

import unittest

import torch
from transformers import Qwen3Config, Qwen3ForCausalLM

from prophetkv.hf_engine import BlendEngine


def make_qwen3(seed=0, layers=3, qk_norm=True):
    torch.manual_seed(seed)
    cfg = Qwen3Config(
        vocab_size=256,
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=layers,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=16,
        max_position_embeddings=512,
        rope_theta=10000.0,
    )
    model = Qwen3ForCausalLM(cfg)
    if not qk_norm:
        # Capability check for the test itself: strip the norms and the
        # engine must produce the plain projection (so the test can tell).
        for layer in model.model.layers:
            layer.self_attn.q_norm = torch.nn.Identity()
            layer.self_attn.k_norm = torch.nn.Identity()
    model.eval()
    return model


class Qwen3EngineTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.model = make_qwen3()
        cls.engine = BlendEngine(cls.model)
        cls.chunk_ids = [torch.arange(1, 9), torch.arange(9, 17)]
        cls.query_ids = torch.arange(20, 25)
        cls.ctx_ids = torch.cat(cls.chunk_ids)
        states = [cls.engine.chunk_kv(c) for c in cls.chunk_ids]
        cls.ctx_k, cls.ctx_v = cls.engine.assemble_context(states)

    def test_model_has_qk_norm(self):
        a = self.model.model.layers[0].self_attn
        self.assertIsNotNone(getattr(a, "q_norm", None))
        self.assertIsNotNone(getattr(a, "k_norm", None))

    def test_qkv_applies_qk_norm(self):
        """_qkv must equal q_norm(q_proj(x)).view().transpose() exactly, and
        must differ from the un-normalised projection."""
        layer = self.model.model.layers[0]
        x = torch.randn(5, 64)
        q, k, v = self.engine._qkv(layer, x)
        a = layer.self_attn
        q_ref = a.q_norm(a.q_proj(x).view(5, 4, 16)).transpose(0, 1)
        k_ref = a.k_norm(a.k_proj(x).view(5, 2, 16)).transpose(0, 1)
        v_ref = a.v_proj(x).view(5, 2, 16).transpose(0, 1)
        self.assertTrue(torch.allclose(q, q_ref, atol=1e-6))
        self.assertTrue(torch.allclose(k, k_ref, atol=1e-6))
        self.assertTrue(torch.allclose(v, v_ref, atol=1e-6))
        q_plain = a.q_proj(x).view(5, 4, 16).transpose(0, 1)
        self.assertFalse(torch.allclose(q, q_plain, atol=1e-4))

    def test_full_matches_plain_forward(self):
        ids = torch.cat([self.ctx_ids, self.query_ids])
        ref = self.model(input_ids=ids.unsqueeze(0), logits_to_keep=1).logits[0, -1]
        full = self.engine.full(self.ctx_ids, self.query_ids)
        self.assertTrue(torch.allclose(full["logits"], ref, atol=1e-4))

    def test_prophetkv_p1_equals_full(self):
        full = self.engine.full(self.ctx_ids, self.query_ids)
        out = self.engine.prophetkv(
            self.ctx_k, self.ctx_v, self.ctx_ids, self.query_ids, p=1.0
        )
        self.assertEqual(out["selected"].numel(), self.ctx_ids.numel())
        self.assertTrue(torch.allclose(out["logits"], full["logits"], atol=1e-4))
        for l in range(3):
            self.assertTrue(torch.allclose(out["k"][l], full["k"][l], atol=1e-4))
            self.assertTrue(torch.allclose(out["v"][l], full["v"][l], atol=1e-4))

    def test_prophetkv_p0_equals_naive(self):
        naive = self.engine.naive(self.ctx_k, self.ctx_v, self.query_ids)
        out = self.engine.prophetkv(
            self.ctx_k, self.ctx_v, self.ctx_ids, self.query_ids, p=0.0
        )
        self.assertTrue(torch.allclose(out["logits"], naive["logits"], atol=1e-5))

    def test_naive_matches_hf_forward_with_prefilled_cache(self):
        naive = self.engine.naive(self.ctx_k, self.ctx_v, self.query_ids)
        cache = self.engine.cache_from_kv(self.ctx_k, self.ctx_v)
        c = self.ctx_ids.numel()
        q = self.query_ids.numel()
        out = self.model(
            input_ids=self.query_ids.unsqueeze(0),
            past_key_values=cache,
            position_ids=torch.arange(c, c + q).unsqueeze(0),
            use_cache=True,
        )
        self.assertTrue(torch.allclose(naive["logits"], out.logits[0, -1], atol=1e-4))

    def test_cacheblend_ratio_one_equals_full(self):
        full = self.engine.full(self.ctx_ids, self.query_ids)
        out = self.engine.cacheblend(
            self.ctx_k, self.ctx_v, self.ctx_ids, self.query_ids,
            check_layer=1, recomp_ratio=1.0,
        )
        self.assertTrue(torch.allclose(out["logits"], full["logits"], atol=1e-4))

    def test_alpha_is_normalised_per_layer(self):
        qp = self.engine.query_pass(self.ctx_k, self.ctx_v, self.query_ids)
        a = qp["alpha"]
        self.assertEqual(tuple(a.shape), (3, 16))
        self.assertTrue(torch.allclose(a.sum(-1), torch.ones(3), atol=1e-5))

    def test_identity_norms_keep_plain_projections(self):
        """With q_norm/k_norm = Identity, _qkv equals the plain projections
        (no extra normalisation) and the p=1 / p=0 invariants still hold."""
        m = make_qwen3(seed=0, qk_norm=False)
        eng = BlendEngine(m)
        layer = m.model.layers[0]
        x = torch.randn(4, 64)
        q, k, _ = eng._qkv(layer, x)
        a = layer.self_attn
        q_plain = a.q_proj(x).view(4, 4, 16).transpose(0, 1)
        k_plain = a.k_proj(x).view(4, 2, 16).transpose(0, 1)
        self.assertTrue(torch.allclose(q, q_plain, atol=1e-6))
        self.assertTrue(torch.allclose(k, k_plain, atol=1e-6))
        states = [eng.chunk_kv(c) for c in self.chunk_ids]
        ck, cv = eng.assemble_context(states)
        full = eng.full(self.ctx_ids, self.query_ids)
        out = eng.prophetkv(ck, cv, self.ctx_ids, self.query_ids, p=1.0)
        self.assertTrue(torch.allclose(out["logits"], full["logits"], atol=1e-4))


if __name__ == "__main__":
    unittest.main()
