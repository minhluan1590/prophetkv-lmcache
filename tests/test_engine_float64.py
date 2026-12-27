"""Float64 parity: every identity of the engine must hold to ~1e-9 when the
tiny model runs in float64.  Float32 tests use 1e-5..1e-4 tolerances that can
hide a wrong convention; at double precision the conventions must be exact."""

import unittest

import torch
from transformers import Qwen2Config, Qwen2ForCausalLM

from prophetkv.hf_engine import BlendEngine
from prophetkv.rope import apply_rope

TOL = 1e-9


def make_model_double(seed=0, layers=3):
    torch.manual_seed(seed)
    cfg = Qwen2Config(
        vocab_size=256,
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=layers,
        num_attention_heads=4,
        num_key_value_heads=2,
        max_position_embeddings=512,
        rope_theta=10000.0,
    )
    model = Qwen2ForCausalLM(cfg).double()
    model.eval()
    return model


class EngineFloat64Test(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.model = make_model_double()
        cls.engine = BlendEngine(cls.model)
        cls.chunk_ids = [torch.arange(1, 9), torch.arange(9, 17)]
        cls.query_ids = torch.arange(20, 25)
        cls.ctx_ids = torch.cat(cls.chunk_ids)
        states = [cls.engine.chunk_kv(c) for c in cls.chunk_ids]
        cls.ctx_k, cls.ctx_v = cls.engine.assemble_context(states)

    def test_dtype_is_float64(self):
        self.assertEqual(self.ctx_k[0].dtype, torch.float64)
        qp = self.engine.query_pass(self.ctx_k, self.ctx_v, self.query_ids)
        self.assertEqual(qp["alpha"].dtype, torch.float64)
        self.assertEqual(qp["logits"].dtype, torch.float64)

    def test_full_matches_plain_forward(self):
        ids = torch.cat([self.ctx_ids, self.query_ids])
        ref = self.model(input_ids=ids.unsqueeze(0), logits_to_keep=1).logits[0, -1]
        full = self.engine.full(self.ctx_ids, self.query_ids)
        self.assertLess((full["logits"] - ref).abs().max().item(), TOL)

    def test_prophetkv_p1_equals_full(self):
        full = self.engine.full(self.ctx_ids, self.query_ids)
        out = self.engine.prophetkv(
            self.ctx_k, self.ctx_v, self.ctx_ids, self.query_ids, p=1.0
        )
        self.assertLess((out["logits"] - full["logits"]).abs().max().item(), TOL)
        for l in range(3):
            self.assertLess((out["k"][l] - full["k"][l]).abs().max().item(), TOL)
            self.assertLess((out["v"][l] - full["v"][l]).abs().max().item(), TOL)

    def test_prophetkv_p0_equals_naive(self):
        naive = self.engine.naive(self.ctx_k, self.ctx_v, self.query_ids)
        out = self.engine.prophetkv(
            self.ctx_k, self.ctx_v, self.ctx_ids, self.query_ids, p=0.0
        )
        self.assertLess((out["logits"] - naive["logits"]).abs().max().item(), TOL)
        for l in range(3):
            self.assertLess((out["k"][l] - naive["k"][l]).abs().max().item(), TOL)
            self.assertLess((out["v"][l] - naive["v"][l]).abs().max().item(), TOL)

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
        self.assertLess((naive["logits"] - out.logits[0, -1]).abs().max().item(), TOL)

    def test_cacheblend_ratio_one_equals_full(self):
        full = self.engine.full(self.ctx_ids, self.query_ids)
        for cl in (0, 1, 2):
            out = self.engine.cacheblend(
                self.ctx_k, self.ctx_v, self.ctx_ids, self.query_ids,
                check_layer=cl, recomp_ratio=1.0,
            )
            self.assertLess((out["logits"] - full["logits"]).abs().max().item(), TOL)

    def test_query_pass_alpha_matches_independent_dense_reference(self):
        """Layer-0 alpha computed straight from the definition: context-only
        softmax of q_query . k_ctx^T / sqrt(d), mean over query heads and query
        tokens (an independent path from the engine's renormalised-full one)."""
        layer = self.model.model.layers[0]
        attn = layer.self_attn
        c = self.ctx_ids.numel()
        q_len = self.query_ids.numel()
        h = self.model.model.embed_tokens(self.query_ids)
        x = layer.input_layernorm(h)
        q = attn.q_proj(x).view(q_len, self.engine.num_heads, self.engine.head_dim).transpose(0, 1)
        k = attn.k_proj(x).view(q_len, self.engine.num_kv_heads, self.engine.head_dim).transpose(0, 1)
        cos, sin = self.engine.rope_tables(torch.arange(c, c + q_len))
        q = apply_rope(q, cos[None], sin[None])
        k = apply_rope(k, cos[None], sin[None])
        k_ctx = self.ctx_k[0].repeat_interleave(self.engine.n_rep, dim=0)  # [H, c, d]
        scores = torch.matmul(q, k_ctx.transpose(-1, -2)) * attn.scaling  # [H, q, c]
        w = torch.softmax(scores, dim=-1)
        alpha0 = w.mean(dim=(0, 1))
        qp = self.engine.query_pass(self.ctx_k, self.ctx_v, self.query_ids)
        self.assertLess((qp["alpha"][0] - alpha0).abs().max().item(), TOL)
        self.assertLess((qp["alpha"].sum(-1) - 1.0).abs().max().item(), TOL)

    def test_alpha_softmax_domain_full_differs_from_context_domain(self):
        """softmax_domain='full' uses the full causal softmax's context columns
        (not renormalised): its context mass is strictly below 1 for a non-empty
        query span."""
        eng = BlendEngine(self.model, softmax_domain="full")
        a_full = eng.query_pass(self.ctx_k, self.ctx_v, self.query_ids)["alpha"]
        a_ctx = self.engine.query_pass(self.ctx_k, self.ctx_v, self.query_ids)["alpha"]
        self.assertTrue(bool((a_full.sum(-1) <= 1.0 + 1e-12).all()))
        self.assertTrue(bool((a_ctx.sum(-1) - 1.0).abs().max() < 1e-12))
        self.assertFalse(torch.allclose(a_full, a_ctx, atol=1e-6))


if __name__ == "__main__":
    unittest.main()
