"""Muse-Glimmer-style block in the reference engine (production track P1b).

``tests/glimmer_tiny.py`` is a tiny plain-PyTorch replica of the Muse-Glimmer
block of ``ref/vllm/vllm/models/muse_glimmer/common/model.py``:
Gemma-style sandwich norms, weightless fp32 QK-norm before RoPE, the query
pre-scaled by ``scale_query_by``, an attention output gate, a weightless
RMSNorm on the token embeddings, and the [sliding, sliding, sliding, full]
layer pattern with a window of 4 (the Muse-Glimmer-1.5-30B
[Local, Local, Local, Global] pattern at window 2048 in miniature).

The engine recognises the block from its modules (``pre_feedforward_layernorm``
/ ``post_feedforward_layernorm`` plus ``self_attn.qk_norm``,
``self_attn.output_gate_proj``, ``self_attn.scale_query_by``) and runs the
same four procedures on it.  What is checked:

* the block style is detected (``glimmer_style``) and the windows parsed;
* the engine's own causal forward equals the model's forward (logits) and
  its per-layer KV equals the model's own cache;
* ``prophetkv(p=1)`` == ``full`` (logits and per-layer K/V);
* ``prophetkv(p=0)`` == ``naive``;
* a single-chunk context makes ``naive`` == ``full``;
* ``alpha`` of a sliding layer is 0 outside the window and positive inside,
  the full layer's alpha is positive everywhere;
* the window is in effect (an all-full twin with the same weights differs);
* ``cacheblend(ratio=1.0)`` == ``full``.
"""

import unittest

import torch

from prophetkv.hf_engine import BlendEngine
from tests.glimmer_tiny import GlimmerTinyConfig, TinyGlimmerForCausalLM

WINDOW = 4
C = 16
Q = 5


def make_glimmer(seed=0, layer_types=None, sliding_window=WINDOW, qk_scale_factor=2.0):
    torch.manual_seed(seed)
    cfg = GlimmerTinyConfig(
        vocab_size=256, hidden_size=64, intermediate_size=128,
        num_hidden_layers=4, num_attention_heads=4, num_key_value_heads=2,
        head_dim=16, max_position_embeddings=512,
        layer_types=(layer_types if layer_types is not None
                     else ["sliding_attention", "sliding_attention",
                           "sliding_attention", "full_attention"]),
        sliding_window=sliding_window, qk_scale_factor=qk_scale_factor,
    )
    model = TinyGlimmerForCausalLM(cfg)
    model.eval()
    return model


def plain_logits(model, ids):
    with torch.no_grad():
        out = model(input_ids=ids.unsqueeze(0), use_cache=True, logits_to_keep=1)
    return out.logits[0, -1]


class GlimmerBlockTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.model = make_glimmer()
        cls.engine = BlendEngine(cls.model)
        cls.chunk_ids = [torch.arange(1, 9), torch.arange(9, 17)]
        cls.ctx_ids = torch.cat(cls.chunk_ids)
        cls.query_ids = torch.arange(20, 25)
        states = [cls.engine.chunk_kv(c) for c in cls.chunk_ids]
        cls.ctx_k, cls.ctx_v = cls.engine.assemble_context(states)

    def test_block_style_and_windows(self):
        self.assertTrue(self.engine.glimmer_style)
        self.assertEqual(self.engine.layer_windows, [4, 4, 4, None])
        self.assertTrue(self.engine.has_sliding)
        full_engine = BlendEngine(make_glimmer(layer_types=["full_attention"] * 4,
                                               sliding_window=None))
        self.assertTrue(full_engine.glimmer_style)
        self.assertFalse(full_engine.has_sliding)

    def test_causal_forward_equals_the_model_forward(self):
        ids_all = torch.cat([self.ctx_ids, self.query_ids])
        ks, vs, logits = self.engine._causal_forward(ids_all)
        self.assertTrue(torch.allclose(logits[0], plain_logits(self.model, ids_all),
                                       atol=1e-5))
        # the model's own cache (full length for every layer)
        with torch.no_grad():
            out = self.model(input_ids=ids_all.unsqueeze(0), use_cache=True,
                             logits_to_keep=1)
        legacy = out.past_key_values.to_legacy_cache()
        for l in range(4):
            self.assertTrue(torch.allclose(ks[l], legacy[l][0][0], atol=1e-6))
            self.assertTrue(torch.allclose(vs[l], legacy[l][1][0], atol=1e-6))

    def test_full_returns_full_length_kv_for_every_layer(self):
        ids_all = torch.cat([self.ctx_ids, self.query_ids])
        full = self.engine.full(self.ctx_ids, self.query_ids)
        self.assertTrue(torch.allclose(full["logits"], plain_logits(self.model, ids_all),
                                       atol=1e-5))
        n = int(ids_all.numel())
        for l in range(4):
            self.assertEqual(tuple(full["k"][l].shape), (2, n, 16))
            self.assertEqual(tuple(full["v"][l].shape), (2, n, 16))

    def test_prophetkv_p1_equals_full(self):
        full = self.engine.full(self.ctx_ids, self.query_ids)
        out = self.engine.prophetkv(
            self.ctx_k, self.ctx_v, self.ctx_ids, self.query_ids, p=1.0
        )
        self.assertEqual(int(out["selected"].numel()), C)
        self.assertTrue(torch.allclose(out["logits"], full["logits"], atol=1e-4))
        for l in range(4):
            self.assertTrue(torch.allclose(out["k"][l], full["k"][l], atol=1e-4))
            self.assertTrue(torch.allclose(out["v"][l], full["v"][l], atol=1e-4))

    def test_prophetkv_p0_equals_naive(self):
        naive = self.engine.naive(self.ctx_k, self.ctx_v, self.query_ids)
        out = self.engine.prophetkv(
            self.ctx_k, self.ctx_v, self.ctx_ids, self.query_ids, p=0.0
        )
        self.assertEqual(int(out["selected"].numel()), 0)
        self.assertTrue(torch.allclose(out["logits"], naive["logits"], atol=1e-5))
        for l in range(4):
            self.assertTrue(torch.allclose(out["k"][l], naive["k"][l], atol=1e-5))
            self.assertTrue(torch.allclose(out["v"][l], naive["v"][l], atol=1e-5))

    def test_single_chunk_naive_equals_full(self):
        ck, cv = self.engine.assemble_context([self.engine.chunk_kv(self.ctx_ids)])
        naive = self.engine.naive(ck, cv, self.query_ids)
        full = self.engine.full(self.ctx_ids, self.query_ids)
        self.assertTrue(torch.allclose(naive["logits"], full["logits"], atol=1e-4))

    def test_alpha_zero_outside_the_window(self):
        naive = self.engine.naive(self.ctx_k, self.ctx_v, self.query_ids)
        alpha = naive["alpha"]
        self.assertFalse(bool(torch.isnan(alpha).any()))
        self.assertEqual(tuple(alpha.shape), (4, C))
        first_visible = C - WINDOW + 1
        for l in (0, 1, 2):
            self.assertTrue(bool((alpha[l][:first_visible] == 0).all()))
            self.assertTrue(bool((alpha[l][first_visible:] > 0).all()))
        self.assertTrue(bool((alpha[3] > 0).all()))

    def test_window_changes_the_logits(self):
        twin = make_glimmer(layer_types=["full_attention"] * 4, sliding_window=None)
        twin.load_state_dict(self.model.state_dict())
        twin_engine = BlendEngine(twin)
        self.assertFalse(twin_engine.has_sliding)
        states = [twin_engine.chunk_kv(c) for c in self.chunk_ids]
        ck, cv = twin_engine.assemble_context(states)
        n_twin = twin_engine.naive(ck, cv, self.query_ids)
        n_glimmer = self.engine.naive(self.ctx_k, self.ctx_v, self.query_ids)
        self.assertGreater(float((n_twin["logits"] - n_glimmer["logits"]).abs().max()), 1e-2)

    def test_cacheblend_ratio_one_equals_full(self):
        full = self.engine.full(self.ctx_ids, self.query_ids)
        for cl in (1, 2):
            out = self.engine.cacheblend(
                self.ctx_k, self.ctx_v, self.ctx_ids, self.query_ids,
                check_layer=cl, recomp_ratio=1.0,
            )
            self.assertEqual(int(out["selected"].numel()), C)
            self.assertTrue(torch.allclose(out["logits"], full["logits"], atol=1e-4))


if __name__ == "__main__":
    unittest.main()
