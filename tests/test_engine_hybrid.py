"""Hybrid sliding-window models: per-layer window masks in every procedure.

A tiny Qwen2 model with ``layer_types = [sliding, sliding, sliding, full]``
and ``sliding_window = 4`` -- the Muse-Glimmer-1.5-30B pattern
[Local, Local, Local, Global] (2048-token window) in miniature -- is the
first non-full-attention model the reference engine accepts (round 74,
plan/PRODUCTION.md P1).  The window rule is transformers'
``sliding_window_overlay``: a row at position p attends keys at positions
``> p - window`` (itself plus the window - 1 previous positions).

What is checked:

* ``_window_allow`` boundary (row 10, window 4: columns 7..10);
* ``chunk_kv`` returns the full-length KV for every layer; the model's own
  sliding-layer cache keeps only the last ``window - 1`` tokens and is
  exactly the tail of that state; the full-layer cache equals the full state;
* the engine's causal forward logits equal the plain HF forward;
* ``full`` returns full-length KV for every layer;
* ``prophetkv(p=1)`` == ``full`` (logits and per-layer K/V);
* ``prophetkv(p=0)`` == ``naive``;
* a single-chunk context makes ``naive`` == ``full`` (the query-pass window
  mask is the model's own mask);
* ``alpha`` of a sliding layer is 0 outside the window (the first
  ``C - window + 1`` context columns) and positive inside; the full layer's
  alpha is positive on every context column;
* the window is in effect: ``naive`` differs from the same weights with an
  all-full attention config;
* ``cacheblend(ratio=1.0)`` == ``full``;
* the Mistral shape (no layer_types, sliding_window on every layer) obeys
  the same invariants, and its HF forward applies the window (differs from
  an all-full twin with the same weights).
"""

import unittest

import torch
from transformers import (
    MistralConfig,
    MistralForCausalLM,
    Qwen2Config,
    Qwen2ForCausalLM,
)

from prophetkv.hf_engine import BlendEngine

WINDOW = 4
C = 16
Q = 5


def make_hybrid_model(seed=0):
    torch.manual_seed(seed)
    cfg = Qwen2Config(
        vocab_size=256, hidden_size=64, intermediate_size=128,
        num_hidden_layers=4, num_attention_heads=4, num_key_value_heads=2,
        max_position_embeddings=512, rope_theta=10000.0,
        use_sliding_window=True, sliding_window=WINDOW,
        layer_types=["sliding_attention", "sliding_attention",
                     "sliding_attention", "full_attention"],
    )
    model = Qwen2ForCausalLM(cfg)
    model.eval()
    return model


def make_all_full_twin(model):
    """The same weights under an all-full attention config (no window)."""
    cfg = Qwen2Config(
        vocab_size=256, hidden_size=64, intermediate_size=128,
        num_hidden_layers=4, num_attention_heads=4, num_key_value_heads=2,
        max_position_embeddings=512, rope_theta=10000.0,
        use_sliding_window=False, sliding_window=None,
    )
    twin = Qwen2ForCausalLM(cfg)
    twin.load_state_dict(model.state_dict())
    twin.eval()
    return twin


def plain_logits(model, ids):
    with torch.no_grad():
        out = model(input_ids=ids.unsqueeze(0), use_cache=True, logits_to_keep=1)
    return out.logits[0, -1]


class HybridEngineTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.model = make_hybrid_model()
        cls.engine = BlendEngine(cls.model)
        cls.chunk_ids = [torch.arange(1, 9), torch.arange(9, 17)]
        cls.ctx_ids = torch.cat(cls.chunk_ids)
        cls.query_ids = torch.arange(20, 25)
        states = [cls.engine.chunk_kv(c) for c in cls.chunk_ids]
        cls.ctx_k, cls.ctx_v = cls.engine.assemble_context(states)

    def test_layer_windows_are_parsed(self):
        self.assertEqual(self.engine.layer_windows, [4, 4, 4, None])
        self.assertTrue(self.engine.has_sliding)

    def test_window_allow_boundary(self):
        # row 10, window 4: the row itself plus the 3 previous positions
        row = torch.tensor([10])
        col = torch.arange(16)
        allow = BlendEngine._window_allow(row, col, 4)
        self.assertEqual(allow[0].nonzero().flatten().tolist(), [7, 8, 9, 10])
        # a future column is never allowed
        self.assertFalse(bool(allow[0, 11:].any()))
        allow_full = BlendEngine._window_allow(row, col, None)
        self.assertEqual(allow_full[0].nonzero().flatten().tolist(), list(range(11)))

    def test_chunk_kv_is_full_length_and_matches_the_model_cache_tail(self):
        ks, vs = self.engine.chunk_kv(self.chunk_ids[0])
        for l in range(4):
            self.assertEqual(tuple(ks[l].shape), (2, 8, 16))
            self.assertEqual(tuple(vs[l].shape), (2, 8, 16))
        ids_all = torch.cat([self.ctx_ids, self.query_ids])
        with torch.no_grad():
            out = self.model(input_ids=ids_all.unsqueeze(0), use_cache=True,
                             logits_to_keep=1)
        legacy = out.past_key_values.to_legacy_cache()
        full = self.engine.full(self.ctx_ids, self.query_ids)
        for l in (0, 1, 2):
            hk, hv = legacy[l][0][0], legacy[l][1][0]
            # the model's own sliding-layer cache keeps only the last window - 1
            self.assertEqual(int(hk.shape[1]), WINDOW - 1)
            self.assertTrue(torch.allclose(hk, full["k"][l][:, -(WINDOW - 1):], atol=1e-6))
            self.assertTrue(torch.allclose(hv, full["v"][l][:, -(WINDOW - 1):], atol=1e-6))
        hk, hv = legacy[3][0][0], legacy[3][1][0]
        self.assertEqual(int(hk.shape[1]), int(ids_all.numel()))
        self.assertTrue(torch.allclose(hk, full["k"][3], atol=1e-6))
        self.assertTrue(torch.allclose(hv, full["v"][3], atol=1e-6))

    def test_causal_forward_logits_equal_the_plain_forward(self):
        ids_all = torch.cat([self.ctx_ids, self.query_ids])
        _, _, logits = self.engine._causal_forward(ids_all)
        self.assertTrue(torch.allclose(logits[0], plain_logits(self.model, ids_all),
                                       atol=1e-5))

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
        # a single chunk prefill of the whole context at positions 0..C-1
        # gives the exact causal prefill KV for those positions, so the query
        # rows alone (naive) must reproduce the full prefill: the query-pass
        # window mask is the model's own mask
        ck, cv = self.engine.assemble_context([self.engine.chunk_kv(self.ctx_ids)])
        naive = self.engine.naive(ck, cv, self.query_ids)
        full = self.engine.full(self.ctx_ids, self.query_ids)
        self.assertTrue(torch.allclose(naive["logits"], full["logits"], atol=1e-4))

    def test_alpha_zero_outside_the_window(self):
        naive = self.engine.naive(self.ctx_k, self.ctx_v, self.query_ids)
        alpha = naive["alpha"]
        self.assertFalse(bool(torch.isnan(alpha).any()))
        self.assertEqual(tuple(alpha.shape), (4, C))
        first_visible = C - WINDOW + 1  # context column C - window + 1 is the first any query row sees
        for l in (0, 1, 2):
            self.assertTrue(bool((alpha[l][:first_visible] == 0).all()))
            self.assertTrue(bool((alpha[l][first_visible:] > 0).all()))
        self.assertTrue(bool((alpha[3] > 0).all()))

    def test_window_changes_the_logits(self):
        twin = BlendEngine(make_all_full_twin(self.model))
        self.assertFalse(twin.has_sliding)
        states = [twin.chunk_kv(c) for c in self.chunk_ids]
        ck, cv = twin.assemble_context(states)
        n_twin = twin.naive(ck, cv, self.query_ids)
        n_hybrid = self.engine.naive(self.ctx_k, self.ctx_v, self.query_ids)
        self.assertGreater(float((n_twin["logits"] - n_hybrid["logits"]).abs().max()), 1e-2)
        self.assertTrue(bool((n_twin["alpha"][0] > 0).all()))

    def test_cacheblend_ratio_one_equals_full(self):
        full = self.engine.full(self.ctx_ids, self.query_ids)
        for cl in (1, 2):
            out = self.engine.cacheblend(
                self.ctx_k, self.ctx_v, self.ctx_ids, self.query_ids,
                check_layer=cl, recomp_ratio=1.0,
            )
            self.assertEqual(int(out["selected"].numel()), C)
            self.assertTrue(torch.allclose(out["logits"], full["logits"], atol=1e-4))

    def test_mistral_style_sliding_on_every_layer(self):
        torch.manual_seed(1)
        kw = dict(vocab_size=256, hidden_size=64, intermediate_size=128,
                  num_hidden_layers=3, num_attention_heads=4, num_key_value_heads=2,
                  max_position_embeddings=512)
        model = MistralForCausalLM(MistralConfig(**kw, sliding_window=WINDOW)).eval()
        engine = BlendEngine(model)
        self.assertEqual(engine.layer_windows, [WINDOW] * 3)
        self.assertTrue(engine.has_sliding)
        ids_all = torch.cat([self.ctx_ids, self.query_ids])
        full = engine.full(self.ctx_ids, self.query_ids)
        self.assertTrue(torch.allclose(full["logits"], plain_logits(model, ids_all),
                                       atol=1e-5))
        # the HF forward applies the window: same weights, window=None differ
        twin = MistralForCausalLM(MistralConfig(**kw, sliding_window=None)).eval()
        twin.load_state_dict(model.state_dict())
        self.assertGreater(float((full["logits"] - plain_logits(twin, ids_all)).abs().max()),
                           1e-2)
        states = [engine.chunk_kv(c) for c in self.chunk_ids]
        ck, cv = engine.assemble_context(states)
        p1 = engine.prophetkv(ck, cv, self.ctx_ids, self.query_ids, p=1.0)
        self.assertTrue(torch.allclose(p1["logits"], full["logits"], atol=1e-4))
        for l in range(3):
            self.assertTrue(torch.allclose(p1["k"][l], full["k"][l], atol=1e-4))
            self.assertTrue(torch.allclose(p1["v"][l], full["v"][l], atol=1e-4))
        p0 = engine.prophetkv(ck, cv, self.ctx_ids, self.query_ids, p=0.0)
        naive = engine.naive(ck, cv, self.query_ids)
        self.assertTrue(torch.allclose(p0["logits"], naive["logits"], atol=1e-5))
        first_visible = C - WINDOW + 1
        for l in range(3):
            self.assertTrue(bool((naive["alpha"][l][:first_visible] == 0).all()))
            self.assertTrue(bool((naive["alpha"][l][first_visible:] > 0).all()))
        ck1, cv1 = engine.assemble_context([engine.chunk_kv(self.ctx_ids)])
        n1 = engine.naive(ck1, cv1, self.query_ids)
        self.assertTrue(torch.allclose(n1["logits"], full["logits"], atol=1e-4))


if __name__ == "__main__":
    unittest.main()
