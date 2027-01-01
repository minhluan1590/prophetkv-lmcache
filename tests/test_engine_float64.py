"""Float64 parity: every identity of the engine must hold to ~1e-9 when the
tiny model runs in float64.  Float32 tests use 1e-5..1e-4 tolerances that can
hide a wrong convention; at double precision the conventions must be exact."""

import unittest

import torch
from transformers import Qwen2Config, Qwen2ForCausalLM

from prophetkv.hf_engine import BlendEngine
from prophetkv.rope import apply_rope
from prophetkv.scoring import fuse_layer_scores, select_top_p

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


    # ---- selection swaps: _partial_forward for arbitrary sets T ----------
    def _ref_partial_forward(self, T, query_ids=None):
        """Independent forward of the rows ``T`` (context indices, any order)
        + the query tokens, with the cached KV of the other context tokens.

        Straight from the definition (einsum scores, repeat_interleave KV,
        explicit absolute-position mask); returns ``(logits [1, vocab],
        k_layers, v_layers)`` like ``_partial_forward``.
        """
        query_ids = self.query_ids if query_ids is None else query_ids
        layers = self.model.model.layers
        c = self.ctx_ids.numel()
        q_len = query_ids.numel()
        n_t = T.numel()
        ids = torch.cat([self.ctx_ids[T], query_ids])
        r = ids.numel()
        h = self.model.model.embed_tokens(ids)
        pos = torch.cat([T, torch.arange(c, c + q_len)])
        col_pos = torch.cat([torch.arange(c), torch.arange(c, c + q_len)])
        allow = col_pos.unsqueeze(0) <= pos.unsqueeze(1)  # [R, C+Q]
        cos, sin = self.engine.rope_tables(pos)
        hd = self.engine.num_heads * self.engine.head_dim
        ks, vs = [], []
        for l, layer in enumerate(layers):
            attn = layer.self_attn
            x = layer.input_layernorm(h)
            q = attn.q_proj(x).view(r, self.engine.num_heads, self.engine.head_dim).transpose(0, 1)
            k = attn.k_proj(x).view(r, self.engine.num_kv_heads, self.engine.head_dim).transpose(0, 1)
            v = attn.v_proj(x).view(r, self.engine.num_kv_heads, self.engine.head_dim).transpose(0, 1)
            q = apply_rope(q, cos[None], sin[None])
            k = apply_rope(k, cos[None], sin[None])
            k_all = self.ctx_k[l].clone()
            v_all = self.ctx_v[l].clone()
            if n_t:
                k_all[:, T, :] = k[:, :n_t, :]
                v_all[:, T, :] = v[:, :n_t, :]
            k_all = torch.cat([k_all, k[:, n_t:, :]], dim=1)
            v_all = torch.cat([v_all, v[:, n_t:, :]], dim=1)
            kr = k_all.repeat_interleave(self.engine.n_rep, dim=0)
            vr = v_all.repeat_interleave(self.engine.n_rep, dim=0)
            scores = torch.einsum("hrd,hsd->hrs", q, kr) * attn.scaling
            scores = scores.masked_fill(~allow.unsqueeze(0), float("-inf"))
            probs = torch.softmax(scores, dim=-1)
            out = torch.einsum("hrs,hsd->hrd", probs, vr)
            out = out.transpose(0, 1).reshape(r, hd)
            h = h + attn.o_proj(out)
            h = h + layer.mlp(layer.post_attention_layernorm(h))
            ks.append(k_all)
            vs.append(v_all)
        logits = self.model.lm_head(self.model.model.norm(h[-1:]))
        return logits, ks, vs

    def _selection_sets(self):
        """The p = 0.2 selection and hand-made alternatives, including
        swapped-membership and permuted (unsorted) sets."""
        qp = self.engine.query_pass(self.ctx_k, self.ctx_v, self.query_ids)
        fused = fuse_layer_scores(qp["alpha"])
        default = select_top_p(fused, 0.2)
        swapped = torch.sort(torch.cat([default[1:], torch.tensor([8])])).values
        return {
            "default_p0.2": default,
            "swapped_membership": swapped,
            "permuted_order": torch.flip(default, dims=[0]),
            "single": torch.tensor([11]),
            "all_but_one": torch.tensor([i for i in range(16) if i != 13]),
            "empty": torch.tensor([], dtype=torch.long),
            "full": torch.arange(16),
        }

    def test_partial_forward_matches_reference_for_arbitrary_T(self):
        """``_partial_forward`` (the Stage II core) equals the independent
        forward for every selection set, whatever its members or order."""
        c = self.ctx_ids.numel()
        qp = self.engine.query_pass(self.ctx_k, self.ctx_v, self.query_ids)
        default = select_top_p(fuse_layer_scores(qp["alpha"]), 0.2)
        self.assertEqual(default.numel(), 3)  # floor(0.2 * 16)
        for name, T in self._selection_sets().items():
            with self.subTest(set=name):
                logits, kf, vf = self.engine._partial_forward(
                    self.ctx_k, self.ctx_v, self.ctx_ids, T, self.query_ids, None,
                    start_layer=0)
                rl, rk, rv = self._ref_partial_forward(T)
                self.assertEqual(logits.shape, (1, 256))
                self.assertLess((logits - rl).abs().max().item(), TOL)
                for l in range(3):
                    self.assertEqual(kf[l].shape, (self.engine.num_kv_heads, c + 5, self.engine.head_dim))
                    self.assertLess((kf[l] - rk[l]).abs().max().item(), TOL)
                    self.assertLess((vf[l] - rv[l]).abs().max().item(), TOL)

    def test_selection_order_does_not_matter(self):
        """T is scattered by position: an unsorted T gives the same result as
        its sorted version (the rows are computed in T order, the mask is by
        absolute position)."""
        T = torch.tensor([13, 7, 11])
        sorted_T = torch.sort(T).values
        a = self.engine._partial_forward(self.ctx_k, self.ctx_v, self.ctx_ids, T,
                                         self.query_ids, None, start_layer=0)
        b = self.engine._partial_forward(self.ctx_k, self.ctx_v, self.ctx_ids, sorted_T,
                                         self.query_ids, None, start_layer=0)
        self.assertLess((a[0] - b[0]).abs().max().item(), TOL)
        for l in range(3):
            self.assertLess((a[1][l] - b[1][l]).abs().max().item(), TOL)
            self.assertLess((a[2][l] - b[2][l]).abs().max().item(), TOL)

    def test_selection_membership_changes_the_logits(self):
        """Swapping a selected token for one from a later chunk changes the
        logits; swapping among tokens of the first chunk does not (the
        cached first-chunk KV already equals its causal-prefix recomputation)."""

        def logits(T):
            return self.engine._partial_forward(
                self.ctx_k, self.ctx_v, self.ctx_ids, T, self.query_ids, None,
                start_layer=0)[0]

        base = logits(torch.tensor([7, 11, 13]))
        # first chunk (positions 0..7): recomputing any of them matches the cache
        for a in range(8):
            swapped = torch.sort(torch.tensor([a, 11, 13])).values
            self.assertLess((logits(swapped) - base).abs().max().item(), TOL, a)
        # second chunk (positions 8..15): their cached KV was computed within
        # the chunk, so a recomputed row differs from the cache
        for a in (8, 9, 10, 12, 14, 15):
            swapped = torch.sort(torch.tensor([a, 11, 13])).values
            self.assertGreater((logits(swapped) - base).abs().max().item(), 1e-3, a)
        # dropping the whole selection (naive) differs as well
        self.assertGreater((logits(torch.tensor([], dtype=torch.long)) - base).abs().max().item(), 1e-3)

    def test_prophetkv_uses_the_top_p_selection_of_the_fused_alpha(self):
        """The ``selected`` set of ``prophetkv(p)`` is select_top_p of the
        fused Stage I alpha, and its logits equal a direct _partial_forward
        with that set (the selection is what Stage II runs)."""
        qp = self.engine.query_pass(self.ctx_k, self.ctx_v, self.query_ids)
        fused = fuse_layer_scores(qp["alpha"])
        for p in (0.0, 0.2, 0.5, 1.0):
            with self.subTest(p=p):
                out = self.engine.prophetkv(self.ctx_k, self.ctx_v, self.ctx_ids,
                                            self.query_ids, p=p)
                T = select_top_p(fused, p)
                self.assertTrue(torch.equal(out["selected"], T))
                direct = self.engine._partial_forward(
                    self.ctx_k, self.ctx_v, self.ctx_ids, T, self.query_ids, None,
                    start_layer=0)
                self.assertLess((out["logits"] - direct[0][-1]).abs().max().item(), TOL)


if __name__ == "__main__":
    unittest.main()
