import unittest

import torch

from integration.lmcache.prophetkv_selection import ProphetKVSelector
from prophetkv.scoring import context_attention, top_p_count


def reference_alpha(q, k, n_rep):
    """alpha_l computed the long way: full [H, Q, C] softmax over the context keys.

    GQA mapping written independently of ``ProphetKVSelector``: query head h
    reads KV head ``h // n_rep``.
    """
    q = q.float()                                    # [Q, H, d]
    H = q.shape[1]
    idx = torch.tensor([h // n_rep for h in range(H)])
    k = k.float()[:, idx, :]                         # [C, H, d]
    scores = torch.einsum("qhd,chd->hqc", q, k) * (q.shape[-1] ** -0.5)
    probs = torch.softmax(scores, dim=-1)
    return probs.mean(dim=(0, 1))


class TestProphetKVSelector(unittest.TestCase):
    def test_layer_alpha_matches_reference(self):
        torch.manual_seed(0)
        Q, C, H, Hkv, d = 5, 11, 4, 2, 8
        q = torch.randn(Q, H * d)            # flattened projection layout
        k = torch.randn(C, Hkv * d)
        sel = ProphetKVSelector(0.2, H, Hkv, d)
        alpha = sel.update(q, k)
        ref = reference_alpha(q.view(Q, H, d), k.view(C, Hkv, d), H // Hkv)
        self.assertTrue(torch.allclose(alpha, ref, atol=1e-6))
        self.assertEqual(tuple(alpha.shape), (C,))

    def test_fused_is_layer_mean_and_finalize_sorted_top_p(self):
        torch.manual_seed(1)
        Q, C, H, Hkv, d = 3, 20, 4, 4, 8
        sel = ProphetKVSelector(0.25, H, Hkv, d)
        alphas = []
        for _ in range(3):
            q = torch.randn(Q, H, d)
            k = torch.randn(C, Hkv, d)
            alphas.append(sel.update(q, k))
        fused = sel.fused()
        self.assertTrue(torch.allclose(fused, torch.stack(alphas).mean(0), atol=1e-6))
        T = sel.finalize()
        self.assertEqual(T.numel(), top_p_count(C, 0.25))   # 5
        self.assertEqual(T.tolist(), sorted(T.tolist()))
        # same tokens as selecting on the fused scores directly
        ref = fused.argsort(descending=True, stable=True)[:5].sort().values
        self.assertEqual(T.tolist(), ref.tolist())

    def test_context_only_softmax_equals_renormalised_full(self):
        # alpha from softmax over context keys only == context_attention(softmax over [ctx|q])
        torch.manual_seed(2)
        Q, C, H, d = 4, 9, 2, 8
        q = torch.randn(Q, H, d)
        k_ctx = torch.randn(C, H, d)
        k_q = torch.randn(Q, H, d)
        sel = ProphetKVSelector(0.2, H, H, d)
        a_ctx_only = sel.update(q.reshape(Q, H * d), k_ctx.reshape(C, H * d))
        # full causal attention of query rows over [ctx | query]
        k_all = torch.cat([k_ctx, k_q], dim=0)  # [C+Q, H, d]
        scores = torch.einsum("qhd,khd->hqk", q, k_all) * (d ** -0.5)
        mask = torch.ones(Q, C + Q, dtype=torch.bool)
        mask[:, C:] = torch.ones(Q, Q, dtype=torch.bool).tril_()
        scores = scores.masked_fill(~mask.unsqueeze(0), float("-inf"))
        probs = torch.softmax(scores, dim=-1)
        a_full = context_attention(probs, C).mean(dim=(0, 1))
        self.assertTrue(torch.allclose(a_ctx_only, a_full, atol=1e-6))

    def test_context_length_change_raises(self):
        sel = ProphetKVSelector(0.2, 2, 2, 4)
        sel.update(torch.randn(3, 8), torch.randn(5, 8))
        with self.assertRaises(ValueError):
            sel.update(torch.randn(3, 8), torch.randn(6, 8))

    def test_finalize_before_update_raises(self):
        with self.assertRaises(RuntimeError):
            ProphetKVSelector(0.2, 2, 2, 4).finalize()

    def test_bad_flattened_size_raises(self):
        sel = ProphetKVSelector(0.2, 4, 2, 8)
        with self.assertRaises(ValueError):
            sel.update(torch.randn(3, 4 * 8 + 1), torch.randn(5, 2 * 8))
        with self.assertRaises(ValueError):
            sel.update(torch.randn(3, 4 * 8), torch.randn(5, 2 * 8 + 3))

    def test_module_is_standalone(self):
        """prophetkv_selection.py must import and run without the prophetkv package."""
        import pathlib
        import subprocess
        import sys

        path = pathlib.Path(__file__).resolve().parents[1] / "integration" / "lmcache" / "prophetkv_selection.py"
        code = (
            "import importlib.util as u, torch\n"
            f"s = u.spec_from_file_location('pkvsel', r'{path}')\n"
            "m = u.module_from_spec(s); s.loader.exec_module(m)\n"
            "sel = m.ProphetKVSelector(0.2, 2, 2, 4)\n"
            "sel.update(torch.randn(2, 8), torch.randn(5, 8))\n"
            "sel.update(torch.randn(2, 8), torch.randn(5, 8), window=2,\n"
            "           query_positions=torch.tensor([5, 6]))\n"
            "print(sel.finalize().tolist())\n"
        )
        r = subprocess.run([sys.executable, "-c", code], cwd="/", capture_output=True, text=True)
        self.assertEqual(r.returncode, 0, r.stderr[-500:])
        self.assertRegex(r.stdout.strip(), r"^\[\d\]$")  # floor(0.2*5) = 1 index


    def test_selector_top_p_edge_cases(self):
        # p = 0 -> empty, p = 1 and p > 1 -> all context indices
        for p, expect in ((0.0, 0), (1.0, 5), (2.0, 5)):
            sel = ProphetKVSelector(p, 1, 1, 4)
            sel.update(torch.randn(2, 4), torch.randn(5, 4))
            self.assertEqual(sel.finalize().numel(), expect)
        # C = 1 -> the single index; p < 1/C clamps to 1 -> argmax only
        sel = ProphetKVSelector(0.2, 1, 1, 4)
        sel.update(torch.randn(2, 4), torch.randn(1, 4))
        self.assertEqual(sel.finalize().tolist(), [0])
        sel = ProphetKVSelector(0.01, 1, 1, 4)
        a = sel.update(torch.randn(10, 4), torch.randn(4, 4)).detach().clone()
        sel2 = ProphetKVSelector(0.01, 1, 1, 4)
        sel2._alpha_sum = a
        sel2._layers = 1
        sel2._context_len = 4
        self.assertEqual(sel2.finalize().tolist(), [int(a.argmax())])
        # ties -> the lower indices win (stable argsort); C = 5, p = 0.4 -> 2
        sel = ProphetKVSelector(0.4, 1, 1, 4)
        sel._alpha_sum = torch.zeros(5)
        sel._layers = 1
        self.assertEqual(sel.finalize().tolist(), [0, 1])
        # finalize is repeatable
        self.assertEqual(sel.finalize().tolist(), [0, 1])

    def test_selector_mqa_gqa_head_mapping(self):
        """With one KV head (MQA) every query head reads that KV head; with
        n_rep = 3 the mapping is h // n_rep, checked against the independent
        reference."""
        torch.manual_seed(3)
        for H, Hkv in ((4, 1), (6, 2)):
            Q, C, d = 3, 7, 8
            q = torch.randn(Q, H, d)
            k = torch.randn(C, Hkv, d)
            sel = ProphetKVSelector(0.2, H, Hkv, d)
            alpha = sel.update(q, k)
            self.assertTrue(torch.allclose(alpha, reference_alpha(q, k, H // Hkv), atol=1e-6))

    def test_selector_empty_context(self):
        sel = ProphetKVSelector(0.2, 4, 2, 8)
        a = sel.update(torch.randn(3, 32), torch.randn(0, 16))
        self.assertEqual(tuple(a.shape), (0,))
        self.assertEqual(sel.finalize().numel(), 0)

    def test_selector_reset_starts_a_new_request(self):
        sel = ProphetKVSelector(0.5, 2, 2, 4)
        sel.update(torch.randn(2, 8), torch.randn(4, 8))
        sel.update(torch.randn(2, 8), torch.randn(4, 8))
        _ = sel.finalize()
        sel.reset()
        with self.assertRaises(RuntimeError):
            sel.finalize()
        # after reset one layer gives the same result as a fresh selector
        q, k = torch.randn(2, 8), torch.randn(4, 8)
        sel.update(q, k)
        fresh = ProphetKVSelector(0.5, 2, 2, 4)
        fresh.update(q, k)
        self.assertTrue(torch.allclose(sel.fused(), fresh.fused(), atol=1e-7))
        self.assertEqual(sel.finalize().tolist(), fresh.finalize().tolist())

    def test_selector_empty_query_raises(self):
        sel = ProphetKVSelector(0.5, 4, 2, 8)
        with self.assertRaisesRegex(ValueError, "at least one query token"):
            sel.update(torch.randn(0, 32), torch.randn(5, 16))
        # nothing was accumulated by the refused call
        with self.assertRaises(RuntimeError):
            sel.finalize()

    def test_selector_shape_errors(self):
        sel = ProphetKVSelector(0.5, 4, 2, 8)
        with self.assertRaisesRegex(ValueError, r"q_query must be \[Q, num_heads, head_dim\]"):
            sel.update(torch.randn(3, 3, 8), torch.randn(5, 16))
        with self.assertRaisesRegex(ValueError, r"k_context must be \[C, num_kv_heads, head_dim\]"):
            sel.update(torch.randn(3, 32), torch.randn(5, 4, 8))
        with self.assertRaisesRegex(ValueError, r"k_context must be \[C, num_kv_heads, head_dim\]"):
            sel.update(torch.randn(3, 32), torch.randn(5, 2, 9))
        with self.assertRaisesRegex(ValueError, "q_query must be 2-D or 3-D"):
            sel.update(torch.randn(2, 3, 4, 8), torch.randn(5, 16))
        with self.assertRaisesRegex(ValueError, "k_context must be 2-D or 3-D"):
            sel.update(torch.randn(3, 32), torch.randn(1, 1, 5, 16))
        with self.assertRaisesRegex(ValueError, "q_query last dim"):
            sel.update(torch.randn(3, 8), torch.randn(5, 16))

    def test_selector_scaling_override_matches_engine_alpha(self):
        """A model whose attention uses scaling 0.5 (not head_dim ** -0.5):
        the selector's default scale is off by 4.1e-4 on layer-0 alpha; the
        scaling= override matches the engine's query_pass alpha."""
        from prophetkv.hf_engine import BlendEngine
        from prophetkv.rope import apply_rope
        from tests.test_engine_small import make_model
        model = make_model()
        for layer in model.model.layers:
            layer.self_attn.scaling = 0.5
        eng = BlendEngine(model)
        query = torch.arange(20, 25)
        states = [eng.chunk_kv(c) for c in (torch.arange(1, 9), torch.arange(9, 17))]
        ctx_k, ctx_v = eng.assemble_context(states)
        a_engine = eng.query_pass(ctx_k, ctx_v, query)["alpha"][0]
        layer = model.model.layers[0]
        q, _, _ = eng._qkv(layer, layer.input_layernorm(eng.embed(query)))
        cos, sin = eng.rope_tables(torch.arange(16, 21))
        q = apply_rope(q, cos[None], sin[None]).transpose(0, 1)   # [Q, H, d]
        k = ctx_k[0].transpose(0, 1)                               # [C, Hkv, d]
        a_default = ProphetKVSelector(0.5, 4, 2, 16).update(q, k)
        a_scaled = ProphetKVSelector(0.5, 4, 2, 16, scaling=0.5).update(q, k)
        self.assertGreater((a_engine - a_default).abs().max().item(), 1e-4)
        self.assertTrue(torch.allclose(a_engine, a_scaled, atol=1e-6))

def _rowwise_alpha(q, k, window, query_positions, n_rep):
    """alpha computed row by row the long way (independent reference).

    Query row r at position p sees context column t iff t <= p and, with a
    window, t > p - window; its softmax runs over those columns only.  A row
    with no allowed column contributes zero.
    """
    q = q.float()
    q_len, heads, d = q.shape
    c = k.shape[0]
    k = k.float()[:, torch.tensor([h // n_rep for h in range(heads)]), :]  # [C, H, d]
    pos = (torch.arange(c, c + q_len) if query_positions is None
           else torch.as_tensor(query_positions))
    alpha = torch.zeros(c)
    for r in range(q_len):
        p = int(pos[r])
        cols = [t for t in range(c) if t <= p and (window is None or t > p - window)]
        if not cols:
            continue
        sel = torch.tensor(cols)
        scores = torch.einsum("hd,chd->hc", q[r], k[sel]) * (d ** -0.5)
        alpha[sel] += torch.softmax(scores, dim=-1).mean(dim=0)
    return alpha / q_len


class TestProphetKVSelectorHybrid(unittest.TestCase):
    """Sliding-window layers and query positions (the Glimmer layout, P3)."""

    def test_window_matches_rowwise_reference(self):
        torch.manual_seed(3)
        q_len, c, heads, hkv, d, w = 5, 16, 4, 2, 8, 4
        q = torch.randn(q_len, heads, d)
        k = torch.randn(c, hkv, d)
        sel = ProphetKVSelector(0.2, heads, hkv, d)
        alpha = sel.update(q, k, window=w)
        ref = _rowwise_alpha(q, k, w, None, heads // hkv)
        self.assertTrue(torch.allclose(alpha, ref, atol=1e-6))
        first = c - (w - 1)                    # 13: outside every row's window
        self.assertTrue(bool((alpha[:first] == 0).all()))
        self.assertTrue(bool((alpha[first:] > 0).all()))

    def test_rows_with_no_allowed_context_contribute_zero(self):
        torch.manual_seed(4)
        q, k = torch.randn(3, 2, 8), torch.randn(10, 2, 8)
        far = torch.tensor([20, 21, 22])       # window 4: lowest allowed column 17
        sel = ProphetKVSelector(0.2, 2, 2, 8)
        alpha = sel.update(q, k, window=4, query_positions=far)
        self.assertTrue(bool((alpha == 0).all()))
        self.assertFalse(bool(torch.isnan(alpha).any()))
        # one row far, one row inside the context: only the inside row votes
        pos = torch.tensor([5, 20, 21])
        alpha = sel.update(q, k, window=4, query_positions=pos)
        ref = _rowwise_alpha(q, k, 4, pos, 1)
        self.assertTrue(torch.allclose(alpha, ref, atol=1e-6))
        self.assertTrue(bool((alpha[:2] == 0).all()))  # row at 5 sees columns 2..5 only

    def test_custom_query_positions_match_rowwise_reference(self):
        torch.manual_seed(5)
        q, k = torch.randn(5, 4, 8), torch.randn(16, 2, 8)
        sel = ProphetKVSelector(0.2, 4, 2, 8)
        for window in (4, None):
            for pos in ([10, 10, 12, 3, 15], [2, 1, 0, 5, 9]):
                with self.subTest(window=window, pos=pos):
                    pos_t = torch.tensor(pos)
                    alpha = sel.update(q, k, window=window, query_positions=pos_t)
                    ref = _rowwise_alpha(q, k, window, pos_t, 2)
                    self.assertTrue(torch.allclose(alpha, ref, atol=1e-6))

    def test_window_and_position_validation(self):
        sel = ProphetKVSelector(0.2, 2, 2, 8)
        q, k = torch.randn(3, 2, 8), torch.randn(10, 2, 8)
        for bad in (0, -1, True, 2.5, 4.0):
            with self.subTest(window=bad):
                with self.assertRaisesRegex(ValueError, "window must be a positive integer"):
                    sel.update(q, k, window=bad)
        with self.assertRaisesRegex(ValueError, "1-D tensor of 3 positions"):
            sel.update(q, k, window=4, query_positions=torch.tensor([1, 2]))
        with self.assertRaisesRegex(ValueError, "1-D tensor of 3 positions"):
            sel.update(q, k, window=4, query_positions=torch.tensor([[1, 2, 3]]))
        for bad in (torch.tensor([1.0, 2.0, 3.0]), torch.tensor([True, False, True]),
                    torch.tensor([1 + 0j, 2 + 0j, 3 + 0j])):
            with self.subTest(dtype=bad.dtype):
                with self.assertRaisesRegex(ValueError, "integer tensor"):
                    sel.update(q, k, window=4, query_positions=bad)
        with self.assertRaisesRegex(ValueError, "non-negative"):
            sel.update(q, k, window=4, query_positions=torch.tensor([1, 2, -1]))

    def test_fast_path_equals_masked_path(self):
        torch.manual_seed(6)
        q, k = torch.randn(5, 4, 8), torch.randn(16, 2, 8)
        sel = ProphetKVSelector(0.2, 4, 2, 8)
        fast = sel.update(q, k)
        huge = sel.update(q, k, window=10 ** 6)
        explicit = sel.update(q, k, query_positions=torch.arange(16, 21))
        both = sel.update(q, k, window=10 ** 6, query_positions=torch.arange(16, 21))
        for other in (huge, explicit, both):
            self.assertTrue(torch.equal(fast, other))

    def _connector_loop(self, engine, ctx_k, ctx_v, ctx_ids, query_ids, p):
        """The production connector's Stage I loop on the reference engine.

        Per layer: the layer's own forward for the query rows (its norms, QKV,
        QK-norm, query scale, its RoPE or NoPE flag), the cached context K
        (post-RoPE), the layer's window -> ``ProphetKVSelector.update``.  The
        engine's own Stage I attention output feeds the next layer so the
        hidden state follows ``BlendEngine.query_pass`` exactly.
        """
        c = int(ctx_ids.numel())
        q_len = int(query_ids.numel())
        qpos = torch.arange(c, c + q_len)
        col_pos = torch.cat([torch.arange(c), qpos])
        allow_by_window = {w: engine._window_allow(qpos, col_pos, w)
                           for w in set(engine.layer_windows)}
        sel = ProphetKVSelector(p, engine.num_heads, engine.num_kv_heads, engine.head_dim,
                                scaling=engine.scaling)
        h = engine.embed(query_ids)
        cos, sin = engine.rope_tables(qpos)
        alphas = []
        for l, layer in enumerate(engine.layers):
            x = layer.input_layernorm(h)
            q, k, v = engine._qkv(layer, x)
            q = engine._apply_layer_rope(l, q, cos[None], sin[None])
            k = engine._apply_layer_rope(l, k, cos[None], sin[None])
            w = engine.layer_windows[l]
            k_full = torch.cat([ctx_k[l], k], dim=1)
            v_full = torch.cat([ctx_v[l], v], dim=1)
            allow = allow_by_window[w]
            out, alpha_engine = engine._stage1_attention(
                q, k_full, v_full, allow, c, neg_mask=~allow.unsqueeze(0))
            alpha_sel = sel.update(q.transpose(0, 1), ctx_k[l].transpose(0, 1), window=w)
            self.assertTrue(torch.allclose(alpha_sel, alpha_engine, atol=1e-6), l)
            alphas.append(alpha_sel)
            h = engine._block_update(layer, h, engine._o_proj(layer, out, x))
        # the loop's alpha must equal the engine's own query_pass alpha (not
        # only the loop's own _stage1_attention output): this catches a loop
        # that feeds the selector a wrong q (e.g. rotating a NoPE layer)
        qp = engine.query_pass(ctx_k, ctx_v, query_ids)
        self.assertTrue(torch.allclose(torch.stack(alphas), qp["alpha"], atol=1e-6))
        return sel, alphas

    def test_matches_the_engine_on_the_glimmer_replica(self):
        from prophetkv.hf_engine import BlendEngine
        from tests.test_engine_glimmer import C, WINDOW, make_glimmer
        model = make_glimmer(rope_theta=500000.0,
                             layer_rope_theta=[500000.0, 500000.0, 500000.0, 0.0])
        engine = BlendEngine(model)
        ctx_ids = torch.arange(1, 17)
        query_ids = torch.arange(20, 25)
        states = [engine.chunk_kv(torch.arange(1, 9)), engine.chunk_kv(torch.arange(9, 17))]
        ctx_k, ctx_v = engine.assemble_context(states)
        p = 0.2
        out = engine.prophetkv(ctx_k, ctx_v, ctx_ids, query_ids, p=p)
        sel, alphas = self._connector_loop(engine, ctx_k, ctx_v, ctx_ids, query_ids, p)
        self.assertEqual(len(alphas), 4)
        # sliding layers: zero alpha outside the window; the NoPE full layer positive
        first = C - (WINDOW - 1)
        for l in (0, 1, 2):
            self.assertTrue(bool((alphas[l][:first] == 0).all()), l)
        self.assertTrue(bool((alphas[3] > 0).all()))
        self.assertEqual(sel.finalize().tolist(), out["selected"].tolist())

    def test_matches_the_engine_on_the_hybrid_qwen2_model(self):
        from prophetkv.hf_engine import BlendEngine
        from tests.test_engine_hybrid import make_hybrid_model
        engine = BlendEngine(make_hybrid_model())
        ctx_ids = torch.arange(1, 17)
        query_ids = torch.arange(20, 25)
        states = [engine.chunk_kv(torch.arange(1, 9)), engine.chunk_kv(torch.arange(9, 17))]
        ctx_k, ctx_v = engine.assemble_context(states)
        p = 0.2
        out = engine.prophetkv(ctx_k, ctx_v, ctx_ids, query_ids, p=p)
        sel, alphas = self._connector_loop(engine, ctx_k, ctx_v, ctx_ids, query_ids, p)
        self.assertEqual(sel.finalize().tolist(), out["selected"].tolist())


if __name__ == "__main__":
    unittest.main()
