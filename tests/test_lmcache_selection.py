import unittest

import torch

from integration.lmcache.prophetkv_selection import ProphetKVSelector
from prophetkv.scoring import context_attention, top_p_count


def reference_alpha(q, k, n_rep):
    """alpha_l computed the long way: full [H, Q, C] softmax over the context keys."""
    q = q.float()                       # [Q, H, d]
    k = k.float().repeat_interleave(n_rep, dim=1)  # [C, H, d]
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


if __name__ == "__main__":
    unittest.main()
