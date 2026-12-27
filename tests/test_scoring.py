import unittest

import torch

from prophetkv import scoring


class TestScoring(unittest.TestCase):
    def test_context_attention_renormalises_over_context_only(self):
        # [H=1, Q=2, K=5]; first 3 keys are context, last 2 are query keys.
        w = torch.tensor(
            [[[0.10, 0.20, 0.30, 0.25, 0.15],
              [0.40, 0.10, 0.10, 0.20, 0.20]]]
        )
        out = scoring.context_attention(w, ctx_len=3)
        self.assertEqual(tuple(out.shape), (1, 2, 3))
        # each row is renormalised to sum to 1 over the context columns
        self.assertTrue(torch.allclose(out.sum(-1), torch.ones(1, 2)))
        # values are the original context weights divided by the context mass
        mass = w[..., :3].sum(-1, keepdim=True)
        self.assertTrue(torch.allclose(out, w[..., :3] / mass))

    def test_alpha_is_mean_over_heads_and_query_tokens(self):
        attn = torch.arange(2 * 3 * 4, dtype=torch.float32).view(2, 3, 4)
        a = scoring.alpha_from_attention(attn)
        self.assertEqual(tuple(a.shape), (4,))
        self.assertTrue(torch.allclose(a, attn.mean(dim=(0, 1))))
        # [L, H, Q, C] -> [L, C]
        batch = torch.stack([attn, attn * 2], dim=0)
        ab = scoring.alpha_from_attention(batch)
        self.assertEqual(tuple(ab.shape), (2, 4))

    def test_fuse_layer_scores_is_uniform_mean(self):
        ls = torch.tensor([[1.0, 2.0, 3.0], [3.0, 2.0, 1.0]])
        f = scoring.fuse_layer_scores(ls)
        self.assertTrue(torch.allclose(f, torch.tensor([2.0, 2.0, 2.0])))
        f2 = scoring.fuse_layer_scores([ls[0], ls[1]])
        self.assertTrue(torch.allclose(f2, f))

    def test_top_p_count_rounding(self):
        self.assertEqual(scoring.top_p_count(100, 0.2), 20)
        self.assertEqual(scoring.top_p_count(100, 0.0), 0)
        self.assertEqual(scoring.top_p_count(100, 1.0), 100)
        self.assertEqual(scoring.top_p_count(100, 2.0), 100)
        self.assertEqual(scoring.top_p_count(100, 0.001), 1)  # floor 0 -> clamped to 1
        self.assertEqual(scoring.top_p_count(5900, 0.2), 1180)
        # binary floating point: 0.29 * 100 == 28.999999999999996 -> floor 29
        self.assertEqual(scoring.top_p_count(100, 0.29), 29)
        self.assertEqual(scoring.top_p_count(100, 0.57), 57)
        self.assertEqual(scoring.top_p_count(100, 0.58), 58)
        self.assertEqual(scoring.top_p_count(0, 0.2), 0)

    def test_select_top_p_returns_sorted_indices_of_largest(self):
        scores = torch.tensor([0.1, 0.5, 0.3, 0.9, 0.2, 0.7])
        idx = scoring.select_top_p(scores, 0.5)
        self.assertEqual(idx.tolist(), [1, 3, 5])
        self.assertTrue(torch.all(idx[1:] > idx[:-1]))
        # p = 0 -> empty, p = 1 -> everything
        self.assertEqual(scoring.select_top_p(scores, 0.0).numel(), 0)
        self.assertEqual(scoring.select_top_p(scores, 1.0).tolist(), list(range(6)))

    def test_top_p_count_boundaries_and_clamps(self):
        # p <= 0 -> 0, also for negative p
        self.assertEqual(scoring.top_p_count(100, -0.5), 0)
        # exactly at an integer p*C is not floored down by float noise
        self.assertEqual(scoring.top_p_count(10, 0.3), 3)
        self.assertEqual(scoring.top_p_count(5, 0.2), 1)
        # p < 1/C clamps to 1 for p > 0, and 0 for p == 0
        self.assertEqual(scoring.top_p_count(100, 0.001), 1)
        self.assertEqual(scoring.top_p_count(100, 0.0), 0)
        # C == 1
        self.assertEqual(scoring.top_p_count(1, 0.2), 1)
        self.assertEqual(scoring.top_p_count(1, 1.0), 1)
        self.assertEqual(scoring.top_p_count(1, 0.0), 0)
        # C == 0
        self.assertEqual(scoring.top_p_count(0, 0.5), 0)

    def test_select_top_p_with_equal_scores_and_c1(self):
        # all-equal scores: stable argsort -> the lowest indices win
        scores = torch.full((5,), 0.2)
        self.assertEqual(scoring.select_top_p(scores, 0.4).tolist(), [0, 1])
        # C = 1 -> the single token
        self.assertEqual(scoring.select_top_p(torch.tensor([0.7]), 0.2).tolist(), [0])
        # p < 1/C -> argmax only, sorted
        s = torch.tensor([0.1, 0.4, 0.3, 0.2])
        self.assertEqual(scoring.select_top_p(s, 0.01).tolist(), [1])
        # C = 0 -> empty
        self.assertEqual(scoring.select_top_p(torch.empty(0), 0.2).numel(), 0)

    def test_select_top_k_breaks_ties_deterministically(self):
        scores = torch.tensor([1.0, 1.0, 1.0, 1.0])
        idx = scoring.select_top_k(scores, 2)
        self.assertEqual(idx.tolist(), [0, 1])

    def test_hkvd_scores_is_squared_l2_of_v(self):
        v_new = torch.zeros(2, 3, 4)
        v_cached = torch.zeros(2, 3, 4)
        v_new[0, 1, 0] = 3.0
        v_cached[1, 1, 1] = 4.0
        s = scoring.hkvd_scores(v_new, v_cached)
        self.assertEqual(tuple(s.shape), (3,))
        self.assertAlmostEqual(float(s[1]), 9.0 + 16.0, places=6)
        self.assertAlmostEqual(float(s[0]), 0.0, places=6)
        # float16/bfloat16 inputs are scored in float32
        s16 = scoring.hkvd_scores(v_new.to(torch.bfloat16), v_cached.to(torch.bfloat16))
        self.assertAlmostEqual(float(s16[1]), 25.0, places=2)


if __name__ == "__main__":
    unittest.main()
