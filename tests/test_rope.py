import unittest

import torch

from prophetkv.rope import (
    apply_inverse_rope,
    apply_rope,
    reposition,
    rotate_half,
    sinusoidal_tables,
)


class TestRope(unittest.TestCase):
    def test_rotate_half_pairs(self):
        x = torch.tensor([[1.0, 2.0, 3.0, 4.0]])
        self.assertEqual(rotate_half(x).tolist(), [[-3.0, -4.0, 1.0, 2.0]])

    def test_inverse_is_inverse(self):
        torch.manual_seed(0)
        x = torch.randn(2, 5, 16)
        cos, sin = sinusoidal_tables(torch.arange(5), 16)
        y = apply_rope(x, cos, sin)
        back = apply_inverse_rope(y, cos, sin)
        self.assertTrue(torch.allclose(back, x, atol=1e-6))

    def test_reposition_matches_direct_rotation(self):
        torch.manual_seed(0)
        k_pre = torch.randn(3, 4, 16)  # [kv_heads, L, d] key without RoPE
        cos_o, sin_o = sinusoidal_tables(torch.arange(4), 16)
        cos_n, sin_n = sinusoidal_tables(torch.arange(10, 14), 16)
        k_old = apply_rope(k_pre, cos_o, sin_o)
        out = reposition(k_old, cos_o, sin_o, cos_n, sin_n)
        self.assertTrue(torch.allclose(out, apply_rope(k_pre, cos_n, sin_n), atol=1e-6))

    def test_rope_tables_shape(self):
        cos, sin = sinusoidal_tables(torch.arange(7), 16)
        self.assertEqual(tuple(cos.shape), (7, 16))
        self.assertEqual(tuple(sin.shape), (7, 16))
        # first position: cos = 1, sin = 0
        self.assertTrue(torch.allclose(cos[0], torch.ones(16)))
        self.assertTrue(torch.allclose(sin[0], torch.zeros(16)))


if __name__ == "__main__":
    unittest.main()
