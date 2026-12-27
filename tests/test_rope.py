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


    def test_sinusoidal_tables_match_the_model_rotary_emb(self):
        """sinusoidal_tables reproduces the (unscaled) Qwen2 rotary tables
        from the model's own config for arbitrary positions and theta."""
        from transformers import Qwen2Config, Qwen2ForCausalLM

        torch.manual_seed(0)
        cfg = Qwen2Config(
            vocab_size=64, hidden_size=32, intermediate_size=64,
            num_hidden_layers=1, num_attention_heads=2, num_key_value_heads=1,
            max_position_embeddings=256, rope_theta=1000000.0,
        )
        m = Qwen2ForCausalLM(cfg).eval()
        pos = torch.arange(0, 40)
        x = torch.empty(1, pos.numel(), 1)
        cos_m, sin_m = m.model.rotary_emb(x, pos.unsqueeze(0))
        cos_s, sin_s = sinusoidal_tables(pos, cfg.hidden_size // cfg.num_attention_heads,
                                         theta=1e6)
        self.assertTrue(torch.allclose(cos_s, cos_m[0], atol=1e-5))
        self.assertTrue(torch.allclose(sin_s, sin_m[0], atol=1e-5))
        # a different theta must not match (the check is sensitive)
        cos_w, _ = sinusoidal_tables(pos, cfg.hidden_size // cfg.num_attention_heads,
                                     theta=10000.0)
        self.assertFalse(torch.allclose(cos_w, cos_m[0], atol=1e-3))


if __name__ == "__main__":
    unittest.main()
