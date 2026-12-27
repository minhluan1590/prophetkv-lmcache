"""CPU tests for bench/attn_microbench.py helpers (no GPU run)."""

import unittest

import torch
import torch.nn.functional as F

from bench import attn_microbench as amb


class TestAttnMicrobench(unittest.TestCase):
    def test_parse_args_defaults(self):
        a = amb.parse_args([])
        self.assertEqual((a.h, a.r, a.s, a.d), (14, 1246, 6050, 64))
        self.assertEqual(a.repeats, 5)
        self.assertIn("5000", a.sweep_s)
        self.assertEqual(a.out, "")

    def test_parse_args_overrides(self):
        a = amb.parse_args(["--h", "4", "--r", "10", "--s", "20", "--d", "8",
                            "--repeats", "2", "--sweep-s", "100,200", "--out", "x.json"])
        self.assertEqual((a.h, a.r, a.s, a.d), (4, 10, 20, 8))
        self.assertEqual(a.sweep_s, "100,200")
        self.assertEqual(a.out, "x.json")

    def test_summarize_sweep(self):
        rows = [{"s": 1, "r": 1, "first_ms": 10.0, "second_ms": 1.0},
                {"s": 2, "r": 2, "first_ms": 30.0, "second_ms": 2.0},
                {"s": 3, "r": 3, "first_ms": 20.0, "second_ms": 3.0}]
        s = amb.summarize_sweep(rows)
        self.assertEqual(s["n"], 3)
        self.assertEqual(s["first_ms_min"], 10.0)
        self.assertEqual(s["first_ms_median"], 20.0)
        self.assertEqual(s["first_ms_max"], 30.0)
        self.assertEqual(s["second_ms_median"], 2.0)

    def test_make_inputs_shapes_and_mask(self):
        q, k, v, allow, row_pos = amb.make_inputs(2, 5, 9, 4, device="cpu", dtype=torch.float32)
        self.assertEqual(tuple(q.shape), (1, 2, 5, 4))
        self.assertEqual(tuple(k.shape), (1, 2, 9, 4))
        self.assertEqual(tuple(allow.shape), (1, 1, 5, 9))
        self.assertEqual(allow.dtype, torch.bool)
        # mask semantics: allow[i, j] == (j <= row_pos[i]); row_pos sorted
        self.assertTrue(torch.equal(allow[0, 0],
                                    torch.arange(9).unsqueeze(0) <= row_pos.unsqueeze(1)))
        self.assertTrue(bool((row_pos[1:] >= row_pos[:-1]).all()))

    def test_bucketed_attention_matches_full_mask(self):
        torch.manual_seed(0)
        H, R, S, D = 2, 6, 10, 4
        q, k, v, allow, row_pos = amb.make_inputs(H, R, S, D, device="cpu",
                                                  dtype=torch.float32)
        ref = F.scaled_dot_product_attention(q, k, v, attn_mask=allow)
        for nb in (2, 3, 6):
            out = amb.bucketed_attention(q, k, v, allow, row_pos, nb)
            self.assertEqual(tuple(out.shape), tuple(ref.shape))
            self.assertTrue(torch.allclose(out, ref, atol=1e-6), f"buckets={nb}")


if __name__ == "__main__":
    unittest.main()
