"""CPU tests for bench/masked_attn_scaling.py (parser, shapes, masks; no CUDA)."""

import contextlib
import io
import types
import unittest

import torch

from bench.masked_attn_scaling import (
    _int_list,
    _stats,
    head_config,
    make_inputs,
    make_qkv,
    model_tag,
    parse_args,
    stage2_mask,
    valid_shapes,
)


class TestMaskedAttnScalingCli(unittest.TestCase):
    def test_defaults(self):
        a = parse_args([])
        self.assertEqual(a.models, "Qwen/Qwen2.5-0.5B-Instruct,"
                                   "Qwen/Qwen2.5-1.5B-Instruct,"
                                   "Qwen/Qwen2.5-3B-Instruct")
        self.assertEqual((a.contexts, a.rows), ("1500,3000,6005", "45,165,600,1246,3047"))
        self.assertEqual((a.query, a.warmups, a.repeats, a.seed), (45, 3, 10, 0))
        self.assertEqual((a.dataset, a.index, a.real_p, a.out), ("", 0, "0.02,0.2", ""))

    def test_overrides(self):
        a = parse_args(["--models", "m", "--contexts", "500,6005", "--rows", "45,100",
                        "--query", "20", "--warmups", "0", "--repeats", "5",
                        "--dataset", "d.json", "--index", "2", "--real-p", "0.1",
                        "--out", "o.json"])
        self.assertEqual((a.models, a.contexts, a.rows, a.query), ("m", "500,6005", "45,100", 20))
        self.assertEqual((a.warmups, a.repeats, a.dataset, a.index, a.real_p, a.out),
                         (0, 5, "d.json", 2, "0.1", "o.json"))

    def test_invalid_arguments_exit(self):
        for bad in (["--repeats", "0"], ["--warmups", "-1"], ["--query", "0"],
                    ["--rows", "45,10"], ["--real-p", "a,b"], ["--contexts", "x"]):
            with contextlib.redirect_stderr(io.StringIO()):
                with self.assertRaises(SystemExit) as cm:
                    parse_args(bad)
            self.assertEqual(cm.exception.code, 2, bad)

    def test_int_list(self):
        self.assertEqual(_int_list("1, 2,3", "--x"), [1, 2, 3])
        self.assertEqual(_int_list("", "--x"), [])


class TestHelpers(unittest.TestCase):
    def test_model_tag(self):
        self.assertEqual(model_tag("Qwen/Qwen2.5-0.5B-Instruct"), "0.5B")
        self.assertEqual(model_tag("Qwen/Qwen2.5-1.5B-Instruct"), "1.5B")
        self.assertEqual(model_tag("Qwen/Qwen2.5-3B-Instruct"), "3B")
        self.assertEqual(model_tag("org/other-model"), "other-model")

    def test_head_config(self):
        cfg = types.SimpleNamespace(num_attention_heads=14, num_key_value_heads=2,
                                    hidden_size=896)
        self.assertEqual(head_config(cfg), (14, 2, 64))
        cfg = types.SimpleNamespace(num_attention_heads=12, num_key_value_heads=2,
                                    hidden_size=1536, head_dim=128)
        self.assertEqual(head_config(cfg), (12, 2, 128))
        cfg = types.SimpleNamespace(num_attention_heads=8, hidden_size=512)
        self.assertEqual(head_config(cfg), (8, 8, 64))

    def test_valid_shapes_grid(self):
        pairs = list(valid_shapes([1500, 3000, 6005], [45, 165, 600, 1246, 3047], 45))
        self.assertEqual(len(pairs), 13)
        self.assertIn((6005, 3047), pairs)
        self.assertNotIn((1500, 3047), pairs)
        self.assertNotIn((3000, 3047), pairs)
        self.assertTrue(all(r - 45 <= c for c, r in pairs))

    def test_stats(self):
        xs = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0]
        self.assertEqual(_stats(xs), {"mean_ms": 5.5, "median_ms": 5.5, "p90_ms": 9.1})


class TestMasks(unittest.TestCase):
    def test_make_inputs_shapes_and_mask(self):
        H, Hkv, R, C, Q, D = 4, 2, 165, 750, 45, 8
        q, k, v, allow, T = make_inputs(H, Hkv, R, C, Q, D, seed=0, device="cpu",
                                        dtype=torch.float32)
        self.assertEqual(tuple(q.shape), (H, R, D))
        self.assertEqual(tuple(k.shape), (H, C + Q, D))
        self.assertEqual(tuple(v.shape), (H, C + Q, D))
        self.assertEqual(tuple(allow.shape), (R, C + Q))
        self.assertEqual(allow.dtype, torch.bool)
        self.assertEqual(T.numel(), R - Q)
        self.assertTrue(bool(torch.all(T[1:] > T[:-1])))
        # GQA: the repeated KV heads are equal copies
        self.assertTrue(torch.equal(k[0], k[1]))
        self.assertTrue(torch.equal(k[2], k[3]))
        self.assertFalse(torch.equal(k[0], k[2]))
        # selected rows i attend to context columns 0..T[i] only
        for i in (0, 60, R - Q - 1):
            row = allow[i]
            self.assertEqual(int(row.sum()), int(T[i]) + 1)
            self.assertTrue(bool(row[:T[i] + 1].all()) and not bool(row[T[i] + 1:].any()))
        # query rows: all C context columns plus the causal query block
        for j in range(Q):
            row = allow[R - Q + j]
            self.assertTrue(bool(row[:C].all()))
            self.assertEqual(int(row[C:].sum()), j + 1)

    def test_make_qkv_shapes(self):
        q, k, v = make_qkv(4, 2, 45, 100, 8, seed=0, device="cpu", dtype=torch.float32)
        self.assertEqual(tuple(q.shape), (4, 45, 8))
        self.assertEqual(tuple(k.shape), (4, 100, 8))
        self.assertEqual(tuple(v.shape), (4, 100, 8))

    def test_stage2_mask_matches_make_inputs(self):
        C, Q = 300, 45
        T = torch.tensor([3, 17, 100, 299])
        allow = stage2_mask(C, Q, T)
        self.assertEqual(tuple(allow.shape), (4 + Q, C + Q))
        self.assertEqual(int(allow[0].sum()), 4)
        self.assertEqual(int(allow[3].sum()), 300)
        for j in range(Q):
            self.assertEqual(int(allow[4 + j].sum()), C + j + 1)
        _, _, _, allow2, T2 = make_inputs(1, 1, 4 + Q, C, Q, 1, seed=3, device="cpu",
                                          dtype=torch.float32)
        self.assertTrue(torch.equal(stage2_mask(C, Q, T2), allow2))


class TestQLayoutCli(unittest.TestCase):
    def test_defaults(self):
        from bench.masked_attn_q_layout import parse_args as qparse
        a = qparse([])
        self.assertEqual(a.models, "Qwen/Qwen2.5-0.5B-Instruct,"
                                   "Qwen/Qwen2.5-1.5B-Instruct,"
                                   "Qwen/Qwen2.5-3B-Instruct")
        self.assertEqual((a.context, a.rows, a.query), (6005, "165,1246", 45))
        self.assertEqual((a.warmups, a.repeats, a.seed, a.out), (3, 10, 0, ""))

    def test_invalid_arguments_exit(self):
        from bench.masked_attn_q_layout import parse_args as qparse
        for bad in (["--repeats", "0"], ["--warmups", "-1"], ["--rows", "45,10"],
                    ["--rows", "x"]):
            with contextlib.redirect_stderr(io.StringIO()):
                with self.assertRaises(SystemExit) as cm:
                    qparse(bad)
            self.assertEqual(cm.exception.code, 2, bad)

    def test_engine_layout_q(self):
        from bench.masked_attn_q_layout import engine_layout_q
        torch.manual_seed(0)
        q = torch.randn(4, 5, 8)  # [H, R, d] contiguous
        qe = engine_layout_q(q)
        self.assertEqual(tuple(qe.shape), (4, 5, 8))
        self.assertEqual(qe.stride(), (8, 32, 1))
        self.assertFalse(qe.is_contiguous())
        self.assertTrue(q.is_contiguous())
        self.assertTrue(torch.equal(qe, q))

    def test_engine_transposed_q_keeps_strides_through_apply_rope(self):
        """The probe's docstring claim: apply_rope keeps the transposed q
        strides (d, H*d, 1) that _qkv's transpose gives, and the values match
        the contiguous path."""
        from bench.masked_attn_q_layout import engine_layout_q
        from prophetkv.rope import apply_rope
        torch.manual_seed(0)
        h, r, d = 4, 5, 8
        q = engine_layout_q(torch.randn(h, r, d))
        cos = torch.randn(r, d)
        sin = torch.randn(r, d)
        out = apply_rope(q, cos[None], sin[None])
        self.assertEqual(tuple(out.shape), (h, r, d))
        self.assertEqual(out.stride(), (d, h * d, 1))
        self.assertTrue(torch.equal(out, apply_rope(q.contiguous(), cos[None], sin[None])))

    def test_engine_qkv_returns_transposed_non_contiguous_q(self):
        """BlendEngine._qkv (q.transpose(0, 1)) and apply_rope give the q
        strides (d, H*d, 1) that engine_layout_q reproduces; k/v are
        [Hkv, R, d] views."""
        from transformers import Qwen2Config, Qwen2ForCausalLM
        from prophetkv.hf_engine import BlendEngine
        from prophetkv.rope import apply_rope
        from bench.masked_attn_q_layout import engine_layout_q
        torch.manual_seed(0)
        cfg = Qwen2Config(vocab_size=64, hidden_size=64, intermediate_size=128,
                          num_hidden_layers=2, num_attention_heads=4,
                          num_key_value_heads=2, max_position_embeddings=64)
        engine = BlendEngine(Qwen2ForCausalLM(cfg).eval())
        x = torch.randn(5, 64)  # [R, hidden]
        q, k, v = engine._qkv(engine.layers[0], x)
        self.assertEqual(tuple(q.shape), (4, 5, 16))
        self.assertEqual(q.stride(), (16, 64, 1))
        self.assertFalse(q.is_contiguous())
        self.assertEqual(q.stride(), engine_layout_q(q.contiguous()).stride())
        cos = torch.randn(5, 16)
        sin = torch.randn(5, 16)
        qr = apply_rope(q, cos[None], sin[None])
        self.assertEqual(qr.stride(), (16, 64, 1))
        self.assertTrue(torch.equal(qr, apply_rope(q.contiguous(), cos[None], sin[None])))
        self.assertEqual(tuple(k.shape), (2, 5, 16))
        self.assertEqual(tuple(v.shape), (2, 5, 16))


if __name__ == "__main__":
    unittest.main()
