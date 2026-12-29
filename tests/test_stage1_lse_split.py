"""CPU tests for bench/stage1_lse_split.py (parser, LSE combine, tiny model)."""

import contextlib
import io
import unittest

import torch

from bench.stage1_lse_split import (
    _ctx_attention_lse,
    parse_args,
    query_pass_lse_split,
)
from prophetkv.hf_engine import BlendEngine
from tests.test_engine_small import make_model
from tests.test_engine_float64 import make_model_double


class TestLseSplitCli(unittest.TestCase):
    def test_defaults(self):
        a = parse_args(["--dataset", "d.json"])
        self.assertEqual((a.index, a.warmups, a.repeats), (0, 2, 10))
        self.assertEqual(a.model, "Qwen/Qwen2.5-3B-Instruct")

    def test_invalid_repeats_or_warmups_exit(self):
        for bad in (["--repeats", "0"], ["--warmups", "-1"]):
            with contextlib.redirect_stderr(io.StringIO()):
                with self.assertRaises(SystemExit) as cm:
                    parse_args(["--dataset", "d.json", *bad])
            self.assertEqual(cm.exception.code, 2, bad)


class TestCtxAttentionLse(unittest.TestCase):
    def test_fallback_matches_reference(self):
        torch.manual_seed(0)
        engine = BlendEngine(make_model())
        H, Q, C, d = engine.num_heads, 4, 9, engine.head_dim
        q = torch.randn(H, Q, d)
        k = torch.randn(engine.num_kv_heads, C, d)
        v = torch.randn(engine.num_kv_heads, C, d)
        out, lse = _ctx_attention_lse(engine, q, k, v, engine.scaling, torch.float32)
        kk = engine._repeat_kv(k)
        s = torch.matmul(q, kk.transpose(-1, -2)) * engine.scaling
        self.assertTrue(torch.allclose(lse, torch.logsumexp(s, dim=-1), atol=1e-5))
        self.assertTrue(torch.allclose(out, torch.softmax(s, dim=-1) @ v.repeat_interleave(
            engine.n_rep, dim=0), atol=1e-5))


class TestLseSplitOnTinyModel(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.model = make_model()
        cls.engine = BlendEngine(cls.model)
        cls.query_ids = torch.arange(20, 25)
        states = [cls.engine.chunk_kv(c) for c in (torch.arange(1, 9), torch.arange(9, 17))]
        cls.ctx_k, cls.ctx_v = cls.engine.assemble_context(states)
        cls.dense = cls.engine.query_pass(cls.ctx_k, cls.ctx_v, cls.query_ids)

    def test_matches_dense_outputs(self):
        v = query_pass_lse_split(self.engine, self.ctx_k, self.ctx_v, self.query_ids)
        self.assertTrue(torch.allclose(self.dense["alpha"], v["alpha"], atol=1e-6))
        self.assertTrue(torch.allclose(self.dense["logits"], v["logits"], atol=1e-5))
        self.assertTrue(torch.equal(self.dense["k_q"][0], v["k_q"][0]))
        self.assertTrue(torch.equal(self.dense["v_q"][0], v["v_q"][0]))
        self.assertTrue(torch.allclose(self.dense["k_q"][-1], v["k_q"][-1], atol=1e-5))

    def test_without_alpha_same_logits(self):
        v = query_pass_lse_split(self.engine, self.ctx_k, self.ctx_v, self.query_ids)
        na = query_pass_lse_split(self.engine, self.ctx_k, self.ctx_v, self.query_ids,
                                  with_alpha=False)
        self.assertIsNone(na["alpha"])
        self.assertTrue(torch.equal(v["logits"], na["logits"]))

    def test_full_domain_needs_no_alpha(self):
        full = BlendEngine(self.model, softmax_domain="full")
        with self.assertRaises(ValueError):
            query_pass_lse_split(full, self.ctx_k, self.ctx_v, self.query_ids)
        a = query_pass_lse_split(self.engine, self.ctx_k, self.ctx_v, self.query_ids,
                                 with_alpha=False)
        b = query_pass_lse_split(full, self.ctx_k, self.ctx_v, self.query_ids,
                                 with_alpha=False)
        self.assertTrue(torch.equal(a["logits"], b["logits"]))

    def test_query_positions_are_mirrored(self):
        pos = torch.arange(100, 105)
        d = self.engine.query_pass(self.ctx_k, self.ctx_v, self.query_ids, pos)
        v = query_pass_lse_split(self.engine, self.ctx_k, self.ctx_v, self.query_ids,
                                 query_positions=pos)
        self.assertTrue(torch.allclose(d["alpha"], v["alpha"], atol=1e-6))
        self.assertTrue(torch.allclose(d["logits"], v["logits"], atol=1e-5))



class TestLseSplitOnFloat64Model(unittest.TestCase):
    """The float64 accumulation branch (``acc = float64`` when q.dtype is
    float64), on the float64 CPU model.  On this model ``q`` is already
    float64, so the branch is caught by the allclose checks against the
    dense ``query_pass``; the bf16 -> float32 accumulation is covered by
    the bf16-model test below."""

    @classmethod
    def setUpClass(cls):
        cls.model = make_model_double()
        cls.engine = BlendEngine(cls.model)
        cls.query_ids = torch.arange(20, 25)
        states = [cls.engine.chunk_kv(c) for c in (torch.arange(1, 9), torch.arange(9, 17))]
        cls.ctx_k, cls.ctx_v = cls.engine.assemble_context(states)
        cls.dense = cls.engine.query_pass(cls.ctx_k, cls.ctx_v, cls.query_ids)

    def test_matches_dense_outputs(self):
        v = query_pass_lse_split(self.engine, self.ctx_k, self.ctx_v, self.query_ids)
        self.assertEqual(self.dense["alpha"].dtype, torch.float64)
        self.assertEqual(v["alpha"].dtype, torch.float64)
        self.assertEqual(v["logits"].dtype, torch.float64)
        self.assertTrue(torch.allclose(self.dense["alpha"], v["alpha"], atol=1e-12))
        self.assertTrue(torch.allclose(self.dense["logits"], v["logits"], atol=1e-9))
        self.assertTrue(torch.equal(self.dense["k_q"][0], v["k_q"][0]))
        self.assertTrue(torch.equal(self.dense["v_q"][0], v["v_q"][0]))
        self.assertTrue(torch.allclose(self.dense["k_q"][-1], v["k_q"][-1], atol=1e-9))



class TestLseSplitOnBf16Model(unittest.TestCase):
    """The bf16 -> float32 accumulation (``acc = float32`` when q.dtype is
    bfloat16) on the bf16 CPU model: alpha comes back as float32 through
    the cast of the bf16 score matmul, the outputs stay close to the
    engine's dense ``query_pass`` (softmax and alpha run in float32 in both paths)
    and the logits keep the model dtype."""

    @classmethod
    def setUpClass(cls):
        cls.model = make_model().to(torch.bfloat16)
        cls.engine = BlendEngine(cls.model)
        cls.query_ids = torch.arange(20, 25)
        states = [cls.engine.chunk_kv(c) for c in (torch.arange(1, 9), torch.arange(9, 17))]
        cls.ctx_k, cls.ctx_v = cls.engine.assemble_context(states)
        cls.dense = cls.engine.query_pass(cls.ctx_k, cls.ctx_v, cls.query_ids)

    def test_matches_dense_outputs(self):
        v = query_pass_lse_split(self.engine, self.ctx_k, self.ctx_v, self.query_ids)
        self.assertEqual(self.dense["alpha"].dtype, torch.float32)
        self.assertEqual(v["alpha"].dtype, torch.float32)
        self.assertEqual(v["logits"].dtype, torch.bfloat16)
        # measured on this model: alpha 3.7e-6, logits 0.0039 (one bf16 step at
        # |logit| 0.5625); a bf16 softmax on the same scores gives 5.2e-5
        self.assertTrue(torch.allclose(self.dense["alpha"], v["alpha"], atol=1e-5))
        self.assertTrue(torch.allclose(self.dense["logits"].float(), v["logits"].float(), atol=0.01))
        self.assertTrue(torch.equal(self.dense["k_q"][0], v["k_q"][0]))
        self.assertTrue(torch.equal(self.dense["v_q"][0], v["v_q"][0]))
        self.assertTrue(torch.allclose(self.dense["k_q"][-1].float(), v["k_q"][-1].float(), atol=0.01))


if __name__ == "__main__":
    unittest.main()
