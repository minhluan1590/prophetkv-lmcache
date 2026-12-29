"""CPU tests for bench/stage1_alt_attention.py (parser, comparison, variants)."""

import contextlib
import io
import unittest

import torch

from bench.stage1_alt_attention import (
    P_VALUES,
    VARIANTS,
    compare_outputs,
    parse_args,
    query_pass_variant,
)
from prophetkv.hf_engine import BlendEngine
from tests.test_engine_small import make_model


class TestAltAttentionCli(unittest.TestCase):
    def test_defaults(self):
        a = parse_args(["--dataset", "d.json"])
        self.assertEqual((a.index, a.warmups, a.repeats), (0, 2, 10))
        self.assertEqual(a.model, "Qwen/Qwen2.5-3B-Instruct")
        self.assertEqual(P_VALUES, (0.1, 0.2, 0.3, 0.5))
        self.assertEqual(VARIANTS, ("sdpa_split", "dense_bf16", "dense_bf16_mm"))

    def test_invalid_repeats_or_warmups_exit(self):
        for bad in (["--repeats", "0"], ["--warmups", "-1"]):
            with contextlib.redirect_stderr(io.StringIO()):
                with self.assertRaises(SystemExit) as cm:
                    parse_args(["--dataset", "d.json", *bad])
            self.assertEqual(cm.exception.code, 2, bad)


class TestCompareOutputs(unittest.TestCase):
    def test_identical_outputs(self):
        alpha = torch.full((2, 10), 0.1)
        logits = torch.tensor([[1.0, 2.0, 3.0], [3.0, 1.0, 2.0]])
        out = compare_outputs(
            {"alpha": alpha, "logits": logits},
            {"alpha": alpha.clone(), "logits": logits.clone()},
            p_values=(0.2,),
        )
        self.assertEqual(out["alpha_max_abs_diff"], 0.0)
        self.assertEqual(out["alpha_mean_abs_diff"], 0.0)
        self.assertEqual(out["logits_max_abs_diff"], 0.0)
        self.assertEqual(out["logits_rows"], 2)
        self.assertEqual(out["logits_argmax_agree_rows"], 2)
        self.assertTrue(out["last_row_argmax_equal"])
        self.assertEqual(out["top_p"]["0.2"],
                         {"selected": 2, "overlap": 2, "swapped": 0, "jaccard": 1.0})

    def test_perturbed_selection_and_argmax(self):
        # C = 10, p = 0.2 -> 2 selected tokens; dense top: 0, 1; split top: 0, 2
        d_alpha = torch.tensor([[5.0, 4.0] + [0.0] * 8] * 2)
        s_alpha = torch.tensor([[5.0, 0.0, 4.0] + [0.0] * 7] * 2)
        d_logits = torch.tensor([[1.0, 2.0, 3.0], [3.0, 1.0, 2.0]])
        s_logits = torch.tensor([[1.0, 2.0, 4.0], [1.0, 5.0, 2.0]])
        out = compare_outputs(
            {"alpha": d_alpha, "logits": d_logits},
            {"alpha": s_alpha, "logits": s_logits},
            p_values=(0.2,),
        )
        self.assertEqual(out["top_p"]["0.2"],
                         {"selected": 2, "overlap": 1, "swapped": 1, "jaccard": 0.3333})
        self.assertEqual(out["logits_argmax_agree_rows"], 1)
        self.assertFalse(out["last_row_argmax_equal"])
        self.assertAlmostEqual(out["alpha_max_abs_diff"], 4.0)
        self.assertAlmostEqual(out["alpha_mean_abs_diff"], 16.0 / 20.0)
        self.assertAlmostEqual(out["logits_max_abs_diff"], 4.0)
        self.assertAlmostEqual(out["logits_mean_abs_diff"], 7.0 / 6.0)


class TestVariantsOnTinyModel(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.model = make_model()
        cls.engine = BlendEngine(cls.model)
        cls.query_ids = torch.arange(20, 25)
        states = [cls.engine.chunk_kv(c) for c in (torch.arange(1, 9), torch.arange(9, 17))]
        cls.ctx_k, cls.ctx_v = cls.engine.assemble_context(states)
        cls.dense = cls.engine.query_pass(cls.ctx_k, cls.ctx_v, cls.query_ids)

    def variant(self, mode, with_alpha=True, engine=None):
        return query_pass_variant(engine or self.engine, self.ctx_k, self.ctx_v,
                                  self.query_ids, mode, with_alpha=with_alpha)

    def test_variants_match_dense_outputs(self):
        for mode in VARIANTS:
            with self.subTest(mode=mode):
                v = self.variant(mode)
                self.assertTrue(torch.allclose(self.dense["alpha"], v["alpha"], atol=1e-6))
                self.assertTrue(torch.allclose(self.dense["logits"], v["logits"], atol=1e-5))
                # layer 0 sees the same hidden state in every path; deeper
                # layers see the slightly different attention outputs
                self.assertTrue(torch.equal(self.dense["k_q"][0], v["k_q"][0]))
                self.assertTrue(torch.equal(self.dense["v_q"][0], v["v_q"][0]))
                self.assertTrue(torch.allclose(self.dense["k_q"][-1], v["k_q"][-1], atol=1e-5))

    def test_without_alpha_same_logits(self):
        for mode in VARIANTS:
            with self.subTest(mode=mode):
                v = self.variant(mode)
                na = self.variant(mode, with_alpha=False)
                self.assertIsNone(na["alpha"])
                self.assertTrue(torch.equal(v["logits"], na["logits"]))

    def test_sdpa_split_alpha_requires_context_domain(self):
        full = BlendEngine(self.model, softmax_domain="full")
        with self.assertRaises(ValueError):
            self.variant("sdpa_split", engine=full)
        # the attention output does not depend on the domain: no alpha, same logits
        a = self.variant("sdpa_split", with_alpha=False)
        b = self.variant("sdpa_split", with_alpha=False, engine=full)
        self.assertTrue(torch.equal(a["logits"], b["logits"]))
        # the dense variants can produce the full-domain alpha
        dense_full = full.query_pass(self.ctx_k, self.ctx_v, self.query_ids)
        for mode in ("dense_bf16", "dense_bf16_mm"):
            with self.subTest(mode=mode):
                v = self.variant(mode, engine=full)
                self.assertTrue(torch.allclose(dense_full["alpha"], v["alpha"], atol=1e-6))
                self.assertTrue(torch.allclose(dense_full["logits"], v["logits"], atol=1e-5))

    def test_query_positions_are_mirrored(self):
        pos = torch.arange(100, 105)
        d = self.engine.query_pass(self.ctx_k, self.ctx_v, self.query_ids, pos)
        for mode in VARIANTS:
            with self.subTest(mode=mode):
                v = query_pass_variant(self.engine, self.ctx_k, self.ctx_v, self.query_ids,
                                       mode, query_positions=pos)
                self.assertTrue(torch.allclose(d["alpha"], v["alpha"], atol=1e-6))
                self.assertTrue(torch.allclose(d["logits"], v["logits"], atol=1e-5))

    def test_unknown_mode_raises(self):
        with self.assertRaises(ValueError):
            self.variant("nope")


class TestEngineStage1AttentionOption(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.model = make_model()
        cls.engine = BlendEngine(cls.model)
        cls.bf16 = BlendEngine(cls.model, stage1_attention="bf16")
        cls.query_ids = torch.arange(20, 25)
        states = [cls.engine.chunk_kv(c) for c in (torch.arange(1, 9), torch.arange(9, 17))]
        cls.ctx_k, cls.ctx_v = cls.engine.assemble_context(states)

    def test_invalid_value_raises(self):
        with self.assertRaises(ValueError):
            BlendEngine(self.model, stage1_attention="fp16")

    def test_bf16_path_is_the_probe_variant(self):
        # on a float32 tiny model the bf16 path runs in float32 and must equal
        # the probe's dense_bf16 variant; dense and bf16 agree bitwise there
        dense = self.engine.query_pass(self.ctx_k, self.ctx_v, self.query_ids)
        opt = self.bf16.query_pass(self.ctx_k, self.ctx_v, self.query_ids)
        var = query_pass_variant(self.engine, self.ctx_k, self.ctx_v, self.query_ids,
                                 "dense_bf16")
        for k in ("alpha", "logits"):
            self.assertTrue(torch.equal(opt[k], var[k]), k)
        self.assertTrue(torch.equal(dense["alpha"], opt["alpha"]))
        self.assertTrue(torch.equal(dense["logits"], opt["logits"]))

    def test_bf16_path_on_a_bfloat16_model(self):
        model_bf = make_model().to(torch.bfloat16)
        eng_d = BlendEngine(model_bf)
        eng_b = BlendEngine(model_bf, stage1_attention="bf16")
        states = [eng_d.chunk_kv(c) for c in (torch.arange(1, 9), torch.arange(9, 17))]
        ctx_k, ctx_v = eng_d.assemble_context(states)
        q = torch.arange(20, 25)
        d = eng_d.query_pass(ctx_k, ctx_v, q)
        b = eng_b.query_pass(ctx_k, ctx_v, q)
        var = query_pass_variant(eng_d, ctx_k, ctx_v, q, "dense_bf16")
        self.assertTrue(torch.equal(b["alpha"], var["alpha"]))
        self.assertTrue(torch.equal(b["logits"], var["logits"]))
        self.assertEqual(b["alpha"].dtype, torch.float32)
        self.assertFalse(torch.equal(d["alpha"], b["alpha"]))
        self.assertFalse(torch.equal(d["logits"], b["logits"]))
        # naive() goes through query_pass and so uses the bf16 path too
        self.assertTrue(torch.equal(eng_b.naive(ctx_k, ctx_v, q)["logits"], b["logits"][-1]))

    def test_bf16_option_full_domain_on_engine(self):
        full_dense = BlendEngine(self.model, softmax_domain="full")
        full_bf = BlendEngine(self.model, softmax_domain="full", stage1_attention="bf16")
        d = full_dense.query_pass(self.ctx_k, self.ctx_v, self.query_ids)
        b = full_bf.query_pass(self.ctx_k, self.ctx_v, self.query_ids)
        var = query_pass_variant(full_dense, self.ctx_k, self.ctx_v, self.query_ids, "dense_bf16")
        self.assertTrue(torch.equal(b["alpha"], var["alpha"]))
        self.assertTrue(torch.equal(b["logits"], var["logits"]))
        self.assertTrue(torch.allclose(d["alpha"], b["alpha"], atol=1e-6))

    def test_bf16_option_on_a_float64_model(self):
        from tests.test_engine_float64 import make_model_double
        model64 = make_model_double()
        e0 = BlendEngine(model64)
        e1 = BlendEngine(model64, stage1_attention="bf16")
        states = [e0.chunk_kv(c) for c in (torch.arange(1, 9), torch.arange(9, 17))]
        ctx_k, ctx_v = e0.assemble_context(states)
        q = torch.arange(20, 25)
        d = e0.query_pass(ctx_k, ctx_v, q)
        b = e1.query_pass(ctx_k, ctx_v, q)
        self.assertEqual(b["alpha"].dtype, torch.float64)
        self.assertTrue(torch.equal(d["alpha"], b["alpha"]))
        self.assertTrue(torch.equal(d["logits"], b["logits"]))

    def test_prophetkv_works_with_bf16_stage1(self):
        ctx_ids = torch.arange(1, 17)
        out = self.bf16.prophetkv(self.ctx_k, self.ctx_v, ctx_ids, self.query_ids, p=0.2)
        self.assertEqual(out["selected"].numel(), 3)  # floor(0.2 * 16) = 3
        self.assertTrue(torch.isfinite(out["logits"]).all())
        qp = self.bf16.query_pass(self.ctx_k, self.ctx_v, self.query_ids)
        self.assertTrue(torch.equal(out["alpha"], qp["alpha"]))
        self.assertEqual(self.engine.stage1_attention, "dense")

if __name__ == "__main__":
    unittest.main()
