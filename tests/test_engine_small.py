import unittest

import torch
from transformers import Qwen2Config, Qwen2ForCausalLM

from prophetkv.hf_engine import BlendEngine
from prophetkv.rope import apply_inverse_rope, apply_rope


def make_model(seed=0, layers=3):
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
    model = Qwen2ForCausalLM(cfg)
    model.eval()
    return model


class EngineSmallTest(unittest.TestCase):
    """Invariants of the reference engine on a tiny random Qwen2 model (CPU)."""

    @classmethod
    def setUpClass(cls):
        cls.model = make_model()
        cls.engine = BlendEngine(cls.model)
        cls.chunk_ids = [torch.arange(1, 9), torch.arange(9, 17)]
        cls.query_ids = torch.arange(20, 25)
        cls.ctx_ids = torch.cat(cls.chunk_ids)
        states = [cls.engine.chunk_kv(c) for c in cls.chunk_ids]
        cls.ctx_k, cls.ctx_v = cls.engine.assemble_context(states)

    def test_00_shapes(self):
        c = self.ctx_ids.numel()
        self.assertEqual(c, 16)
        self.assertEqual(tuple(self.ctx_k[0].shape), (2, c, 16))
        self.assertEqual(len(self.ctx_k), 3)

    def test_rope_reposition_matches_forward_with_offset_positions(self):
        """Re-rotating a chunk pre-filled at 0..L-1 to positions 100..L+99 must
        equal a forward of the same chunk with position_ids = 100..L+99."""
        ids = self.chunk_ids[0]
        cos, sin = self.engine.rope_tables(torch.arange(100, 100 + ids.numel()))
        k_from_cache = self.ctx_k[0][:, : ids.numel(), :]  # positions 0..7 currently
        # assemble_context rotated the first chunk at positions 0..7 (identity shift)
        cos0, sin0 = self.engine.rope_tables(torch.arange(ids.numel()))
        k_new = apply_rope(apply_inverse_rope(k_from_cache, cos0, sin0), cos, sin)
        pos = torch.arange(100, 100 + ids.numel()).unsqueeze(0)
        out = self.model(input_ids=ids.unsqueeze(0), position_ids=pos, use_cache=True)
        legacy = out.past_key_values.to_legacy_cache()
        k_ref = legacy[0][0][0]
        self.assertTrue(torch.allclose(k_new, k_ref, atol=1e-5))

    def test_prophetkv_p1_equals_full_prefill(self):
        full = self.engine.full(self.ctx_ids, self.query_ids)
        out = self.engine.prophetkv(
            self.ctx_k, self.ctx_v, self.ctx_ids, self.query_ids, p=1.0
        )
        self.assertEqual(out["selected"].numel(), self.ctx_ids.numel())
        self.assertTrue(torch.allclose(out["logits"], full["logits"], atol=1e-4))
        for l in range(3):
            self.assertTrue(torch.allclose(out["k"][l], full["k"][l], atol=1e-4))
            self.assertTrue(torch.allclose(out["v"][l], full["v"][l], atol=1e-4))

    def test_prophetkv_p0_equals_naive(self):
        naive = self.engine.naive(self.ctx_k, self.ctx_v, self.query_ids)
        out = self.engine.prophetkv(
            self.ctx_k, self.ctx_v, self.ctx_ids, self.query_ids, p=0.0
        )
        self.assertEqual(out["selected"].numel(), 0)
        self.assertTrue(torch.allclose(out["logits"], naive["logits"], atol=1e-5))
        for l in range(3):
            self.assertTrue(torch.allclose(out["k"][l], naive["k"][l], atol=1e-5))
            self.assertTrue(torch.allclose(out["v"][l], naive["v"][l], atol=1e-5))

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
        self.assertTrue(torch.allclose(naive["logits"], out.logits[0, -1], atol=1e-4))

    def test_cacheblend_all_ratio_equals_full(self):
        full = self.engine.full(self.ctx_ids, self.query_ids)
        for cl in (1, 2):
            out = self.engine.cacheblend(
                self.ctx_k, self.ctx_v, self.ctx_ids, self.query_ids,
                check_layer=cl, recomp_ratio=1.0,
            )
            self.assertEqual(out["selected"].numel(), self.ctx_ids.numel())
            self.assertTrue(torch.allclose(out["logits"], full["logits"], atol=1e-4))

    def test_cacheblend_check_layer_zero_and_last(self):
        full = self.engine.full(self.ctx_ids, self.query_ids)
        for cl in (0, 2):
            out = self.engine.cacheblend(
                self.ctx_k, self.ctx_v, self.ctx_ids, self.query_ids,
                check_layer=cl, recomp_ratio=1.0,
            )
            self.assertTrue(torch.allclose(out["logits"], full["logits"], atol=1e-4))
        # With the check layer at the last layer there is no layer left to
        # apply a partial selection to: every layer is already fresh, so any
        # ratio reproduces the full prefill.
        out = self.engine.cacheblend(
            self.ctx_k, self.ctx_v, self.ctx_ids, self.query_ids,
            check_layer=2, recomp_ratio=0.25,
        )
        self.assertTrue(torch.allclose(out["logits"], full["logits"], atol=1e-4))
        for l in range(3):
            self.assertTrue(torch.allclose(out["k"][l], full["k"][l], atol=1e-4))
            self.assertTrue(torch.allclose(out["v"][l], full["v"][l], atol=1e-4))

    def test_cacheblend_hkvd_is_cached_v_deviation_at_the_check_layer(self):
        """The HKVD score must be recomputable independently: fresh V of the
        check layer over the context tokens, minus the cached V of that same
        layer (not of another layer), squared and summed over KV heads and
        dims; selected = top-k of it."""
        cl = 1
        out = self.engine.cacheblend(
            self.ctx_k, self.ctx_v, self.ctx_ids, self.query_ids,
            check_layer=cl, recomp_ratio=0.25,
        )
        ids = torch.cat([self.ctx_ids, self.query_ids])
        hs = self.model(input_ids=ids.unsqueeze(0), output_hidden_states=True).hidden_states
        layer = self.model.model.layers[cl]
        x = layer.input_layernorm(hs[cl][0])  # hidden_states[cl] = input to layer cl
        v = layer.self_attn.v_proj(x).view(ids.numel(), 2, 16).transpose(0, 1)
        c = self.ctx_ids.numel()
        ref = ((v[:, :c].float() - self.ctx_v[cl].float()) ** 2).sum(dim=(0, 2))
        self.assertTrue(torch.allclose(out["hkvd"], ref, atol=1e-5))
        other = ((v[:, :c].float() - self.ctx_v[0].float()) ** 2).sum(dim=(0, 2))
        self.assertFalse(torch.allclose(out["hkvd"], other, atol=1e-3))
        k = 4  # floor(0.25 * 16)
        expect = torch.sort(torch.argsort(out["hkvd"], descending=True, stable=True)[:k]).values
        self.assertEqual(out["selected"].tolist(), expect.tolist())
        self.assertEqual(out["hkvd"].numel(), c)

    def test_cacheblend_check_layer_out_of_range_raises(self):
        with self.assertRaises(ValueError):
            self.engine.cacheblend(
                self.ctx_k, self.ctx_v, self.ctx_ids, self.query_ids, check_layer=3
            )
        with self.assertRaises(ValueError):
            self.engine.cacheblend(
                self.ctx_k, self.ctx_v, self.ctx_ids, self.query_ids, check_layer=-1
            )

    def test_cacheblend_partial_ratio_runs_and_selects_expected_count(self):
        out = self.engine.cacheblend(
            self.ctx_k, self.ctx_v, self.ctx_ids, self.query_ids,
            check_layer=1, recomp_ratio=0.25,
        )
        self.assertEqual(out["selected"].numel(), 4)  # int(0.25 * 16)
        self.assertEqual(tuple(out["k"][0].shape), (2, 16 + 5, 16))
        # cache below and above the check layer are both complete
        self.assertEqual(tuple(out["k"][2].shape), (2, 16 + 5, 16))

    def test_alpha_is_normalised_per_layer(self):
        qp = self.engine.query_pass(self.ctx_k, self.ctx_v, self.query_ids)
        a = qp["alpha"]
        self.assertEqual(tuple(a.shape), (3, 16))
        self.assertTrue(torch.allclose(a.sum(-1), torch.ones(3), atol=1e-5))

    def test_full_softmax_domain_option_runs(self):
        eng = BlendEngine(self.model, softmax_domain="full")
        qp = eng.query_pass(self.ctx_k, self.ctx_v, self.query_ids)
        a = qp["alpha"]
        self.assertEqual(tuple(a.shape), (3, 16))
        # not renormalised: the context mass is <= 1 because query keys take some
        self.assertTrue(bool((a.sum(-1) <= 1.0 + 1e-5).all()))

    def test_greedy_generate_matches_hf_generate(self):
        full = self.engine.full(self.ctx_ids, self.query_ids)
        ids = self.engine.greedy_generate(full["logits"], full["k"], full["v"], max_new_tokens=8)
        all_ids = torch.cat([self.ctx_ids, self.query_ids])
        gen = self.model.generate(all_ids.unsqueeze(0), max_new_tokens=8, do_sample=False)
        ref = gen[0, all_ids.numel():].tolist()
        self.assertEqual(ids, ref)

    def test_prophetkv_p1_greedy_matches_full(self):
        full = self.engine.full(self.ctx_ids, self.query_ids)
        pkv = self.engine.prophetkv(self.ctx_k, self.ctx_v, self.ctx_ids, self.query_ids, p=1.0)
        a = self.engine.greedy_generate(full["logits"], full["k"], full["v"], max_new_tokens=6)
        b = self.engine.greedy_generate(pkv["logits"], pkv["k"], pkv["v"], max_new_tokens=6)
        self.assertEqual(a, b)


    def test_greedy_generate_eos_cases(self):
        """EOS handling: eos as the first token stops before any forward; eos
        in the middle stops there; max_new_tokens=1 returns just the first
        token; no eos returns exactly max_new_tokens tokens."""
        vocab = 256

        class _Out:
            def __init__(self, logits):
                self.logits = logits

        class _Scripted:
            """Only the two attributes greedy_generate reads."""
            def __init__(self, seq):
                self.seq = list(seq)
                self.calls = 0

            def __call__(self, input_ids, past_key_values=None, use_cache=True):
                logits = torch.full((1, 1, vocab), -1e4)
                logits[0, 0, self.seq[self.calls]] = 0.0
                self.calls += 1
                return _Out(logits)

        def first_logits_for(tid):
            logits = torch.full((vocab,), -1e4)
            logits[tid] = 0.0
            return logits

        eos = 3
        eng = BlendEngine.__new__(BlendEngine)  # no model needed for this method
        eng.model = _Scripted([7, eos, 9])
        # 1) EOS first: returned as the only token, no forward is made
        self.assertEqual(
            eng.greedy_generate(first_logits_for(eos), [], [], max_new_tokens=5,
                                eos_token_ids={eos}),
            [eos],
        )
        self.assertEqual(eng.model.calls, 0)
        # 2) EOS in the middle: [5, 7, eos]
        eng.model = _Scripted([7, eos, 9])
        self.assertEqual(
            eng.greedy_generate(first_logits_for(5), [], [], max_new_tokens=8,
                                eos_token_ids={eos}),
            [5, 7, eos],
        )
        self.assertEqual(eng.model.calls, 2)
        # 3) max_new_tokens=1: only the first token, no forward
        eng.model = _Scripted([7, 9])
        self.assertEqual(
            eng.greedy_generate(first_logits_for(5), [], [], max_new_tokens=1,
                                eos_token_ids={eos}),
            [5],
        )
        self.assertEqual(eng.model.calls, 0)
        # 4) no EOS: exactly max_new_tokens tokens
        eng.model = _Scripted([7, 8, 9, 10])
        self.assertEqual(
            eng.greedy_generate(first_logits_for(5), [], [], max_new_tokens=4,
                                eos_token_ids={eos}),
            [5, 7, 8, 9],
        )
        self.assertEqual(eng.model.calls, 3)

    def test_query_positions_are_respected_in_stage2_mask(self):
        qpos = torch.arange(100, 100 + self.query_ids.numel())
        naive = self.engine.naive(self.ctx_k, self.ctx_v, self.query_ids, query_positions=qpos)
        out = self.engine.prophetkv(
            self.ctx_k, self.ctx_v, self.ctx_ids, self.query_ids, p=0.0, query_positions=qpos
        )
        self.assertTrue(torch.allclose(out["logits"], naive["logits"], atol=1e-5))

    def test_custom_query_positions_keep_p0_equal_to_naive(self):
        """Stage I uses the same absolute-position mask as Stage II: a query
        row at position p attends columns at position <= p.  Duplicate,
        overlapping and decreasing query_positions therefore keep
        prophetkv(p=0) == naive (Stage I used 'all context + query lower
        triangle' and differed by up to 0.39 before)."""
        for qpos in (torch.tensor([16, 16, 17, 18, 19]),
                     torch.tensor([0, 1, 2, 3, 4]),
                     torch.tensor([20, 19, 18, 17, 16])):
            with self.subTest(qpos=qpos.tolist()):
                naive = self.engine.naive(self.ctx_k, self.ctx_v, self.query_ids,
                                          query_positions=qpos)
                out = self.engine.prophetkv(
                    self.ctx_k, self.ctx_v, self.ctx_ids, self.query_ids,
                    p=0.0, query_positions=qpos,
                )
                self.assertTrue(torch.allclose(out["logits"], naive["logits"], atol=1e-5))
                # a row at position 0 still sees the context column 0, so the
                # Stage I alpha is finite and sums to 1 per layer
                qp = self.engine.query_pass(self.ctx_k, self.ctx_v, self.query_ids,
                                            query_positions=qpos)
                self.assertTrue(bool(torch.isfinite(qp["alpha"]).all()))
                self.assertTrue(torch.allclose(qp["alpha"].sum(dim=-1),
                                               torch.ones(self.engine.num_layers), atol=1e-5))

    def test_scaled_rope_tables_round_trip_chunk_keys(self):
        cfg = Qwen2Config(
            vocab_size=256, hidden_size=64, intermediate_size=128,
            num_hidden_layers=2, num_attention_heads=4, num_key_value_heads=2,
            max_position_embeddings=512, rope_theta=10000.0,
            rope_scaling={"rope_type": "yarn", "factor": 4.0},
        )
        m = Qwen2ForCausalLM(cfg)
        m.eval()
        eng = BlendEngine(m)
        cos, sin = eng.rope_tables(torch.arange(8))
        # YaRN tables carry attention_scaling: cos^2 + sin^2 != 1
        self.assertFalse(torch.allclose(cos * cos + sin * sin, torch.ones_like(cos), atol=1e-4))
        ids = self.chunk_ids[0]
        ks, vs = eng.chunk_kv(ids)
        k_asm, _ = eng.assemble_context([(ks, vs)])
        out = m(input_ids=ids.unsqueeze(0), use_cache=True)
        k_ref = out.past_key_values.to_legacy_cache()[0][0][0]
        self.assertTrue(torch.allclose(k_asm[0], k_ref, atol=1e-5))

    def test_full_matches_plain_forward_with_eager_attention(self):
        m = make_model(seed=1)
        m.config._attn_implementation = "eager"
        eng = BlendEngine(m)
        full = eng.full(self.ctx_ids, self.query_ids)
        ids = torch.cat([self.ctx_ids, self.query_ids])
        ref = m(input_ids=ids.unsqueeze(0), logits_to_keep=1).logits[0, -1]
        self.assertTrue(torch.allclose(full["logits"], ref, atol=1e-4))


if __name__ == "__main__":
    unittest.main()
