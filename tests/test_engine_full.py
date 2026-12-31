"""full() equals a plain HF forward, and the engine takes full-attention models only.

On an sdpa model whose config carries a ``layer_types`` list (Qwen2 / Qwen3,
all full attention), full() passes an all-None attention_mask mapping (the
SDPA causal fast path); a config without the list (Llama, Mistral with
sliding_window=None) takes the plain forward because its forward rejects a
mapping.  A config with sliding-window layers is refused at construction: a
Qwen2 config with use_sliding_window=True, Gemma2, or Mistral's default
sliding_window=4096 would otherwise get full attention in reuse procedures
that do not implement sliding windows.  A Gemma2 / Gemma3 block is also
refused when its config lists only full-attention layers: its norm placement
(extra feed-forward layernorms) differs from the Llama/Qwen block the reuse
procedures run, so full() matches a plain forward but p=1 does not.  (Round-55
audit: full() crashed on a tiny Llama; a sliding-window Qwen2 was 0.276 off a
plain forward under the all-None mapping.  Round-56: the reuse procedures are
full-attention only.  Round-57 review: the all-full Gemma3 gap.)
"""

import unittest

import torch
from transformers import (
    Gemma2Config,
    Gemma2ForCausalLM,
    Gemma3ForCausalLM,
    Gemma3TextConfig,
    LlamaConfig,
    LlamaForCausalLM,
    MistralConfig,
    MistralForCausalLM,
    Qwen2Config,
    Qwen2ForCausalLM,
)

from prophetkv.hf_engine import BlendEngine
from tests.test_engine_small import make_model

CTX = torch.arange(1, 17)
QUERY = torch.arange(20, 25)


def _plain_logits(model, ids):
    with torch.no_grad():
        out = model(input_ids=ids.unsqueeze(0), use_cache=True, logits_to_keep=1)
    return out.logits[0, -1]


def _spy_kwargs(model, fn):
    """Run ``fn()`` and return the kwargs the backbone received."""
    seen = {}
    orig = model.model.forward

    def spy(*args, **kwargs):
        seen.update(kwargs)
        return orig(*args, **kwargs)

    model.model.forward = spy
    try:
        fn()
    finally:
        model.model.forward = orig
    return seen


class EngineFullMaskTest(unittest.TestCase):
    def _check(self, model, expect_mask_kwarg):
        engine = BlendEngine(model)
        out = engine.full(CTX, QUERY)
        ref = _plain_logits(model, torch.cat([CTX, QUERY]))
        self.assertTrue(torch.allclose(out["logits"], ref, atol=1e-5))
        self.assertTrue(bool(torch.isfinite(out["logits"]).all()))
        seen = _spy_kwargs(model, lambda: engine.full(CTX, QUERY))
        # the CausalLM forward always passes attention_mask=None to the
        # backbone; only the fast path replaces it with the mapping
        if expect_mask_kwarg:
            self.assertEqual(seen.get("attention_mask"), {"full_attention": None})
        else:
            self.assertIsNone(seen.get("attention_mask"))
        # the returned KV covers the whole prompt
        self.assertEqual(tuple(out["k"][0].shape),
                         (model.config.num_key_value_heads, int(CTX.numel() + QUERY.numel()),
                          model.config.hidden_size // model.config.num_attention_heads))
        return engine

    def test_llama_without_layer_types_matches_plain_forward(self):
        torch.manual_seed(0)
        model = LlamaForCausalLM(LlamaConfig(
            vocab_size=256, hidden_size=64, intermediate_size=128,
            num_hidden_layers=3, num_attention_heads=4, num_key_value_heads=2,
            max_position_embeddings=512,
        )).eval()
        self.assertFalse(hasattr(model.config, "layer_types"))
        self.assertEqual(model.config._attn_implementation, "sdpa")
        self._check(model, expect_mask_kwarg=False)

    def test_qwen2_all_full_layers_keep_the_none_mask_fast_path(self):
        model = make_model()
        self.assertEqual(set(model.config.layer_types), {"full_attention"})
        self.assertEqual(model.config._attn_implementation, "sdpa")
        self._check(model, expect_mask_kwarg=True)

    def test_qwen2_sliding_window_config_is_refused(self):
        torch.manual_seed(0)
        model = Qwen2ForCausalLM(Qwen2Config(
            vocab_size=256, hidden_size=64, intermediate_size=128,
            num_hidden_layers=4, num_attention_heads=4, num_key_value_heads=2,
            max_position_embeddings=512, rope_theta=10000.0,
            use_sliding_window=True, sliding_window=4, max_window_layers=2,
        )).eval()
        self.assertEqual(model.config.layer_types,
                         ["full_attention", "full_attention",
                          "sliding_attention", "sliding_attention"])
        with self.assertRaisesRegex(ValueError,
                                    "full causal attention only; the model's layer_types "
                                    "include sliding_attention"):
            BlendEngine(model)

    def test_mistral_default_sliding_window_is_refused_and_none_is_allowed(self):
        torch.manual_seed(0)
        kw = dict(vocab_size=256, hidden_size=64, intermediate_size=128,
                  num_hidden_layers=3, num_attention_heads=4, num_key_value_heads=2,
                  max_position_embeddings=512)
        sliding = MistralForCausalLM(MistralConfig(**kw)).eval()
        self.assertEqual(sliding.config.sliding_window, 4096)
        self.assertFalse(hasattr(sliding.config, "layer_types"))
        with self.assertRaisesRegex(ValueError, "full causal attention only; the model's config "
                                                 "sets sliding_window=4096 with no layer_types list"):
            BlendEngine(sliding)
        model = MistralForCausalLM(MistralConfig(**kw, sliding_window=None)).eval()
        engine = self._check(model, expect_mask_kwarg=False)
        # the reuse procedures run on the full-attention Mistral config
        states = [engine.chunk_kv(c) for c in (torch.arange(1, 9), torch.arange(9, 17))]
        ctx_k, ctx_v = engine.assemble_context(states)
        p1 = engine.prophetkv(ctx_k, ctx_v, CTX, QUERY, p=1.0)
        self.assertTrue(torch.allclose(p1["logits"], _plain_logits(model, torch.cat([CTX, QUERY])),
                                       atol=1e-5))

    def test_malformed_layer_types_are_refused(self):
        for bad in ([], ["full_attention", 3], "full_attention", {"full_attention": 1},
                    ("full_attention",)):
            model = make_model()
            model.config.layer_types = bad
            with self.assertRaisesRegex(ValueError, "layer_types must be a non-empty list of strings"):
                BlendEngine(model)

    def test_gemma2_layer_types_are_refused(self):
        torch.manual_seed(0)
        model = Gemma2ForCausalLM(Gemma2Config(
            vocab_size=256, hidden_size=64, intermediate_size=128,
            num_hidden_layers=4, num_attention_heads=4, num_key_value_heads=2,
            max_position_embeddings=512,
        )).eval()
        self.assertIn("sliding_attention", model.config.layer_types)
        with self.assertRaisesRegex(ValueError, "layer_types include sliding_attention"):
            BlendEngine(model)

    def test_gemma_blocks_with_all_full_layers_are_refused(self):
        # an all-full layer_types list passes the sliding-window guard, but
        # the Gemma2 / Gemma3 block places its norms differently from the
        # Llama/Qwen block the reuse procedures run: full() may equal a plain
        # forward, naive / prophetkv / cacheblend would not (round-57 review:
        # p=1 was 1.26 logits off a plain forward on a tiny Gemma3)
        torch.manual_seed(0)
        gemma3 = Gemma3ForCausalLM(Gemma3TextConfig(
            vocab_size=256, hidden_size=64, intermediate_size=128,
            num_hidden_layers=4, num_attention_heads=4, num_key_value_heads=2,
            max_position_embeddings=512, sliding_window=512, head_dim=16,
            layer_types=["full_attention"] * 4,
        )).eval()
        self.assertEqual(gemma3.config.layer_types, ["full_attention"] * 4)
        gemma2 = Gemma2ForCausalLM(Gemma2Config(
            vocab_size=256, hidden_size=64, intermediate_size=128,
            num_hidden_layers=4, num_attention_heads=4, num_key_value_heads=2,
            max_position_embeddings=512, layer_types=["full_attention"] * 4,
        )).eval()
        self.assertEqual(gemma2.config.layer_types, ["full_attention"] * 4)
        self.assertEqual({l.attention_type for l in gemma2.model.layers}, {"full_attention"})
        for model in (gemma3, gemma2):
            with self.assertRaisesRegex(ValueError, "Llama/Qwen/Mistral-style blocks only; "
                                                      "layer 0 has Gemma2/Gemma3-style feed-forward "
                                                      "layernorms"):
                BlendEngine(model)


if __name__ == "__main__":
    unittest.main()
