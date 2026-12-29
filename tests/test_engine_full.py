"""full() must equal a plain HF forward on every model family the engine takes.

On an sdpa model whose config lists only full-attention layers, full() passes
an all-None attention_mask mapping (the SDPA causal fast path).  A config
without layer_types (Llama) rejects that mapping, and a Qwen2 config with
sliding-window layers loses those window masks under an all-None mapping;
both run the plain forward instead.  (Round-55 audit: full() crashed on a
tiny Llama and was 0.276 off a plain forward on a sliding-window Qwen2.)
"""

import unittest

import torch
from transformers import LlamaConfig, LlamaForCausalLM, Qwen2Config, Qwen2ForCausalLM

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

    def test_qwen2_sliding_window_layers_match_plain_forward(self):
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
        self.assertEqual(model.config._attn_implementation, "sdpa")
        self._check(model, expect_mask_kwarg=False)

    def test_qwen2_all_full_layers_keep_the_none_mask_fast_path(self):
        model = make_model()
        self.assertEqual(set(model.config.layer_types), {"full_attention"})
        self.assertEqual(model.config._attn_implementation, "sdpa")
        self._check(model, expect_mask_kwarg=True)


if __name__ == "__main__":
    unittest.main()
