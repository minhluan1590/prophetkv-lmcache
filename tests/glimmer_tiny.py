"""A tiny Muse-Glimmer-style causal LM for the reference-engine tests.

Mirrors the block of ``ref/vllm/vllm/models/muse_glimmer/common/model.py``
(Muse-Glimmer-1.5-30B) at a size a CPU test can run:

* token embeddings normalised by a weightless RMSNorm (``embed_norm``), not
  a sqrt(hidden) multiplier;
* Gemma-style sandwich norms per layer: ``input_layernorm`` (GemmaRMSNorm,
  +1 offset, ``rms_norm_eps``), ``post_attention_layernorm`` (``post_norm_eps``),
  ``pre_feedforward_layernorm`` (``rms_norm_eps``),
  ``post_feedforward_layernorm`` (``post_norm_eps``);
* attention: ``q_proj`` / ``k_proj`` / ``v_proj`` / ``o_proj``, one weightless
  QK-norm over head_dim for q and k (computed in fp32), the query pre-scaled
  by ``scale_query_by = qk_scale_factor`` before RoPE, half-split RoPE, and an
  attention output gate ``sigmoid(output_gate_proj(x)) * attn``;
* per-layer RoPE (iRoPE): ``layer_rope_theta`` lists one theta per layer; a
  zero entry is a NoPE layer that skips RoPE, as vLLM Muse-Glimmer does
  (``use_rope = bool(config.layer_rope_theta[layer_idx])``).  Every nonzero
  entry is the shared table's ``rope_theta``.  With the default (no list)
  every layer uses RoPE;
* gated-SiLU MLP (``gate_proj`` / ``up_proj`` / ``down_proj``);
* ``layer_types`` ``sliding_attention`` (window ``sliding_window``, a row
  attends keys at positions ``> row - window``) or ``full_attention``;
* final RMSNorm with weight-as-scale, no offset.

It is not a HuggingFace model (transformers 4.57 has no MuseGlimmer class); it
exposes the module names the engine reads from a Llama/Qwen2 model and a
``forward(input_ids, use_cache=True, logits_to_keep=1)`` with the HF call
shape: ``.logits`` ``[1, keep, vocab]`` and ``.past_key_values.to_legacy_cache()``
of per-layer ``(k, v)`` ``[1, Hkv, N, d]`` (post-RoPE, full length).
"""

from __future__ import annotations

from types import SimpleNamespace

import torch
import torch.nn as nn
import torch.nn.functional as F

__all__ = [
    "GlimmerTinyConfig",
    "TinyGlimmerForCausalLM",
    "WeightlessRMSNorm",
    "GemmaRMSNorm",
]


class GlimmerTinyConfig:
    """The fields the tiny model and the engine read."""

    def __init__(
        self,
        vocab_size=256,
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=4,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=16,
        max_position_embeddings=512,
        layer_types=None,
        sliding_window=4,
        rms_norm_eps=1e-6,
        post_norm_eps=1e-6,
        qk_scale_factor=2.0,
        rope_theta=10000.0,
        layer_rope_theta=None,
    ):
        self.vocab_size = vocab_size
        self.hidden_size = hidden_size
        self.intermediate_size = intermediate_size
        self.num_hidden_layers = num_hidden_layers
        self.num_attention_heads = num_attention_heads
        self.num_key_value_heads = num_key_value_heads
        self.head_dim = head_dim
        self.max_position_embeddings = max_position_embeddings
        self.layer_types = (list(layer_types) if layer_types is not None
                            else ["full_attention"] * num_hidden_layers)
        self.sliding_window = sliding_window
        self.rms_norm_eps = rms_norm_eps
        self.post_norm_eps = post_norm_eps
        self.qk_scale_factor = qk_scale_factor
        self.rope_theta = rope_theta
        # one theta per layer; 0 marks a NoPE layer (vLLM Muse-Glimmer iRoPE)
        self.layer_rope_theta = (list(layer_rope_theta) if layer_rope_theta is not None
                                 else [rope_theta] * num_hidden_layers)


class WeightlessRMSNorm(nn.Module):
    """RMSNorm with no weight, computed in fp32, returned in the input dtype."""

    def __init__(self, dim: int, eps: float):
        super().__init__()
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        xf = x.float()
        out = xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + self.eps)
        return out.to(x.dtype)


class GemmaRMSNorm(nn.Module):
    """HF GemmaRMSNorm: (1 + weight) scaling, computed in fp32."""

    def __init__(self, dim: int, eps: float):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.zeros(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        xf = x.float()
        out = xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + self.eps)
        out = out * (1.0 + self.weight.float())
        return out.to(x.dtype)


class _ScaleRMSNorm(nn.Module):
    """Final norm of Muse-Glimmer: weight as scale, no offset, fp32 compute."""

    def __init__(self, dim: int, eps: float):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        xf = x.float()
        out = xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + self.eps)
        out = out * self.weight.float()
        return out.to(x.dtype)


class _Rotary(nn.Module):
    """Half-split RoPE tables; callable as ``rotary_emb(x, position_ids)``."""

    def __init__(self, head_dim: int, max_pos: int, theta: float):
        super().__init__()
        inv_freq = 1.0 / (theta ** (torch.arange(0, head_dim, 2).float() / head_dim))
        pos = torch.arange(max_pos).float()
        freqs = torch.outer(pos, inv_freq)
        emb = torch.cat([freqs, freqs], dim=-1)  # [max_pos, head_dim]
        self.register_buffer("cos", emb.cos(), persistent=False)
        self.register_buffer("sin", emb.sin(), persistent=False)

    def forward(self, x, position_ids):
        pos = position_ids[0]
        return self.cos[pos].unsqueeze(0), self.sin[pos].unsqueeze(0)


def _rotate_half(x: torch.Tensor) -> torch.Tensor:
    x1 = x[..., : x.shape[-1] // 2]
    x2 = x[..., x.shape[-1] // 2 :]
    return torch.cat((-x2, x1), dim=-1)


def _allow(n: int, window) -> torch.Tensor:
    """[n, n] boolean: col <= row and, sliding, col > row - window."""
    idx = torch.arange(n)
    allow = idx.unsqueeze(0) <= idx.unsqueeze(1)
    if window is not None:
        allow = allow & (idx.unsqueeze(0) > idx.unsqueeze(1) - window)
    return allow


class _GlimmerMLP(nn.Module):
    def __init__(self, hidden: int, inter: int):
        super().__init__()
        self.gate_proj = nn.Linear(hidden, inter, bias=False)
        self.up_proj = nn.Linear(hidden, inter, bias=False)
        self.down_proj = nn.Linear(inter, hidden, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))


class _GlimmerAttention(nn.Module):
    def __init__(self, cfg: GlimmerTinyConfig, layer_idx: int):
        super().__init__()
        self.head_dim = cfg.head_dim
        self.num_heads = cfg.num_attention_heads
        self.num_kv_heads = cfg.num_key_value_heads
        self.n_rep = self.num_heads // self.num_kv_heads
        self.scaling = self.head_dim ** -0.5
        self.q_proj = nn.Linear(cfg.hidden_size, self.num_heads * self.head_dim, bias=False)
        self.k_proj = nn.Linear(cfg.hidden_size, self.num_kv_heads * self.head_dim, bias=False)
        self.v_proj = nn.Linear(cfg.hidden_size, self.num_kv_heads * self.head_dim, bias=False)
        self.output_gate_proj = nn.Linear(cfg.hidden_size, self.num_heads * self.head_dim,
                                          bias=False)
        self.o_proj = nn.Linear(self.num_heads * self.head_dim, cfg.hidden_size, bias=False)
        self.qk_norm = WeightlessRMSNorm(self.head_dim, cfg.rms_norm_eps)
        self.scale_query_by = cfg.qk_scale_factor
        self.layer_type = cfg.layer_types[layer_idx]
        self.sliding_window = (cfg.sliding_window
                               if self.layer_type == "sliding_attention" else None)
        # iRoPE: a zero layer_rope_theta is a NoPE layer (no RoPE applied)
        self.use_rope = bool(cfg.layer_rope_theta[layer_idx])

    def forward(self, x, cos, sin, allow):
        r = x.shape[0]
        q = self.q_proj(x).view(r, self.num_heads, self.head_dim)
        k = self.k_proj(x).view(r, self.num_kv_heads, self.head_dim)
        v = self.v_proj(x).view(r, self.num_kv_heads, self.head_dim)
        # weightless QK-norm (fp32 inside), then the query pre-scale
        q = self.qk_norm(q) * self.scale_query_by
        k = self.qk_norm(k)
        q = q.transpose(0, 1)
        k = k.transpose(0, 1)
        v = v.transpose(0, 1)
        if self.use_rope:
            q = q * cos[None] + _rotate_half(q) * sin[None]
            k = k * cos[None] + _rotate_half(k) * sin[None]
        k_full = k.repeat_interleave(self.n_rep, dim=0)
        v_full = v.repeat_interleave(self.n_rep, dim=0)
        scores = torch.einsum("hrd,hsd->hrs", q, k_full) * self.scaling
        scores = scores.float().masked_fill(~allow.unsqueeze(0), float("-inf"))
        probs = torch.softmax(scores, dim=-1).to(v.dtype)
        out = torch.einsum("hrs,hsd->hrd", probs, v_full)
        out = out.transpose(0, 1).reshape(r, self.num_heads * self.head_dim)
        out = torch.sigmoid(self.output_gate_proj(x)) * out
        return self.o_proj(out), k, v


class _GlimmerLayer(nn.Module):
    def __init__(self, cfg: GlimmerTinyConfig, layer_idx: int):
        super().__init__()
        self.self_attn = _GlimmerAttention(cfg, layer_idx)
        self.mlp = _GlimmerMLP(cfg.hidden_size, cfg.intermediate_size)
        self.input_layernorm = GemmaRMSNorm(cfg.hidden_size, cfg.rms_norm_eps)
        self.post_attention_layernorm = GemmaRMSNorm(cfg.hidden_size, cfg.post_norm_eps)
        self.pre_feedforward_layernorm = GemmaRMSNorm(cfg.hidden_size, cfg.rms_norm_eps)
        self.post_feedforward_layernorm = GemmaRMSNorm(cfg.hidden_size, cfg.post_norm_eps)

    def forward(self, h, cos, sin, allow):
        residual = h
        x = self.input_layernorm(h)
        a, k, v = self.self_attn(x, cos, sin, allow)
        h = residual + self.post_attention_layernorm(a)
        x = self.pre_feedforward_layernorm(h)
        h = h + self.post_feedforward_layernorm(self.mlp(x))
        return h, k, v


class _GlimmerModel(nn.Module):
    def __init__(self, cfg: GlimmerTinyConfig):
        super().__init__()
        self.embed_tokens = nn.Embedding(cfg.vocab_size, cfg.hidden_size)
        self.embed_norm = WeightlessRMSNorm(cfg.hidden_size, cfg.rms_norm_eps)
        self.rotary_emb = _Rotary(cfg.head_dim, cfg.max_position_embeddings, cfg.rope_theta)
        self.layers = nn.ModuleList(
            [_GlimmerLayer(cfg, i) for i in range(cfg.num_hidden_layers)])
        self.norm = _ScaleRMSNorm(cfg.hidden_size, cfg.rms_norm_eps)


class _LegacyCache:
    def __init__(self, legacy):
        self._legacy = legacy

    def to_legacy_cache(self):
        return self._legacy


class TinyGlimmerForCausalLM(nn.Module):
    def __init__(self, cfg: GlimmerTinyConfig):
        super().__init__()
        self.config = cfg
        self.model = _GlimmerModel(cfg)
        self.lm_head = nn.Linear(cfg.hidden_size, cfg.vocab_size, bias=False)

    def forward(self, input_ids, use_cache=True, logits_to_keep=1, **kwargs):
        ids = input_ids[0]
        n = ids.numel()
        pos = torch.arange(n, device=ids.device)
        cos, sin = self.model.rotary_emb(None, pos.unsqueeze(0))
        cos, sin = cos[0], sin[0]
        h = self.model.embed_norm(self.model.embed_tokens(ids))
        ks, vs = [], []
        for layer in self.model.layers:
            allow = _allow(n, layer.self_attn.sliding_window)
            h, k, v = layer(h, cos, sin, allow)
            ks.append(k)
            vs.append(v)
        h = self.model.norm(h)
        logits = self.lm_head(h)
        keep = n if logits_to_keep is None else logits_to_keep
        logits = logits[-keep:].unsqueeze(0)
        legacy = tuple((k.unsqueeze(0), v.unsqueeze(0)) for k, v in zip(ks, vs))
        return SimpleNamespace(logits=logits, past_key_values=_LegacyCache(legacy))
