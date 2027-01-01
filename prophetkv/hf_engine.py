"""Reference KV-cache reuse engine for HuggingFace transformer models.

One prompt is laid out as ``context | query``:

* ``context`` — all tokens covered by the chunk-wise KV cache (the static
  prefix tokens plus the retrieved chunks), occupying positions ``0..C-1``.
* ``query`` — the query-side prompt tokens (question + answer cue), always
  recomputed, occupying positions ``C..C+Q-1``.

The engine only needs the standard Llama/Qwen2-style module names:
``model.model.layers[i]`` with ``input_layernorm``, ``self_attn`` (``q_proj``,
``k_proj``, ``v_proj``, ``o_proj``, ``scaling``, ``head_dim``),
``post_attention_layernorm``, ``mlp``; ``model.model.embed_tokens``;
``model.model.rotary_emb``; ``model.model.norm``; ``model.lm_head``.
Optional per-head projection norms ``self_attn.q_norm`` / ``k_norm``
(Qwen3) are applied on the ``[rows, heads, head_dim]`` view before RoPE, as
the model's own attention does; ``tests/test_engine_qwen3.py`` covers that
family on a tiny Qwen3 model.

Two block layouts are supported.  Plain Llama / Qwen2 / Qwen3 / Mistral:
``h += o_proj(attn(input_layernorm(h))); h += mlp(post_attention_layernorm(h))``.
Muse-Glimmer (``tests/glimmer_tiny.py``; ``ref/vllm/vllm/models/muse_glimmer/
common/model.py``): Gemma-style sandwich norms (``pre_feedforward_layernorm``
/ ``post_feedforward_layernorm`` plus ``post_attention_layernorm`` on the
attention output), a weightless fp32 QK-norm per head (``self_attn.qk_norm``),
the query pre-scaled by ``self_attn.scale_query_by`` before RoPE, an
attention output gate (``sigmoid(output_gate_proj(x)) * attn``), and a
weightless RMSNorm on the token embeddings (``model.embed_norm``).
Per-layer RoPE (iRoPE, ``config.layer_rope_theta``): a zero entry is a NoPE
layer -- no RoPE is applied to its q or k in any procedure; a nonzero entry
must equal the shared rotary table's theta (``config.rope_theta`` or
``config.rope_parameters["rope_theta"]``), because the engine reads one table
from ``model.model.rotary_emb``; a different per-layer theta is refused.  A
block with the sandwich norms but without those Glimmer attention modules
(Gemma2 / Gemma3, whose attention soft-capping is not implemented) is refused
at construction with ``ValueError``, as is a config whose ``layer_types``
list is malformed or names a layer type other than ``full_attention`` /
``sliding_attention``, or a ``sliding_attention`` layer without a positive
integer ``config.sliding_window``.

Hybrid sliding-window models are supported: a ``sliding_attention`` layer
attends only keys at positions ``> row_position - window`` (transformers'
``sliding_window_overlay``: the row itself plus the ``window - 1`` previous
positions).  A ``layer_types`` list of ``full_attention`` /
``sliding_attention`` entries sets the pattern per layer (a Qwen2 config with
``use_sliding_window=True``, Gemma3-type lists); a config with
``sliding_window`` and no list (Mistral) applies the window to every layer.
Stage I, Stage II and the baselines use the per-layer mask; a query row that
sees no context token in a sliding layer contributes 0 to ``alpha``.

Four procedures run on the same prompt:

====================  ========================================================
``full``              ordinary prefill of the whole prompt (accuracy reference)
``naive``             reuse the chunk-wise cached KV for every context token
``prophetkv``         Stage-I query pass -> alpha -> fuse -> top-p ->
                      Stage-II pruned recomputation
``cacheblend``        HKVD selection at a check layer + partial recomputation
====================  ========================================================

All methods return a dict with ``logits`` (next-token logits, ``[vocab]``),
``k`` / ``v`` (per-layer KV state ``[kv_heads, C+Q, head_dim]`` ready for
``greedy_generate``), and the selection details where applicable.
"""

from __future__ import annotations

from typing import Optional, Sequence

import torch
from torch import Tensor

try:  # sdpa_kernel since torch 2.3; SDPBackend.CUDNN_ATTENTION since 2.5
    from torch.nn.attention import SDPBackend, sdpa_kernel

    _CUDNN_ATTENTION = getattr(SDPBackend, "CUDNN_ATTENTION", None)
except Exception:  # pragma: no cover - older torch: default SDPA kernel only
    sdpa_kernel = None
    _CUDNN_ATTENTION = None

from .rope import apply_inverse_rope, apply_rope
from .scoring import (
    alpha_from_attention,
    context_attention,
    fuse_layer_scores,
    hkvd_scores,
    select_top_k,
    select_top_p,
    top_p_count,
)

__all__ = ["BlendEngine", "prefer_default_kernel"]

# Row-adaptive kernel choice for ``masked_attention="auto"`` (measured,
# bench/results/masked_attn_scaling.json and the timing_0.5b_n1_p* engine
# checks).  On the Qwen2.5-0.5B head shape (H = 14, Hkv = 2, d = 64) the
# default SDPA kernel beats cuDNN on the masked Stage II op while the row
# count R is small: probe grid at C = 6,005, R = 45 / 165: 0.36 vs 0.45 /
# 0.36 vs 0.52 ms per layer, R = 600: 0.63 vs 0.56, R = 1,246: 1.03 vs 0.55;
# engine whole-call back to back: p = 0.02 (R = 165) default faster by
# 3.46 / 3.70 ms on CacheBlend / ProphetKV, p = 0.05 (R = 345) by
# 0.85 / 0.96 ms, p = 0.1 (R = 645) cuDNN faster by 4.32 / 3.49 ms, p = 0.2
# (n = 3, R 1,205–1,246) cuDNN faster by 11.57 ms on ProphetKV (difference
# of the n = 3 summary means 56.64 vs 45.07; per example 11.97 / 10.70 /
# 12.07 ms at R = 1,246 / 1,205 / 1,229).  At 1.5B and 3B
# cuDNN is faster at every measured shape.  The rule below uses the default
# kernel for that head shape at R <= 400 rows (between the measured
# default-win point R = 345 and the cuDNN-win point R = 645).
DEFAULT_KERNEL_HEADS = (14, 2, 64)  # (num_heads, num_kv_heads, head_dim)
DEFAULT_KERNEL_ROWS_MAX = 400


def prefer_default_kernel(num_heads: int, num_kv_heads: int, head_dim: int, rows: int) -> bool:
    """Whether ``masked_attention="auto"`` should use the default SDPA kernel
    for a masked Stage II call of ``rows`` rows on this head shape."""
    return ((num_heads, num_kv_heads, head_dim) == DEFAULT_KERNEL_HEADS
            and rows <= DEFAULT_KERNEL_ROWS_MAX)


def _layer_rope_flags(config, num_layers: int) -> list[bool]:
    """Per-layer RoPE flags from ``config.layer_rope_theta`` (iRoPE).

    Muse-Glimmer (``ref/vllm/vllm/models/muse_glimmer/common/model.py``) marks
    a layer NoPE with a zero entry: ``use_rope =
    bool(config.layer_rope_theta[layer_idx])``.  A nonzero entry must equal
    the model's rotary-table theta (``config.rope_theta`` or
    ``config.rope_parameters["rope_theta"]``): the engine reads one table
    from ``model.model.rotary_emb`` and applies it to every RoPE layer, so a
    model whose layers need different tables is refused instead of being
    silently rotated with the shared one.  A config without the attribute
    uses the table on every layer.
    """
    thetas = getattr(config, "layer_rope_theta", None)
    if thetas is None:
        return [True] * num_layers
    if not isinstance(thetas, (list, tuple)) or len(thetas) != num_layers:
        raise ValueError(
            f"config.layer_rope_theta must be a list of {num_layers} numbers, "
            f"got {thetas!r}"
        )
    for i, th in enumerate(thetas):
        if isinstance(th, bool) or not isinstance(th, (int, float)) or th < 0:
            raise ValueError(
                f"config.layer_rope_theta[{i}] must be a non-negative number, got {th!r}"
            )
    if any(th != 0 for th in thetas):
        ref = getattr(config, "rope_theta", None)
        if ref is None:
            rp = getattr(config, "rope_parameters", None)
            if isinstance(rp, dict):
                ref = rp.get("rope_theta")
        if ref is None:
            raise ValueError(
                "config.layer_rope_theta has nonzero entries but the config has no "
                "rope_theta / rope_parameters['rope_theta'] to check them against"
            )
        for i, th in enumerate(thetas):
            if th != 0 and th != ref:
                raise ValueError(
                    f"layer {i} has layer_rope_theta {th} but the rotary table theta "
                    f"is {ref}; BlendEngine applies the one table from "
                    "model.model.rotary_emb to every RoPE layer, so only 0 (NoPE) or "
                    "the table's own theta is supported"
                )
    return [bool(th) for th in thetas]


class BlendEngine:
    """Runs the KV-reuse procedures above on a HuggingFace causal LM."""

    def __init__(
        self,
        model,
        softmax_domain: str = "context",
        masked_attention: str = "auto",
        stage1_attention: str = "dense",
    ):
        if softmax_domain not in ("context", "full"):
            raise ValueError("softmax_domain must be 'context' or 'full'")
        if masked_attention not in ("auto", "default", "cudnn"):
            raise ValueError("masked_attention must be 'auto', 'default' or 'cudnn'")
        if stage1_attention not in ("dense", "bf16"):
            raise ValueError("stage1_attention must be 'dense' or 'bf16'")
        self.model = model
        self.config = model.config
        self.layers = model.model.layers
        # Attention pattern per layer.  ``layer_types`` (Qwen2 / Qwen3 /
        # Gemma3 style) names each layer ``full_attention`` or
        # ``sliding_attention``; the window is ``config.sliding_window``.  A
        # config without the list uses its sliding_window on every layer when
        # it is set (Mistral, unless sliding_window=None).  A sliding layer
        # attends keys at positions ``> row_position - window`` --
        # transformers' ``sliding_window_overlay`` (the row itself plus the
        # ``window - 1`` previous positions); ``_window_allow`` builds the
        # mask and every procedure uses the layer's window.
        layer_types = getattr(self.config, "layer_types", None)
        sliding_window = getattr(self.config, "sliding_window", None)
        windows: list[Optional[int]] = []
        if layer_types is not None:
            if (not isinstance(layer_types, list) or not layer_types
                    or not all(isinstance(t, str) for t in layer_types)):
                raise ValueError(
                    f"layer_types must be a non-empty list of strings, got {layer_types!r}"
                )
            if len(layer_types) != len(self.layers):
                raise ValueError(
                    f"layer_types lists {len(layer_types)} layers, the model has "
                    f"{len(self.layers)}"
                )
            for i, t in enumerate(layer_types):
                if t == "full_attention":
                    windows.append(None)
                elif t == "sliding_attention":
                    if (not isinstance(sliding_window, int)
                            or isinstance(sliding_window, bool) or sliding_window <= 0):
                        raise ValueError(
                            f"layer {i} is sliding_attention but config.sliding_window is "
                            f"{sliding_window!r}; a positive integer window is required"
                        )
                    windows.append(sliding_window)
                else:
                    raise ValueError(
                        "BlendEngine supports full_attention and sliding_attention "
                        f"layers only; layer_types[{i}] is {t!r}"
                    )
        elif sliding_window is not None:
            if (not isinstance(sliding_window, int) or isinstance(sliding_window, bool)
                    or sliding_window <= 0):
                raise ValueError(
                    "config.sliding_window must be a positive integer, got "
                    f"{sliding_window!r}"
                )
            windows = [sliding_window] * len(self.layers)
        else:
            windows = [None] * len(self.layers)
        self.layer_windows: list[Optional[int]] = windows
        self.has_sliding = any(w is not None for w in windows)
        # Per-layer RoPE: a zero ``config.layer_rope_theta`` entry is a NoPE
        # layer (Muse-Glimmer's 13 full-attention layers have theta 0; the 39
        # sliding layers use the model's table).  Every RoPE call in the
        # procedures goes through ``_apply_layer_rope`` /
        # ``_unrope_layer`` so a NoPE layer is left unrotated everywhere.
        self.layer_rope: list[bool] = _layer_rope_flags(self.config, len(self.layers))
        # Block styles.  Plain (Llama / Qwen2 / Qwen3 / Mistral):
        #   h += o_proj(attn(input_layernorm(h))); h += mlp(post_attention_layernorm(h)).
        # Muse-Glimmer (ref/vllm/vllm/models/muse_glimmer/common/model.py):
        #   a = o_proj(sigmoid(output_gate_proj(x)) * attn(input_layernorm(h)));
        #   h = h + post_attention_layernorm(a);
        #   h = h + post_feedforward_layernorm(mlp(pre_feedforward_layernorm(h))),
        #   with a weightless fp32 QK-norm per head (attn.qk_norm), the query
        #   pre-scaled by attn.scale_query_by before RoPE, and a weightless
        #   RMSNorm on the token embeddings (model.embed_norm).  A Gemma2 /
        #   Gemma3 block has the sandwich norms but none of the Glimmer
        #   attention modules, and its attention soft-capping is not
        #   implemented: refuse it (round-57 review: a tiny all-full Gemma3
        #   slipped past the sliding-window guard and p=1 was 1.26 logits off).
        styles = set()
        for i, layer in enumerate(self.layers):
            if hasattr(layer, "pre_feedforward_layernorm") or hasattr(
                    layer, "post_feedforward_layernorm"):
                attn = layer.self_attn
                if not (hasattr(attn, "qk_norm") and hasattr(attn, "output_gate_proj")
                        and hasattr(attn, "scale_query_by")):
                    raise ValueError(
                        "BlendEngine supports Llama/Qwen/Mistral-style blocks only; layer "
                        f"{i} has Gemma2/Gemma3-style feed-forward layernorms "
                        "(pre_feedforward_layernorm / post_feedforward_layernorm), whose "
                        "sandwich norms the reuse procedures implement only for a "
                        "Muse-Glimmer-style block (self_attn.qk_norm, "
                        "self_attn.output_gate_proj and self_attn.scale_query_by)"
                    )
                styles.add("glimmer")
            else:
                styles.add("plain")
        if len(styles) > 1:
            raise ValueError(
                "BlendEngine needs one block style for the whole model, got a mix of "
                f"{sorted(styles)}"
            )
        self.glimmer_style = styles == {"glimmer"}
        self.num_layers = len(self.layers)
        attn0 = self.layers[0].self_attn
        self.head_dim = attn0.head_dim
        self.num_heads = self.config.num_attention_heads
        self.num_kv_heads = self.config.num_key_value_heads
        if self.num_kv_heads is None:
            self.num_kv_heads = self.num_heads
        if self.num_heads % self.num_kv_heads != 0:
            raise ValueError("num_attention_heads must be a multiple of num_key_value_heads")
        self.n_rep = self.num_heads // self.num_kv_heads
        self.scaling = attn0.scaling
        # "context": alpha uses softmax over the context keys alone (Algorithm 1).
        # "full":    alpha uses the full causal attention weights incl. query keys.
        self.softmax_domain = softmax_domain
        # "auto": try the cuDNN attention kernel for the masked Stage II call
        # on CUDA, except on the 0.5B head shape at R <= 400 rows where the
        # default kernel is faster (``prefer_default_kernel``); "default":
        # always the default SDPA kernel (the behaviour before the cuDNN path
        # was added); "cudnn": always try the cuDNN kernel on CUDA, at every
        # shape, skipping the row-adaptive default-kernel exception.
        self.masked_attention = masked_attention
        # Stage I attention path in ``query_pass``: "dense" (default) keeps the
        # float32 probabilities of ``_attend(need_probs=True)``; "bf16" runs
        # the same dense probability path in the model dtype (bf16 on the bf16
        # GPU models) with alpha from the float32-cast probabilities -- an
        # opt-in probe path, 1.13-1.29x faster on one example at the cost of
        # moving the top-p selection (bench/stage1_alt_attention.py).
        self.stage1_attention = stage1_attention
        # Whether the cuDNN masked-attention kernel is usable on this device:
        # None = not tried yet, True = in use, False = rejected, fall back.
        self._cudnn_masked: Optional[bool] = None

    # ------------------------------------------------------------------ basics
    def _dtype(self):
        return next(self.model.parameters()).dtype

    def _model_device(self):
        return next(self.model.parameters()).device

    def _validate_context(
        self, ctx_k: Sequence[Tensor], ctx_v: Sequence[Tensor]
    ) -> int:
        """Check the per-layer cached context KV lists and return the context
        length ``C``.

        Raises ``ValueError`` naming the layer and the expected shape, dtype
        or device, instead of letting a shape mismatch surface as an obscure
        torch error deep inside the model.
        """
        if len(ctx_k) != self.num_layers or len(ctx_v) != self.num_layers:
            raise ValueError(
                f"expected {self.num_layers} layers of context KV, got "
                f"{len(ctx_k)} K and {len(ctx_v)} V"
            )
        device = self._model_device()
        dtype = self._dtype()
        if ctx_k[0].ndim != 3:
            raise ValueError(
                f"layer 0 k has shape {tuple(ctx_k[0].shape)}, expected a 3-D "
                f"tensor [Hkv, C, d]"
            )
        c = int(ctx_k[0].shape[1])
        if c == 0:
            raise ValueError("context KV cache is empty (C = 0)")
        for l in range(self.num_layers):
            for name, x in (("k", ctx_k[l]), ("v", ctx_v[l])):
                if tuple(x.shape) != (self.num_kv_heads, c, self.head_dim):
                    raise ValueError(
                        f"layer {l} {name} has shape {tuple(x.shape)}, expected "
                        f"({self.num_kv_heads}, {c}, {self.head_dim})"
                    )
                if x.dtype != dtype:
                    raise ValueError(
                        f"layer {l} {name} dtype is {x.dtype}, the model dtype is {dtype}"
                    )
                if x.device != device:
                    raise ValueError(
                        f"layer {l} {name} is on {x.device}, the model is on {device}"
                    )
        return c

    def _validate_ids(self, ids: Tensor, name: str, device) -> None:
        """Check a 1-D non-empty integer token-id tensor on ``device``."""
        if ids.ndim != 1 or ids.numel() == 0:
            raise ValueError(
                f"{name} must be a non-empty 1-D tensor, got shape {tuple(ids.shape)}"
            )
        if ids.is_floating_point() or ids.dtype == torch.bool:
            raise ValueError(f"{name} must be an integer tensor, got {ids.dtype}")
        if ids.device != device:
            raise ValueError(f"{name} is on {ids.device}, the model is on {device}")

    def _check_ctx_ids(self, ctx_ids: Tensor, c: int, device) -> None:
        """Check the context token ids against the cached context length ``c``."""
        if ctx_ids.ndim != 1 or int(ctx_ids.numel()) != c:
            raise ValueError(
                f"ctx_ids must be a 1-D tensor of length {c} (the context KV "
                f"length), got shape {tuple(ctx_ids.shape)}"
            )
        if ctx_ids.is_floating_point() or ctx_ids.dtype == torch.bool:
            raise ValueError(f"ctx_ids must be an integer tensor, got {ctx_ids.dtype}")
        if ctx_ids.device != device:
            raise ValueError(
                f"ctx_ids is on {ctx_ids.device}, the context KV is on {device}"
            )

    def _validate_query(
        self,
        query_ids: Tensor,
        query_positions: Optional[Tensor],
        device: torch.device,
    ) -> None:
        """Check the query ids / optional positions against the context KV."""
        self._validate_ids(query_ids, "query_ids", device)
        if query_positions is not None:
            if query_positions.ndim != 1 or query_positions.numel() != query_ids.numel():
                raise ValueError(
                    f"query_positions must be a 1-D tensor of length "
                    f"{query_ids.numel()}, got shape {tuple(query_positions.shape)}"
                )
            if query_positions.is_floating_point() or query_positions.dtype == torch.bool:
                raise ValueError(
                    f"query_positions must be an integer tensor, got {query_positions.dtype}"
                )
            if query_positions.device != device:
                raise ValueError(
                    f"query_positions is on {query_positions.device}, the context KV "
                    f"is on {device}"
                )
            # A negative position sees no key at all: the context columns are
            # at positions 0..C-1 and the absolute-position mask keeps only
            # columns at position <= row position, so the row's softmax would
            # be over an empty set (NaN alpha).
            if bool((query_positions < 0).any()):
                raise ValueError(
                    "query_positions must be non-negative, got min "
                    f"{int(query_positions.min())}"
                )

    def embed(self, ids: Tensor) -> Tensor:
        """Token ids -> embeddings.  A Muse-Glimmer model normalises the
        embeddings with a weightless RMSNorm (``model.embed_norm``); apply it
        when present, exactly as the model's own forward does."""
        h = self.model.model.embed_tokens(ids)
        embed_norm = getattr(self.model.model, "embed_norm", None)
        if embed_norm is not None:
            h = embed_norm(h)
        return h

    def rope_tables(self, positions: Tensor) -> tuple[Tensor, Tensor]:
        """``(cos, sin)`` for ``positions``, shape ``[len(positions), head_dim]``,
        taken from the model's own rotary embedding."""
        x = torch.empty(
            1, positions.numel(), 1, device=positions.device, dtype=self._dtype()
        )
        cos, sin = self.model.model.rotary_emb(x, positions.unsqueeze(0))
        return cos[0], sin[0]

    def _apply_layer_rope(self, l: int, x: Tensor, cos: Tensor, sin: Tensor) -> Tensor:
        """RoPE of layer ``l`` on a q or k tensor: identity on a NoPE layer."""
        if not self.layer_rope[l]:
            return x
        return apply_rope(x, cos, sin)

    def _unrope_layer(self, l: int, k: Tensor, cos: Tensor, sin: Tensor) -> Tensor:
        """Inverse of ``_apply_layer_rope`` for a cached chunk key: a NoPE
        layer's key was never rotated."""
        if not self.layer_rope[l]:
            return k
        return apply_inverse_rope(k, cos, sin)

    def _qkv(self, layer, x: Tensor) -> tuple[Tensor, Tensor, Tensor]:
        """Project hidden states ``[R, hidden]`` to ``q`` ``[H, R, d]``,
        ``k`` and ``v`` ``[Hkv, R, d]`` (pre-RoPE).

        Some attention blocks normalise the projections per head before RoPE
        (``q_norm`` / ``k_norm``: Qwen3).  When the block has them, they run
        on the ``[R, heads, d]`` view exactly as in the model's own
        ``forward`` (Qwen3: ``q_norm(q_proj(x).view(...))``).
        """
        attn = layer.self_attn
        r = x.shape[0]
        q = attn.q_proj(x).view(r, self.num_heads, self.head_dim)
        k = attn.k_proj(x).view(r, self.num_kv_heads, self.head_dim)
        v = attn.v_proj(x).view(r, self.num_kv_heads, self.head_dim)
        q_norm = getattr(attn, "q_norm", None)
        k_norm = getattr(attn, "k_norm", None)
        if q_norm is not None:
            q = q_norm(q)
        if k_norm is not None:
            k = k_norm(k)
        # Muse-Glimmer: one weightless QK-norm over head_dim for both
        # projections (the module computes in fp32), then the query is
        # pre-scaled by scale_query_by -- before RoPE, as the model does.
        qk_norm = getattr(attn, "qk_norm", None)
        if qk_norm is not None:
            q = qk_norm(q) * getattr(attn, "scale_query_by", 1.0)
            k = qk_norm(k)
        return q.transpose(0, 1), k.transpose(0, 1), v.transpose(0, 1)

    def _o_proj(self, layer, out: Tensor, x: Tensor) -> Tensor:
        """Attention output projection; a Muse-Glimmer block gates the
        attention output first (``sigmoid(output_gate_proj(x)) * attn``)."""
        attn = layer.self_attn
        gate_proj = getattr(attn, "output_gate_proj", None)
        if gate_proj is not None:
            out = torch.sigmoid(gate_proj(x)) * out
        return attn.o_proj(out)

    def _block_update(self, layer, h: Tensor, attn_out: Tensor) -> Tensor:
        """Residual + MLP after the attention output ``attn_out`` (already
        projected): the plain block adds ``attn_out`` and
        ``mlp(post_attention_layernorm(h))``; the Muse-Glimmer sandwich adds
        ``post_attention_layernorm(attn_out)`` to the residual and
        ``post_feedforward_layernorm(mlp(pre_feedforward_layernorm(h)))``."""
        if self.glimmer_style:
            h = h + layer.post_attention_layernorm(attn_out)
            h = h + layer.post_feedforward_layernorm(
                layer.mlp(layer.pre_feedforward_layernorm(h)))
            return h
        h = h + attn_out
        h = h + layer.mlp(layer.post_attention_layernorm(h))
        return h

    def _repeat_kv(self, x: Tensor) -> Tensor:
        """``[Hkv, S, d] -> [H, S, d]`` (grouped-query attention)."""
        if self.n_rep == 1:
            return x
        return x.repeat_interleave(self.n_rep, dim=0)

    @staticmethod
    def _window_allow(row_pos: Tensor, col_pos: Tensor, window: Optional[int]) -> Tensor:
        """``[R, S]`` boolean mask: which key columns each row may attend.

        Causal (``col_pos <= row_pos``) and, when ``window`` is not None, inside
        the sliding window: ``col_pos > row_pos - window`` -- the transformers
        convention (``sliding_window_overlay``: the row itself plus the
        ``window - 1`` previous positions).  ``window=None`` is full causal.
        """
        allow = col_pos.unsqueeze(0) <= row_pos.unsqueeze(1)
        if window is not None:
            allow = allow & (col_pos.unsqueeze(0) > row_pos.unsqueeze(1) - window)
        return allow

    def _attend(
        self,
        q: Tensor,
        k_full: Tensor,
        v_full: Tensor,
        allow: Optional[Tensor] = None,
        need_probs: bool = False,
        is_causal: bool = False,
        neg_mask: Optional[Tensor] = None,
    ) -> tuple[Tensor, Optional[Tensor]]:
        """Attention for explicit query rows.

        ``q`` ``[H, R, d]``; ``k_full`` / ``v_full`` ``[Hkv, S, d]``;
        ``allow`` ``[R, S]`` boolean (True = may attend); ``is_causal`` for
        the case rows == columns (standard causal prefill, uses SDPA's fast
        path).  ``neg_mask`` (optional, ``[1, R, S]`` boolean, equal to
        ``~allow.unsqueeze(0)``) lets a loop over layers build the mask once
        instead of once per layer.

        Returns ``(out, probs)``: ``out`` ``[R, H*d]`` before ``o_proj``;
        ``probs`` float32 (float64 for a float64 model) ``[H, R, S]`` only when
        ``need_probs`` (dense matmul path), else ``None`` (memory-efficient SDPA
        path).
        """
        kr = self._repeat_kv(k_full)
        vr = self._repeat_kv(v_full)
        if need_probs:
            # scores are needed for the selection: compute them in float32
            # (q is small here: |Q| rows); a float64 model keeps float64 so
            # the reference-parity tests can use a 1e-9 tolerance.
            # ``torch.bmm`` on the 3D operands is the same kernel call
            # ``torch.matmul`` makes after its expand/view plumbing (five
            # extra aten ops per matmul); see bench/stage1_opcount.py.
            acc = torch.float64 if q.dtype == torch.float64 else torch.float32
            score = torch.bmm(q.to(acc), kr.to(acc).transpose(-1, -2)) * self.scaling
            mask = neg_mask if neg_mask is not None else ~allow.unsqueeze(0)
            score.masked_fill_(mask, float("-inf"))
            probs = torch.softmax(score, dim=-1)
            out = torch.bmm(probs.to(q.dtype), vr)
        elif is_causal:
            out = torch.nn.functional.scaled_dot_product_attention(
                q.unsqueeze(0), kr.unsqueeze(0), vr.unsqueeze(0),
                is_causal=True, scale=self.scaling,
            )[0]
            probs = None
        else:
            out = self._masked_attention(q, kr, vr, allow)
            probs = None
        out = out.transpose(0, 1).contiguous().view(q.shape[1], self.num_heads * self.head_dim)
        return out, probs

    def _masked_attention(
        self, q: Tensor, kr: Tensor, vr: Tensor, allow: Tensor
    ) -> Tensor:
        """SDPA with an explicit boolean mask for the Stage II rows.

        With ``masked_attention="auto"`` (the default) the cuDNN attention
        kernel is tried first on CUDA: it handles the ``[R, S]`` boolean mask
        about twice as fast as the default memory-efficient kernel on this
        GPU (1.04 -> 0.54 ms for H=14, R=1246, S=6050, D=64 bf16) and agrees
        with it to bf16 rounding.  cuDNN builds a plan per (R, S) shape on
        first use (~20 ms, up to ~230 ms observed), so the first call of a
        new shape is slower.  When torch's SDPA rejects the call (a dtype or
        shape the kernel does not support, e.g. float32) the engine falls
        back to the default kernel and remembers that for later calls.
        ``prefer_default_kernel`` carves out the one measured exception: on
        the 0.5B head shape at R <= 400 rows ``"auto"`` goes straight to the
        default kernel.  ``masked_attention="default"`` always uses the
        default kernel; ``masked_attention="cudnn"`` always tries cuDNN on
        CUDA, including the small-row 0.5B shapes where ``"auto"`` takes the
        default kernel (for kernel comparisons at those shapes).
        """
        fn = torch.nn.functional.scaled_dot_product_attention
        if self._cudnn_masked_usable(q):
            try:
                with sdpa_kernel([_CUDNN_ATTENTION]):
                    out = fn(
                        q.unsqueeze(0), kr.unsqueeze(0), vr.unsqueeze(0),
                        attn_mask=allow, scale=self.scaling,
                    )[0]
                self._cudnn_masked = True
                return out
            except RuntimeError:
                self._cudnn_masked = False
        return fn(
            q.unsqueeze(0), kr.unsqueeze(0), vr.unsqueeze(0),
            attn_mask=allow, scale=self.scaling,
        )[0]

    def _cudnn_masked_usable(self, q: Tensor) -> bool:
        """Whether to try the cuDNN attention kernel for this call: ``"auto"``
        on CUDA for shapes outside the row-adaptive default-kernel rule, and
        ``"cudnn"`` on CUDA for every shape."""
        if self.masked_attention == "cudnn":
            want = True
        elif self.masked_attention == "auto":
            want = not prefer_default_kernel(self.num_heads, self.num_kv_heads,
                                             self.head_dim, int(q.shape[1]))
        else:
            want = False
        return (
            want
            and q.is_cuda
            and sdpa_kernel is not None
            and _CUDNN_ATTENTION is not None
            and self._cudnn_masked is not False
        )

    # ------------------------------------------------------- chunk KV cache
    @torch.no_grad()
    def _causal_forward(self, ids: Tensor) -> tuple[list[Tensor], list[Tensor], Tensor]:
        """Run the model's own layers over ``ids`` at positions ``0..L-1``
        (all rows, the default causal prefill) with this engine's per-layer
        window masks.

        Returns ``(ks, vs, logits)``: post-RoPE K and V per layer
        ``[Hkv, L, d]`` and the next-token logits of the last row ``[1, vocab]``.
        Used where the model's own cache cannot give the full-length state: a
        sliding layer's transformers cache keeps only the last ``window - 1``
        tokens (``SlidingWindowLayer``), so ``to_legacy_cache`` there returns a
        truncated tensor.
        """
        device = ids.device
        pos = torch.arange(ids.numel(), device=device)
        h = self.embed(ids)
        cos, sin = self.rope_tables(pos)
        ks, vs = [], []
        for l, layer in enumerate(self.layers):
            w = self.layer_windows[l]
            x = layer.input_layernorm(h)
            q, k, v = self._qkv(layer, x)
            q = self._apply_layer_rope(l, q, cos[None], sin[None])
            k = self._apply_layer_rope(l, k, cos[None], sin[None])
            allow = self._window_allow(pos, pos, w)
            out, _ = self._attend(q, k, v, allow, is_causal=(w is None))
            h = self._block_update(layer, h, self._o_proj(layer, out, x))
            ks.append(k)
            vs.append(v)
        logits = self.model.lm_head(self.model.model.norm(h[-1:]))
        return ks, vs, logits

    @torch.no_grad()
    def chunk_kv(self, ids: Tensor) -> tuple[list[Tensor], list[Tensor]]:
        """Prefill ONE isolated chunk at positions ``0..len-1``.

        Returns per-layer ``(K, V)`` where ``K`` is stored **without RoPE**
        (inverse-rotated back) and ``V`` as computed; shapes ``[Hkv, L, d]``.

        A hybrid sliding-window model runs through ``_causal_forward``: the
        model's own cache keeps only the last ``window - 1`` tokens of a
        sliding layer, so reading its legacy cache would truncate those
        layers; the engine's layer loop gives the full-length KV with the
        same per-layer masks as the other procedures.
        """
        self._validate_ids(ids, "ids", self._model_device())
        cos, sin = self.rope_tables(torch.arange(ids.numel(), device=ids.device))
        if self.has_sliding:
            ks_post, vs, _ = self._causal_forward(ids)
            return [self._unrope_layer(l, k, cos, sin)
                    for l, k in enumerate(ks_post)], vs
        out = self.model(input_ids=ids.unsqueeze(0), use_cache=True)
        legacy = out.past_key_values.to_legacy_cache()
        ks, vs = [], []
        for l, (k, v) in enumerate(legacy):
            ks.append(self._unrope_layer(l, k[0], cos, sin))
            vs.append(v[0])
        return ks, vs

    @torch.no_grad()
    def assemble_context(
        self, chunk_states: Sequence[tuple[list[Tensor], list[Tensor]]]
    ) -> tuple[list[Tensor], list[Tensor]]:
        """Concatenate chunk states in prompt order and apply RoPE at the
        runtime context positions ``0..C-1``.  Returns ``(k_layers, v_layers)``
        with shape ``[Hkv, C, d]`` each (post-RoPE, ready to use)."""
        if not chunk_states:
            raise ValueError("chunk_states must contain at least one chunk")
        device = chunk_states[0][0][0].device
        c = sum(int(cs[1][0].shape[1]) for cs in chunk_states)
        cos, sin = self.rope_tables(torch.arange(c, device=device))
        ks, vs = [], []
        for l in range(self.num_layers):
            k_pre = torch.cat([cs[0][l] for cs in chunk_states], dim=1)
            v = torch.cat([cs[1][l] for cs in chunk_states], dim=1)
            ks.append(self._apply_layer_rope(l, k_pre, cos, sin))
            vs.append(v)
        return ks, vs

    # ---------------------------------------------------------- Stage I pass
    @torch.no_grad()
    def query_pass(
        self,
        ctx_k: Sequence[Tensor],
        ctx_v: Sequence[Tensor],
        query_ids: Tensor,
        query_positions: Optional[Tensor] = None,
    ) -> dict:
        """ProphetKV Stage I: run only the query tokens through all layers
        against the cached context KV.

        Returns dict: ``alpha`` ``[L, C]``, ``logits`` ``[Q, vocab]``,
        ``k_q`` / ``v_q`` per layer ``[Hkv, Q, d]`` (the query KV under the
        cached context).
        """
        c = self._validate_context(ctx_k, ctx_v)
        device = ctx_k[0].device
        self._validate_query(query_ids, query_positions, device)
        q_len = query_ids.numel()
        if query_positions is None:
            query_positions = torch.arange(c, c + q_len, device=device)
        h = self.embed(query_ids)
        cos, sin = self.rope_tables(query_positions)
        # Same absolute-position rule as Stage II: a query row at position p
        # attends a context column t (position t) when t <= p and a query
        # column at position p' when p' <= p.  For the default positions
        # C..C+Q-1 this is "every context column + the query lower triangle";
        # for custom positions (duplicates, overlap with the context, a
        # decreasing order) it keeps prophetkv(p=0) == naive.
        col_pos = torch.cat([torch.arange(c, device=device), query_positions])
        # One mask per distinct window value (None = full causal; a hybrid
        # model has at most two, the sliding window and full attention).  The
        # query columns are at their own absolute positions, so the same
        # causal + window rule covers the query-to-query block.
        allow_by_window = {
            w: self._window_allow(query_positions, col_pos, w)
            for w in set(self.layer_windows)
        }
        # Stage I issues many small aten ops per layer (bench/stage1_opcount.py
        # counts them; the LSE-split probe's extra small ops cost time at
        # 0.5B) and its time may be partly op-count / launch bound, so the
        # per-call work that does not change from layer to layer is done
        # once here: the disallowed-key mask for ``masked_fill_`` and the
        # ``[1, Q, d]`` RoPE broadcasts.
        neg_by_window = {w: ~allow.unsqueeze(0) for w, allow in allow_by_window.items()}
        cos1, sin1 = cos[None], sin[None]
        alphas, k_q, v_q = [], [], []
        for l, layer in enumerate(self.layers):
            x = layer.input_layernorm(h)
            q, k, v = self._qkv(layer, x)
            q = self._apply_layer_rope(l, q, cos1, sin1)
            k = self._apply_layer_rope(l, k, cos1, sin1)
            k_q.append(k)
            v_q.append(v)
            k_full = torch.cat([ctx_k[l], k], dim=1)  # [Hkv, C+Q, d]
            v_full = torch.cat([ctx_v[l], v], dim=1)
            w = self.layer_windows[l]
            out, alpha = self._stage1_attention(
                q, k_full, v_full, allow_by_window[w], c, neg_mask=neg_by_window[w]
            )
            alphas.append(alpha)  # [C]
            h = self._block_update(layer, h, self._o_proj(layer, out, x))
        h = self.model.model.norm(h)
        logits = self.model.lm_head(h)
        return {
            "alpha": torch.stack(alphas, dim=0),
            "logits": logits,
            "k_q": k_q,
            "v_q": v_q,
        }

    def _stage1_attention(self, q: Tensor, k_full: Tensor, v_full: Tensor,
                          allow: Tensor, c: int,
                          neg_mask: Optional[Tensor] = None) -> tuple[Tensor, Tensor]:
        """One Stage I layer's attention output and alpha (``[C]``).

        ``stage1_attention="dense"`` (default): ``_attend(..., need_probs=True)``
        -- float32 scores over the ``[H, Q, C+Q]`` grid -- and the context
        columns of those probabilities for alpha.  ``"bf16"``: the dense
        probability path with the score matmul, mask, softmax and
        ``probs @ V`` in the model dtype (bf16 on the bf16 GPU models), and
        alpha from the context columns of the probabilities cast to float32
        (float64 for a float64 model).  The two paths differ only in the
        attention + alpha step; see ``bench/stage1_alt_attention.py`` for the
        measured speed and numerics.  ``neg_mask`` (optional) is the
        precomputed ``~allow.unsqueeze(0)`` passed by ``query_pass``.
        """
        if self.stage1_attention == "dense":
            out, probs = self._attend(q, k_full, v_full, allow, need_probs=True,
                                      neg_mask=neg_mask)
            # [H, Q, C] context columns of the full causal softmax
            if self.softmax_domain == "context":
                w_ctx = context_attention(probs, c)
                if self.has_sliding:
                    # a query row that sees no context column (sliding layer,
                    # row more than window - 1 positions past the context) has
                    # zero context mass: 0/0 there is 0, not NaN (its alpha
                    # contribution is 0; alpha still divides by all Q rows)
                    w_ctx = torch.nan_to_num(w_ctx, nan=0.0)
            else:
                w_ctx = probs[:, :, :c]
            return out, alpha_from_attention(w_ctx)
        kr = self._repeat_kv(k_full)
        vr = self._repeat_kv(v_full)
        score = torch.bmm(q, kr.transpose(-1, -2)) * self.scaling
        mask = neg_mask if neg_mask is not None else ~allow.unsqueeze(0)
        score.masked_fill_(mask, float("-inf"))
        probs = torch.softmax(score, dim=-1)
        out = torch.bmm(probs, vr)
        out = out.transpose(0, 1).contiguous().view(
            q.shape[1], self.num_heads * self.head_dim)
        acc = torch.float64 if q.dtype == torch.float64 else torch.float32
        pf = probs.to(acc)
        if self.softmax_domain == "context":
            w_ctx = context_attention(pf, c)
            if self.has_sliding:
                w_ctx = torch.nan_to_num(w_ctx, nan=0.0)
        else:
            w_ctx = pf[:, :, :c]
        return out, alpha_from_attention(w_ctx)

    # --------------------------------------------------- partial row forward
    @torch.no_grad()
    def _partial_forward(
        self,
        ctx_k: Sequence[Tensor],
        ctx_v: Sequence[Tensor],
        ctx_ids: Tensor,
        T: Tensor,
        query_ids: Tensor,
        query_positions: Optional[Tensor],
        start_layer: int,
        h_rows: Optional[Tensor] = None,
    ) -> tuple[Tensor, list[Tensor], list[Tensor]]:
        """ProphetKV Stage II core: one pruned forward pass over the rows
        ``T`` (context indices) + every query token, from ``start_layer`` to
        the last layer.

        At each layer the rows' fresh K/V are scattered into the cached
        context KV at ``T``; the query rows' fresh K/V are appended; rows
        attend causally (by absolute position) over ``[context | query]``.

        Returns ``(logits [1, vocab], k_final, v_final)``.  Only the last row
        (the last query token) is projected to the vocabulary, because both
        callers use only that row.  ``k_final[l]`` for ``l >= start_layer``
        is the ``[Hkv, C+Q, d]`` state and for ``l < start_layer`` the
        unchanged cache ``ctx_k[l]``.
        """
        c = self._validate_context(ctx_k, ctx_v)
        device = ctx_k[0].device
        self._check_ctx_ids(ctx_ids, c, device)
        self._validate_query(query_ids, query_positions, device)
        q_len = query_ids.numel()
        T = T.to(device=device, dtype=torch.long)
        n_t = int(T.numel())
        if query_positions is None:
            query_positions = torch.arange(c, c + q_len, device=device)
        if h_rows is None:
            rows_ids = torch.cat([ctx_ids[T], query_ids])
            h = self.embed(rows_ids)
        else:
            h = h_rows
        row_pos = torch.cat([T, query_positions])  # context positions == indices
        # absolute position of every key column: context 0..C-1, query at query_positions
        col_pos = torch.cat([torch.arange(c, device=device), query_positions])
        # Per-layer mask: full causal, or causal + the layer's sliding window
        # (one tensor per distinct window value).  The SDPA is_causal fast
        # path is only valid for a full-attention layer with the rows equal to
        # all columns in order; a sliding layer always takes its window mask.
        allow_by_window = {
            w: self._window_allow(row_pos, col_pos, w)
            for w in set(self.layer_windows)
        }
        default_q_pos = torch.arange(c, c + q_len, device=device)
        is_all_causal = n_t == c and bool(torch.equal(T, col_pos[:c])) and bool(
            torch.equal(query_positions, default_q_pos)
        )
        cos, sin = self.rope_tables(row_pos)
        k_final: list[Tensor] = [None] * self.num_layers  # type: ignore[list-item]
        v_final: list[Tensor] = [None] * self.num_layers  # type: ignore[list-item]
        for l in range(self.num_layers):
            if l < start_layer:
                k_final[l] = ctx_k[l]
                v_final[l] = ctx_v[l]
                continue
            layer = self.layers[l]
            x = layer.input_layernorm(h)
            q, k, v = self._qkv(layer, x)
            q = self._apply_layer_rope(l, q, cos[None], sin[None])
            k = self._apply_layer_rope(l, k, cos[None], sin[None])
            full_k = ctx_k[l].clone()
            full_v = ctx_v[l].clone()
            if n_t:
                full_k[:, T, :] = k[:, :n_t, :]
                full_v[:, T, :] = v[:, :n_t, :]
            full_k = torch.cat([full_k, k[:, n_t:, :]], dim=1)
            full_v = torch.cat([full_v, v[:, n_t:, :]], dim=1)
            w = self.layer_windows[l]
            out, _ = self._attend(q, full_k, full_v, allow_by_window[w],
                                  is_causal=is_all_causal and w is None)
            h = self._block_update(layer, h, self._o_proj(layer, out, x))
            k_final[l] = full_k
            v_final[l] = full_v
        # Only the last row's next-token logits are used by both callers
        # (``logits[-1]``).  Projecting all R rows to the vocab is ~5 ms of
        # the ~55 ms Stage II at 0.5B; the norm and the projection are
        # row-wise, so the last row is identical either way.
        h_last = self.model.model.norm(h[-1:])
        logits = self.model.lm_head(h_last)
        return logits, k_final, v_final

    # ------------------------------------------------------------- procedures
    @torch.no_grad()
    def full(self, ctx_ids: Tensor, query_ids: Tensor) -> dict:
        """Ordinary prefill of the whole prompt (HF forward, reference).

        On an sdpa model whose config carries a ``layer_types`` list of
        full-attention layers only (Qwen2 / Qwen3), an all-None
        ``attention_mask`` mapping is passed so transformers takes SDPA's
        causal fast path (``is_causal=True``, GQA kernel) instead of building
        a 4-D mask that falls back to the math kernel and materialises an
        N x N matrix.  A config without the list (Llama, or Mistral with
        sliding_window=None) takes the plain forward: its forward rejects a
        mapping.  A hybrid sliding-window model (``has_sliding``) also takes
        the plain forward -- transformers builds the per-layer masks itself,
        and the mapping would need an entry per layer type (the all-None
        mapping raises ``KeyError: 'sliding_attention'``).  Its per-layer KV
        comes from ``_causal_forward``: the model's own sliding-layer cache
        keeps only the last ``window - 1`` tokens, and ``full`` returns the
        full-length state for every layer (equal to that cache's tail).
        """
        device = self._model_device()
        self._validate_ids(ctx_ids, "ctx_ids", device)
        self._validate_ids(query_ids, "query_ids", device)
        ids = torch.cat([ctx_ids, query_ids])
        kwargs = {}
        if getattr(self.config, "_attn_implementation", None) == "sdpa":
            # An all-None attention_mask mapping makes transformers skip
            # building the 4-D causal mask; sdpa then takes is_causal=True.
            # (Under eager attention a None mask would drop the causal mask
            # entirely, so only use it for sdpa.)
            layer_types = getattr(self.config, "layer_types", None)
            if layer_types is not None and not self.has_sliding:
                kwargs["attention_mask"] = {"full_attention": None}
        out = self.model(
            input_ids=ids.unsqueeze(0),
            use_cache=True,
            logits_to_keep=1,
            **kwargs,
        )
        logits = out.logits[0, -1]
        if self.has_sliding:
            ks, vs, _ = self._causal_forward(ids)
            return {"logits": logits, "k": ks, "v": vs, "selected": None}
        legacy = out.past_key_values.to_legacy_cache()
        k = [kk[0] for kk, _ in legacy]
        v = [vv[0] for _, vv in legacy]
        return {"logits": logits, "k": k, "v": v, "selected": None}

    @torch.no_grad()
    def naive(
        self,
        ctx_k: Sequence[Tensor],
        ctx_v: Sequence[Tensor],
        query_ids: Tensor,
        query_positions: Optional[Tensor] = None,
    ) -> dict:
        """Reuse the cached KV for all context tokens; compute only the query."""
        qp = self.query_pass(ctx_k, ctx_v, query_ids, query_positions)
        k = [torch.cat([ctx_k[l], qp["k_q"][l]], dim=1) for l in range(self.num_layers)]
        v = [torch.cat([ctx_v[l], qp["v_q"][l]], dim=1) for l in range(self.num_layers)]
        return {
            "logits": qp["logits"][-1],
            "k": k,
            "v": v,
            "selected": None,
            "alpha": qp["alpha"],
        }

    @torch.no_grad()
    def prophetkv(
        self,
        ctx_k: Sequence[Tensor],
        ctx_v: Sequence[Tensor],
        ctx_ids: Tensor,
        query_ids: Tensor,
        p: float = 0.2,
        query_positions: Optional[Tensor] = None,
    ) -> dict:
        """ProphetKV: Stage I query pass -> alpha -> Eq. 7 fusion -> top-p ->
        Stage II pruned recomputation of the one global set T_p."""
        if not (0.0 <= p <= 1.0):
            raise ValueError(f"p must be in [0, 1], got {p}")
        qp = self.query_pass(ctx_k, ctx_v, query_ids, query_positions)
        fused = fuse_layer_scores(qp["alpha"])  # [C]
        T = select_top_p(fused, p)
        logits, kf, vf = self._partial_forward(
            ctx_k, ctx_v, ctx_ids, T, query_ids, query_positions, start_layer=0
        )
        return {
            "logits": logits[-1],
            "k": kf,
            "v": vf,
            "selected": T,
            "alpha": qp["alpha"],
            "fused": fused,
        }

    @torch.no_grad()
    def cacheblend(
        self,
        ctx_k: Sequence[Tensor],
        ctx_v: Sequence[Tensor],
        ctx_ids: Tensor,
        query_ids: Tensor,
        check_layer: int = 1,
        recomp_ratio: float = 0.2,
    ) -> dict:
        """CacheBlend baseline: full prefill through ``check_layer``, HKVD
        selection (``§4.1``: squared L2 deviation of V, reference
        implementation), then partial recomputation of ``T ∪ query`` above.

        Mirrors ``YaoJiayi/CacheBlend``: the check layer's attention for the
        selected rows uses the fresh full K/V; layers above the check layer
        scatter the selected rows into the cached KV.  One divergence: the
        causal mask here is exact (the reference used a bottom-right block
        mask, an approximation).
        """
        if (not isinstance(check_layer, int) or isinstance(check_layer, bool)
                or not (0 <= check_layer < self.num_layers)):
            raise ValueError(
                f"check_layer must be an integer in [0, {self.num_layers - 1}], got {check_layer!r}"
            )
        if not (0.0 <= recomp_ratio <= 1.0):
            raise ValueError(f"recomp_ratio must be in [0, 1], got {recomp_ratio}")
        c = self._validate_context(ctx_k, ctx_v)
        device = ctx_k[0].device
        self._validate_query(query_ids, None, device)
        self._check_ctx_ids(ctx_ids, c, device)
        q_len = query_ids.numel()
        n = c + q_len
        all_ids = torch.cat([ctx_ids, query_ids])
        all_pos = torch.arange(n, device=device)
        h = self.embed(all_ids)
        cos, sin = self.rope_tables(all_pos)
        fresh_k: list[Tensor] = [None] * self.num_layers  # type: ignore[list-item]
        fresh_v: list[Tensor] = [None] * self.num_layers  # type: ignore[list-item]
        for l in range(check_layer):
            layer = self.layers[l]
            w = self.layer_windows[l]
            x = layer.input_layernorm(h)
            q, k, v = self._qkv(layer, x)
            q = self._apply_layer_rope(l, q, cos[None], sin[None])
            k = self._apply_layer_rope(l, k, cos[None], sin[None])
            fresh_k[l] = k
            fresh_v[l] = v
            allow_l = self._window_allow(all_pos, all_pos, w)
            out, _ = self._attend(q, k, v, allow_l, is_causal=(w is None))
            h = self._block_update(layer, h, self._o_proj(layer, out, x))
        cl = check_layer
        layer = self.layers[cl]
        x = layer.input_layernorm(h)
        q, k, v = self._qkv(layer, x)
        q = self._apply_layer_rope(cl, q, cos[None], sin[None])
        k = self._apply_layer_rope(cl, k, cos[None], sin[None])
        fresh_k[cl] = k
        fresh_v[cl] = v
        # HKVD scores over the context tokens only (cached V at this layer).
        scores = hkvd_scores(v[:, :c, :], ctx_v[cl])
        T = select_top_k(scores, top_p_count(c, recomp_ratio))
        q_idx = torch.arange(c, n, device=device)
        rows = torch.cat([T, q_idx])
        row_pos = all_pos[rows]
        allow_rows = self._window_allow(row_pos, all_pos, self.layer_windows[cl])
        out, _ = self._attend(q[:, rows, :], k, v, allow_rows)
        h_rows = self._block_update(layer, h[rows], self._o_proj(layer, out, x[rows]))
        logits, kf, vf = self._partial_forward(
            ctx_k, ctx_v, ctx_ids, T, query_ids, None, start_layer=cl + 1, h_rows=h_rows
        )
        for l in range(cl + 1):
            kf[l] = fresh_k[l]
            vf[l] = fresh_v[l]
        return {
            "logits": logits[-1],
            "k": kf,
            "v": vf,
            "selected": T,
            "hkvd": scores,
        }

    # -------------------------------------------------------------- decoding
    def cache_from_kv(self, k_list: Sequence[Tensor], v_list: Sequence[Tensor]):
        """Build a HuggingFace ``DynamicCache`` from per-layer ``[Hkv, S, d]``."""
        from transformers.cache_utils import DynamicCache

        if len(k_list) != len(v_list):
            raise ValueError(
                f"got {len(k_list)} K layers and {len(v_list)} V layers"
            )
        # An empty cache is allowed: greedy_generate's scripted-model test
        # passes no KV at all, and transformers then takes the ordinary path.
        if k_list and len(k_list) != self.num_layers:
            raise ValueError(
                f"expected {self.num_layers} KV layers, got {len(k_list)}"
            )
        legacy = tuple(
            (k.unsqueeze(0), v.unsqueeze(0)) for k, v in zip(k_list, v_list)
        )
        return DynamicCache.from_legacy_cache(legacy)

    @torch.no_grad()
    def greedy_generate(
        self,
        first_logits: Tensor,
        k_list: Sequence[Tensor],
        v_list: Sequence[Tensor],
        max_new_tokens: int = 16,
        eos_token_ids: Optional[set[int]] = None,
    ) -> list[int]:
        """Greedy decode after a full ``[context | query]`` KV state."""
        cache = self.cache_from_kv(k_list, v_list)
        out: list[int] = []
        tok = first_logits.argmax(dim=-1).view(1)
        eos = eos_token_ids or set()
        for i in range(max_new_tokens):
            tid = int(tok.item())
            out.append(tid)
            if tid in eos or i == max_new_tokens - 1:
                break
            o = self.model(input_ids=tok.view(1, 1), past_key_values=cache, use_cache=True)
            tok = o.logits[0, -1].argmax(dim=-1)
        return out
