"""Token scoring, layer fusion and top-p selection for ProphetKV; HKVD baseline.

Pure PyTorch, no model dependency.

References
----------
* ProphetKV — "ProphetKV: User-Query-Driven Selective Recomputation for
  Efficient KV Cache Reuse in RAG", arXiv:2602.02579 (Eq. 7, Algorithm 1 in
  Appendix A, head aggregation in Appendix F).
* CacheBlend — arXiv:2405.16444; reference implementation
  YaoJiayi/CacheBlend, ``vllm/attention/backends/xformers.py``.

Every convention the papers leave open is recorded in ``docs/DECISIONS.md``.
"""

from __future__ import annotations

import math
from typing import Sequence

import torch
from torch import Tensor

__all__ = [
    "context_attention",
    "alpha_from_attention",
    "fuse_layer_scores",
    "top_p_count",
    "select_top_k",
    "select_top_p",
    "hkvd_scores",
]


def context_attention(attn_weights: Tensor, ctx_len: int) -> Tensor:
    """Restrict query->context attention to the context columns and renormalise.

    ``attn_weights`` are post-softmax weights of shape
    ``[..., heads, q_len, k_len]`` where the first ``ctx_len`` key columns are
    the context tokens.  Softmax over the context keys alone equals the full
    softmax restricted to those columns and renormalised (Algorithm 1 writes
    ``Softmax(Q_s K'^T / sqrt(d_k))`` over the context keys only).
    """
    w = attn_weights[..., :ctx_len]
    return w / w.sum(dim=-1, keepdim=True)


def alpha_from_attention(attn_ctx: Tensor) -> Tensor:
    """alpha_l(t): mean over heads and query tokens of the context attention.

    ``attn_ctx`` has shape ``[..., heads, q_len, ctx_len]`` with the head and
    query-token dims in the last three positions (e.g. ``[L, H, Q, C]`` ->
    ``[L, C]``).

    Sec. 4.2 defines a mean over query tokens; Algorithm 1 writes the column
    sum.  The two differ by the constant factor ``|Q_s|``, so the ranking (and
    hence T_p) is identical.
    """
    return attn_ctx.mean(dim=(-3, -2))


def fuse_layer_scores(layer_scores: Tensor | Sequence[Tensor]) -> Tensor:
    """Eq. 7: uniform mean over layers, ``alpha_bar(t) = (1/L) sum_l alpha_l(t)``.

    ``layer_scores`` is ``[L, C]`` (or a sequence of ``[C]`` tensors).
    Algorithm 1 prints the sum without the ``1/L``; the ranking is identical.
    """
    if not torch.is_tensor(layer_scores):
        layer_scores = torch.stack(list(layer_scores), dim=0)
    return layer_scores.mean(dim=0)


def top_p_count(num_tokens: int, p: float) -> int:
    """``|T_p|`` for a recomputation ratio ``p``.

    The paper does not state a rounding rule.  Decision: ``floor(p * C)``,
    clamped to ``[1, C]`` for ``p > 0``; ``0`` for ``p <= 0``; ``C`` for
    ``p >= 1``.
    """
    if num_tokens <= 0 or p <= 0:
        return 0
    if p >= 1:
        return num_tokens
    # floor(p * C) with a small epsilon: 0.29 * 100 is 28.999999999999996 in
    # binary floating point but must floor to 29.
    return max(1, min(num_tokens, math.floor(p * num_tokens + 1e-9)))


def select_top_k(scores: Tensor, k: int) -> Tensor:
    """Indices of the ``k`` largest scores, sorted ascending.

    Ties are broken towards the lower index (stable argsort), so the result
    is deterministic.
    """
    c = scores.shape[-1]
    k = max(0, min(int(k), c))
    if k == 0:
        return torch.empty(0, dtype=torch.long, device=scores.device)
    if k == c:
        return torch.arange(c, device=scores.device)
    order = torch.argsort(scores, descending=True, stable=True)[:k]
    return torch.sort(order).values


def select_top_p(scores: Tensor, p: float) -> Tensor:
    """Algorithm 1: ``T_p <- Top-p_{t <= C} alpha_bar(t)`` (sorted indices)."""
    return select_top_k(scores, top_p_count(scores.shape[-1], p))


def hkvd_scores(v_new: Tensor, v_cached: Tensor) -> Tensor:
    """CacheBlend HKVD per token: squared L2 deviation of the value vectors.

    ``v_new`` and ``v_cached`` have shape ``[kv_heads, ctx_len, head_dim]``.
    CacheBlend's reference implementation scores V only:
    ``temp_diff = sum((value - value_old) ** 2, dim=[1, 2])``.
    (LMCache v0.5.0's in-process blender scored K instead, ``diff_k``; this
    repository follows the reference implementation and the paper's
    ``||Delta V||`` summary.)
    """
    diff = v_new.float() - v_cached.float()
    return (diff * diff).sum(dim=(0, 2))
