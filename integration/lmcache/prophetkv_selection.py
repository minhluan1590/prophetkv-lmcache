"""ProphetKV token selection for LMCache's in-process blend engine.

This module is the drop-in replacement for the HKVD block of the legacy
LMCache in-process blender (``LMCBlender.process_qkv``, LMCache v0.5.0
``lmcache/v1/compute/blend/blender.py:89-114`` and ``LMCache_inprocess``
``lmcache/inprocess/v1/compute/blend/blender.py:92-117``)::

    diff_k = torch.sum((k.float() - old_k.float()) ** 2, dim=[1])
    topk_num = int(total_len * recomp_ratios[0])
    top_indices = torch.topk(diff_k, k=topk_num).indices

ProphetKV (arXiv:2602.02579) instead accumulates, over *all* layers of the
query-only pass, each context token's attention weight from the query tokens
against the cached keys, fuses the layer scores with a uniform mean (Eq. 7)
and takes one global top-p set ``T_p`` (Algorithm 1).

Usage inside the layerwise blend loop (one ``update`` per layer)::

    sel = ProphetKVSelector(recomp_ratio=0.2, num_heads=14,
                            num_kv_heads=2, head_dim=64)
    for layer_id, layer in enumerate(model.layers):
        ...                                   # query-only pass, cached KV
        sel.update(q_query, old_k)            # post-RoPE tensors of this layer
    top_indices = sel.finalize()              # sorted indices, |T| = floor(p*C)

``q_query`` is the query tokens' query projection for this layer (post-RoPE,
before the head split or already split) and ``old_k`` are the cached context
keys this layer attends to (post-RoPE, the same tensor the blender would
pass to attention).  The softmax runs over the context keys only, exactly as
written in Algorithm 1.

Hybrid sliding-window models (Muse-Glimmer-1.5-30B: 39 sliding-window layers
+ 13 global layers): pass the layer's ``window`` (``config.sliding_window``
for a sliding layer, ``None`` for a full-attention layer; the caller's own
per-layer window, as ``BlendEngine.layer_windows``) and, when the query rows
are not at the default positions ``C..C+Q-1``, ``query_positions``.  A query
row at position ``p`` attends context column ``t`` iff ``t <= p`` and, with
a window, ``t > p - window`` (the same rule as the reference engine).  The
softmax of each row runs over its allowed context columns; a row with none
contributes 0 to the layer mean (no NaN).  A NoPE layer (``layer_rope_theta``
0) needs nothing here: the caller passes that layer's q and k un-rotated, as
the layer itself uses them.
"""

from __future__ import annotations

import math
from typing import Optional

import torch

__all__ = ["ProphetKVSelector"]


class ProphetKVSelector:
    """Accumulate ``alpha_l(t)`` per layer and return the fused top-p set.

    Parameters
    ----------
    recomp_ratio : float
        ``p`` of Algorithm 1 (fraction of context tokens recomputed).
    num_heads : int
        Number of query heads.
    num_kv_heads : int
        Number of KV heads (GQA; equal to ``num_heads`` for MHA).
    head_dim : int
        Per-head dimension.
    scaling : float, optional
        Attention score scale.  Defaults to ``head_dim ** -0.5``, which is
        what the Qwen2 / Qwen3 / Llama attention modules use; pass the
        model's ``attn.scaling`` when it differs.
    """

    def __init__(self, recomp_ratio: float, num_heads: int, num_kv_heads: int, head_dim: int,
                 scaling: Optional[float] = None):
        if num_heads % num_kv_heads != 0:
            raise ValueError("num_heads must be a multiple of num_kv_heads")
        self.recomp_ratio = float(recomp_ratio)
        self.num_heads = int(num_heads)
        self.num_kv_heads = int(num_kv_heads)
        self.head_dim = int(head_dim)
        self.n_rep = self.num_heads // self.num_kv_heads
        self.scale = self.head_dim ** -0.5 if scaling is None else float(scaling)
        self._alpha_sum: Optional[torch.Tensor] = None
        self._layers = 0
        self._context_len: Optional[int] = None

    # ------------------------------------------------------------------ Stage I
    def update(
        self,
        q_query: torch.Tensor,
        k_context: torch.Tensor,
        window: Optional[int] = None,
        query_positions: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Add one layer's ``alpha_l(t)`` and return it.

        ``q_query``  : ``[Q, num_heads * head_dim]`` or ``[Q, num_heads, head_dim]``
        ``k_context``: ``[C, num_kv_heads * head_dim]`` or ``[C, num_kv_heads, head_dim]``

        Both are post-RoPE (the same tensors the layer's attention uses).
        ``window`` (optional): the layer's sliding window (a positive int) or
        ``None`` for a full-attention layer; context columns are at positions
        ``0..C-1``.  ``query_positions`` (optional): absolute positions of the
        Q query rows, default ``C..C+Q-1``.  Returns ``alpha_l`` as a float32
        ``[C]`` tensor.  An empty query raises ValueError (it would make the
        softmax mean NaN); an empty context is allowed and gives an empty
        alpha.  A query row with no allowed context column contributes 0.
        """
        h = self.num_heads
        d = self.head_dim
        if q_query.dim() not in (2, 3):
            raise ValueError(f"q_query must be 2-D or 3-D, got shape {tuple(q_query.shape)}")
        if k_context.dim() not in (2, 3):
            raise ValueError(f"k_context must be 2-D or 3-D, got shape {tuple(k_context.shape)}")
        if q_query.shape[0] == 0:
            raise ValueError("q_query must contain at least one query token")
        if q_query.dim() == 2 and q_query.shape[1] != h * d:
            raise ValueError("q_query last dim must be num_heads * head_dim")
        if q_query.dim() == 3 and tuple(q_query.shape[1:]) != (h, d):
            raise ValueError("q_query must be [Q, num_heads, head_dim]")
        if k_context.dim() == 2 and k_context.shape[1] != self.num_kv_heads * d:
            raise ValueError("k_context last dim must be num_kv_heads * head_dim")
        if k_context.dim() == 3 and tuple(k_context.shape[1:]) != (self.num_kv_heads, d):
            raise ValueError("k_context must be [C, num_kv_heads, head_dim]")
        if window is not None and (isinstance(window, bool) or not isinstance(window, int)
                                   or window <= 0):
            raise ValueError(f"window must be a positive integer or None, got {window!r}")
        q_len = q_query.shape[0]
        c = k_context.shape[0]
        if query_positions is not None:
            pos = torch.as_tensor(query_positions)
            if pos.ndim != 1 or pos.numel() != q_len:
                raise ValueError(
                    f"query_positions must be a 1-D tensor of {q_len} positions, got "
                    f"shape {tuple(pos.shape)}"
                )
            if pos.is_floating_point() or pos.is_complex() or pos.dtype == torch.bool:
                raise ValueError(f"query_positions must be an integer tensor, got {pos.dtype}")
            if bool((pos < 0).any()):
                raise ValueError("query_positions must be non-negative")
        q = q_query.reshape(q_len, h, d).float()
        k = k_context.reshape(c, self.num_kv_heads, d).float()
        if self.n_rep > 1:
            k = k.repeat_interleave(self.n_rep, dim=1)  # [C, H, d], GQA expansion
        # [H, Q, C] scores; softmax over the C context keys (Algorithm 1)
        scores = torch.einsum("qhd,chd->hqc", q, k) * self.scale
        if window is None and query_positions is None:
            # full attention at the default positions: every row sees every
            # context column (t <= p holds for all of them)
            probs = torch.softmax(scores, dim=-1, dtype=torch.float32)
        else:
            if query_positions is None:
                pos = torch.arange(c, c + q_len, device=q.device)
            else:
                pos = pos.to(device=q.device)
            col = torch.arange(c, device=q.device)
            allow = col.unsqueeze(0) <= pos.unsqueeze(1)          # [Q, C]: t <= p
            if window is not None:
                allow = allow & (col.unsqueeze(0) > pos.unsqueeze(1) - window)
            scores = scores.masked_fill(~allow.unsqueeze(0), float("-inf"))
            probs = torch.softmax(scores, dim=-1, dtype=torch.float32)
            # a query row with no allowed context column has zero context
            # mass: 0/0 is 0, not NaN (it contributes 0 to the layer mean)
            probs = torch.nan_to_num(probs, nan=0.0)
        alpha = probs.mean(dim=(0, 1))  # mean over heads and query tokens -> [C]
        if self._alpha_sum is None:
            self._alpha_sum = alpha.clone()
            self._context_len = c
        else:
            if c != self._context_len:
                raise ValueError("context length changed between layers")
            self._alpha_sum += alpha
        self._layers += 1
        return alpha

    def reset(self) -> None:
        """Forget everything accumulated so far (start a new request with the
        same selector object).  A fresh ``ProphetKVSelector`` is equivalent."""
        self._alpha_sum = None
        self._layers = 0
        self._context_len = None

    # ----------------------------------------------------------------- Stage II
    def fused(self) -> torch.Tensor:
        """``alpha_bar(t) = (1/L) sum_l alpha_l(t)`` (Eq. 7), float32 ``[C]``."""
        if self._alpha_sum is None or self._layers == 0:
            raise RuntimeError("update() was never called")
        return self._alpha_sum / self._layers

    def finalize(self) -> torch.Tensor:
        """``T_p = Top-p_{t <= C} alpha_bar(t)``: sorted context indices.

        Self-contained (no import of the ``prophetkv`` package) so this file
        can be copied into an LMCache checkout on its own.  Same convention as
        ``prophetkv.scoring.select_top_p``: ``floor(p*C)`` clamped to
        ``[1, C]`` for ``p > 0``; ties to the lower index.
        """
        scores = self.fused()
        c = scores.shape[-1]
        p = self.recomp_ratio
        if c == 0 or p <= 0:
            k = 0
        elif p >= 1:
            k = c
        else:
            k = max(1, min(c, math.floor(p * c + 1e-9)))
        if k == 0:
            return torch.empty(0, dtype=torch.long, device=scores.device)
        if k == c:
            return torch.arange(c, device=scores.device)
        order = torch.argsort(scores, descending=True, stable=True)[:k]
        return torch.sort(order).values
