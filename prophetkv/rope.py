"""Rotary position embedding helpers (Qwen2 / Llama half-split convention).

A cached chunk is pre-filled at its own local positions ``0..L-1``; to reuse
it at another position the key is un-rotated with the old positions and
rotated again with the new ones (ProphetKV footnote 1 and Appendix F;
CacheBlend Appendix A).  Values are not rotated.

The convention is the one used by HuggingFace Qwen2/Llama:
``rotate_half(x) = cat(-x[..., d/2:], x[..., :d/2])`` and
``rope(x, cos, sin) = x * cos + rotate_half(x) * sin``.
"""

from __future__ import annotations

import torch
from torch import Tensor

__all__ = [
    "rotate_half",
    "apply_rope",
    "apply_inverse_rope",
    "reposition",
    "sinusoidal_tables",
]


def rotate_half(x: Tensor) -> Tensor:
    x1 = x[..., : x.shape[-1] // 2]
    x2 = x[..., x.shape[-1] // 2 :]
    return torch.cat((-x2, x1), dim=-1)


def apply_rope(x: Tensor, cos: Tensor, sin: Tensor) -> Tensor:
    """``x * cos + rotate_half(x) * sin`` (cos/sin broadcast against x)."""
    return x * cos + rotate_half(x) * sin


def apply_inverse_rope(x: Tensor, cos: Tensor, sin: Tensor) -> Tensor:
    """The inverse rotation of ``apply_rope``.

    Models whose RoPE tables carry an ``attention_scaling`` factor (YaRN and
    other scaled variants) give ``cos^2 + sin^2 = s^2 != 1``; the raw
    ``x*cos - rotate_half(x)*sin`` would then return ``s^2 * x``.  Dividing
    by ``cos^2 + sin^2`` makes the rotation's inverse exact for any such
    scaling (for unscaled tables the denominator is 1).
    """
    denom = cos * cos + sin * sin
    return (x * cos - rotate_half(x) * sin) / denom


def reposition(
    x_rotated: Tensor,
    cos_old: Tensor,
    sin_old: Tensor,
    cos_new: Tensor,
    sin_new: Tensor,
) -> Tensor:
    """Re-rotate a key tensor from old positions to new positions."""
    return apply_rope(
        apply_inverse_rope(x_rotated, cos_old, sin_old), cos_new, sin_new
    )


def sinusoidal_tables(
    positions: Tensor,
    head_dim: int,
    theta: float = 10000.0,
    dtype: torch.dtype | None = None,
    device: torch.device | None = None,
) -> tuple[Tensor, Tensor]:
    """``(cos, sin)`` tables in the half-split layout.

    Standalone helper for tests and for models whose tables are not exposed.
    ``positions``: 1-D int tensor, result shape ``[len(positions), head_dim]``.
    """
    positions = torch.as_tensor(positions, dtype=torch.float32, device=device)
    inv_freq = 1.0 / (
        theta ** (torch.arange(0, head_dim, 2, dtype=torch.float32, device=device) / head_dim)
    )
    freqs = positions[:, None].float() * inv_freq[None, :]
    emb = torch.cat((freqs, freqs), dim=-1)
    cos, sin = emb.cos(), emb.sin()
    if dtype is not None:
        cos, sin = cos.to(dtype), sin.to(dtype)
    return cos, sin
