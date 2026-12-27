"""ProphetKV reference implementation (arXiv:2602.02579) — core package."""

from .hf_engine import BlendEngine
from .rope import apply_inverse_rope, apply_rope, reposition
from .scoring import (
    alpha_from_attention,
    context_attention,
    fuse_layer_scores,
    hkvd_scores,
    select_top_k,
    select_top_p,
    top_p_count,
)

__all__ = [
    "BlendEngine",
    "apply_rope",
    "apply_inverse_rope",
    "reposition",
    "alpha_from_attention",
    "context_attention",
    "fuse_layer_scores",
    "hkvd_scores",
    "select_top_k",
    "select_top_p",
    "top_p_count",
]
