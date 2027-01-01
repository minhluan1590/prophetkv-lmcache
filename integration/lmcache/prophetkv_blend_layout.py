"""Layout facts of a hybrid model for LMCache's MP blend path (no torch).

A pure-Python description of how LMCache's multiprocess server (main
``04f6f00``) buckets a hybrid sliding-window model's attention layers into
object groups, and of the rules that bound a blend request.  It is the
connector-side arithmetic a ProphetKV MP connector needs; nothing here talks
to a server or imports LMCache / torch.

Sources (vendored snapshot ``ref/lmcache``):

* **Object groups** — ``lmcache/v1/common/kv_layer_groups.py``: an attention
  layer's sliding window ``sw_size_tokens`` becomes ``sw_size_chunks =
  ceil(sw_size_tokens / chunk_tokens)``; full attention is ``-1``.  Layers
  with the same bucket ``(extra_object_group_tag, recurrent_state,
  sw_size_chunks)`` share one object group, so two sliding windows that
  round to the same number of chunks are one group.  Object groups are
  ordered by their first kernel group index (regular groups before extras).
* **Prefix lock range** — ``lmcache/v1/multiprocess/modules/lookup.py:213-232``:
  for a hit of ``hit_chunks`` chunks the full-attention group locks chunks
  ``[0, hit_chunks)``; a windowed group locks only its trailing
  ``num_chunks_in_sw`` chunks, ``[max(0, hit_chunks - window), hit_chunks)``.
* **Blend prefetch** — ``lmcache/v1/multiprocess/modules/blend/lookup.py:222-232``:
  every blend prefetch row is forced to ``FULL_ATTENTION_WINDOW_CHUNKS =
  -1`` (whole matched chunks, no window trim).
* **Segmented prefix** — ``blend/lookup.py:569-579``: forced off when any
  prefix group is windowed.
* **Scatter bound** — ``blend/retrieve.py:993-998``: the scatter slots are
  bounded by the smallest group, ``min(blocks * block_size)`` over the
  request's block tables (under HMA the sliding group has fewer blocks); a
  match with ``cur_ed > n_slots`` is a RuntimeError.

Model conventions: context columns are ``0..C-1``; each layer's window is
``config.sliding_window`` for a ``sliding_attention`` layer (a row at
position p sees keys ``t > p - window``, the engine's mask) and full causal
for a ``full_attention`` layer (``layer_types`` as in ``BlendEngine``).
"""

from __future__ import annotations

from typing import Optional, Sequence

__all__ = [
    "FULL_ATTENTION_WINDOW_CHUNKS",
    "window_chunks",
    "attention_object_groups",
    "prefix_lock_windows",
    "blend_prefetch_windows",
    "segmented_prefix_allowed",
    "min_scatter_slots",
    "check_scatter_fits",
]

FULL_ATTENTION_WINDOW_CHUNKS = -1
_LAYER_TYPES = ("full_attention", "sliding_attention")


def _is_int(x) -> bool:
    return isinstance(x, int) and not isinstance(x, bool)


def window_chunks(sw_size_tokens: int, chunk_tokens: int) -> int:
    """``num_chunks_in_sw`` of a sliding window: ``ceil(sw_size_tokens /
    chunk_tokens)`` (at least 1); ``-1`` for full attention."""
    if not _is_int(chunk_tokens) or chunk_tokens <= 0:
        raise ValueError(f"chunk_tokens must be a positive integer, got {chunk_tokens!r}")
    if sw_size_tokens == FULL_ATTENTION_WINDOW_CHUNKS:
        return FULL_ATTENTION_WINDOW_CHUNKS
    if not _is_int(sw_size_tokens) or sw_size_tokens <= 0:
        raise ValueError(
            f"sw_size_tokens must be a positive integer or "
            f"{FULL_ATTENTION_WINDOW_CHUNKS}, got {sw_size_tokens!r}"
        )
    return max(1, (sw_size_tokens + chunk_tokens - 1) // chunk_tokens)


def attention_object_groups(
    layer_types: Sequence[str],
    sliding_window: Optional[int],
    chunk_tokens: int,
) -> list[dict]:
    """The attention object groups of a model, in LMCache's object-group order.

    ``layer_types`` (``full_attention`` / ``sliding_attention``) and
    ``sliding_window`` follow the engine's rules: a ``sliding_attention``
    layer needs a positive integer window.  Layers are bucketed by their
    chunk window (``-1`` for full attention) and ordered by their first
    layer index.  Each group is a dict: ``gid``, ``kind`` (``"attention"``),
    ``num_chunks_in_sw`` (``-1`` = full attention), ``sw_size_tokens`` (the
    sorted distinct token windows in the bucket; ``[-1]`` for full),
    ``layer_ids`` and ``n_layers``.
    """
    if (not isinstance(layer_types, (list, tuple)) or not layer_types
            or not all(isinstance(t, str) for t in layer_types)):
        raise ValueError(
            f"layer_types must be a non-empty list of strings, got {layer_types!r}"
        )
    buckets: dict[int, list[int]] = {}
    tokens: dict[int, set] = {}
    for i, t in enumerate(layer_types):
        if t == "full_attention":
            sw_tokens = FULL_ATTENTION_WINDOW_CHUNKS
        elif t == "sliding_attention":
            if not _is_int(sliding_window) or sliding_window <= 0:
                raise ValueError(
                    f"layer {i} is sliding_attention but sliding_window is "
                    f"{sliding_window!r}; a positive integer window is required"
                )
            sw_tokens = sliding_window
        else:
            raise ValueError(
                "attention_object_groups supports full_attention and sliding_attention "
                f"layers only; layer_types[{i}] is {t!r}"
            )
        sw_chunks = window_chunks(sw_tokens, chunk_tokens)
        buckets.setdefault(sw_chunks, []).append(i)
        tokens.setdefault(sw_chunks, set()).add(sw_tokens)
    ordered = sorted(buckets.items(), key=lambda kv: kv[1][0])
    return [
        {
            "gid": gid,
            "kind": "attention",
            "num_chunks_in_sw": sw_chunks,
            "sw_size_tokens": sorted(tokens[sw_chunks]),
            "layer_ids": layer_ids,
            "n_layers": len(layer_ids),
        }
        for gid, (sw_chunks, layer_ids) in enumerate(ordered)
    ]


def prefix_lock_windows(groups: Sequence[dict], hit_chunks: int) -> list[Optional[tuple[int, int]]]:
    """The chunk range ``[lo, hi)`` each group locks for a prefix hit of
    ``hit_chunks`` chunks (``lmcache/v1/multiprocess/modules/lookup.py:213-232``).

    Full attention locks the whole hit ``[0, hit_chunks)``; a windowed group
    locks its trailing ``num_chunks_in_sw`` chunks, ``[max(0, hit_chunks -
    window), hit_chunks)``.  A group with nothing to lock (no hit, or a
    windowed group when ``hit_chunks`` is 0) maps to ``None``.
    """
    if not _is_int(hit_chunks) or hit_chunks < 0:
        raise ValueError(f"hit_chunks must be a non-negative integer, got {hit_chunks!r}")
    out: list[Optional[tuple[int, int]]] = []
    for g in groups:
        window = g["num_chunks_in_sw"]
        if hit_chunks == 0:
            out.append(None)
            continue
        if window < 0:
            lo = 0
        else:
            lo = max(0, hit_chunks - window)
        out.append((lo, hit_chunks) if lo < hit_chunks else None)
    return out


def blend_prefetch_windows(groups: Sequence[dict]) -> list[int]:
    """The ``sliding_window_size`` of every blend prefetch row: forced to
    ``FULL_ATTENTION_WINDOW_CHUNKS = -1`` for every group, windowed or not
    (``blend/lookup.py:222-232``) -- the blend leg fetches whole matched
    chunks and does no window trim."""
    return [FULL_ATTENTION_WINDOW_CHUNKS for _ in groups]


def segmented_prefix_allowed(groups: Sequence[dict]) -> bool:
    """Whether LMCache's segmented-prefix leg may stay on: it is forced off
    when any prefix group is windowed (``blend/lookup.py:569-579``)."""
    return not any(g["num_chunks_in_sw"] != FULL_ATTENTION_WINDOW_CHUNKS for g in groups)


def min_scatter_slots(block_tables: Sequence[tuple[int, int]]) -> int:
    """The scatter slot bound of a retrieve: ``min(blocks * block_size)``
    over the request's block tables, one per group (``blend/retrieve.py:993-998``).

    Under HMA the sliding group has fewer blocks than the full group, so the
    smallest table bounds where a matched row may be scattered.
    """
    if not block_tables:
        raise ValueError("block_tables must contain at least one (blocks, block_size)")
    slots = []
    for blocks, block_size in block_tables:
        if not _is_int(blocks) or blocks < 0 or not _is_int(block_size) or block_size <= 0:
            raise ValueError(
                f"block_tables entries must be (blocks >= 0, block_size > 0), got "
                f"{(blocks, block_size)!r}"
            )
        slots.append(blocks * block_size)
    return min(slots)


def check_scatter_fits(
    matches: Sequence[tuple[int, int]],
    block_tables: Sequence[tuple[int, int]],
) -> int:
    """Raise if any match's ``cur_ed`` exceeds :func:`min_scatter_slots`.

    ``matches`` are ``(cur_st, cur_ed)`` token ranges (``CBMatchResult``);
    returns the slot bound when every match fits.
    """
    num_slots = min_scatter_slots(block_tables)
    for cur_st, cur_ed in matches:
        if cur_ed > num_slots:
            raise RuntimeError(
                f"CB scatter: match cur_st={cur_st} cur_ed={cur_ed} exceeds "
                f"{num_slots} slots"
            )
    return num_slots
