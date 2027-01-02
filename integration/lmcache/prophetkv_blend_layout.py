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
  sw_size_chunks)`` share one object group, so in general two sliding
  windows that round to the same number of chunks are one group (this API
  takes a single ``sliding_window``, so each bucket holds one token window).
  Object groups are ordered by their first kernel group index (regular
  groups before extras).
* **Prefix lock range** — ``lmcache/v1/multiprocess/modules/lookup.py:208-209,
  217-231``: the key covers chunks ``[start_chunk, end_chunk)`` with
  ``start_chunk = key.start // chunk_size`` and ``end_chunk = start_chunk +
  len(chunk_hashes)``.  For a hit boundary of ``hit_chunks`` chunks the
  full-attention group locks ``[0, hit_chunks)`` clamped to the key range,
  and a windowed group locks its trailing ``num_chunks_in_sw`` chunks,
  ``[max(0, hit_chunks - window), hit_chunks)`` clamped the same way
  (``lo = max(lo, start_chunk)``, ``hi = min(hit_chunks, end_chunk)``).  With
  ``hit_chunks < 0`` (the server's "no hit boundary" branch) the full groups
  lock the whole key range ``[start_chunk, end_chunk)`` and the windowed
  groups are skipped.
* **Blend prefetch** — ``lmcache/v1/multiprocess/modules/blend/lookup.py:222-232``:
  every blend prefetch row is forced to ``FULL_ATTENTION_WINDOW_CHUNKS =
  -1`` (whole matched chunks, no window trim).
* **Segmented prefix** — ``blend/lookup.py:569-579``: forced off when any
  prefix group is windowed.
* **Scatter bound** — ``blend/retrieve.py:996-999``: the scatter slots are
  bounded by the smallest table, ``min(blocks * block_size)`` over the
  request's block tables; a match with ``cur_ed > num_slots`` is a
  RuntimeError (1002-1009).  The tables are one per staged kernel group of
  the blend read set (``blend/retrieve.py:878-891``), which is not
  necessarily one per object group; under HMA the sliding group has fewer
  blocks.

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
    "engine_kv_cache_groups",
    "prefix_lock_windows",
    "blend_prefetch_windows",
    "segmented_prefix_allowed",
    "min_scatter_slots",
    "check_scatter_fits",
]

FULL_ATTENTION_WINDOW_CHUNKS = -1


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
    ``num_chunks_in_sw`` (``-1`` = full attention), ``sw_size_tokens``
    (``[sliding_window]``, or ``[-1]`` for a full-attention bucket; one token
    window per bucket because the window is a single scalar), ``layer_ids``
    and ``n_layers``.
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


def engine_kv_cache_groups(
    layer_types: Sequence[str],
    sliding_window: Optional[int],
    block_size: int = 16,
) -> list[dict]:
    """The engine's ``kv_cache_groups`` for a hybrid model under vLLM main's
    default grouping (``_get_kv_cache_groups_uniform_page_size``,
    kv_cache_planning.py:369-431; ``get_kv_cache_groups`` at 938 promotes
    every layer to full attention first with
    ``--disable-hybrid-kv-cache-manager``, one group, reach 0).

    The layers are bucketed by attention type in layer order
    (``_bucket_layers``: one bucket per kind present, so the bucket order is
    the order of each kind's first layer).  ``group_size`` is the smallest
    bucket size, or the largest when the largest is less than 1.5x the
    smallest (kv_cache_planning.py:392-396); every bucket is split into
    ``cdiv(len(bucket), group_size)`` groups, group ``i`` taking
    ``layers[i::num_groups]`` (413-426).

    Returns one dict per group, in ``kv_cache_groups`` order: ``gid`` (its
    index), ``kind`` (``"sliding"`` or ``"full"``),
    ``sliding_window_reach`` (``sliding_window - 1`` for a sliding group --
    ``SlidingWindowManager.sliding_window_reach`` with no extra retained
    tokens -- and 0 for a full group), ``block_size`` (the engine's block
    size, the same for every group: kv_cache_planning.py:329), ``layer_ids``
    (tuple, ascending) and ``num_layers``.

    Muse-Glimmer (39 sliding + 13 full) gives four groups: gid 0-2 sliding
    (13 layers each, reach 2,047) and gid 3 full (13 layers, reach 0).
    """
    if (not isinstance(layer_types, (list, tuple)) or not layer_types
            or not all(isinstance(t, str) for t in layer_types)):
        raise ValueError(
            f"layer_types must be a non-empty list of strings, got {layer_types!r}"
        )
    if not _is_int(block_size) or block_size <= 0:
        raise ValueError(f"block_size must be a positive integer, got {block_size!r}")
    buckets: dict[str, list[int]] = {}
    for i, t in enumerate(layer_types):
        if t == "full_attention":
            kind = "full"
        elif t == "sliding_attention":
            if not _is_int(sliding_window) or sliding_window <= 0:
                raise ValueError(
                    f"layer {i} is sliding_attention but sliding_window is "
                    f"{sliding_window!r}; a positive integer window is required"
                )
            kind = "sliding"
        else:
            raise ValueError(
                "engine_kv_cache_groups supports full_attention and "
                f"sliding_attention layers only; layer_types[{i}] is {t!r}"
            )
        buckets.setdefault(kind, []).append(i)
    sizes = [len(v) for v in buckets.values()]
    min_n, max_n = min(sizes), max(sizes)
    group_size = max_n if max_n < min_n * 1.5 else min_n
    out = []
    for kind, layers in buckets.items():
        num_groups = -(-len(layers) // group_size)   # cdiv
        for i in range(num_groups):
            ids = tuple(layers[i::num_groups])
            out.append({
                "gid": len(out),
                "kind": kind,
                "sliding_window_reach": sliding_window - 1 if kind == "sliding" else 0,
                "block_size": block_size,
                "layer_ids": ids,
                "num_layers": len(ids),
            })
    return out


def prefix_lock_windows(
    groups: Sequence[dict],
    hit_chunks: int,
    start_chunk: int = 0,
    end_chunk: Optional[int] = None,
) -> list[Optional[tuple[int, int]]]:
    """The chunk range ``[lo, hi)`` each group locks for a prefix hit of
    ``hit_chunks`` chunks (``lmcache/v1/multiprocess/modules/lookup.py:208-209,
    217-231``).

    The lookup key covers chunks ``[start_chunk, end_chunk)``
    (``start_chunk = key.start // chunk_size``; ``end_chunk`` defaults to
    ``hit_chunks``, the whole-prompt key that reaches the hit boundary).

    * ``hit_chunks >= 0``: full attention locks ``[0, hit_chunks)``; a
      windowed group locks its trailing ``num_chunks_in_sw`` chunks,
      ``[max(0, hit_chunks - window), hit_chunks)``.  Both are clamped to the
      key range (``lo = max(lo, start_chunk)``, ``hi = min(hit_chunks,
      end_chunk)``).
    * ``hit_chunks < 0`` (the server's "no hit boundary" branch): full groups
      lock the whole key range ``[start_chunk, end_chunk)`` and windowed
      groups are skipped; ``end_chunk`` must be given.

    A group with nothing to lock (``lo >= hi``, e.g. ``hit_chunks == 0`` or a
    windowed group on a negative boundary) maps to ``None``.
    """
    if not _is_int(hit_chunks):
        raise ValueError(f"hit_chunks must be an integer, got {hit_chunks!r}")
    if not _is_int(start_chunk) or start_chunk < 0:
        raise ValueError(
            f"start_chunk must be a non-negative integer, got {start_chunk!r}"
        )
    if end_chunk is None:
        if hit_chunks < 0:
            raise ValueError("end_chunk is required when hit_chunks < 0")
        end_chunk = hit_chunks
    if not _is_int(end_chunk) or end_chunk < start_chunk:
        raise ValueError(
            f"end_chunk must be an integer >= start_chunk ({start_chunk}), "
            f"got {end_chunk!r}"
        )
    out: list[Optional[tuple[int, int]]] = []
    for g in groups:
        window = g["num_chunks_in_sw"]
        if hit_chunks < 0:
            if window >= 0:
                out.append(None)
                continue
            lo, hi = start_chunk, end_chunk
        else:
            lo = 0 if window < 0 else max(0, hit_chunks - window)
            lo = max(lo, start_chunk)
            hi = min(hit_chunks, end_chunk)
        out.append((lo, hi) if lo < hi else None)
    return out


def blend_prefetch_windows(groups: Sequence[dict]) -> list[int]:
    """The ``sliding_window_size`` of every blend prefetch row: forced to
    ``FULL_ATTENTION_WINDOW_CHUNKS = -1`` for every group, windowed or not
    (``blend/lookup.py:222-232``) -- the blend leg fetches whole matched
    chunks and does no window trim."""
    return [FULL_ATTENTION_WINDOW_CHUNKS for _ in groups]


def segmented_prefix_allowed(prefix_groups: Sequence[dict]) -> bool:
    """Whether LMCache's segmented-prefix leg may stay on: it is forced off
    when any prefix group is windowed (``blend/lookup.py:569-579``).

    ``prefix_groups`` are the groups of the prefix read set only (the server
    checks ``prefix_gids``)."""
    return not any(
        g["num_chunks_in_sw"] != FULL_ATTENTION_WINDOW_CHUNKS for g in prefix_groups
    )


def min_scatter_slots(block_tables: Sequence[tuple[int, int]]) -> int:
    """The scatter slot bound of a retrieve: ``min(blocks * block_size)``
    over the request's block tables (``blend/retrieve.py:996-999``).

    ``block_tables`` has one ``(blocks, block_size)`` entry per staged kernel
    group of the blend read set (``blend/retrieve.py:878-891``), not
    necessarily one per object group.  Under HMA the sliding group has fewer
    blocks than the full group, so the smallest table bounds where a matched
    row may be scattered.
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
    returns the slot bound when every match fits.  Mirrors the
    ``blend/retrieve.py:1002-1009`` RuntimeError.
    """
    num_slots = min_scatter_slots(block_tables)
    for cur_st, cur_ed in matches:
        if cur_ed > num_slots:
            raise RuntimeError(
                f"CB scatter: match cur_st={cur_st} cur_ed={cur_ed} exceeds "
                f"{num_slots} slots"
            )
    return num_slots
