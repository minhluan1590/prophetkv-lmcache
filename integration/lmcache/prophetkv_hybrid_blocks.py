"""P3g: the Stage II row-subset batch under a hybrid KV cache -- one block
table and slot-mapping row per KV-cache group (pure Python: no torch, no
vLLM import).

vLLM main's vendored GPU runner keeps one block table per KV-cache group:
``BlockTables(block_sizes=[g.block_size for g in kv_cache_groups], ...,
sliding_window_reach=[g.sliding_window_reach for g in kv_cache_groups], ...)``
(model_runner.py:835-850), and ``build_attn_metadata`` hands each group its
own ``block_table`` and ``slot_mapping`` row (attn_utils.py:545-546:
``block_table = block_tables[i]``, ``slot_mapping = slot_mappings[i]``).
P3e (``prophetkv_runner_step.py``) wrote the Stage II row-subset batch with
one block table; this module is the same batch seen per group.

How many groups a hybrid model gets is the engine's ``kv_cache_groups``
list, not its attention types.  For the Muse-Glimmer layout (39
sliding-window layers + 13 full-attention layers, ``[S, S, S, F] x 13``) the
default grouping gives FOUR groups: the layers are bucketed by type
(``_bucket_layers``), ``group_size = min_num_layers = 13``, the sliding
bucket splits into ``cdiv(39, 13) = 3`` groups of 13 layers (reach 2,047)
and the full bucket is one group of 13 layers (reach 0) -- gid 0-2 sliding,
gid 3 full (``_get_kv_cache_groups_uniform_page_size``,
kv_cache_planning.py:392-426); all use the engine's block size (default
path, kv_cache_planning.py:329).  With ``--disable-hybrid-kv-cache-manager``
every layer is promoted to full attention: one group, reach 0
(``unify_hybrid_kv_cache_specs``, kv_cache_planning.py:695-719, 938).
LMCache's attention object groups (``prophetkv_blend_layout.
attention_object_groups``: two for Glimmer, sliding and full) are a
different view of the same layers; the two-group form in the tests below is
that object view / a unit-test example, and this module is generic over any
number of groups.

* **Slot mapping per group** -- the ``_compute_slot_mappings_kernel`` rule
  for a slot-mapped attention group at CP = 1, with that group's block
  size: ``block_indices = positions // kv_block_size``, ``slot_ids =
  block_numbers * kv_block_size + block_offsets`` (block_table.py:415-422),
  i.e. ``stock_slot`` of ``prophetkv_runner_step`` run over the group's
  block-table row.  (Groups without slot mapping emit ``PAD_SLOT_ID``,
  block_table.py:426; the null-below masking is disabled at CP > 1,
  block_table.py:75-76.)
* **Block-table rows per run** -- ``gather_block_tables`` (block_table.py:173)
  gathers a row per batch "request" by ``idx_mapping`` -> the request state,
  so every run of the row-subset batch reads the same request's row of each
  group's table (that row repeated once per run).
* **Null-below entries** -- for a group whose ``sliding_window_reach`` is
  > 0 (``SlidingWindowManager.sliding_window_reach`` = sliding_window - 1 +
  extra retained tokens, single_type_kv_cache_manager.py:1136-1139; 0 for a
  full-attention group) ``gather_block_tables`` nulls the leading block-table
  entries below the window of the request's first scheduled token:
  ``num_null = max(first_pos - reach, 0) // block_size`` when ``reach > 0``,
  else 0 (block_table.py:329-334); it stores 0 below ``num_null`` and copies
  entries ``[num_null, num_blocks)`` (block_table.py:336-343; entries >=
  ``num_blocks`` are not written -- only padded rows are zeroed, 311-316).
  The kernel reads ``first_pos = num_computed_tokens[req_state_idx]`` -- one
  value per request state -- so a row-subset batch whose runs share one
  request state would take one first position for every run.  At the Stage
  II trigger point that value is still C (set when the request is added,
  model_runner.py:1409; advanced to C+Q only after sampling,
  model_runner.py:1940-1943, 2570-2578, input_batch.py:672-678): either
  shared value over-nulls.  :func:`num_null_blocks` takes the per-run first
  position instead, the run's ``pos_start`` (the value the batch already
  carries as ``num_computed_tokens`` in ``stage2_metadata``).

The engine group order is the model's ``kv_cache_groups`` order; nothing
here is a new vLLM patch: it is the arithmetic a row-subset batch needs
under several KV-cache groups.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Set
from typing import Optional, Sequence

try:  # imported as integration.lmcache.<module> (tests) or loaded standalone
    from . import prophetkv_runner_step as _runner
    from . import prophetkv_vllm_patch as _patch
except ImportError:  # pragma: no cover - standalone import next to the module
    import prophetkv_runner_step as _runner  # type: ignore
    import prophetkv_vllm_patch as _patch  # type: ignore

__all__ = ["num_null_blocks", "stage2_group_fields"]


def num_null_blocks(first_pos: int, reach: int, block_size: int) -> int:
    """Leading block-table entries ``gather_block_tables`` nulls for one run.

    ``first_pos`` is the run's first position (``pos_start``); ``reach`` the
    group's ``sliding_window_reach`` (``sliding_window - 1`` + extra retained
    tokens for a sliding-window group, 0 for a full-attention group);
    ``block_size`` that group's block size.  The kernel rule
    (block_table.py:332-334): ``reach > 0`` -> ``max(first_pos - reach, 0) //
    block_size``, else 0.
    """
    if not _patch._is_int(first_pos) or first_pos < 0:
        raise ValueError(f"first_pos must be a non-negative integer, got {first_pos!r}")
    if not _patch._is_int(reach) or reach < 0:
        raise ValueError(f"reach must be a non-negative integer, got {reach!r}")
    if not _patch._is_int(block_size) or block_size <= 0:
        raise ValueError(f"block_size must be a positive integer, got {block_size!r}")
    if reach == 0:
        return 0
    return max(first_pos - reach, 0) // block_size


def _int_list(values, n: int, name: str, positive: bool) -> list:
    """A length-``n`` list of ints (``> 0`` if ``positive`` else ``>= 0``)."""
    if (isinstance(values, (str, bytes, Mapping, Set))
            or not isinstance(values, Iterable)):
        raise ValueError(f"{name} must be a sequence of {n} integers, got {values!r}")
    out = list(values)
    if len(out) != n:
        raise ValueError(
            f"{name} has {len(out)} entries but there are {n} KV-cache group(s)"
        )
    for v in out:
        if not _patch._is_int(v) or (v <= 0 if positive else v < 0):
            raise ValueError(
                f"{name} entries must be "
                f"{'positive' if positive else 'non-negative'} integers, got {v!r}"
            )
    return out


def _block_table_rows(block_tables) -> list:
    """List the block-table rows (one per KV-cache group) and check entries."""
    if (isinstance(block_tables, (str, bytes, Mapping, Set))
            or not isinstance(block_tables, Iterable)):
        raise ValueError(
            "block_tables must be a sequence of block-table rows, one per KV-cache group"
        )
    tables = list(block_tables)
    if not tables:
        raise ValueError("block_tables must contain at least one KV-cache group")
    out = []
    for gi, table in enumerate(tables):
        row = _patch._block_table_list(table)
        for b in row:
            if not _patch._is_int(b) or b < 0:
                raise ValueError(
                    f"block_tables[{gi}] entries must be non-negative integers, got {b!r}"
                )
        out.append(row)
    return out


def stage2_group_fields(
    selected: Sequence[int],
    context_len: int,
    query_len: int,
    block_tables: Sequence[Sequence[int]],
    block_sizes: Sequence[int],
    sliding_window_reaches: Optional[Sequence[int]] = None,
) -> dict:
    """The Stage II row-subset batch per KV-cache group.

    ``selected`` is ``T_p`` (strictly increasing context indices in
    ``[0, context_len)``); the query rows are ``context_len ..
    context_len + query_len - 1``.  ``block_tables``: the request's
    block-table row in each group's table, in ``kv_cache_groups`` order;
    ``block_sizes``: each group's block size (a group's block size is its
    own: ``g.block_size``); ``sliding_window_reaches`` (optional): each
    group's ``sliding_window_reach`` (default: 0 for every group, the
    ``BlockTables`` default = no null masking).

    Returns a dict:

    * the batch-level fields every group shares: ``rows`` (= ``positions``),
      ``num_tokens``, ``num_reqs`` (the runs), ``runs``, ``query_start_loc``,
      ``seq_lens``, ``num_computed_tokens`` (one ``pos_start`` per run, the
      ``stage2_metadata`` list), ``num_scheduled_tokens``, ``logits_indices``;
    * ``groups``: one dict per KV-cache group, in group order:
      - ``block_size``: the group's block size;
      - ``block_table_row``: ``tuple(block_table)`` -- the request's row;
      - ``block_table_rows``: ``[tuple(block_table)] * num_reqs`` -- one row
        per run (the request's row);
      - ``slot_mapping``: ``[stock_slot(p, block_table, block_size) for p in
        rows]`` -- the group's row of the ``[num_groups, num_tokens]``
        slot-mapping buffer; a position whose block lies beyond the table
        raises ``ValueError``;
      - ``sliding_window_reach``: the reach given for the group;
      - ``null_below``: one int per run -- ``num_null_blocks(run.pos_start,
        reach, block_size)``: the leading block-table entries
        ``gather_block_tables`` nulls for that run.

    ``selected`` is consumed once; each block table is listed once.  The
    group fields are one per KV-cache group: a model whose layers share one
    block table has a single group.
    """
    sel = _patch._selected_list(selected, context_len)
    runs = _patch.stage2_runs(sel, context_len, query_len)
    rows = sel + list(range(context_len, context_len + query_len))
    qsl = [0]
    for r in runs:
        qsl.append(qsl[-1] + r.q_len)
    tables = _block_table_rows(block_tables)
    n = len(tables)
    sizes = _int_list(block_sizes, n, "block_sizes", positive=True)
    reaches = ([0] * n if sliding_window_reaches is None
               else _int_list(sliding_window_reaches, n, "sliding_window_reaches",
                              positive=False))
    groups = []
    for tbl, bs, reach in zip(tables, sizes, reaches):
        groups.append({
            "block_size": bs,
            "block_table_row": tuple(tbl),
            "block_table_rows": [tuple(tbl)] * len(runs),
            "slot_mapping": [_runner.stock_slot(p, tbl, bs) for p in rows],
            "sliding_window_reach": reach,
            "null_below": [num_null_blocks(r.pos_start, reach, bs) for r in runs],
        })
    return {
        "rows": rows,
        "positions": list(rows),
        "num_tokens": len(rows),
        "num_reqs": len(runs),
        "runs": runs,
        "query_start_loc": qsl,
        "seq_lens": [r.seq_len for r in runs],
        "num_computed_tokens": [r.pos_start for r in runs],
        "num_scheduled_tokens": [r.q_len for r in runs],
        "logits_indices": [len(rows) - 1],
        "groups": groups,
    }
