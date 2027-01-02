"""P3d: the attention / model patch sketch for ProphetKV on the vendored
vLLM Muse-Glimmer forward (pure Python: no torch, no vLLM import).

``docs/FINDINGS.md`` §6.2 records why the vLLM v1 KV-connector contract
cannot express ProphetKV by itself: ``get_num_new_matched_tokens`` returns
only the largest matched prompt prefix, so a connector can say "context
0..C-1 comes from the cache, compute the rest", never "recompute the rows
``T_p ∪ query`` from layer 0" (Stage II).  The two model-side patches below
are what the connector-plus-vLLM design needs instead.  This module writes
them down as data checked against the vendored vLLM tree (``ref/vllm``, vLLM
main ``145e89d``, 27 Dec 2026 snapshot) and as the pure-Python half of the
Stage II step that can be tested on CPU.

**Patch 1 -- Stage I capture** (``ANCHORS`` with ``stage == "stage1"``).  The
Stage I pass is the stock prefix-cached prefill: the scheduler computes only
the Q query rows (positions ``C..C+Q-1``) and every attention op reads the
cached context KV from the paged cache (context columns ``0..C-1``) plus the
query rows' own K/V -- the computation of ``BlendEngine.query_pass``.  One
line is inserted in ``MuseGlimmerAttention.forward``
(``vllm/models/muse_glimmer/common/model.py``, anchor ``model-capture``),
just before ``attn_output = self.attn(q, k, v)``::

    prophetkv_capture(self.layer_idx, self.attn, q, positions)

At that point ``q`` is the query projection the attention op consumes:
weightless QK-norm in fp32, multiplied by ``scale_query_by``
(``qk_scale_factor``), then RoPE at ``positions`` -- or un-rotated on a NoPE
layer (``layer_rope_theta`` 0; the 13 global layers of Muse-Glimmer-1.5-30B).
Both QK branches (the fused CUDA bf16 kernel and the eager path) join before
this line, so one insertion covers both.  The hook is a no-op unless the
forward context carries a ProphetKV Stage I state
(``ForwardContext.additional_kwargs``, anchor ``fwdctx-additional-kwargs``,
is the existing free-form dict it is bound in).  When it is present it calls,
per layer::

    selector.update(q, old_k[layer_idx], window=attn.sliding_window,
                    query_positions=positions)

``attn.sliding_window`` is the layer's window (2048 on a sliding layer,
``None`` on a global layer; the same value the backends turn into
flash-attn's ``(sliding_window - 1, 0)``, anchor ``flash-window-rule``: a
row at position p attends keys at positions ``> p - window``, the reference
engine's ``_window_allow`` rule) and ``positions`` are the query rows'
absolute positions.  ``old_k[layer_idx]`` is the cached context K the layer
attends to, supplied by the connector (``CONNECTOR_NEEDS``): post-RoPE at
context positions on RoPE layers, un-rotated on NoPE layers.  After the last
layer's capture (``layer_idx == num_layers - 1``) the state calls
``selector.finalize()`` and holds ``T_p`` (``|T_p| = floor(p*C)``).  On a
sliding layer a query row at position p sees the context columns of
``(p - W, C-1]`` only (W = 2048): the earliest row (p = C) sees the last
W - 1 = 2,047 context columns, the last row (p = C+Q-1) the last W - Q =
2,003, and the rows' windows nest inside the earliest row's, so the union
over the rows is the last W - 1 = 2,047 context columns -- the columns
before it get the 13 global layers' votes only (``stage1_window_bounds``;
FINDINGS §7).

**Patch 2 -- Stage II row-subset forward** (``stage == "stage2"``).  Rows
``R = T_p ∪ query`` run through the stock model forward from layer 0 with
the cached context KV everywhere else in the paged cache.  No model-file
change is needed: ``Attention.forward`` writes the rows' fresh K/V at
``slot_mapping`` (overwriting the cached KV at ``T_p``) and the attention
backend computes, per row, the ordinary chunked-prefill causal attention
over positions ``0..pos(row)`` (window-trimmed on sliding layers).  What the
stock model runner cannot build is the batch: its positions come from
``prepare_pos_seq_lens`` (anchor ``runner-prepare-pos``) --
``num_computed_tokens + local offset`` with
``seq_len = num_computed_tokens + q_len``, a contiguous suffix per request --
and the rows of a Stage II request are scattered.  ``stage2_runs`` splits R
into contiguous runs; ``stage2_metadata`` turns them into an ordinary
chunked-prefill batch in which each run is one "request" (``num_computed``
= the run's first position, ``q_len`` = the run length,
``seq_len = pos_end + 1``) that shares the request's block-table row: the
backend rule "query token i of a request with seq_len S and q_len L attends
keys ``0..S-L+i``" then gives row r exactly keys ``0..pos(r)``.
``chunked_prefill_keys`` is that rule; the tests check it against the
reference engine's causal + window mask for every row.

What neither patch changes: the rest of the Muse-Glimmer forward (sandwich
norms, MLP, output gate, ``o_proj``), the computation inside
``Attention.forward``, and the decode after Stage II (the KV cache then
holds fresh KV at ``T_p ∪ query`` and cached KV elsewhere; the request's
``num_computed_tokens`` is C+Q and the next token is sampled from the last
row, position C+Q-1).

An alternative Stage I capture site exists at framework level: the
``maybe_transfer_kv_layer`` wrapper around the attention op
(``kv_transfer_utils.py:51-57``) is called per layer with ``query`` among
its arguments and runs in an eager segment during breakable-cudagraph
capture; it has no ``positions`` argument, which the connector state would
have to supply.  The sketch keeps the model-file insertion because every
value it needs (``positions``, the window, the NoPE flag) is in scope there.

Not settled here (GPU / live engine, P4): whether torch.compile traces the
capture hook or it has to be a custom op or run eagerly; the per-layer
``old_k`` layout the connector actually sees; whether the hybrid block-table
groups build for a row-subset batch; and every cost of Stage I / Stage II on
the GPU.
"""

from __future__ import annotations

import pathlib
from collections.abc import Iterable
from dataclasses import dataclass
from typing import Optional, Sequence

# --------------------------------------------------------------------------
# The vendored tree the anchors were read from

VLLM_REV = "145e89d"  # vLLM main, 27 Dec 2026 snapshot (FINDINGS §6)
ANCHORS_READ = "2 Jan 2027"

MODEL_PY = "vllm/models/muse_glimmer/common/model.py"
ATTENTION_PY = "vllm/model_executor/layers/attention/attention.py"
KV_TRANSFER_PY = "vllm/model_executor/layers/attention/kv_transfer_utils.py"
FORWARD_CONTEXT_PY = "vllm/forward_context.py"
BACKEND_PY = "vllm/v1/attention/backend.py"
INPUT_BATCH_PY = "vllm/v1/worker/gpu/input_batch.py"
MODEL_RUNNER_PY = "vllm/v1/worker/gpu/model_runner.py"
FLASH_ATTN_PY = "vllm/v1/attention/backends/flash_attn.py"


@dataclass(frozen=True)
class Anchor:
    """One source line of the vendored vLLM tree the patch sketch relies on.

    ``text`` is the stripped line at 1-based ``line`` in ``file`` (relative
    to the vLLM checkout root) of vLLM main ``145e89d``; each text occurs
    exactly once in its file (``verify_anchors``).
    """

    name: str
    stage: str   # "stage1" | "stage2"
    file: str
    line: int
    text: str
    role: str


ANCHORS: tuple[Anchor, ...] = (
    # ---------------------------------------------- Patch 1: Stage I capture
    Anchor(
        "model-attn-class", "stage1", MODEL_PY, 1589,
        "class MuseGlimmerAttention(nn.Module):",
        "the attention module of one decoder layer; the capture is inserted in its forward",
    ),
    Anchor(
        "model-layer-idx", "stage1", MODEL_PY, 1600,
        "self.layer_idx = extract_layer_index(prefix)",
        "the layer index the hook passes; attn.layer_name (attention.py:377) is the same "
        "layer's prefix + '.attn'",
    ),
    Anchor(
        "model-scaling", "stage1", MODEL_PY, 1619,
        "self.scaling = self.head_dim**-0.5",
        "the attention score scale 1/sqrt(head_dim); the selector's default scaling "
        "equals it on this model (the hook does not read this attribute)",
    ),
    Anchor(
        "model-use-rope", "stage1", MODEL_PY, 1622,
        "self.use_rope = bool(config.layer_rope_theta[self.layer_idx])",
        "iRoPE: theta 0 = NoPE layer; its q is un-rotated and old_k must be un-rotated "
        "too (Muse-Glimmer-1.5-30B: the 13 global layers)",
    ),
    Anchor(
        "model-qk-norm", "stage1", MODEL_PY, 1625,
        "self.qk_norm = RMSNorm(self.head_dim, eps=config.rms_norm_eps, has_weight=False)",
        "weightless per-head QK-norm computed in fp32, applied before RoPE",
    ),
    Anchor(
        "model-query-prescale", "stage1", MODEL_PY, 1626,
        "self.scale_query_by = config.qk_scale_factor",
        "q is multiplied by qk_scale_factor (3.87 in the stored config) after QK-norm; "
        "the captured q already includes it",
    ),
    Anchor(
        "model-sliding-flag", "stage1", MODEL_PY, 1689,
        "is_sliding = config.layer_types[self.layer_idx] == \"sliding_attention\"",
        "layer type from the hybrid layer_types list (sliding_attention / full_attention)",
    ),
    Anchor(
        "model-layer-window", "stage1", MODEL_PY, 1690,
        "sliding_window = config.sliding_window if is_sliding else None",
        "the per-layer window: config.sliding_window (2048) on a sliding layer, None on a "
        "global layer",
    ),
    Anchor(
        "model-attn-window", "stage1", MODEL_PY, 1699,
        "per_layer_sliding_window=sliding_window,",
        "passed to Attention and stored as attn.sliding_window (attention.py:383)",
    ),
    Anchor(
        "model-fused-qk", "stage1", MODEL_PY, 1715,
        "q, k = fused_weightless_qk_norm_rope(",
        "CUDA bf16 fused QK-norm + RoPE branch; its q is post-RoPE as well, and the "
        "capture sits after the branch join",
    ),
    Anchor(
        "model-qk-eager", "stage1", MODEL_PY, 1727,
        "q = self.qk_norm(q).reshape(-1, self.q_size) * self.scale_query_by",
        "eager branch: QK-norm then query pre-scale, before RoPE",
    ),
    Anchor(
        "model-rope", "stage1", MODEL_PY, 1734,
        "q, k = self.rotary_emb(positions, q, k)",
        "RoPE at the absolute positions; skipped when self.rotary_emb is None (NoPE)",
    ),
    Anchor(
        "model-capture", "stage1", MODEL_PY, 1736,
        "attn_output = self.attn(q, k, v)",
        "INSERT POINT: prophetkv_capture(self.layer_idx, self.attn, q, positions) before "
        "the attention op; q is [Q, H*d] after QK-norm, pre-scale and RoPE (or un-rotated "
        "on a NoPE layer); the attn call itself is unchanged",
    ),
    Anchor(
        "model-o-proj", "stage1", MODEL_PY, 1745,
        "output, _ = self.o_proj(attn_output)",
        "unchanged: attention output -> gate -> o_proj",
    ),
    Anchor(
        "attn-layer-name", "stage1", ATTENTION_PY, 377,
        "self.layer_name = prefix",
        "layer_name = the layer's prefix + '.attn'; the connector's per-layer callbacks "
        "and the forward context are keyed by it",
    ),
    Anchor(
        "attn-sliding-window-attr", "stage1", ATTENTION_PY, 383,
        "self.sliding_window = sliding_window",
        "stored window the hook reads: attn.sliding_window (2048 / None) -> "
        "selector.update(window=...)",
    ),
    Anchor(
        "attn-unified-decorator", "stage1", ATTENTION_PY, 889,
        "@maybe_transfer_kv_layer",
        "wraps the attention op: wait_for_layer_load on entry, save_kv_layer on exit -- "
        "the connector's per-layer call point, and the alternative capture site",
    ),
    Anchor(
        "attn-unified-func", "stage1", ATTENTION_PY, 890,
        "def unified_attention_with_output(",
        "resolves attn_metadata + kv_cache for layer_name and calls impl.forward(...) for "
        "the layer",
    ),
    Anchor(
        "kvtransfer-wait", "stage1", KV_TRANSFER_PY, 51,
        "connector.wait_for_layer_load(layer_name)",
        "the per-layer connector callback before the attention op: the layerwise context "
        "load (and the connector's old_k) lands here",
    ),
    Anchor(
        "kvtransfer-save", "stage1", KV_TRANSFER_PY, 57,
        "connector.save_kv_layer(layer_name, kv_cache, attn_metadata)",
        "the per-layer connector callback after the attention op",
    ),
    Anchor(
        "fwdctx-additional-kwargs", "stage1", FORWARD_CONTEXT_PY, 197,
        "additional_kwargs: dict[str, Any] = field(default_factory=dict)",
        "ForwardContext.additional_kwargs: the free-form dict the connector binds the "
        "Stage I state in (additional_kwargs={'prophetkv': state}); no schema change",
    ),
    Anchor(
        "fwdctx-get", "stage1", FORWARD_CONTEXT_PY, 208,
        "def get_forward_context() -> ForwardContext:",
        "how the capture hook reaches the state (after is_forward_context_available())",
    ),
    # ------------------------------------------------ Patch 2: Stage II rows
    Anchor(
        "cam-class", "stage2", BACKEND_PY, 419,
        "class CommonAttentionMetadata:",
        "the per-batch fields the row-subset step fills: query_start_loc, seq_lens, "
        "block_table_tensor, slot_mapping, positions",
    ),
    Anchor(
        "runner-prepare-pos", "stage2", MODEL_RUNNER_PY, 1683,
        "prepare_pos_seq_lens(",
        "the stock positions / seq_lens preparation (num_computed_tokens + local offset, "
        "a contiguous suffix per request): it cannot express the scattered rows of Stage II",
    ),
    Anchor(
        "input-prepare-pos", "stage2", INPUT_BATCH_PY, 434,
        "def prepare_pos_seq_lens(",
        "wrapper of the Triton kernel: pos = num_computed_tokens + offset (0..q_len-1), "
        "seq_len = num_computed_tokens + q_len",
    ),
    Anchor(
        "flash-window-rule", "stage2", FLASH_ATTN_PY, 1314,
        "self.sliding_window = (sliding_window - 1, 0)",
        "flash-attn's window: a row at p attends positions > p - window -- the reference "
        "engine's _window_allow rule; window=2048 means the same thing to selector.update",
    ),
    Anchor(
        "attn-view-q", "stage2", ATTENTION_PY, 603,
        "query = query.view(-1, self.num_heads, self.head_size)",
        "Attention.forward reshapes q [T, H*d] -> [T, H, d]; the Stage II rows use this "
        "unchanged",
    ),
    Anchor(
        "attn-kv-update-direct", "stage2", ATTENTION_PY, 618,
        "kv_cache_dummy_dep = unified_kv_cache_update(",
        "KV update op, direct-call branch: Stage II writes the fresh K/V of rows "
        "T_p ∪ query at their slots (overwriting the cached KV at T_p)",
    ),
    Anchor(
        "attn-forward-direct", "stage2", ATTENTION_PY, 621,
        "unified_attention_with_output(",
        "attention op, direct-call branch",
    ),
    Anchor(
        "attn-kv-update-op", "stage2", ATTENTION_PY, 639,
        "kv_cache_dummy_dep = torch.ops.vllm.unified_kv_cache_update(",
        "KV update op, compiled branch (same as attn-kv-update-direct)",
    ),
    Anchor(
        "attn-forward-op", "stage2", ATTENTION_PY, 642,
        "torch.ops.vllm.unified_attention_with_output(",
        "attention op, compiled branch",
    ),
)


def verify_anchors(root, anchors: Sequence[Anchor] = ANCHORS) -> list[str]:
    """Check every anchor against a vLLM checkout at ``root``.

    Returns a list of problems (empty: every anchor is the stripped text at
    its line and occurs exactly once in its file).  Read-only.
    """
    root = pathlib.Path(root)
    problems: list[str] = []
    cache: dict[str, Optional[list[str]]] = {}
    for a in anchors:
        if a.file not in cache:
            p = root / a.file
            cache[a.file] = p.read_text().splitlines() if p.is_file() else None
        lines = cache[a.file]
        if lines is None:
            problems.append(f"{a.name}: missing file {a.file}")
            continue
        want = a.text.strip()
        if not (1 <= a.line <= len(lines)):
            problems.append(f"{a.name}: {a.file}:{a.line} is past the end ({len(lines)} lines)")
            continue
        actual = lines[a.line - 1].strip()
        if actual != want:
            problems.append(
                f"{a.name}: {a.file}:{a.line} is {actual!r}, expected {want!r}"
            )
        hits = [i + 1 for i, ln in enumerate(lines) if ln.strip() == want]
        if len(hits) != 1:
            problems.append(
                f"{a.name}: anchor text occurs {len(hits)} times in {a.file} (lines {hits})"
            )
    return problems


# --------------------------------------------------------------------------
# Stage I: the sliding-window columns a query row can see


def _is_int(x) -> bool:
    return isinstance(x, int) and not isinstance(x, bool)


def stage1_window_bounds(context_len: int, query_len: int,
                         window: Optional[int]) -> dict:
    """Context columns each Stage I query row can attend on one layer.

    Query row ``i`` sits at absolute position ``p = context_len + i``; it
    attends context column ``t`` (position ``t``, columns ``0..context_len-1``)
    iff ``t <= p`` and, with a window, ``t > p - window`` (the reference
    engine's ``_window_allow`` rule, the same as flash-attn's
    ``(sliding_window - 1, 0)``).  ``window=None`` is a full-attention layer.

    The rows' windows nest: row ``i + 1`` starts one column later than row
    ``i``, so the earliest row (``p = C``) has the widest window and the union
    over the rows is that first row's range.  Returns a dict:

    * ``first_row`` / ``last_row``: inclusive ``(lo, hi)`` column range the
      earliest (``p = C``) / latest (``p = C+Q-1``) query row attends; an
      empty range has ``lo > hi``;
    * ``first_row_count`` / ``last_row_count``: its length;
    * ``union``: inclusive ``(lo, hi)`` range any query row attends (equal to
      ``first_row``);
    * ``union_count``: its length;
    * ``old_columns``: number of context columns no query row attends on this
      layer (their ``alpha_l`` is exactly 0);
    * ``per_row_counts``: the count for every query row ``i = 0..Q-1``.
    """
    if not _is_int(context_len) or context_len < 0:
        raise ValueError(f"context_len must be a non-negative integer, got {context_len!r}")
    if not _is_int(query_len) or query_len <= 0:
        raise ValueError(f"query_len must be a positive integer, got {query_len!r}")
    if window is not None and (not _is_int(window) or window <= 0):
        raise ValueError(f"window must be a positive integer or None, got {window!r}")
    c = context_len
    hi = c - 1  # the last context column (no query row sees beyond the context)

    def row_lo(p: int) -> int:
        return 0 if window is None else max(0, p - window + 1)

    def row_count(p: int) -> int:
        lo = row_lo(p)
        return max(0, c - lo) if c else 0

    first_p = c
    last_p = c + query_len - 1
    per_row = tuple(row_count(c + i) for i in range(query_len))
    first_lo, last_lo = row_lo(first_p), row_lo(last_p)
    union_count = per_row[0]
    old_columns = first_lo if union_count else c
    return {
        "first_row": (first_lo, hi),
        "last_row": (last_lo, hi),
        "first_row_count": per_row[0],
        "last_row_count": per_row[-1],
        "union": (first_lo, hi),
        "union_count": union_count,
        "old_columns": old_columns,
        "per_row_counts": per_row,
    }


# --------------------------------------------------------------------------
# Stage II: the rows T_p ∪ query as contiguous runs of chunked-prefill rows


@dataclass(frozen=True)
class Stage2Run:
    """One contiguous run of Stage II rows, as a chunked-prefill "request".

    ``row_start..row_end`` are offsets into the Stage II row list R (in
    prompt order); ``pos_start..pos_end`` are the absolute positions of the
    run's first and last row (contiguous: ``pos_end - pos_start + 1 ==
    row_end - row_start``).  In vLLM's chunked-prefill rule the run is a
    request with ``num_computed_tokens = pos_start``, ``q_len = row_end -
    row_start`` and ``seq_len = pos_end + 1``.
    """

    row_start: int
    row_end: int
    pos_start: int
    pos_end: int

    @property
    def q_len(self) -> int:
        return self.row_end - self.row_start

    @property
    def seq_len(self) -> int:
        return self.pos_end + 1


def stage2_runs(selected: Sequence[int], context_len: int,
                query_len: int) -> tuple[Stage2Run, ...]:
    """Split the Stage II rows ``R = T_p ∪ query`` into contiguous runs.

    ``selected`` is ``T_p``: strictly increasing context indices in
    ``[0, context_len)`` (the contract of
    ``prophetkv_connector_trace.stage2_rows``); the query rows are
    ``context_len .. context_len + query_len - 1``.  A run ends wherever the
    next row's position is not the previous one + 1, so a ``T_p`` index of
    ``context_len - 1`` merges with the query rows into one run.
    """
    if not _is_int(context_len) or context_len < 0:
        raise ValueError(f"context_len must be a non-negative integer, got {context_len!r}")
    if not _is_int(query_len) or query_len <= 0:
        raise ValueError(f"query_len must be a positive integer, got {query_len!r}")
    if isinstance(selected, (str, bytes)) or not isinstance(selected, Iterable):
        raise ValueError(f"selected must be a sequence of integers, got {selected!r}")
    sel = list(selected)
    for i, t in enumerate(sel):
        if not _is_int(t) or not (0 <= t < context_len):
            raise ValueError(
                f"selected indices must be integers in [0, {context_len}), got {t!r}"
            )
        if i and t <= sel[i - 1]:
            raise ValueError(
                f"selected must be strictly increasing, got {sel[i - 1]} then {t}"
            )
    rows = sel + list(range(context_len, context_len + query_len))
    runs: list[Stage2Run] = []
    start = 0
    for i in range(1, len(rows) + 1):
        if i == len(rows) or rows[i] != rows[i - 1] + 1:
            runs.append(Stage2Run(row_start=start, row_end=i,
                                  pos_start=rows[start], pos_end=rows[i - 1]))
            start = i
    return tuple(runs)


def chunked_prefill_keys(run: Stage2Run,
                         window: Optional[int] = None) -> tuple[tuple[int, int], ...]:
    """The key columns vLLM's chunked-prefill rule lets each row of ``run``
    attend, as inclusive ``(lo, hi)`` ranges (one per row, in row order).

    A request with ``seq_len = S`` and ``q_len = L`` gives query token
    ``i = 0..L-1`` the keys ``0..S-L+i``; for a run ``S - L + i == pos_i``.
    A sliding layer (window W) additionally trims to keys ``> pos_i - W``.
    """
    keys = []
    for i in range(run.q_len):
        p = run.pos_start + i
        hi = run.seq_len - run.q_len + i
        lo = 0 if window is None else max(0, p - window + 1)
        keys.append((lo, hi))
    return tuple(keys)


def slot_of(pos: int, block_table: Sequence[int], block_size: int) -> int:
    """KV-cache slot of the token at absolute position ``pos``."""
    if not _is_int(pos) or pos < 0:
        raise ValueError(f"pos must be a non-negative integer, got {pos!r}")
    if not _is_int(block_size) or block_size <= 0:
        raise ValueError(f"block_size must be a positive integer, got {block_size!r}")
    tbl = list(block_table)
    if pos // block_size >= len(tbl):
        raise ValueError(
            f"position {pos} needs block {pos // block_size} but block_table has "
            f"{len(tbl)} entries"
        )
    b = tbl[pos // block_size]
    if not _is_int(b) or b < 0:
        raise ValueError(f"block_table entries must be non-negative integers, got {b!r}")
    return b * block_size + pos % block_size


def stage2_metadata(selected: Sequence[int], context_len: int, query_len: int,
                    block_table: Sequence[int], block_size: int) -> dict:
    """The Stage II row-subset batch in vLLM's chunked-prefill terms.

    Builds the fields a row-subset forward feeds to the attention-metadata
    builder (``CommonAttentionMetadata``) from the runs of
    :func:`stage2_runs`: each run is one request sharing the request's
    block-table row, with ``seq_len = pos_end + 1`` and
    ``query_start_loc`` the run offsets.  Returns a dict:

    * ``rows``: positions of R in prompt order (``T_p`` then the query rows);
    * ``runs``: the :class:`Stage2Run` tuple;
    * ``positions``: ``rows`` (the model forward's position tensor);
    * ``seq_lens``: one ``pos_end + 1`` per run;
    * ``query_start_loc``: ``[0, len(run 0), len(run 0) + len(run 1), ...]``;
    * ``num_computed_tokens``: one ``pos_start`` per run (its "cached prefix");
    * ``slot_mapping``: the KV-cache slot of each row;
    * ``block_table_rows``: the request's block-table row once per run (the
      runs share it);
    * ``max_query_len`` / ``max_seq_len`` / ``num_tokens`` / ``num_reqs``;
    * ``logits_row``: index into R of the row sampled (the last row, absolute
      position ``context_len + query_len - 1``).
    """
    runs = stage2_runs(selected, context_len, query_len)
    tbl = list(block_table)
    rows = [int(t) for t in selected] + list(range(context_len, context_len + query_len))
    qsl = [0]
    for r in runs:
        qsl.append(qsl[-1] + r.q_len)
    slots = [slot_of(p, tbl, block_size) for p in rows]
    return {
        "rows": rows,
        "runs": runs,
        "positions": list(rows),
        "seq_lens": [r.seq_len for r in runs],
        "query_start_loc": qsl,
        "num_computed_tokens": [r.pos_start for r in runs],
        "slot_mapping": slots,
        "block_table_rows": [tuple(tbl) for _ in runs],
        "max_query_len": max(r.q_len for r in runs),
        "max_seq_len": context_len + query_len,
        "num_tokens": len(rows),
        "num_reqs": len(runs),
        "logits_row": len(rows) - 1,
    }


# --------------------------------------------------------------------------
# The hook sketch (text only: nothing here is imported by a live engine)


STAGE1_INSERT = "prophetkv_capture(self.layer_idx, self.attn, q, positions)"

STAGE1_HOOK_SKETCH = '''\
# vllm/prophetkv_hooks.py (new module; imported by muse_glimmer/common/model.py)
from vllm.forward_context import get_forward_context, is_forward_context_available


def prophetkv_capture(layer_idx, attn, q, positions):
    if not is_forward_context_available():
        return
    state = get_forward_context().additional_kwargs.get("prophetkv")
    if state is not None:
        state.capture(layer_idx, attn, q, positions)


# connector side (worker process), one per Stage I request
class Stage1Capture:
    def __init__(self, selector, old_k, num_layers):
        self.selector, self.old_k = selector, old_k
        self.num_layers, self.T = num_layers, None

    def capture(self, layer_idx, attn, q, positions):
        # q: [Q, num_heads*head_dim] after QK-norm, *scale_query_by and RoPE
        #    (un-rotated on a NoPE layer); old_k[layer_idx]: [C, kv] cached
        #    context K as the layer attends it; attn.sliding_window: 2048/None
        self.selector.update(q, self.old_k[layer_idx],
                             window=attn.sliding_window,
                             query_positions=positions)
        if layer_idx == self.num_layers - 1:
            self.T = self.selector.finalize()
'''


@dataclass(frozen=True)
class ConnectorNeed:
    """One thing the connector must supply to the patch (see DESIGN §11)."""

    stage: str
    name: str
    shape: str
    note: str


CONNECTOR_NEEDS: tuple[ConnectorNeed, ...] = (
    ConnectorNeed(
        "stage1", "stage1_state",
        "object in ForwardContext.additional_kwargs['prophetkv']",
        "bound before the Stage I forward: the ProphetKVSelector, the per-layer old_k "
        "accessor and num_layers (52); the capture hook is a no-op when it is absent",
    ),
    ConnectorNeed(
        "stage1", "old_k[layer_idx]",
        "[C, num_kv_heads, head_dim] or [C, num_kv_heads*head_dim], model dtype",
        "the cached context K the layer attends to: post-RoPE at context positions on "
        "RoPE layers (39 sliding layers), un-rotated on NoPE layers (13 global layers); "
        "K-only re-RoPE'd for shifted matches by the MP retrieve",
    ),
    ConnectorNeed(
        "stage1", "selector",
        "ProphetKVSelector(recomp_ratio=p, num_heads=attn.num_heads, "
        "num_kv_heads=attn.num_kv_heads, head_dim=attn.head_size)",
        "prophetkv_selection.py (32 / 2 / 128 on Muse-Glimmer; the default scaling "
        "head_dim**-0.5 equals the model's self.scaling); one instance per request; "
        "finalize() at the last layer's capture gives T_p (|T_p| = floor(p*C))",
    ),
    ConnectorNeed(
        "stage1", "context KV in the paged cache",
        "cached context rows at the slots of positions 0..C-1, all 52 layers",
        "so the stock attention op computes the Stage I attention output of the query "
        "rows against the cached context + query rows (prefix-cached prefill); loaded "
        "layerwise through wait_for_layer_load or before the forward",
    ),
    ConnectorNeed(
        "stage1", "query rows at positions C..C+Q-1",
        "the scheduler computes only the Q query rows (prefix hit of C tokens)",
        "positions is the query_positions tensor the capture passes to selector.update",
    ),
    ConnectorNeed(
        "stage2", "cached context KV in the paged cache",
        "positions 0..C-1, all layers, except the rows of T_p",
        "present before the Stage II forward; the rows of T_p are overwritten by the "
        "Stage II KV update",
    ),
    ConnectorNeed(
        "stage2", "block_table + block_size",
        "block ids covering positions 0..C+Q-1",
        "stage2_metadata() turns them into slot_mapping for the rows R",
    ),
    ConnectorNeed(
        "stage2", "row-subset step inputs",
        "input_ids = prompt tokens at rows R; positions = R; seq_lens / query_start_loc "
        "/ num_computed_tokens from the runs; block_table_tensor = the request's row "
        "repeated per run; logits from logits_row (the last row)",
        "the Stage II forward itself runs the stock MuseGlimmerModel.forward over the R "
        "rows: no model-file change",
    ),
    ConnectorNeed(
        "stage2", "after the forward",
        "num_computed_tokens = C+Q; sample from row R-1 (position C+Q-1); decode "
        "continues on the same block table",
        "the KV cache then holds fresh KV at T_p ∪ query and cached KV elsewhere",
    ),
)


def connector_needs(stage: Optional[str] = None) -> tuple[ConnectorNeed, ...]:
    """The CONNECTOR_NEEDS entries of one stage (or all when stage is None)."""
    if stage not in (None, "stage1", "stage2"):
        raise ValueError(f"stage must be None, 'stage1' or 'stage2', got {stage!r}")
    return tuple(n for n in CONNECTOR_NEEDS if stage is None or n.stage == stage)
