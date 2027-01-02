"""P3e: the runner-side sketch for the ProphetKV Stage II row-subset step in
the vendored vLLM (main ``145e89d``) GPU model runner (pure Python: no torch,
no vLLM import).

P3d (``prophetkv_vllm_patch.py``, DESIGN §11) gave the two model/attention
patches: one capture line in ``MuseGlimmerAttention.forward`` (Stage I) and
the Stage II rows ``T_p ∪ query`` as chunked-prefill runs.  What is missing
is the piece that *runs* the Stage II forward.  This module writes that
sketch down against the vendored runner: the exact source lines it relies on
(``ANCHORS``), the order of the calls in one step, what the connector must
hand the runner, and the pure-Python arithmetic of the batch the runner has
to build (``stage2_step_fields``, ``stage2_step_plan``).

The flow as the vendored code runs it (line numbers are anchors below):

1. **Scheduling** (scheduler side, unchanged).  The connector's
   ``get_num_new_matched_tokens`` returns the matched prefix C
   (``sched-matched-prefix``, scheduler.py:1312); the scheduler sets
   ``num_computed_tokens = num_new_local_computed_tokens +
   num_external_computed_tokens`` (scheduler.py:1397-1399) and schedules the
   rest of the prompt: the Q query rows, positions ``C..C+Q-1``.  Its
   ``_update_after_schedule`` advances ``request.num_computed_tokens +=
   num_scheduled_token`` at schedule time (``sched-advance-computed``,
   scheduler.py:2153): once the Stage I step is scheduled the scheduler
   already counts the prompt as complete (C+Q) and would next schedule a
   decode step.  So the Stage II pass has to happen inside the same step,
   before sampling; the scheduler needs no change.
2. **The Stage I step** (``GPUModelRunner.execute_model(scheduler_output)``,
   ``runner-execute-model``, model_runner.py:1956): ``prepare_inputs``
   (``runner-prepare-inputs``, 1573; called at ``runner-prepare-inputs-call``,
   2069) fills the ``InputBatch`` (``ibatch-class``, input_batch.py:43):
   positions = ``num_computed_tokens + local offset`` (anchor
   ``runner-prepare-pos`` of prophetkv_vllm_patch.py) and the logits rows
   from ``combine_sampled_and_draft_tokens`` (``runner-logits-indices``,
   1694; in the kernel ``logits_start = query_end - num_logits``,
   ``ibatch-logits-start``, input_batch.py:482: one logit per request, the
   last token of its query block).  ``prepare_attn`` (``runner-prepare-attn``,
   1782; called at ``runner-prepare-attn-call``, 2072) gathers the block
   tables (``bt-gather``, block_table.py:173) and computes the slot mapping
   (``bt-slot-mappings``, 242) with the kernel rule ``block_indices =
   positions // block_size`` / ``slot_ids = block_numbers * block_size +
   block_offsets`` (``bt-slot-kernel-pos`` 415, ``bt-slot-kernel-slot`` 422)
   -- the same rule as ``stock_slot`` below and ``slot_of`` in P3d.
   ``model_state.prepare_attn`` (``runner-model-state-attn``, 2212) builds
   the per-layer metadata through ``build_attn_metadata``
   (``attn-build-metadata``, attn_utils.py:490) and its
   ``CommonAttentionMetadata`` (``attn-common-metadata``, 568).  The forward
   then takes one of three branches: FULL cudagraph replay calls
   ``kv_connector.pre_forward`` at model_runner.py:2306 and replays the
   captured graph, with no forward context; the piecewise and eager
   branches run under ``with set_forward_context(...)``
   (``runner-set-forward-context``, 2317), with ``kv_connector.pre_forward``
   inside it (2333) and the raw eager call ``self.model(**model_inputs)``
   (``runner-model-call``, 2351) as the eager branch.
   ``kv_connector.finish_forward()`` (``runner-finish-forward``, 2353) runs
   right after the forward on every branch.
3. **Trigger point** (the patch).  Right after ``finish_forward()`` and
   before ``ExecuteModelState`` (``runner-execute-state``, 2381) is stored,
   the patched runner asks the connector for this step's Stage II work, e.g.
   a new optional connector method ``take_prophetkv_stage2()`` returning the
   requests whose Stage I capture finalized ``T_p`` in this forward (the
   ``Stage1Capture`` class of the P3d hook sketch, ``STAGE1_HOOK_SKETCH`` in
   prophetkv_vllm_patch.py / DESIGN §11.1, already holds ``.T`` per request).
   For each such request the runner runs one extra forward over the rows
   ``R = T_p ∪ query`` from layer 0: the batch fields are
   ``stage2_step_fields`` (``stage2_metadata`` of P3d plus the runner's
   ``query_start_loc_np``, ``num_scheduled_tokens`` and ``logits_indices``),
   the attention metadata
   is built for it like any prefill-shaped batch (one "request" per run),
   and the forward runs eagerly (the row count depends on ``T_p``: no
   cudagraph replay) under a fresh ``set_forward_context``.
4. **Sampler row replacement**.  ``sample_tokens`` (``runner-sample-tokens``,
   2413) calls ``sample`` (``runner-sample``, 1822), which projects exactly
   the rows ``input_batch.logits_indices`` (``runner-select-hidden``, 1848;
   ``states-select-hidden``, model_states/interface.py:308:
   ``return hidden_states[input_batch.logits_indices]``).  Copying the last
   Stage II hidden row (index ``R - 1``, position C+Q-1) over the step's
   logits row of that request (``query_end - 1``: the last query row, also
   position C+Q-1) makes the stock sampler sample the first generated token
   from the Stage II hidden state; nothing else in the sampler changes.
5. **After the step**: the Stage II forward has written the rows' fresh K/V
   at their slots (P3d's KV-write anchors ``attn-kv-update-direct`` /
   ``attn-kv-update-op``, DESIGN §11.2; overwriting the cached KV at
   ``T_p``); decode continues on the stock path with
   ``num_computed_tokens`` already C+Q.

What the row-subset batch reuses unchanged from the runner, and the limits:
``compute_slot_mappings`` already derives each slot from the absolute
``positions`` entry and the request-state's block-table row, so a row-subset
batch with ``positions = rows``, ``query_start_loc`` = the run offsets and
the runs' ``idx_mapping`` pointing at the request state computes the P3d
slot mapping with the stock kernel.  ``gather_block_tables`` nulls the
sliding-window groups' entries wholly below ``max(first_pos - reach, 0) //
block_size`` with ``first_pos = num_computed_tokens[req_state_idx]``
(block_table.py:329-333) -- one value per request state, not per run and
not the run's first position -- so the row-subset batch needs a per-run
first position (distinct pseudo request-state slots, or a direct block-table
build) for that masking to start at each run's first row; and the
sliding-layer KV eviction itself (DESIGN §11.2: blocks below the retained
window are null blocks) still has to be handled (``CONNECTOR_NEEDS``
"sliding-window KV retention" of P3d).  The batch-size limits are P3d's:
at most ``|T_p| + 1`` runs (1,025 at C = 5,120, p = 0.2) against the default
``max_num_seqs`` = 128, and one block table per KV-cache group under HMA.

Not settled here (live engine / GPU, P4): the shape of the connector hook
that hands ``T_p`` back; whether the extra forward runs inside
``execute_model`` (as sketched) or in ``sample_tokens`` before ``sample``;
how the runner's request-state buffers (``idx_mapping`` per run) and the
CUDA-graph dispatch treat the extra batch; the sliding-window retention;
and every timing question on the GPU.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

try:  # imported as integration.lmcache.<module> (tests) or loaded standalone
    from . import prophetkv_vllm_patch as _patch
except ImportError:  # pragma: no cover - standalone import next to the module
    import prophetkv_vllm_patch as _patch  # type: ignore

VLLM_REV = _patch.VLLM_REV

MODEL_RUNNER_PY = "vllm/v1/worker/gpu/model_runner.py"
INPUT_BATCH_PY = "vllm/v1/worker/gpu/input_batch.py"
BLOCK_TABLE_PY = "vllm/v1/worker/gpu/block_table.py"
ATTN_UTILS_PY = "vllm/v1/worker/gpu/attn_utils.py"
MODEL_STATES_PY = "vllm/v1/worker/gpu/model_states/interface.py"
SCHEDULER_PY = "vllm/v1/core/sched/scheduler.py"


@dataclass(frozen=True)
class RunnerAnchor:
    """One source line of the vendored vLLM GPU model runner the sketch uses."""

    name: str
    file: str
    line: int
    text: str
    role: str


ANCHORS: tuple[RunnerAnchor, ...] = (
    RunnerAnchor(
        "sched-matched-prefix", SCHEDULER_PY, 1312,
        "self.connector.get_num_new_matched_tokens(",
        "the connector's matched prefix C (external tokens): num_computed_tokens = local + "
        "external (scheduler.py:1397-1399), so the step schedules the Q query rows at "
        "positions C..C+Q-1",
    ),
    RunnerAnchor(
        "sched-advance-computed", SCHEDULER_PY, 2153,
        "request.num_computed_tokens += num_scheduled_token",
        "_update_after_schedule advances num_computed_tokens at schedule time: after the "
        "Stage I step (C+Q) the scheduler treats the prompt as complete; the Stage II pass "
        "must happen in the same step",
    ),
    RunnerAnchor(
        "runner-execute-model", MODEL_RUNNER_PY, 1956,
        "def execute_model(",
        "GPUModelRunner.execute_model(scheduler_output): the one forward of the step, then "
        "ExecuteModelState for the sampling phase",
    ),
    RunnerAnchor(
        "runner-prepare-inputs", MODEL_RUNNER_PY, 1573,
        "def prepare_inputs(",
        "builds the InputBatch from scheduler_output.num_scheduled_tokens (counts only); "
        "positions come from prepare_pos_seq_lens (P3d runner-prepare-pos)",
    ),
    RunnerAnchor(
        "runner-prepare-inputs-call", MODEL_RUNNER_PY, 2069,
        "input_batch = self.prepare_inputs(",
        "where the step's InputBatch is created inside execute_model",
    ),
    RunnerAnchor(
        "runner-logits-indices", MODEL_RUNNER_PY, 1694,
        "logits_indices = combine_sampled_and_draft_tokens(",
        "fills input_batch.logits_indices: the rows the sampler projects",
    ),
    RunnerAnchor(
        "ibatch-class", INPUT_BATCH_PY, 43,
        "class InputBatch:",
        "the batch record: idx_mapping, num_scheduled_tokens, query_start_loc, seq_lens, "
        "positions, logits_indices, ... -- the fields the row-subset batch has to fill",
    ),
    RunnerAnchor(
        "ibatch-logits-start", INPUT_BATCH_PY, 482,
        "logits_start = query_end - num_logits",
        "the logits row of a request in a prefill step = query_end - num_logits = the last "
        "token of its query block (position C+Q-1 for the Stage I step), one logit per "
        "request",
    ),
    RunnerAnchor(
        "runner-prepare-attn", MODEL_RUNNER_PY, 1782,
        "def prepare_attn(",
        "gathers the block tables (by idx_mapping, with num_computed_tokens) and computes "
        "the slot mappings from query_start_loc and positions",
    ),
    RunnerAnchor(
        "runner-prepare-attn-call", MODEL_RUNNER_PY, 2072,
        "block_tables, slot_mappings = self.prepare_attn(input_batch)",
        "where the step's block tables and slot mappings are produced inside execute_model",
    ),
    RunnerAnchor(
        "bt-gather", BLOCK_TABLE_PY, 173,
        "def gather_block_tables(",
        "copies each request-state's block-table row per batch row; with "
        "num_computed_tokens, sliding-window groups null the entries wholly below "
        "max(first_pos - reach, 0) // block_size (block_table.py:329-333), first_pos = "
        "num_computed_tokens[req_state_idx] -- per request state, not per run",
    ),
    RunnerAnchor(
        "bt-slot-mappings", BLOCK_TABLE_PY, 242,
        "def compute_slot_mappings(",
        "slot mapping from idx_mapping, query_start_loc and the positions tensor -- the "
        "kernel the row-subset batch can reuse unchanged",
    ),
    RunnerAnchor(
        "bt-slot-kernel-pos", BLOCK_TABLE_PY, 415,
        "block_indices = tl.where(mapping_enabled, local_positions // kv_block_size, 0)",
        "block index from the absolute token position (not from a per-request offset)",
    ),
    RunnerAnchor(
        "bt-slot-kernel-slot", BLOCK_TABLE_PY, 422,
        "slot_ids = block_numbers * kv_block_size + block_offsets",
        "slot = block_table[req_state][pos // block_size] * block_size + pos % "
        "block_size: the same rule as stock_slot() below and slot_of() of P3d",
    ),
    RunnerAnchor(
        "runner-model-state-attn", MODEL_RUNNER_PY, 2212,
        "attn_metadata = self.model_state.prepare_attn(",
        "builds the per-layer attention metadata from the InputBatch, block tables and "
        "slot mappings",
    ),
    RunnerAnchor(
        "attn-build-metadata", ATTN_UTILS_PY, 490,
        "def build_attn_metadata(",
        "the metadata builder the row-subset batch goes through as a prefill-shaped batch",
    ),
    RunnerAnchor(
        "attn-common-metadata", ATTN_UTILS_PY, 568,
        "common_attn_metadata = CommonAttentionMetadata(",
        "the per-batch record built from query_start_loc, seq_lens, block tables, slot "
        "mapping and positions (P3d cam-class)",
    ),
    RunnerAnchor(
        "runner-set-forward-context", MODEL_RUNNER_PY, 2317,
        "with set_forward_context(",
        "the eager / piecewise branch's forward context block; kv_connector.pre_forward "
        "binds the connector metadata inside it (model_runner.py:2333)",
    ),
    RunnerAnchor(
        "runner-model-call", MODEL_RUNNER_PY, 2351,
        "model_output = self.model(**model_inputs)",
        "the eager model forward (the piecewise path is run_pw_graph above it, the FULL "
        "cudagraph path run_fullgraph earlier in execute_model)",
    ),
    RunnerAnchor(
        "runner-finish-forward", MODEL_RUNNER_PY, 2353,
        "self.kv_connector.finish_forward()",
        "the connector callback right after the forward: the sketch's trigger point for "
        "the Stage II pass (a new take_prophetkv_stage2() hook beside it)",
    ),
    RunnerAnchor(
        "runner-execute-state", MODEL_RUNNER_PY, 2381,
        "self.execute_model_state = ExecuteModelState(",
        "the hidden states stored for the sampling phase: the Stage II replacement row "
        "has to be written before this point (or before sample())",
    ),
    RunnerAnchor(
        "runner-sample-tokens", MODEL_RUNNER_PY, 2413,
        "def sample_tokens(",
        "the sampling phase of the step (called after execute_model)",
    ),
    RunnerAnchor(
        "runner-sample", MODEL_RUNNER_PY, 1822,
        "def sample(",
        "projects the logits rows and samples / runs the rejection sampler",
    ),
    RunnerAnchor(
        "runner-select-hidden", MODEL_RUNNER_PY, 1848,
        "sample_hidden_states = self.model_state.select_sample_hidden_states(",
        "the sampler's selected hidden rows = hidden_states[logits_indices]",
    ),
    RunnerAnchor(
        "states-select-hidden", MODEL_STATES_PY, 308,
        "return hidden_states[input_batch.logits_indices]",
        "select_sample_hidden_states: replacing hidden_states[logits_index] of a request "
        "with the Stage II row R-1 makes the stock sampler sample the Stage II result",
    ),
)


def verify_anchors(root, anchors: Sequence[RunnerAnchor] = ANCHORS) -> list[str]:
    """Check every anchor against a vLLM checkout at ``root`` (read-only).

    Returns the list of problems (empty: every anchor is the stripped text at
    its line and occurs exactly once in its file).
    """
    return _patch.verify_anchors(root, anchors)


def stock_slot(position: int, block_table: Sequence[int], block_size: int) -> int:
    """The slot rule of vLLM's slot-mapping kernel (block_table.py:415-422).

    ``slot = block_table[position // block_size] * block_size
    + position % block_size`` -- the absolute position picks the block, the
    request-state's block-table row gives the block number.  Same rule as
    ``slot_of`` in P3d.
    """
    if not _patch._is_int(position) or position < 0:
        raise ValueError(f"position must be a non-negative integer, got {position!r}")
    if not _patch._is_int(block_size) or block_size <= 0:
        raise ValueError(f"block_size must be a positive integer, got {block_size!r}")
    tbl = _patch._block_table_list(block_table)
    if position // block_size >= len(tbl):
        raise ValueError(
            f"position {position} needs block {position // block_size} but block_table "
            f"has {len(tbl)} entries"
        )
    b = tbl[position // block_size]
    if not _patch._is_int(b) or b < 0:
        raise ValueError(f"block_table entries must be non-negative integers, got {b!r}")
    return b * block_size + position % block_size


def stage2_step_fields(selected: Sequence[int], context_len: int, query_len: int,
                       block_table: Sequence[int], block_size: int) -> dict:
    """The row-subset batch in the runner's InputBatch field names.

    Everything ``prophetkv_vllm_patch.stage2_metadata`` returns (``rows``,
    ``runs``, ``positions``, ``seq_lens``, ``query_start_loc``,
    ``num_computed_tokens``, ``slot_mapping``, ``block_table_rows``,
    ``max_query_len``, ``max_seq_len``, ``num_tokens``, ``num_reqs``,
    ``logits_row``) plus three runner-side fields:

    * ``num_scheduled_tokens``: one ``q_len`` per run (the runs are the
      batch's "requests");
    * ``logits_indices``: ``[R - 1]`` -- only the last row (position
      C+Q-1, the query run's last row) is sampled;
    * ``query_start_loc_np``: the same offsets as ``query_start_loc`` (the
      runner keeps a CPU copy under that name).

    ``slot_mapping`` is re-checked against ``stock_slot`` (the vendored
    kernel rule).  ``selected`` is consumed once and ``block_table`` is
    listed once here, so a one-shot iterable is fine for either.
    """
    tbl = _patch._block_table_list(block_table)
    m = _patch.stage2_metadata(selected, context_len, query_len, tbl, block_size)
    slots = [stock_slot(p, tbl, block_size) for p in m["positions"]]
    if slots != m["slot_mapping"]:
        raise AssertionError("stock_slot disagrees with stage2_metadata slot_mapping")
    out = dict(m)
    out.update({
        "query_start_loc_np": list(m["query_start_loc"]),
        "num_scheduled_tokens": [r.q_len for r in m["runs"]],
        "logits_indices": [m["logits_row"]],
    })
    return out


def stage1_logits_row(query_start_loc: Sequence[int], batch_index: int,
                      query_len: int) -> int:
    """The row sampled for one request in the Stage I step.

    ``query_start_loc`` is the step's ``[num_reqs + 1]`` offsets; the
    request must own exactly ``query_len`` rows in the step (all its query
    rows in one chunk), starting at ``query_start_loc[batch_index]``.  The
    sampled row is the last one: ``query_end - 1`` with ``query_end =
    query_start_loc[batch_index + 1]`` (input_batch.py:482 with one logit
    per request).
    """
    qsl = list(query_start_loc)
    if len(qsl) < 2:
        raise ValueError(f"query_start_loc needs at least two offsets, got {qsl!r}")
    for i, v in enumerate(qsl):
        if not _patch._is_int(v) or v < 0:
            raise ValueError(f"query_start_loc entries must be non-negative ints, got {v!r}")
        if i and v < qsl[i - 1]:
            raise ValueError(f"query_start_loc must be non-decreasing, got {qsl!r}")
    if not _patch._is_int(batch_index) or not 0 <= batch_index < len(qsl) - 1:
        raise ValueError(
            f"batch_index must be in [0, {len(qsl) - 1}), got {batch_index!r}"
        )
    if not _patch._is_int(query_len) or query_len <= 0:
        raise ValueError(f"query_len must be a positive integer, got {query_len!r}")
    start, end = qsl[batch_index], qsl[batch_index + 1]
    if end - start != query_len:
        raise ValueError(
            f"request {batch_index} owns rows {start}..{end - 1} ({end - start} rows), "
            f"expected its {query_len} query rows in one chunk"
        )
    return end - 1


def select_sample_hidden_states(hidden_rows: Sequence, logits_indices: Sequence[int]) -> list:
    """Pure-Python mirror of ``select_sample_hidden_states``
    (model_states/interface.py:308): ``hidden_states[logits_indices]``."""
    out = []
    for i in logits_indices:
        if not _patch._is_int(i) or not 0 <= i < len(hidden_rows):
            raise ValueError(f"logits index {i!r} out of range for {len(hidden_rows)} rows")
        out.append(hidden_rows[i])
    return out


def stage2_step_plan(query_start_loc: Sequence[int], batch_index: int,
                     selected: Sequence[int], context_len: int, query_len: int,
                     block_table: Sequence[int], block_size: int) -> dict:
    """The complete Stage II replacement for one request in a Stage I step.

    ``query_start_loc`` and ``batch_index`` locate the request in the step's
    hidden states; ``selected`` is its ``T_p``; ``context_len`` = C, the
    prefix from the connector; ``query_len`` = Q.  Returns a dict:

    * ``stage1_rows``: ``(start, end - 1)`` rows of the request in the step;
    * ``stage1_logits_row``: the row the sampler projects for it (last query
      row, absolute position C+Q-1);
    * ``stage2``: the row-subset batch (:func:`stage2_step_fields`);
    * ``stage2_row``: the hidden row to copy (``R - 1``, also position
      C+Q-1);
    * ``sampled_position``: C+Q-1;
    * ``replacement``: ``(stage1_logits_row, stage2_row)`` -- copy
      ``stage2_hidden[stage2_row]`` into ``hidden_states[stage1_logits_row]``.
    """
    qsl = list(query_start_loc)
    row = stage1_logits_row(qsl, batch_index, query_len)
    start = qsl[batch_index]
    fields = stage2_step_fields(selected, context_len, query_len, block_table, block_size)
    last_pos = context_len + query_len - 1
    if row - start != query_len - 1:
        raise AssertionError("the Stage I logits row is not the last query row")
    if fields["positions"][fields["logits_indices"][0]] != last_pos:
        raise AssertionError("the Stage II logits row is not the last query position")
    stage2_row = fields["logits_indices"][0]
    return {
        "stage1_rows": (start, row),
        "stage1_logits_row": row,
        "stage2": fields,
        "stage2_row": stage2_row,
        "sampled_position": last_pos,
        "replacement": (row, stage2_row),
    }


def apply_replacement(hidden_rows: Sequence, step_plan: dict,
                      stage2_hidden_rows: Sequence) -> list:
    """Apply ``step_plan['replacement']`` to a copy of ``hidden_rows``.

    ``hidden_rows`` is the step's hidden states list (pure Python); the
    returned list has ``hidden_rows[stage1_logits_row]`` replaced by
    ``stage2_hidden_rows[stage2_row]``.  Then
    ``select_sample_hidden_states(out, logits_indices)`` at that request's
    logits index returns the Stage II row.
    """
    i, j = step_plan["replacement"]
    if not _patch._is_int(i) or not 0 <= i < len(hidden_rows):
        raise ValueError(f"stage1 logits row {i!r} out of range")
    if not _patch._is_int(j) or not 0 <= j < len(stage2_hidden_rows):
        raise ValueError(f"stage2 row {j!r} out of range")
    out = list(hidden_rows)
    out[i] = stage2_hidden_rows[j]
    return out
