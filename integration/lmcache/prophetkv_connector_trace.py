"""Call-sequence trace of a ProphetKV connector over a fake LMCache MP blend
server (pure Python: no torch, no vLLM / LMCache import).

What a vLLM KV connector for ProphetKV on LMCache's multiprocess blend server
sends, and in what order, written as executable code against the layout facts
of ``prophetkv_blend_layout.py``.  It is the trace scaffold for the connector
(production track P3c), not a connector: the RPCs below are modelled on the
server's handlers in ``ref/lmcache/lmcache/v1/multiprocess/modules/blend/``
closely enough to pin the order and the bounds:

1. once, at engine start: ``REGISTER_KV_CACHE`` (a paged KV instance) then
   ``CB_REGISTER_ROPE`` for that instance -- the server rejects a rope
   registration for an unregistered instance (``registration.py:104-107``),
   the registration is idempotent (``registration.py:72``) and
   ``group_to_cache`` must cover every engine group (``registration.py:118-123``).
   On Muse-Glimmer the full-attention group is NoPE (``layer_rope_theta``
   0), so its entry is ``-1``; the 39 sliding layers share cache 0.
2. per request, in ``get_num_new_matched_tokens``: ``CB_UNIFIED_LOOKUP``
   (non-blocking: ``None`` while the legs load, the caller polls;
   ``lookup.py:532-548``) and return **the largest prompt prefix** as
   externally loadable tokens (vLLM ``base.py:662-695``).  Non-prefix
   segments are not counted there.
3. per block-alloc round, while non-prefix segments exist:
   ``CB_RETRIEVE_PRE_COMPUTED(key, matches, gpu_block_ids, instance_id, ...)``
   with one block table per engine group (``retrieve.py:590-630, 878-891``).
   The scatter is all-or-nothing (``retrieve.py:747-777, 996-1009``):
   * every match starts beyond the allocation ``min(blocks * block_size)``
     over the tables -> the server defers (reason ``matches_beyond_alloc``,
     ``scatter_ran`` True, nothing applied): call again after the next
     allocation;
   * the allocation covers part of the match set and not all of it ->
     ``matches_straddle_alloc``, ``scatter_ran`` False: the connector
     degrades the request itself (full recompute), never raises;
   * every match fits -> scattered (``ok``); a repeated call for the same
     destination blocks -> ``already_applied``.
4. the cached context is the prefix coverage plus the applied match ranges
   (at the request's own positions); :func:`covered_context_len` gives the
   context length ``C`` a retrieve round has made usable -- the run from 0
   with no gap.  Stage I's selector loop (``prophetkv_selection.py``,
   DESIGN §8) then picks ``T_p`` and Stage II recomputes rows
   ``T_p ∪ query`` from layer 0 (:func:`stage2_rows`).

Not in the trace: the Stage I capture / Stage II attention patch in the
model, the GPU scatter itself, the REGISTER_KV_CACHE payloads, and the
prefix-leg load (prefix coverage is loaded by the prefix path, not by
``CB_RETRIEVE_PRE_COMPUTED``).

Engine groups: the trace takes the engine's ``kv_cache_groups`` from
``prophetkv_blend_layout.engine_kv_cache_groups`` (vLLM main's default
grouping: four for Muse-Glimmer -- three sliding groups of 13 layers, reach
2,047, and one full group of 13 layers, reach 0; kv_cache_planning.py:392-426)
-- ``FakeBlendServer(..., engine_groups=ENGINE_GROUPS)`` -- and passes one
block table per engine group (``gpu_block_ids`` indexed by the engine group;
LMCache's ``engine_group_idx`` is that vLLM index, kv_cache_groups.py:673).
The attention object groups of ``attention_object_groups`` (two for Glimmer:
sliding, full) stay the input of the window rules (``segmented_prefix_allowed``).
Without ``engine_groups`` the object groups stand in for the engine groups
(the earlier two-group simplification, kept for small examples).
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from typing import Optional, Sequence

try:  # imported as integration.lmcache.<module> (tests) or loaded standalone
    from . import prophetkv_blend_layout as _layout
except ImportError:  # pragma: no cover - standalone import next to the module
    import prophetkv_blend_layout as _layout  # type: ignore

__all__ = [
    "OK",
    "ALREADY_APPLIED",
    "MATCHES_BEYOND_ALLOC",
    "MATCHES_STRADDLE_ALLOC",
    "EMPTY",
    "Key",
    "Match",
    "LookupResult",
    "RetrieveReply",
    "FakeBlendServer",
    "RequestState",
    "ConnectorTrace",
    "covered_context_len",
    "stage2_rows",
]

# RetrieveReason values (retrieve.py:61-75); ``scatter_ran`` is True for
# every reason except matches_straddle_alloc.
OK = "ok"
ALREADY_APPLIED = "already_applied"
MATCHES_BEYOND_ALLOC = "matches_beyond_alloc"
MATCHES_STRADDLE_ALLOC = "matches_straddle_alloc"
EMPTY = "empty"  # trace convention: retrieve called with no matches


def _is_int(x) -> bool:
    return isinstance(x, int) and not isinstance(x, bool)


def _table_list(block_ids, num_groups: int) -> tuple:
    """Validate ``gpu_block_ids``: one list of block ids per engine group
    (the engine's ``kv_cache_groups``: ``num_groups`` = the engine groups; extra
    tables after the model's engine groups are kept but not staged)."""
    if not isinstance(block_ids, (list, tuple)) or len(block_ids) < num_groups:
        raise ValueError(
            f"CB retrieve: kernel group {num_groups - 1} maps to engine group "
            f"{num_groups - 1}, but only "
            f"{len(block_ids) if isinstance(block_ids, (list, tuple)) else 0} "
            f"block table(s) were provided."
        )
    out = []
    for gi, table in enumerate(block_ids):
        if not isinstance(table, (list, tuple)) or not all(
            _is_int(b) and b >= 0 for b in table
        ):
            raise ValueError(f"block table {gi} must be a list of non-negative block ids")
        out.append(tuple(table))
    return tuple(out)


@dataclass(frozen=True)
class Key:
    """The fields of LMCache's ``IPCCacheServerKey`` the trace uses
    (``lmcache/v1/common/custom_types.py:51-85``): the token range
    ``[start, end)`` of one request."""

    request_id: str
    model_name: str
    world_size: int
    start: int
    end: int

    def __post_init__(self) -> None:
        if not _is_int(self.start) or self.start < 0:
            raise ValueError(f"key.start must be a non-negative integer, got {self.start!r}")
        if not _is_int(self.end) or self.end < self.start:
            raise ValueError(
                f"key.end must be an integer >= start ({self.start}), got {self.end!r}"
            )


@dataclass(frozen=True)
class Match:
    """A matched token range (``CBMatchResult``): the query range
    ``[cur_st, cur_ed)`` found at ``[old_st, old_ed)`` of the stored
    sequence.  ``old_st`` / ``old_ed`` default to the same positions
    (unshifted)."""

    cur_st: int
    cur_ed: int
    old_st: Optional[int] = None
    old_ed: Optional[int] = None

    def __post_init__(self) -> None:
        if not (_is_int(self.cur_st) and _is_int(self.cur_ed)) or not (
            0 <= self.cur_st < self.cur_ed
        ):
            raise ValueError(
                f"match cur range must be integers with 0 <= cur_st < cur_ed, got "
                f"({self.cur_st!r}, {self.cur_ed!r})"
            )
        old_st = self.cur_st if self.old_st is None else self.old_st
        old_ed = self.cur_ed if self.old_ed is None else self.old_ed
        if not (_is_int(old_st) and _is_int(old_ed)) or not (0 <= old_st < old_ed):
            raise ValueError(
                f"match old range must be integers with 0 <= old_st < old_ed, got "
                f"({old_st!r}, {old_ed!r})"
            )
        if old_ed - old_st != self.cur_ed - self.cur_st:
            raise ValueError(
                f"match old range [{old_st}, {old_ed}) and cur range "
                f"[{self.cur_st}, {self.cur_ed}) differ in length"
            )
        object.__setattr__(self, "old_st", old_st)
        object.__setattr__(self, "old_ed", old_ed)


@dataclass(frozen=True)
class LookupResult:
    """Resolved ``CB_UNIFIED_LOOKUP`` payload (``CBUnifiedLookupResult``):
    the contiguous prefix coverage in tokens, the non-prefix matched ranges
    (in ``cur_st`` order, already prefetched) and the segmented-prefix
    ranges (always empty when a prefix group is windowed)."""

    prefix_coverage_tokens: int
    non_prefix_segments: tuple = ()
    segmented_prefix_segments: tuple = ()

    def __post_init__(self) -> None:
        if not _is_int(self.prefix_coverage_tokens) or self.prefix_coverage_tokens < 0:
            raise ValueError(
                "prefix_coverage_tokens must be a non-negative integer, got "
                f"{self.prefix_coverage_tokens!r}"
            )
        for field in ("non_prefix_segments", "segmented_prefix_segments"):
            segs = tuple(getattr(self, field))
            if not all(isinstance(m, Match) for m in segs):
                raise ValueError(f"{field} must contain Match values")
            object.__setattr__(self, field, tuple(sorted(segs, key=lambda m: m.cur_st)))


@dataclass(frozen=True)
class RetrieveReply:
    """Reply of ``CB_RETRIEVE_PRE_COMPUTED``.  On the wire the handler
    returns ``(handle, scatter_ran)`` (``retrieve.py:590-630``); ``reason``
    (the server-side ``RetrieveReason``) and ``applied`` (the match ranges
    this call wrote) are the trace's record of what happened."""

    handle: bytes
    scatter_ran: bool
    reason: str
    applied: tuple = ()


class FakeBlendServer:
    """A stand-in for LMCache's MP blend server side, enough to enforce the
    contract a connector must satisfy:

    * ``register_kv_cache`` (REGISTER_KV_CACHE) must precede
      ``cb_register_rope`` (``registration.py:104-107``); the rope
      registration is idempotent and ``group_to_cache`` must cover every
      engine group (``registration.py:118-123``);
    * ``cb_unified_lookup`` returns ``None`` for the first
      ``polls_before_result`` calls, then the seeded result
      (``lookup.py:532-548``);
    * ``cb_retrieve_pre_computed`` requires a rope registration
      (``retrieve.py:638-640``) and scatters all-or-nothing against the
      smallest block table (``retrieve.py:747-777, 996-1009``).

    ``groups`` are the attention object groups (the window rules);
    ``engine_groups`` are the engine's ``kv_cache_groups`` (one block table
    and one ``group_to_cache`` entry each; default: the object groups).
    Every RPC call is appended to ``calls`` as ``(name, payload)``.
    """

    def __init__(self, groups, chunk_tokens: int, tokens_per_block: int = 16,
                 polls_before_result: int = 1, engine_groups=None):
        if not isinstance(groups, (list, tuple)) or not groups:
            raise ValueError("groups must be a non-empty list from attention_object_groups")
        for i, g in enumerate(groups):
            if not isinstance(g, dict) or g.get("gid") != i or "num_chunks_in_sw" not in g:
                raise ValueError(
                    f"groups[{i}] is not an attention object group with gid {i}"
                )
        if engine_groups is None:
            # the earlier simplification: the attention object groups stand
            # in for the engine groups (one block table each)
            engine_groups = groups
        if not isinstance(engine_groups, (list, tuple)) or not engine_groups:
            raise ValueError(
                "engine_groups must be a non-empty list (engine_kv_cache_groups)"
            )
        for i, g in enumerate(engine_groups):
            if not isinstance(g, dict) or g.get("gid") != i:
                raise ValueError(
                    f"engine_groups[{i}] is not an engine group dict with gid {i}"
                )
            if "num_chunks_in_sw" not in g and (
                g.get("kind") not in ("sliding", "full")
                or not _is_int(g.get("sliding_window_reach"))
                or g["sliding_window_reach"] < 0
            ):
                raise ValueError(
                    f"engine_groups[{i}] needs kind 'sliding' or 'full' and a "
                    "non-negative integer sliding_window_reach "
                    "(see engine_kv_cache_groups)"
                )
        if not _is_int(chunk_tokens) or chunk_tokens <= 0:
            raise ValueError(f"chunk_tokens must be a positive integer, got {chunk_tokens!r}")
        if not _is_int(tokens_per_block) or tokens_per_block <= 0:
            raise ValueError(
                f"tokens_per_block must be a positive integer, got {tokens_per_block!r}"
            )
        if not _is_int(polls_before_result) or polls_before_result < 0:
            raise ValueError(
                f"polls_before_result must be a non-negative integer, got {polls_before_result!r}"
            )
        self.groups = [dict(g) for g in groups]
        self.num_groups = len(self.groups)
        self.engine_groups = [dict(g) for g in engine_groups]
        self.num_engine_groups = len(self.engine_groups)
        self.chunk_tokens = chunk_tokens
        self.tokens_per_block = tokens_per_block
        self.polls_before_result = polls_before_result
        self.calls: list[tuple[str, dict]] = []
        self.replies: list[RetrieveReply] = []
        self.instances: dict[int, dict] = {}
        self._backing: dict[str, LookupResult] = {}
        self._polls: dict[str, int] = {}
        self._applied: dict[str, set] = {}

    # ------------------------------------------------------------ lookups
    def call_names(self) -> list[str]:
        """The RPC names in call order."""
        return [name for name, _ in self.calls]

    def seed_request(self, request_id: str, prefix_coverage_tokens: int,
                     non_prefix_segments: Sequence[Match] = (),
                     segmented_prefix_segments: Sequence[Match] = ()) -> None:
        """What the store holds for one request: its contiguous prefix
        coverage and its non-prefix matched ranges."""
        seg = tuple(non_prefix_segments)
        sseg = tuple(segmented_prefix_segments)
        if sseg and not _layout.segmented_prefix_allowed(self.groups):
            raise ValueError(
                "segmented_prefix_segments is non-empty but a prefix group is "
                "windowed: the segmented-prefix leg is forced off "
                "(blend/lookup.py:569-579)"
            )
        self._backing[request_id] = LookupResult(prefix_coverage_tokens, seg, sseg)

    # --------------------------------------------------------------- RPCs
    def register_kv_cache(self, instance_id: int) -> None:
        if not _is_int(instance_id) or instance_id < 0:
            raise ValueError(f"instance_id must be a non-negative integer, got {instance_id!r}")
        self.calls.append(("REGISTER_KV_CACHE", {"instance_id": instance_id}))
        self.instances[instance_id] = {"rope": None}

    def cb_register_rope(self, instance_id: int, cos_sin_caches_ipc=(), head_size: int = 128,
                         is_neox_style: bool = True, group_to_cache=(),
                         group_rot=(), group_head_size=(), kv_quant: str = "") -> None:
        if instance_id not in self.instances:
            raise ValueError(
                f"Instance {instance_id} has no paged KV cache registered; "
                "send REGISTER_KV_CACHE before CB_REGISTER_ROPE."
            )
        group_to_cache = list(group_to_cache)
        if group_to_cache:
            if min(group_to_cache) < -1 or max(group_to_cache) >= len(cos_sin_caches_ipc):
                raise ValueError(
                    f"group_to_cache {group_to_cache} contains indices outside "
                    f"[-1, {len(cos_sin_caches_ipc)}) for the sent cache(s)."
                )
            max_eg_idx = self.num_engine_groups - 1
            if len(group_to_cache) <= max_eg_idx:
                raise ValueError(
                    f"group_to_cache covers {len(group_to_cache)} engine group(s) "
                    f"but the registered model has engine groups up to index {max_eg_idx}."
                )
        if kv_quant and kv_quant not in ("fp8_e4m3", "fp8_e5m2"):
            raise ValueError(
                f"kv_quant={kv_quant!r}: expected one of ['fp8_e4m3', 'fp8_e5m2'] or ''."
            )
        self.instances[instance_id]["rope"] = {
            "head_size": head_size, "is_neox_style": is_neox_style,
            "group_to_cache": group_to_cache, "kv_quant": kv_quant,
        }
        self.calls.append(("CB_REGISTER_ROPE", {
            "instance_id": instance_id,
            "head_size": head_size,
            "is_neox_style": is_neox_style,
            "group_to_cache": group_to_cache,
            "num_caches": len(cos_sin_caches_ipc),
            "kv_quant": kv_quant,
        }))

    def cb_unified_lookup(self, key: Key, tp_size: int = 1,
                          engine_id: Optional[str] = None) -> Optional[LookupResult]:
        if not isinstance(key, Key):
            raise ValueError("key must be a Key")
        self.calls.append(("CB_UNIFIED_LOOKUP", {
            "request_id": key.request_id, "tp_size": tp_size, "engine_id": engine_id,
        }))
        seen = self._polls.get(key.request_id, 0)
        self._polls[key.request_id] = seen + 1
        if seen < self.polls_before_result:
            return None
        return self._backing.get(key.request_id, LookupResult(0))

    def cb_retrieve_pre_computed(self, key: Key, matches: Sequence[Match], block_ids,
                                 instance_id: int,
                                 event_ipc_handle: bytes = b"") -> RetrieveReply:
        if not isinstance(key, Key):
            raise ValueError("key must be a Key")
        if instance_id not in self.instances:
            raise ValueError(f"Instance {instance_id} is not registered for paged KV cache")
        if self.instances[instance_id]["rope"] is None:
            raise ValueError(
                f"Instance {instance_id} has no CB rope state; "
                "send CB_REGISTER_ROPE before CB_RETRIEVE_PRE_COMPUTED."
            )
        tables = _table_list(block_ids, self.num_engine_groups)
        matches = list(matches)
        if not all(isinstance(m, Match) for m in matches):
            raise ValueError("matches must contain Match values")
        matches.sort(key=lambda r: r.cur_st)
        self.calls.append(("CB_RETRIEVE_PRE_COMPUTED", {
            "request_id": key.request_id,
            "matches": tuple((m.cur_st, m.cur_ed) for m in matches),
            "block_ids": tables,
            "instance_id": instance_id,
        }))
        reply = self._scatter(key, matches, tables)
        self.replies.append(reply)
        return reply

    def _scatter(self, key: Key, matches: list[Match], tables: tuple) -> RetrieveReply:
        if not matches:
            return RetrieveReply(b"", True, EMPTY)
        tpb = self.tokens_per_block
        staged = tables[:self.num_engine_groups]

        def dest(r: Match) -> tuple:
            # the destination blocks this range writes into, over the staged
            # tables (retrieve.py:707-737)
            return tuple(b for table in staged
                         for b in table[r.cur_st // tpb : (r.cur_ed - 1) // tpb + 1])

        applied = self._applied.setdefault(key.request_id, set())
        pending = [r for r in matches
                   if (r.cur_st, r.cur_ed, dest(r)) not in applied]
        if not pending:
            return RetrieveReply(b"", True, ALREADY_APPLIED)
        slot_bound = min(len(table) * tpb for table in staged)  # retrieve.py:996-999
        if any(r.cur_ed > slot_bound for r in pending):
            if all(r.cur_st >= slot_bound for r in pending):
                return RetrieveReply(b"", True, MATCHES_BEYOND_ALLOC)
            # some match starts inside the allocation and ends past it, or
            # the allocation covers one match and not another: fail, never
            # a partial scatter (retrieve.py:763-777)
            return RetrieveReply(b"", False, MATCHES_STRADDLE_ALLOC)
        for r in pending:
            applied.add((r.cur_st, r.cur_ed, dest(r)))
        return RetrieveReply(b"evt", True, OK,
                             tuple((r.cur_st, r.cur_ed) for r in pending))


@dataclass
class RequestState:
    """Per-request state the connector stub keeps."""

    request_id: str
    key: Key
    lookup: LookupResult
    external_tokens: int = 0
    block_ids: Optional[tuple] = None
    applied: tuple = ()
    degraded: bool = False
    done: bool = False


class ConnectorTrace:
    """A KVConnectorBase_V1-shaped stub over a :class:`FakeBlendServer`.

    The methods are named after the vLLM v1 connector hooks they stand for
    (``ref/vllm/.../kv_connector/v1/base.py``): :meth:`register` is the
    engine-start registration, :meth:`get_num_new_matched_tokens` the
    scheduler-side query, :meth:`update_state_after_alloc` the allocation
    update and :meth:`start_load_kv` the worker-side load step.
    """

    def __init__(self, server: FakeBlendServer, instance_id: int = 0, tp_size: int = 1,
                 engine_id: Optional[str] = None, model_name: str = "muse-glimmer",
                 world_size: int = 1, num_rope_caches: int = 1, head_size: int = 128,
                 is_neox_style: bool = True, group_to_cache=None, kv_quant: str = ""):
        if not isinstance(server, FakeBlendServer):
            raise ValueError("server must be a FakeBlendServer")
        if not _is_int(instance_id) or instance_id < 0:
            raise ValueError(f"instance_id must be a non-negative integer, got {instance_id!r}")
        if not _is_int(num_rope_caches) or num_rope_caches <= 0:
            raise ValueError(
                f"num_rope_caches must be a positive integer, got {num_rope_caches!r}"
            )
        self.server = server
        self.instance_id = instance_id
        self.tp_size = tp_size
        self.engine_id = engine_id
        self.model_name = model_name
        self.world_size = world_size
        self.num_rope_caches = num_rope_caches
        self.head_size = head_size
        self.is_neox_style = is_neox_style
        self.group_to_cache = [] if group_to_cache is None else list(group_to_cache)
        self.kv_quant = kv_quant
        self.requests: dict[str, RequestState] = {}

    def register(self) -> None:
        """Engine start: REGISTER_KV_CACHE then CB_REGISTER_ROPE, once."""
        self.server.register_kv_cache(self.instance_id)
        self.server.cb_register_rope(
            self.instance_id,
            cos_sin_caches_ipc=[None] * self.num_rope_caches,
            head_size=self.head_size,
            is_neox_style=self.is_neox_style,
            group_to_cache=self.group_to_cache,
            kv_quant=self.kv_quant,
        )

    def get_num_new_matched_tokens(self, request_id: str, num_tokens: int,
                                   num_computed_tokens: int = 0) -> tuple[int, bool]:
        """vLLM contract (base.py:662-695): the number of tokens that can be
        loaded from the external cache beyond ``num_computed_tokens``, as the
        **largest prompt prefix** only; ``(0, False)`` when none.

        Polls CB_UNIFIED_LOOKUP until the server returns a result (the
        non-blocking RPC: the first call submits, later calls poll).  A
        second call for the same request reuses the stored lookup (no
        second RPC).
        """
        if not _is_int(num_tokens) or num_tokens <= 0:
            raise ValueError(f"num_tokens must be a positive integer, got {num_tokens!r}")
        if not _is_int(num_computed_tokens) or num_computed_tokens < 0:
            raise ValueError(
                f"num_computed_tokens must be a non-negative integer, got {num_computed_tokens!r}"
            )
        st = self.requests.get(request_id)
        if st is None:
            key = Key(request_id, self.model_name, self.world_size, 0, num_tokens)
            while True:
                result = self.server.cb_unified_lookup(key, self.tp_size, self.engine_id)
                if result is not None:
                    break
            if result.prefix_coverage_tokens > num_tokens:
                raise ValueError(
                    f"lookup prefix coverage {result.prefix_coverage_tokens} exceeds "
                    f"the prompt ({num_tokens} tokens)"
                )
            for m in result.non_prefix_segments + result.segmented_prefix_segments:
                if m.cur_ed > num_tokens:
                    raise ValueError(
                        f"lookup segment [{m.cur_st}, {m.cur_ed}) exceeds the "
                        f"prompt ({num_tokens} tokens)"
                    )
            st = RequestState(request_id, key, result)
            self.requests[request_id] = st
        elif st.key.end != num_tokens:
            raise ValueError(
                f"request {request_id}: num_tokens changed from {st.key.end} to {num_tokens}"
            )
        external = max(0, st.lookup.prefix_coverage_tokens - num_computed_tokens)
        st.external_tokens = external
        if external == 0:
            return (0, False)  # vLLM: load_kv_async must be False when 0
        return (external, True)

    def update_state_after_alloc(self, request_id: str, block_ids,
                                 num_external_tokens: int) -> None:
        """vLLM hook after a block allocation (base.py:716-739; may be
        called again when more blocks are allocated).  Stores the request's
        current block tables, one list per engine group."""
        st = self.requests.get(request_id)
        if st is None:
            raise ValueError(f"unknown request {request_id}")
        if not _is_int(num_external_tokens) or num_external_tokens < 0:
            raise ValueError(
                f"num_external_tokens must be a non-negative integer, got {num_external_tokens!r}"
            )
        st.block_ids = _table_list(block_ids, self.server.num_engine_groups)

    def start_load_kv(self, request_id: str) -> Optional[RetrieveReply]:
        """Worker-side load step for one block-alloc round.

        Sends CB_RETRIEVE_PRE_COMPUTED with the request's current block
        tables while it has non-prefix matches to scatter.  All-or-nothing
        handling: ``ok`` records the applied ranges and finishes the request
        when every match is applied; ``already_applied`` finishes it; a
        deferral (``matches_beyond_alloc``) keeps the request waiting for
        the next allocation; ``matches_straddle_alloc`` (``scatter_ran``
        False) degrades it to full recompute.  Returns the reply, or None
        when nothing is sent.
        """
        st = self.requests.get(request_id)
        if st is None:
            raise ValueError(f"unknown request {request_id}")
        if st.degraded or st.done:
            return None
        matches = st.lookup.non_prefix_segments
        if not matches:
            st.done = True
            return None
        if st.block_ids is None:
            raise RuntimeError("no blocks allocated: call update_state_after_alloc first")
        reply = self.server.cb_retrieve_pre_computed(
            st.key, matches, [list(t) for t in st.block_ids], self.instance_id, b""
        )
        if reply.reason == OK:
            st.applied = tuple(st.applied) + tuple(reply.applied)
            if len(st.applied) == len(matches):
                st.done = True
        elif reply.reason == ALREADY_APPLIED:
            st.done = True
        elif reply.reason == MATCHES_STRADDLE_ALLOC:
            st.degraded = True
        # MATCHES_BEYOND_ALLOC: nothing applied; wait for the next allocation
        return reply


def covered_context_len(prefix_tokens: int,
                        applied: Sequence[tuple[int, int]] = ()) -> int:
    """The cached context length ``C`` after the retrieve rounds.

    The context the connector can treat as cached is the loaded prefix
    ``[0, prefix_tokens)`` plus the match ranges applied so far at the
    request's own positions (``RequestState.applied``: the
    ``RetrieveReply.applied`` ranges of each ``ok`` round, appended by
    ``start_load_kv``).  Stage I's selector runs over every context column
    ``0..C-1``, so the usable context is the run from 0: the largest ``C``
    such that every position in ``[0, C)`` is covered by the prefix or by an
    applied range.  A range that starts beyond the covered run does not
    extend it (the gap ends the context); overlapping or touching ranges do.
    ``applied`` is an iterable of ``(start, end)`` pairs (not a Mapping,
    str or bytes).
    """
    if not _is_int(prefix_tokens) or prefix_tokens < 0:
        raise ValueError(
            f"prefix_tokens must be a non-negative integer, got {prefix_tokens!r}"
        )
    if (isinstance(applied, (str, bytes, Mapping))
            or not isinstance(applied, Iterable)):
        raise ValueError("applied must be an iterable of (start, end) ranges")
    ranges = []
    for r in applied:
        if not isinstance(r, (tuple, list)) or len(r) != 2:
            raise ValueError(f"applied ranges must be (start, end) pairs, got {r!r}")
        a, b = r
        if not (_is_int(a) and _is_int(b)) or not (0 <= a < b):
            raise ValueError(
                f"applied range must have integers 0 <= start < end, got {r!r}"
            )
        ranges.append((a, b))
    c = prefix_tokens
    for a, b in sorted(ranges):
        if a > c:
            break
        if b > c:
            c = b
    return c


def stage2_rows(selected: Sequence[int], context_len: int, query_len: int) -> dict:
    """ProphetKV Stage II row set for ``context_len`` cached context tokens
    and ``query_len`` query tokens.

    ``selected`` is ``T_p`` (the selector's context indices, strictly
    increasing, each ``< context_len``).  Stage II recomputes rows
    ``T_p ∪ query`` (query rows at absolute positions ``context_len ..
    context_len + query_len - 1``) from layer 0; the other context rows keep
    the cached KV (``prophetkv/hf_engine.py::_partial_forward``).
    """
    if not _is_int(context_len) or context_len < 0:
        raise ValueError(f"context_len must be a non-negative integer, got {context_len!r}")
    if not _is_int(query_len) or query_len <= 0:
        raise ValueError(f"query_len must be a positive integer, got {query_len!r}")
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
    query_rows = list(range(context_len, context_len + query_len))
    rows = sel + query_rows
    return {
        "rows": rows,
        "n_rows": len(rows),
        "selected": len(sel),
        "query_rows": query_rows,
        "cached_rows": context_len - len(sel),
    }
