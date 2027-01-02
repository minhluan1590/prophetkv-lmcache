# Replacing CacheBlend's HKVD selection in LMCache with ProphetKV

Status of this directory: **the selection math is implemented and unit-tested
(`prophetkv_selection.py`, `tests/test_lmcache_selection.py`); the patch below
is a design + diff sketch, not run inside a live vLLM/LMCache process** (no
vLLM + LMCache blend stack can run on our test machine — see `docs/FINDINGS.md`
§3). The algorithm itself is validated end-to-end by the HuggingFace engine in
`prophetkv/hf_engine.py`.

## 1. What is replaced

The only public CacheBlend token-selection code in LMCache today is the legacy
in-process blender: `LMCBlender.process_qkv`, LMCache v0.5.0
`lmcache/v1/compute/blend/blender.py:89-114` (identical code in
`LMCache_inprocess`, `lmcache/inprocess/v1/compute/blend/blender.py:92-117`):

```python
        q, k = attn_layer.rotary_emb(self.metadata.positions, q, k)

        if layer_id in self.common_metadata.check_layers:
            diff_k = torch.sum(
                (k.to(torch.float32) - old_k.to(torch.float32)) ** 2, dim=[1]
            )
            total_len = diff_k.shape[0]
            topk_num = int(total_len * self.common_metadata.recomp_ratios[0])
            topk_num = max(topk_num, 1)
            top_indices = torch.topk(diff_k, k=topk_num).indices
            top_indices, _ = torch.sort(top_indices)
            k, v = k[top_indices], v[top_indices]
            q = q[top_indices]
            residual = residual[top_indices]
            self.metadata.imp_indices = top_indices
            self.metadata.positions = self.metadata.positions[top_indices]
            attn_output = attn_output[:topk_num]
            attn_metadata.update_from_top_indices(top_indices)

        if self.metadata.imp_indices is not None:
            old_k[self.metadata.imp_indices] = k
            old_v[self.metadata.imp_indices] = v
            return q, old_k, old_v, residual, attn_output, attn_metadata
```

The machinery around it — restricting rows to `top_indices`, `imp_indices`,
`update_from_top_indices`, `old_k[imp_indices] = k` — is the same for
ProphetKV; only *how `top_indices` is chosen* changes.

## 2. What ProphetKV changes

Today: one check layer scores tokens by `||k_new - k_cached||^2` and keeps the
top `recomp_ratio` of the whole sequence (suffix included).

ProphetKV:

1. **Stage I (new pass):** query tokens only, through **all** layers, against
   the cached context KV. Per layer, `alpha_l(t)` = mean over heads and query
   tokens of the softmax of `q_query · k_ctx^T / sqrt(d)` over the context
   keys (`prophetkv_selection.ProphetKVSelector.update`).
2. **Fuse** `alpha_bar(t) = mean_l alpha_l(t)` (Eq. 7) and take one global
   top-`p` set `T_p` (`ProphetKVSelector.finalize`, same `select_top_p` as the
   HF engine).
3. **Stage II:** rows `T_p ∪ query`; the existing `imp_indices` machinery
   above consumes that set unchanged.

The check layer becomes a set-application point, not a scoring point:

```python
# in process_qkv (sketch; the two branches see different row layouts)
# Stage I branch: the engine runs this layer on QUERY TOKENS ONLY, so q, k,
# v, residual are all query-length tensors; old_k is the cached context KV
# (context-length), which is what the selector scores.
if self.prophetkv is not None and self.prophetkv.query_pass:
    self.selector.update(q, old_k)                     # q: [Q, ...]; old_k: [C, ...]
    return q, k, v, residual, attn_output, attn_metadata   # query rows, no selection

# Stage II branch: full prompt-length tensors; the selection is already fixed
if layer_id == self.common_metadata.check_layers[0] and self.prophetkv is not None:
    top_indices = self.selector.finalize()              # sorted CONTEXT indices, |T| = floor(p*C)
    top_indices = torch.cat([top_indices, self.prophetkv.query_rows]).sort().values
    # ... same restriction block as the code above, without the HKVD lines
```

`recomp_ratio` = ProphetKV's `p` (Algorithm 1); `check_layers[0]` is the layer
from which the partial rows start in the current engine (CacheBlend default 1;
ProphetKV's split is instead "Stage I every layer → Stage II every layer", so
the check layer only decides from where the cached `old_k` begins to be
scattered; the selection itself is fixed for all layers, as Algorithm 1
requires).

## 3. The engine change Stage I needs

The in-process layerwise engine (`LMCBaseModel.compute_layer`, v0.5.0
`lmcache/v1/compute/models/base.py`) runs one forward over all prompt tokens:
`embed -> per layer: qkv_proj, blend.process_qkv, attention, o_proj, mlp`.
It has no "query tokens only against cached KV" pass, so the patch has to add
one. Sketch:

```
def query_pass(query_ids, query_positions, num_layers):
    h = embed(query_ids)                        # [Q, hidden]
    for layer_id in range(num_layers):
        # same per-layer cache load the blend loop does:
        retrieve_layer(...)                     # fills gpu_connector for layer_id
        old_k, old_v = gpu_connector.get_kv(layer_id)      # cached context KV
        # this layer for the query rows only, attending to [old_k ; query k]:
        q, k, v = qkv_proj(layer.input_layernorm(h))
        q, k = rotary_emb(query_positions, q, k)
        selector.update(q, old_k)               # Stage I alpha_l
        attn_out = attention(q_rows, cat(old_k, k), cat(old_v, v), causal-within-query)
        h = h + o_proj(attn_out)                # residual + mlp as in compute_layer
        h = h + mlp(post_attention_layernorm(h))
    T = selector.finalize()
    return T
```

What is reused from the existing engine: the per-layer `retrieve_layer` /
`gpu_connector.get_kv` path (already called inside `process_qkv`), the layer
modules and `qkv_proj`, `rotary_emb`, `o_proj`, `mlp`, layer norms, and the
post-check "rows attend to the full cache" attention path
(`lmc_attn_layers[idx].forward_contiguous` + `attn_metadata.update_from_top_indices`,
exactly what the existing `imp_indices` branch does). What is new: a second,
much shorter forward over the query rows (cost `O(|Q|·C)` per layer instead of
`O(C^2)`), and passing `query_rows` (the query span indices in the prompt) to
the blender.

The HF reference engine (`prophetkv/hf_engine.py`, `query_pass` +
`_partial_forward`) is the executable version of this same split.

## 4. The current MP path (LMCache 0.5.8+ / vLLM main)

Current LMCache has no in-tree selection code (see `docs/FINDINGS.md` §1):

* `lmcache server --engine-type blend` does chunk matching, lookup/prefetch,
  re-RoPE, scatter, store — no scoring.
* the client is the private vLLM plugin `lmcache_cacheblend` (`CBKVConnector`,
  config `cb.check_layer`, `cb.recomp_ratio`), whose forward is
  `FULL_RECOMP -> CHECK -> PARTIAL`.

For the MP path the same scorer would sit in that plugin's `CHECK` hook:
capture per-layer query→context attention during the full-recompute forward
(or compute the `q_query · k_ctx^T` rows in the attention shim), feed
`ProphetKVSelector.update(q, k_ctx)` per layer, call `finalize()` once and use
the resulting row set for the PARTIAL layers. The LMCache server needs no
wire change: it scatters whatever `cb_match_result` ranges the plugin sends,
the per-token selection happens in the worker.

## 5. Files

* `prophetkv_selection.py` — `ProphetKVSelector` (Stage I accumulation +
  Eq. 7 fusion + top-p, with an optional per-layer sliding window and query
  positions, §8). Pure torch, standalone (no `prophetkv` or LMCache
  import; `finalize()` inlines the top-p rule). One instance per request;
  `reset()` clears the accumulation to reuse the object. Tested
  (`tests/test_lmcache_selection.py`, 21 tests: GQA/MQA head mapping, layer
  mean, top-p edges, empty context, reset, sliding windows and query
  positions against a row-by-row reference and against the engine).
* `../../tests/test_lmcache_selection.py` — unit tests, incl. equivalence of
  the context-only softmax with the renormalised full attention and the
  subprocess import check from `/`.
* `patches/process_qkv_prophetkv.patch` — unified diff sketch against LMCache
  v0.5.0 `lmcache/v1/compute/blend/blender.py` (fixture:
  `tests/fixtures/lmcache_v050_blender.py`, upstream Apache-2.0 source):
  the selector import + three attributes, a `prophetkv_query_pass` branch
  (Stage I `update(q, old_k)` per layer), and at the check layer
  `selector.finalize() ∪ prophetkv_query_rows` in place of the HKVD lines.
  `tests/test_lmcache_patch.py` applies it with `patch -p1` and checks the
  result is valid Python. Sketch only: the engine must add the query pass
  (§3) and the caller sets the attributes; not run in a live LMCache.
* `../../tests/test_lmcache_blender_sim.py` — fake-metadata simulation of the
  v0.5.0 `process_qkv` call pattern on LMCache's flat layouts: the legacy HKVD
  path (top-k over all rows incl. the query rows) and the ProphetKV path
  (Stage I `update` per layer, then `T_p ∪ query_rows` at the check layer,
  same scatter / `update_from_top_indices`).
* `prophetkv_blend_layout.py` — hybrid layout facts for the MP blend path
  (§9): attention object groups, prefix lock windows (clamped to the key's
  chunk range), blend prefetch windows, segmented-prefix gate, scatter
  bound.  Pure Python (no torch / LMCache import).  Tested in
  `tests/test_lmcache_blend_layout.py` (10 tests).
* `prophetkv_connector_trace.py` — the connector call sequence over a fake
  MP blend server built on those facts (§10): `FakeBlendServer`,
  `ConnectorTrace`, `stage2_rows`, `covered_context_len`.  Pure Python.
  Tested in `tests/test_lmcache_connector_trace.py` (16 tests).

## 6. What is *not* done here

* The patch sketch (`patches/process_qkv_prophetkv.patch`) is against the
  v0.5.0 `process_qkv` excerpt only, not a complete change set for a specific
  LMCache commit: the in-process engine itself has to grow the query pass
  (§3) and the caller has to set the selector attributes, and neither can be
  exercised without a vLLM build compatible with LMCache in-process blending
  (vLLM pins lmcache 0.5.8 in main; the old in-process path pins torch 2.2.1 /
  vLLM 0.4.1-era kernels that do not target sm_120).
* The position correction of cached keys (`rotary_emb` on `old_k`) is assumed
  to be what the engine already gives `process_qkv` — in v0.5.0 the blender
  applies `attn_layer.rotary_emb(self.metadata.positions, q, k)` to the fresh
  `q, k` and `old_k` comes back from the gpu connector already re-positioned.
  Check this against the exact LMCache commit you patch.

## 7. Update (1 Jan 2027): the MP blend RPCs and the vLLM v1 connector

`docs/FINDINGS.md` §6 records what the MP blend server
(`lmcache/v1/multiprocess/modules/blend/`: `CB_UNIFIED_LOOKUP`,
`CB_RETRIEVE_PRE_COMPUTED`, `CB_REGISTER_ROPE`, ...) and the vLLM v1 KV
connector API offer for a hybrid sliding-window model:

* the MP blend server has per-window attention object groups and a
  connector-private aux group; the blend leg reads attention groups + aux and
  never recurrent state;
* the vLLM v1 connector contract (`get_num_new_matched_tokens`) accepts only a
  contiguous prompt prefix as externally loaded tokens: a connector can
  express "context `0..C-1` is cached, run the rest", not a partial
  recomputation of rows `T_p ∪ query` (vLLM's related range-load / whole-SWA-
  window API and the opt-in SWA bounded replay — a fixed trailing window —
  neither recompute an arbitrary row subset; FINDINGS §6.2).  Stage I
  (query-only pass) and Stage II
  (`T_p ∪ query` rows) therefore need an attention / model patch on top of the
  connector;
* the LMCache SGLang integration has no blend path.

## 8. P3 (round 78): Stage I scoring for the hybrid Glimmer layout

`ProphetKVSelector.update(q_query, k_context, window=None,
query_positions=None)` takes a sliding-window layer's window and the query
rows' positions (default `C..C+Q-1`, context columns at `0..C-1`):

* a query row at position `p` attends context column `t` iff `t <= p` and,
  with a window, `t > p - window` — the reference engine's rule
  (`BlendEngine._window_allow`).  The row's softmax runs over its allowed
  context columns only, and a row with none contributes 0 (no NaN);
* a NoPE layer (`layer_rope_theta` 0) needs nothing in the selector: the
  caller passes that layer's q and k as the layer uses them (un-rotated);
* the fused score stays the uniform mean over layers, so on Muse-Glimmer the
  39 sliding layers vote only inside the last `W - 1` = 2,047 context
  columns and the 13 global layers alone vote on the old ones (FINDINGS §7).

What the connector-side loop does, and what the attention/model patch has to
expose (`tests/test_lmcache_selection.py::TestProphetKVSelectorHybrid` runs it
on the reference engine as the oracle):

1. per layer `l`: from the query rows' hidden state (the layer's own norms,
   QKV, QK-norm, query scale and RoPE-or-NoPE as the model's forward does)
   take this layer's query projection `q`; the cached context K is the
   post-RoPE `old_k` the layer attends to (re-positioned by the server's
   retrieve, K-only re-RoPE);
2. `selector.update(q, old_k, window=layer_window)` — one call per layer;
3. the Stage I attention output of the same pass feeds the next layer
   (`h = block_update(layer, h, o_proj(attn))`), exactly `query_pass`;
4. `T = selector.finalize()` — sorted context indices, `|T| = floor(p*C)`;
5. Stage II: rows `T ∪ query` from layer 0, the cached KV elsewhere.

On the tiny Glimmer replica (`[sliding, sliding, sliding, full]` with the full
layer NoPE, window 4, C = 16, Q = 5) and on the tiny Qwen2 hybrid model the
loop's per-layer alpha equals `BlendEngine.query_pass`'s alpha to 1e-6 and
`finalize()` returns exactly the engine's `prophetkv(p=0.2)["selected"]`.

Still ahead (needs the GPU host / the private client): the vLLM connector
(RPC call order, `SupportsHMA` groups for the two windows, largest-prefix-only
contract) and the attention patch that emits the per-layer `q` / `old_k`
above; FINDINGS §6.2 records why a connector alone cannot express Stage II.

## 9. P3b (round 79): the Glimmer layout as the MP blend server sees it

`prophetkv_blend_layout.py` turns a hybrid config into the attention object
groups and the rules that bound a blend request, following `ref/lmcache`
(`kv_layer_groups.py`, `modules/lookup.py:208-209, 217-231`,
`blend/lookup.py:222-232` and `569-579`, `blend/retrieve.py:996-999` and
`1002-1009`; 14 tests in `tests/test_lmcache_blend_layout.py`).  It also
computes the engine's `kv_cache_groups` under vLLM main's default grouping
(`engine_kv_cache_groups`: four groups for Muse-Glimmer — three sliding,
one full; §14):

* **Groups.** Muse-Glimmer-1.5-30B ([sliding, sliding, sliding, full] x 13,
  window 2048): two attention object groups in object-group order — gid 0
  sliding (39 layers: 0, 1, 2, 4, 5, 6, ..., 50; `num_chunks_in_sw` = 8 at
  chunk 256, 4 at 512, 1 at 2048) and gid 1 full (13 layers: 3, 7, ..., 51;
  `num_chunks_in_sw` = -1).  Object groups bucket by the window in chunks
  (ceil(2048 / chunk)), which is what the server sees.
* **Prefix lock range.** For a prefix hit of H chunks over a key that starts
  at chunk 0 the full group locks `[0, H)`; the sliding group locks only its
  trailing window `[max(0, H - 8), H)` at chunk 256 — a 20-chunk hit (5,120
  tokens) locks chunks 12..19 of the sliding group and 0..19 of the full
  group.  The server clamps both to the key's own chunk range
  `[start_chunk, end_chunk)` (`start_chunk = key.start // chunk_size`), and
  with `hit_chunks < 0` (its "no hit boundary" branch) full groups lock the
  whole key range while windowed groups are skipped.
* **Blend prefetch.** Every blend prefetch row is forced to
  `FULL_ATTENTION_WINDOW_CHUNKS = -1`: the blend leg fetches whole matched
  chunks of the sliding group with no window trim.
* **Segmented prefix** is forced off (a prefix group is windowed).
* **Scatter bound.** A retrieve may scatter only up to
  `min(blocks * block_size)` over the request's block tables — one per
  staged kernel group of the blend read set (`blend/retrieve.py:878-891`),
  not necessarily one per object group; under HMA the sliding group's table
  is the smaller one (10 blocks x 16 against 4 blocks x 16 gives 64 slots);
  a match whose `cur_ed` exceeds it is a RuntimeError.

These are the numbers a connector for Glimmer must satisfy.  What they do
not settle is whether vLLM's scheduler allocates a request that needs a
non-prefix blend over this layout at all (the largest-prefix contract,
FINDINGS §6.2), or whether the blend retrieve plan builds on the real engine
group registration — GPU / live-engine questions (P4).

## 10. P3c (round 80): the connector call sequence over a fake MP blend server

`prophetkv_connector_trace.py` (pure Python: no torch, no vLLM / LMCache
import; 17 tests in `tests/test_lmcache_connector_trace.py`) writes down, as
executable code, what a vLLM connector sends to the LMCache MP blend server
and in what order, on top of the layout facts of §9 (`FakeBlendServer` +
`ConnectorTrace`, named after the vLLM v1 hooks they stand for):

1. **Engine start, once** — `REGISTER_KV_CACHE`, then `CB_REGISTER_ROPE`
   (a rope registration for an unregistered instance is refused,
   `registration.py:104-107`; idempotent, `registration.py:72`;
   `group_to_cache` must cover every engine group, `registration.py:118-123`).
   Glimmer's four engine groups (`engine_kv_cache_groups(GLIMMER, 2048)`,
   `ENGINE_GROUPS` in the tests): `group_to_cache=[0, 0, 0, -1]` — the three
   sliding groups use the one cache, the full-attention group is NoPE
   (`layer_rope_theta` 0). — the sliding
   group uses the one cache, the full-attention group is NoPE
   (`layer_rope_theta` 0).
2. **`get_num_new_matched_tokens`** — `CB_UNIFIED_LOOKUP` is polled until it
   returns a result (the RPC returns `None` while the legs load,
   `lookup.py:532-548`); the connector returns the largest prompt prefix
   beyond `num_computed_tokens` as external tokens, `(0, False)` when none
   (vLLM `base.py:662-695`).  Non-prefix matches never count: with prefix 0
   and a non-prefix match the scheduler sees `(0, False)` — the trace's
   executable form of FINDINGS §6.2.
3. **Per block-alloc round** — `update_state_after_alloc` stores the
   request's block tables (one per engine group), `start_load_kv` sends
   `CB_RETRIEVE_PRE_COMPUTED` with the non-prefix matches while any is
   unapplied.  All-or-nothing against the smallest table
   (`retrieve.py:747-777, 996-1009`): every match starting beyond the bound
   -> deferred (`matches_beyond_alloc`, `scatter_ran` True, nothing
   applied), call again after the next allocation; the allocation covering
   part of the match set -> `matches_straddle_alloc`, `scatter_ran` False ->
   the connector degrades the request itself; every match fits -> `ok`.  A
   repeated call with the same destination blocks is `already_applied`; a
   reassigned block inside a matched range re-scatters that range
   (`retrieve.py:707-737`).  The Glimmer trace: C = 5,120 (20 chunks x 256),
   Q = 45, prefix 3,840, two non-prefix matches (4,096-4,608; 4,864-5,120);
   allocations giving a 960- or 1,280-token sliding-table bound defer, a
   320 x 16 = 5,120-token bound scatters.
4. **Apply step** — `stage2_rows(T_p, C, Q)` gives the Stage II row set
   `T_p ∪ query` from layer 0 (the other C − |T_p| context rows keep the
   cached KV; `prophetkv/hf_engine.py::_partial_forward`): |T_p| = 1,024 at
   p = 0.2, C = 5,120 gives 1,069 recomputed rows.

**Engine groups.** `FakeBlendServer(..., engine_groups=ENGINE_GROUPS)` takes
the engine's `kv_cache_groups` from `engine_kv_cache_groups` (§9): four for
Glimmer — three sliding groups of 13 layers (reach 2,047) and one full group
of 13 layers (reach 0; `_get_kv_cache_groups_uniform_page_size`,
kv_cache_planning.py:392-426).  The trace passes one block table per engine
group to `CB_RETRIEVE_PRE_COMPUTED` (`gpu_block_ids` indexed by the engine
group; LMCache's `engine_group_idx` is that vLLM index, kv_cache_groups.py:673)
and the scatter's slot bound is the smallest of the four tables.  The
attention object groups of `attention_object_groups` (§9: two for Glimmer —
sliding, full — by window in chunks) stay the input of the window rules
(`segmented_prefix_allowed`).  Without `engine_groups` the object groups
stand in for the engine groups — the earlier two-group simplification, kept
for small examples.

Not in the trace (still ahead): the Stage I capture / Stage II attention
patch in the model (sketched in §11), the GPU scatter, the KV-cache
registration payloads, the prefix-leg load and the live scheduler — GPU /
live-engine work (P4).

## 11. P3d (round 103): the attention / model patch against the vendored vLLM Muse-Glimmer forward

`prophetkv_vllm_patch.py` (pure Python: no torch, no vLLM import; 27 tests
in `tests/test_lmcache_vllm_patch.py`) writes down the two model-side
patches the connector cannot do itself (FINDINGS §6.2: vLLM v1's
`get_num_new_matched_tokens` only expresses a matched prefix).  The anchors
are exact (file, line, stripped text) triples of the vendored tree
(`ref/vllm`, vLLM main `145e89d`, 27 Dec 2026 snapshot; read 2 Jan 2027):
31 `ANCHORS` entries, 22 for Stage I and 9 for Stage II.  Each anchor text
occurs once in its file, and `verify_anchors(ref/vllm)` returns no problems
on the vendored tree; `ref/` is not in git, so the two anchor tests skip on
CI and the other 25 tests are pure Python.

### 11.1 Patch 1 — Stage I capture (one inserted line)

The Stage I pass is the stock prefix-cached prefill: the scheduler computes
only the Q query rows (positions `C..C+Q-1`, the prefix hit of C tokens),
each attention op reads the cached context KV from the paged cache plus the
query rows' own K/V — the computation of `BlendEngine.query_pass`.  On the
13 global layers every context column `0..C-1` is in the paged cache; on
the 39 sliding layers the stock hybrid KV cache manager
(`SlidingWindowManager`, `vllm/v1/core/single_type_kv_cache_manager.py`)
keeps only the last `sliding_window - 1` = 2,047 tokens, block-aligned
(`get_num_skipped_tokens(n) = max(0, n - num_retained_tokens)` with
`num_retained_tokens = sliding_window - 1`; older blocks are replaced by
the null block, `remove_skipped_blocks`) — which is the earliest query
row's window, so the sliding-layer Stage I attention is still the reference
computation.  One line goes into `MuseGlimmerAttention.forward`
(`vllm/models/muse_glimmer/common/model.py`) just before anchor
`model-capture` (`attn_output = self.attn(q, k, v)`, line 1736):

```python
        prophetkv_capture(self.layer_idx, self.attn, q, positions)
        attn_output = self.attn(q, k, v)
```

At that line `q` is the query projection the attention op consumes:
weightless per-head QK-norm in fp32 (`model-qk-norm`), multiplied by
`scale_query_by` = `qk_scale_factor` (`model-query-prescale`; 3.87 in the
stored config), then RoPE at `positions` (`model-rope`) — or un-rotated on
a NoPE layer (`model-use-rope`: a zero `layer_rope_theta`, the 13 global
layers of Muse-Glimmer-1.5-30B).  Both QK branches — the fused CUDA bf16
kernel (`model-fused-qk`, line 1715) and the eager path
(`model-qk-eager`, line 1727) — join before this line, so one insertion
covers both.  The rest of the model file is untouched (`model-o-proj`), and
the attention call itself is the stock one.

The hook (`STAGE1_HOOK_SKETCH` in the module) is a no-op unless the forward
context carries a Stage I state; `ForwardContext.additional_kwargs`
(`fwdctx-additional-kwargs`, `forward_context.py:197`) is the per-forward
dict the state can live in, reached through `get_forward_context()`
(`fwdctx-get`).  `set_forward_context` has no `additional_kwargs` parameter
— the dict is built fresh per forward from
`current_platform.set_additional_forward_context` (default `{}`,
`platforms/interface.py:1700`) — so the connector writes the state into it
from inside the active context: its `bind_connector_metadata` or first
`start_load_kv`, reached through `kv_connector.pre_forward` inside the
`with set_forward_context(...)` block (`model_runner.py:2333`; the
FULL-cudagraph branch at 2306 calls `pre_forward` outside the block, where
no forward context exists).  When the state is present, per layer:

```python
    selector.update(q, old_k[layer_idx], window=attn.sliding_window,
                    query_positions=positions)
```

* `attn.sliding_window` (`attn-sliding-window-attr`, from
  `per_layer_sliding_window=sliding_window`, `model-attn-window`) is 2048
  on a sliding layer and `None` on a global layer.  The backends turn it
  into flash-attn's `(sliding_window - 1, 0)` (`flash-window-rule`, line
  1314): a row at position p attends keys at positions `> p - window` —
  the reference engine's `_window_allow` rule, so `window=2048` means the
  same thing to the selector and to the attention op.
* `positions` are the query rows' absolute positions (`C..C+Q-1`).
* `old_k[layer_idx]` is the cached context K the layer attends to — the
  connector's to supply (§11.3): post-RoPE at the context positions on the
  39 RoPE layers, un-rotated on the 13 NoPE layers.  On a sliding layer the
  selector's window mask ignores columns outside the window anyway, so a
  full-C tensor with zeros or stale values outside the window gives the
  same alpha.
* the selector is built from the Attention module's attributes
  (`attn.num_heads`, `attn.num_kv_heads`, `attn.head_size`) and its default
  scaling `head_dim**-0.5` equals the model's `self.scaling`
  (`model-scaling`).
* `layer_idx == num_layers - 1` (the 52nd capture) calls
  `selector.finalize()` → `T_p` (`|T_p| = floor(p*C)`).

`stage1_window_bounds(C, Q, window)` gives the context columns a query row
can see on one layer.  On a sliding layer the rows' windows nest: the
counts are `min(C, W - 1)` for the earliest row and `min(C, max(0, W - Q))`
for the last; with C ≥ W - 1 and Q ≤ W the earliest row (p = C) sees the
last `W - 1` = 2,047 context columns and the last row (p = C+Q-1) the last
`W - Q` = 2,003, and the union over the rows is the earliest row's window
(2,047 columns when C ≥ W - 1) — the columns before it get the 13 global
layers' votes only (FINDINGS §7: at C = 6,005 the 3,958 old columns).  On
the tiny replica (window 4, C = 16, Q = 5) the bounds give the 13 old
columns of FINDINGS §7.

The sketch assumes one GPU (TP = 1: the selector averages the query heads
per rank) and all Q query rows scheduled in one chunk (the default token
budget covers Q = 45).

Alternative capture site: the `maybe_transfer_kv_layer` wrapper around the
attention op (`attn-unified-decorator`, `attn-unified-func`, called per
layer with `query` among its arguments) runs in an eager segment for
breakable-cudagraph capture.  Inside it, `kvtransfer-wait`
(`kv_transfer_utils.py:51`, `connector.wait_for_layer_load(layer_name)`)
and `kvtransfer-save` (line 57) are the per-layer connector callbacks: a
connector that implements `wait_for_layer_load` gets it called before the
attention op.  The LMCache MP connector's `wait_for_layer_load` is a no-op
`return` (FINDINGS §6.2; LMCache loads through `start_load_kv` before the
forward), and the call runs inside the attention op, i.e. after the model's
capture hook for the same layer — so `old_k[layer_idx]` must be in the
state before layer `layer_idx` is reached, not fetched through
`wait_for_layer_load`.  The wrapper has no `positions` argument (the
connector state would have to supply them), which is why the sketch keeps
the model-file insertion, where `positions`, the window and the NoPE flag
are all in scope.

### 11.2 Patch 2 — Stage II row-subset forward (no model-file change)

Rows `R = T_p ∪ query` run through the stock `MuseGlimmerModel.forward`
from layer 0 with the cached context KV everywhere else in the paged cache.
`Attention.forward` writes the rows' fresh K/V at `slot_mapping`
(`attn-kv-update-direct` / `attn-kv-update-op`; the update overwrites the
cached KV at `T_p`), reshapes q (`attn-view-q`), and the attention op
(`attn-forward-direct` / `attn-forward-op`) computes, per row, the ordinary
chunked-prefill causal attention over positions `0..pos(row)`
(window-trimmed on sliding layers).

That needs each row's allowed columns to be in the paged cache.  For the
13 global layers that is every context column; for the 39 sliding layers
it holds for Stage I (the retained window is the earliest query row's
window) but not in general for selected context rows: a `T_p` row at
position t < C attends `(t - W, t]`, blocks below the request's retained
sliding window have been replaced by the null block
(`SlidingWindowManager.remove_skipped_blocks`), and its `slot_mapping`
would target null-block slots.  The KV for those windows must be retained
(skip the eviction for the request) or re-scattered from the connector
(§11.3); running Stage II as a later step after C+Q tokens were scheduled
would also let the sliding layers' cleanup evict blocks the earliest query
rows still need.

What the stock model runner cannot build is the batch: `positions` and
`seq_lens` come from `prepare_pos_seq_lens` (`runner-prepare-pos`,
`input-prepare-pos`: `pos = num_computed_tokens + offset`,
`seq_len = num_computed_tokens + q_len`) — a contiguous suffix per request —
and the rows of a Stage II request are scattered.  `stage2_runs(T_p, C, Q)`
splits R into contiguous runs (a `T_p` index of `C-1` merges with the query
rows); `stage2_metadata` turns them into an ordinary chunked-prefill batch
(`CommonAttentionMetadata`, anchor `cam-class`) in which each run is one
request: `num_computed_tokens = pos_start`, `q_len` the run length,
`seq_len = pos_end + 1`, the request's block-table row repeated per run,
`slot_mapping` = `slot_of(pos)` for each row, `logits_row` = the last row.
The backend rule "query token i of a request with seq_len S and q_len L
attends keys `0..S-L+i`" then gives row r exactly keys `0..pos(r)`:
`chunked_prefill_keys(run, window)` is that rule, and the tests check it
set-for-set against the reference engine's causal + window mask for every
row of random `T_p` sets.  So Stage II needs a row-subset *step* in the
model runner (a batch built like this instead of `prepare_inputs`), not an
attention-kernel or model change.  Two batch limits: the worst case is
`|T_p| + 1` runs (1,025 at C = 5,120, p = 0.2), about 8× the default
`max_num_seqs` = 128 (`config/scheduler.py:43`) that sizes the model
runner's per-request buffers — the runs must be chunked across forwards or
the buffers resized; and `stage2_metadata` takes one block table and block
size (one KV-cache group), while a hybrid model under HMA has one
block-table per kv-cache group.

Muse-Glimmer numbers (C = 5,120, Q = 45, p = 0.2 → `|T_p|` = 1,024): R =
1,069 rows; in the worst case (no two selected rows adjacent) R is 1,024
one-row runs plus the 45-row query run = 1,025 requests, `max_query_len`
45, last `seq_len` 5,165.  At C = 6,005 the same p gives `|T_p|` = 1,201
and 1,246 rows.

### 11.3 What the patch needs from the connector

`CONNECTOR_NEEDS` in the module (10 entries: 5 for Stage I, 5 for Stage II):

* **Stage I** — the state object in `additional_kwargs['prophetkv']`,
  written from inside the active forward context (the selector, an `old_k`
  accessor, `num_layers`); `old_k[layer_idx]` as `[C, num_kv_heads,
  head_dim]` or flat, model dtype, per the NoPE rule above and K-only
  re-RoPE'd for shifted matches by the MP retrieve (on a sliding layer only
  the window columns matter); the `ProphetKVSelector(recomp_ratio=p,
  num_heads=attn.num_heads, num_kv_heads=attn.num_kv_heads,
  head_dim=attn.head_size)` from `prophetkv_selection.py` (32 / 2 / 128 on
  Muse-Glimmer); the context KV in the paged cache before the layer's
  attention op — every context column on the 13 global layers, the retained
  sliding window (2,047 tokens, block-aligned) on the 39 sliding layers
  (loaded before the forward, LMCache's `start_load_kv`; the layerwise
  `wait_for_layer_load` hook, anchor `kvtransfer-wait`, is a no-op in the
  LMCache MP connector); the query rows scheduled at positions `C..C+Q-1`.
* **Stage II** — the sliding-window KV retention: KV for `(t - W, t]` of
  every selected context row t in `T_p` on the 39 sliding layers (e.g.
  skip the request's skipped-block eviction, or re-scatter the window from
  the connector); the cached context KV in the paged cache for every
  context row not in `T_p` (complete on the 13 global layers, the retained
  window only on the sliding layers); the request's block table(s) and
  block size (one table per kv-cache group under HMA); the row-subset step
  inputs (`input_ids` at rows R, `positions` = R, `seq_lens` /
  `query_start_loc` / `num_computed_tokens` from the runs, block-table row
  repeated per run, logits from `logits_row`; the worst case is `|T_p| + 1`
  runs = 1,025 > `max_num_seqs` = 128: chunk or resize); after the forward
  `num_computed_tokens = C+Q`, sampling from row R-1 (position C+Q-1),
  decode on the same block table with fresh KV at `T_p ∪ query` and the
  retained cached KV elsewhere.

### 11.4 Not settled here (live engine / GPU, P4)

Whether torch.compile traces the capture hook or it has to be a custom op
or an eager forward; the per-layer `old_k` layout the connector actually
sees; whether the hybrid block-table groups (vLLM main's default grouping
gives Muse-Glimmer four `kv_cache_groups` — three sliding, one full, §14;
LMCache's object groups are two, §9) build for a row-subset batch with
a repeated block-table row; whether the runs fit the runner's per-request
buffers (`max_num_seqs` = 128) or must be chunked; whether and how
sliding-layer window KV is retained or restored for Stage II rows
(eviction skipped, or re-scatter from the connector); the model-runner
integration of the row-subset step; and every Stage I / Stage II cost on
the GPU.

## 12. P3e (round 105): the runner-side Stage II step in the vendored GPU model runner

`prophetkv_runner_step.py` (pure Python: no torch, no vLLM import; 21 tests
in `tests/test_lmcache_runner_step.py`) is the runner half of the Stage II
sketch of §11: P3d gave the model/attention patches, this module names the
places in the vendored GPU model runner (`vllm/v1/worker/gpu/`) and the
scheduler where the row-subset forward is triggered and what the runner has
to build.  25 `ANCHORS` entries over 6 files (exact, unique, verified
against `ref/vllm`; the anchor check skips when `ref/` is absent).

**The flow, one step.**  The connector's `get_num_new_matched_tokens`
returns the matched prefix C (`sched-matched-prefix`, scheduler.py:1312);
`num_computed_tokens = local + external` (scheduler.py:1397-1399) so the
step schedules the Q query rows at positions `C..C+Q-1`, and
`_update_after_schedule` advances `request.num_computed_tokens +=
num_scheduled_token` at schedule time (`sched-advance-computed`,
scheduler.py:2153): after the Stage I step the scheduler already counts the
prompt as complete (C+Q) and would next schedule a decode step.  The Stage
II pass therefore runs inside the same step, before sampling, and the
scheduler needs no change.

`GPUModelRunner.execute_model` (`runner-execute-model`, model_runner.py:1956)
calls `prepare_inputs` (`runner-prepare-inputs`, 1573; `runner-prepare-inputs-call`,
2069), fills `logits_indices` through `combine_sampled_and_draft_tokens`
(`runner-logits-indices`, 1694; the kernel's `logits_start = query_end -
num_logits`, `ibatch-logits-start`, input_batch.py:482: one logit per
request, the last token of its query block, position C+Q-1),
`prepare_attn` (`runner-prepare-attn`, 1782; call 2072) gathers the block
tables (`bt-gather`, block_table.py:173) and computes the slot mapping
(`bt-slot-mappings`, 242) from the absolute `positions` entries
(`bt-slot-kernel-pos` 415, `bt-slot-kernel-slot` 422: block index =
`pos // block_size`, slot = `block_table[req_state][block] * block_size +
pos % block_size` — `stock_slot()` in the module, the same rule as P3d's
`slot_of`), `model_state.prepare_attn` (`runner-model-state-attn`, 2212)
builds the metadata (`attn-build-metadata`, attn_utils.py:490;
`attn-common-metadata`, 568).  The forward then takes one of three
branches: FULL cudagraph replay calls `kv_connector.pre_forward` at
model_runner.py:2306 and replays the captured graph, with no forward
context; the piecewise and eager branches run under `with
set_forward_context(...)` (`runner-set-forward-context`, 2317), with
`kv_connector.pre_forward` inside it (2333) and the raw eager call
`self.model(**model_inputs)` (`runner-model-call`, 2351).
`kv_connector.finish_forward()` (`runner-finish-forward`, 2353) runs right
after the forward on every branch.

**Trigger (the patch).**  Right after `finish_forward()` and before
`ExecuteModelState` (`runner-execute-state`, 2381) is stored, the patched
runner asks the connector for this step's Stage II work (a new optional
connector method, e.g. `take_prophetkv_stage2()`, returning the requests
whose Stage I capture finalized `T_p` — the `Stage1Capture` class of the
P3d hook sketch (§11.1, `STAGE1_HOOK_SKETCH`) holds `.T`).  For each such
request: build the row-subset batch with `stage2_step_fields()`
(`stage2_metadata` of §11 plus `query_start_loc_np`,
`num_scheduled_tokens` = the run lengths and `logits_indices` = `[R - 1]`),
build its attention metadata like any prefill-shaped batch (one "request"
per run) and run one eager forward from layer 0 over the R rows under a
fresh `set_forward_context` (the row count depends on `T_p`: no cudagraph
replay; the forward writes the rows' fresh K/V at their slots).

**Sampler-row replacement.**  `sample_tokens` (`runner-sample-tokens`,
2413) → `sample` (`runner-sample`, 1822) → `select_sample_hidden_states` =
`hidden_states[input_batch.logits_indices]` (`runner-select-hidden`, 1848;
`states-select-hidden`, model_states/interface.py:308).  Copy the last
Stage II hidden row (index `R - 1`, position C+Q-1) over the step's logits
row of the request (`query_end - 1`, the last query row: also position
C+Q-1 — `stage1_logits_row()` checks the request owns exactly its Q query
rows in the step).  `stage2_step_plan` returns both indices plus the
batch; `apply_replacement` / `select_sample_hidden_states` mirror the
replacement on Python lists; the stock sampler then samples the first
generated token from the Stage II hidden state.  Decode continues on the
stock path (`num_computed_tokens` is already C+Q).

**Reused and open.**  `compute_slot_mappings` works unchanged for the
row-subset batch (positions = rows, `query_start_loc` = run offsets, the
runs' `idx_mapping` → the request state): `stock_slot` is checked against
it (`stage2_step_fields` re-checks `slot_mapping`).  `gather_block_tables`
nulls sliding-window entries below `max(first_pos - reach, 0) //
block_size` with `first_pos = num_computed_tokens[req_state_idx]`
(block_table.py:329-333) — per request state, not per run — so the
row-subset batch needs a per-run first position (distinct pseudo
request-state slots or a direct block-table build) for that masking, and
the sliding-layer KV eviction itself is §11.2 / `CONNECTOR_NEEDS`
("sliding-window KV retention").  Batch-size limits are §11's (up to
`|T_p| + 1` = 1,025 runs against `max_num_seqs` = 128; one block table per
KV-cache group under HMA).  Not settled (P4): the connector hook's shape;
whether the extra forward runs inside `execute_model` or in `sample_tokens`
before `sample`; the runner's request-state buffers per run and the
CUDA-graph dispatch for the extra batch; the sliding-window retention;
GPU timings.

## 13. P3f (round 106): the end-to-end join on the tiny Muse-Glimmer replica

`tests/test_lmcache_e2e_join.py` (6 tests) checks the stages of the P3
chain on one request (each test a stage, on the same constants) on
`tests/glimmer_tiny.py` — the tiny Muse-Glimmer replica ([sliding,
sliding, sliding, full], window 4, a NoPE full layer, C = 16, Q = 5, two
8-token chunks, 4-token blocks):

1. **Connector** (`prophetkv_connector_trace.py`): `register` →
   `get_num_new_matched_tokens` (polls `CB_UNIFIED_LOOKUP`; returns the
   prefix 8 — the largest prompt prefix only) → `update_state_after_alloc`
   with one block table per engine group (the tiny replica's four engine
   groups: three sliding, one full — §10) → `start_load_kv`
   sends `CB_RETRIEVE_PRE_COMPUTED` and scatters the two non-prefix matched
   ranges [8, 12) and [12, 16).  Prefix [0, 8) plus the applied ranges cover
   [0, 16): `covered_context_len(prefix, applied)` — the run from 0 with no
   gap — gives C = 16.
2. **Stage I** (`prophetkv_selection.py` against `BlendEngine`): the
   connector loop over the replica's 4 layers (window 4 for layers 0–2,
   None for the NoPE full layer 3) feeds `ProphetKVSelector`; `finalize()`
   at p = 0.3 gives T_p = [3, 13, 14, 15], the engine's own
   `prophetkv(...)["selected"]` (the fused alpha equals the engine's).
3. **Stage II rows** (`stage2_rows`, `stage2_step_plan`): R = T_p + the
   query rows 16..20 = 9 rows; the request sits at batch index 1 of a
   two-request Stage I step (`query_start_loc` [0, 2, 7]): runs [3] and
   [13..20] (`stage2_runs`), `num_scheduled_tokens` [1, 8], `seq_lens`
   [4, 21], `num_computed_tokens` [3, 13], `logits_indices` [8],
   `slot_mapping` [15, 1, 2, 3, 20, 21, 22, 23, 8] on the sliding group's
   block table under `stock_slot`.  The plan's allow sets (the
   `chunked_prefill_keys` of each run, window 4 and None) equal the
   engine's `_partial_forward` masks `_window_allow(row_pos, col_pos, w)`
   for the same rows.
4. **Replacement** (`apply_replacement`, `select_sample_hidden_states`):
   Stage II hidden row 8 is copied over the step's row 6 (the request's
   logits row); the step's logits indices [1, 6] then select the untouched
   row of the other request and the Stage II row.
5. **Degraded allocation** (a 3-block sliding table, 12 slots, straddles
   the match set): the server scatters nothing (`matches_straddle_alloc`,
   `scatter_ran` False), the connector degrades the request, and the test
   builds the full-recompute plan the degraded request falls back to
   (selected = every context row, the p = 1 plan): one run over positions
   0..C+Q-1 (num_reqs 1, logits row C+Q-1).

What the join checks and what it does not: the stages are checked one test
each on the same constants, and the interfaces of the modules agree on that
request (C from the trace = the engine's context length; T_p from the
selector = the engine's `prophetkv(...)["selected"]`; the plan's rows follow
the engine's Stage II row order (`T_p` then the query rows, the last row
sampled — `prophetkv/hf_engine.py:876, 917-922`; the join does not call
`_partial_forward`); the plan's masks equal the
`_window_allow` masks `_partial_forward` builds).  It does not compare
logits or KV with the engine's Stage II, and it is still a CPU replica with
random weights: not the attention patch inside vLLM, not the LMCache
connector, not the 30B model (§11.4, P4).

## 14. P3g (round 107): the Stage II row-subset batch under a hybrid KV cache (one block table per group)

`prophetkv_hybrid_blocks.py` (pure Python: no torch, no vLLM import; 12
tests in `tests/test_lmcache_hybrid_blocks.py`) is the row-subset batch of
§12–§13 seen per KV-cache group.  vLLM main's vendored `BlockTables` keeps
one block table per KV-cache group (`block_sizes=[g.block_size for g in
kv_cache_groups]`, `sliding_window_reach=[g.sliding_window_reach for g in
kv_cache_groups]`, model_runner.py:835-850), and `build_attn_metadata`
hands each group its own `block_table` and `slot_mapping` row
(attn_utils.py:545-546).

**How many groups.** The engine's `kv_cache_groups` list, not the model's
attention types: for Muse-Glimmer (39 sliding-window layers + 13
full-attention layers, `[S, S, S, F] x 13`) vLLM main's default grouping
makes **four** groups — the sliding bucket (39 layers) splits into
`cdiv(39, 13) = 3` groups of 13 layers (`group_size = min_num_layers = 13`;
`num_groups = cdiv(len(layers), group_size)`; `layers[i::num_groups]`,
kv_cache_planning.py:392-426) and the full bucket is one group of 13
layers: gid 0–2 sliding (`sliding_window_reach` = window − 1 = 2,047, from
`SlidingWindowManager.sliding_window_reach`, single_type_kv_cache_manager.py:
1136-1139), gid 3 full (reach 0), all with the engine's block size (default
path, kv_cache_planning.py:329).  With `--disable-hybrid-kv-cache-manager`
every layer is promoted to full attention: one group, reach 0
(`unify_hybrid_kv_cache_specs`, kv_cache_planning.py:695-719, 938).
LMCache's attention object groups (`prophetkv_blend_layout.
attention_object_groups`: two for Glimmer — sliding, full) are a different
view.  `prophetkv_blend_layout.engine_kv_cache_groups` computes the engine
list (four groups for Glimmer, reaches `[2047, 2047, 2047, 0]`, block size
16; its 4 new tests in `tests/test_lmcache_blend_layout.py`); the connector
trace now passes four tables (`ENGINE_GROUPS`, §10); `stage2_group_fields`
is generic over any number of groups — the two-group form in the tests
below is the object view / a unit-test example, and the 4-group engine case
is the same call with four tables and reaches `[2047, 2047, 2047, 0]`.

**`num_null_blocks(first_pos, reach, block_size)`** — the
`gather_block_tables` null-below rule (block_table.py:329-334):
`max(first_pos − reach, 0) // block_size` when `reach > 0`, else 0.  The
kernel stores 0 below `num_null` and copies entries `[num_null, num_blocks)`
(block_table.py:336-343; entries ≥ `num_blocks` are not written — only
padded rows are zeroed, 311-316).  `first_pos` is the run's first position
(`pos_start`); the kernel reads `num_computed_tokens[req_state_idx]` — one
value per request state — so a row-subset batch whose runs share one
request state would take one first position for every run.  At the Stage II
trigger point that value is still C (set when the request is added,
model_runner.py:1409; it becomes C+Q only after sampling,
model_runner.py:1940-1943, 2570-2578, input_batch.py:672-678).  On the tiny
replica (reach 3, block 4) either shared value over-nulls: C = 16 gives
`num_null_blocks(16, 3, 4)` = 3 and nulls block 2 (columns 8..11), attended
by row 13 of the merged run (window columns 10..13); C+Q = 21 gives 4 and
also nulls block 3 (columns 12..15), attended by row 16 (columns 13..16).
The per-run values are 0 (`pos_start` 3) and 2 (`pos_start` 13).  Glimmer
scale: shared C = 5,120 gives 192 for every run and nulls block 0 for a
single-row run at position 0 (it attends column 0); shared C+Q = 5,165
gives 194 and also nulls block 192 (columns 3072..3087), attended from row
5120 (columns 3073..5120); the per-run query value is 192.

**`stage2_group_fields(selected, context_len, query_len, block_tables,
block_sizes, sliding_window_reaches=None)`** returns the batch-level fields
every group shares (`rows` = `positions`, `num_tokens`, `num_reqs`, `runs`,
`query_start_loc`, `seq_lens`, `num_computed_tokens` (one `pos_start` per
run), `num_scheduled_tokens`, `logits_indices`) and `groups`: one dict per
KV-cache group, in `kv_cache_groups` order:

* `block_size` — the group's block size (`g.block_size`; the groups' block
  sizes may differ);
* `block_table_row` / `block_table_rows` — the request's row and that row
  repeated once per run (`gather_block_tables` gathers by `idx_mapping` →
  the request state, so each run reads the request's row);
* `slot_mapping` — `[stock_slot(p, block_table, block_size) for p in rows]`,
  the group's row of the `[num_groups, num_tokens]` slot-mapping buffer
  (`_compute_slot_mappings_kernel` for a slot-mapped attention group at
  CP = 1, block_table.py:415-422; a group without slot mapping emits
  `PAD_SLOT_ID`, 426);
* `sliding_window_reach` — the reach given for the group;
* `null_below` — one int per run, `num_null_blocks(run.pos_start, reach,
  block_size)`.

**What the tests check** (12): a single group matches `stage2_step_fields`
on the shared batch keys (rows, positions, num_tokens, num_reqs, runs,
query_start_loc, seq_lens, num_computed_tokens, num_scheduled_tokens,
logits_indices — 25 random cases) and on the group's table, slot and
null-below fields (the other `stage2_step_fields` keys — `max_query_len`,
`max_seq_len`, `logits_row`, `query_start_loc_np` — are not returned here);
a four-group call like vLLM's default Glimmer grouping (three sliding
tables with reach 3 and one full table with reach 0); the tiny Glimmer join
(`T_p` = [3, 13, 14, 15]: sliding
slots [15, 1, 2, 3, 20, 21, 22, 23, 8], full slots [39, 29, 30, 31, 44, 45,
46, 47, 24], `null_below` [0, 2] and [0, 0]); a different block size for the
full group (block 8: [35, 13, 14, 15, 24, 25, 26, 27, 28]); the nulled
blocks are never attended (by the `chunked_prefill_keys` sets for each run
and window); Glimmer scale (C = 5,120, Q = 45, 1,024 isolated selected
rows: 1,069 rows, 1,025 runs, sliding `null_below` 0 × 1024 + [192], slots
16000 / 21120 / 21164, query run attends blocks 192..322); the
shared-first-position demonstration above (both shared values); generators
and validation; standalone import.

**Not covered**: the request's block *count* per group (`num_blocks[g, req]`
of `gather_block_tables`) and the entries beyond it are not modelled; the
sliding-window retention (blocks the SlidingWindowManager already evicted
before the Stage II batch — §11.2, `CONNECTOR_NEEDS` "sliding-window KV
retention") is still open; nothing here runs on a GPU.

## 15. P3h (round 108): two requests — the interleaved connector trace and two concurrent requests in one Stage I step

`tests/test_lmcache_multirequest.py` (3 tests) is the two-request counterpart
of the single-request trace (§10) and join (§13).

**Interleaved connector trace** (`test_two_requests_interleave`; the §10
Glimmer layout: C = 5,120, Q = 45, prefix 3,840, chunk 256, block 16).  One
fake server seeded with r1 (prefix 3,840 + two non-prefix matches
4,096–4,608 and 4,864–5,120) and r2 (prefix 0 + one non-prefix match
256–512).  The calls interleave: `get_num_new_matched_tokens` returns
(3,840, True) for r1 and (0, False) for r2 — the non-prefix match is
invisible to the scheduler (FINDINGS §6.2); r1's first allocation (60 / 100
blocks) is too small, so its retrieve is deferred (`matches_beyond_alloc`);
r2's 40-block tables (640 tokens) cover its match and scatter it (`ok`,
applied 256–512) while r1 still waits; r1's larger allocation (320 / 330
blocks) scatters its two matches.  Per-request state stays apart (applied
ranges, done / degraded flags, `external_tokens` 3,840 vs 0); the call list
is REGISTER_KV_CACHE, CB_REGISTER_ROPE, two CB_UNIFIED_LOOKUP, three
CB_RETRIEVE_PRE_COMPUTED (r1 deferred, r2 ok, r1 ok); finished requests send
nothing more.  `covered_context_len(3840, r1.applied)` = 3,840 (the
scenario leaves a gap at 3,840..4,096); for r2 it is 0 (a match at 256
after an uncovered prefix is no covered run).

**Two concurrent requests in one Stage I step** (`TestTwoRequestsInOneStep`;
the tiny Glimmer replica of §13).  r1 is the join's request (context ids
1..16, query ids 20..24, Q = 5, T_p = [3, 13, 14, 15]); r2 is a second
request on the same engine (context ids 33..48, query ids 50..52, Q2 = 3,
T_p = [7, 13, 14, 15]) — each T_p from the connector's Stage I selector
loop equals the engine's `prophetkv(...)["selected"]`.  One trace: both
requests take prefix 8 with their own matched ranges ([8, 12), [12, 16) and
[8, 16)); `covered_context_len(8, applied)` = 16 for both.  In one Stage I
step (`query_start_loc` [0, 3, 8]; r2 at batch 0, r1 at batch 1):

* r2's plan: rows [7, 13, 14, 15, 16, 17, 18] (7 rows), runs [7] and
  [13..18], `num_scheduled_tokens` [1, 6], `seq_lens` [8, 19], slots
  [7, 1, 2, 3, 20, 21, 22], Stage II row 6, replacement (2, 6);
* r1's plan: its own batch (9 rows), replacement (7, 8) — row 7 is its last
  query row in this step;
* applying both replacements to the step's hidden rows changes exactly rows
  2 and 7; `select_sample_hidden_states` at the two logits rows [2, 7]
  returns each request's own Stage II row.

Not covered: the connector trace is the §10 fake server, not LMCache;
nothing runs on a GPU.
