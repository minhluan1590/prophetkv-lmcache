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
  `ConnectorTrace`, `stage2_rows`.  Pure Python.  Tested in
  `tests/test_lmcache_connector_trace.py` (14 tests).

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
`1002-1009`; 10 tests in `tests/test_lmcache_blend_layout.py`):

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
import; 14 tests in `tests/test_lmcache_connector_trace.py`) writes down, as
executable code, what a vLLM connector sends to the LMCache MP blend server
and in what order, on top of the layout facts of §9 (`FakeBlendServer` +
`ConnectorTrace`, named after the vLLM v1 hooks they stand for):

1. **Engine start, once** — `REGISTER_KV_CACHE`, then `CB_REGISTER_ROPE`
   (a rope registration for an unregistered instance is refused,
   `registration.py:104-107`; idempotent, `registration.py:72`;
   `group_to_cache` must cover every engine group, `registration.py:118-123`).
   Glimmer: `group_to_cache=[0, -1]` — the sliding engine group uses the one
   cache, the full-attention group is NoPE (`layer_rope_theta` 0).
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

Not in the trace (still ahead): the Stage I capture / Stage II attention
patch in the model, the GPU scatter, the KV-cache registration payloads, the
prefix-leg load and the live scheduler — GPU / live-engine work (P4).
