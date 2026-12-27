# Findings

Collected while building this repo (Dec 2026). Everything below was checked
against the code of the snapshots named; nothing is taken from memory.

## 1. Where the CacheBlend selection lives in LMCache / vLLM today

Snapshots: LMCache `v0.5.8` (`651617e`) and main (`04f6f00`, 24 Dec 2026),
vLLM main (`145e89d`, 27 Dec 2026), the CacheBlend reference repo
(`YaoJiayi/CacheBlend`, single commit `55ad026`).

* **vLLM main pins `lmcache == 0.5.8`** (`requirements/kv_connectors.txt`).
  `LMCacheConnectorV1` resolves `lmcache.integration.vllm.vllm_v1_adapter`,
  which does not exist in LMCache 0.5.8 or main; the legacy in-process engine
  was extracted to the separate public package **`LMCache_inprocess`**
  (`lmcache.inprocess.v1.compute.blend`, depends on `lmcache >= 0.5.10.dev53`).
* **`LMCacheMPConnector` (the default MP connector) does prefix reuse only.**
  The blend RPCs of the LMCache server — `cb_unified_lookup`,
  `cb_retrieve_pre_computed`, `cb_reorder_plan` — have no in-tree caller
  outside tests. The client is a **private vLLM plugin**
  (`lmcache_cacheblend`, `CBKVConnector`; `kv_connector_module_path:
  lmcache_cacheblend.connector`), injected by the operator; its source is not
  on GitHub. Its config exposes `cb.check_layer` (default 1), `cb.recomp_ratio`
  (default 0.15) and `cb.partial_bucket`; the forward it runs is
  `FULL_RECOMP -> CHECK -> PARTIAL` (layers `0..cl-1` full, layer `cl` scores
  and picks top `recomp_ratio`, layers above partial).
* **The LMCache MP blend server (`lmcache server --engine-type blend`) has no
  scoring code at all.** `lmcache/v1/multiprocess/modules/blend/` does chunk
  matching (rolling poly-hash fingerprints), unified lookup + prefetch, re-RoPE
  of shifted matches, per-token scatter, and fingerprint store. Grep for
  `HKVD`, `check_layer`, `recomp_ratio`, `imp_indices` over LMCache 0.5.8 /
  main finds nothing. `csrc/cuda/blend_kernels.cu` only copies / re-RoPes /
  scatters.
* **The only public, editable selection code is the legacy in-process
  blender**: `LMCBlender.process_qkv` — LMCache `v0.5.0`
  `lmcache/v1/compute/blend/blender.py:89-114` and
  `LMCache_inprocess` `lmcache/inprocess/v1/compute/blend/blender.py:92-117`.
  At `check_layers` it computes

      diff_k = torch.sum((k.float() - old_k.float()) ** 2, dim=[1])
      topk_num = int(total_len * recomp_ratios[0])
      top_indices = torch.topk(diff_k, k=topk_num).indices

  i.e. HKVD on **K** (the CacheBlend reference implementation and the paper
  score V; see `DECISIONS.md` #15), then restricts `q, k, v, residual` to
  `top_indices`, and from then on replaces the cached KV rows with the fresh
  ones (`old_k[imp_indices] = k`).

Consequence for this repo: the replacement target is the legacy in-process
`LMCBlender` (that is the public "blend" module with a selection block);
`integration/lmcache/` patches exactly that block. The MP path would need the
same change inside the private plugin's `CHECK` hook (the scorer would be fed
from the plugin's attention capture) — described in
`integration/lmcache/DESIGN.md` §4.

## 2. The CacheBlend reference implementation

`YaoJiayi/CacheBlend` = vendored vLLM 0.4.1 with 5 patched files. HKVD
selection is in `vllm_blend/vllm/attention/backends/xformers.py:204-221`:
squared L2 of `V - V_old` summed over heads and head dim, `topk_num =
int((total_len - last_len) * recomp_ratio)`, suffix (`last_len`) indices
appended. `check_layers=[1]` (0-based), `recomp_ratio` 0.16–0.18 in the
example drivers. The paper's gradual filtering is not implemented in the
reference repo; one check layer, one top-k.

## 3. The local test environment

* GPU: RTX 5080 Laptop 16 GB (sm_120), 3.7 GB free with the other workloads
  on the machine (15 GB during the larger-model runs).
* `vllm 0.32.0` venv exists; **no lmcache installed anywhere**, and the
  CacheBlend reference (torch 2.2.1 / vLLM 0.4.1 / CUDA 12.1 pinning) cannot
  build for sm_120. There is no runnable vLLM + LMCache blend stack on this
  machine, hence the HF reference engine and the "design + unit-tested
  selection, not run in a live engine" status of the integration.
* transformers 4.57.6, torch 2.12.1+cu130 — the engine only uses the standard
  Llama/Qwen2 module names (see `hf_engine.py` docstring).

## 4. Evaluation runs

`bench/run_eval.py`, CacheBlend prompt layout (prefix chunk + 10 chunks ≈
5,800–7,400 Qwen tokens + query span ≈ 45 tokens), greedy, `max_new_tokens=16`.

**Qwen2.5-0.5B-Instruct, Musique 150 examples, p = 0.2, check_layer = 1**
(`bench/results/musique_n150_p02.json`):

| mode | F1 | EM |
|---|---:|---:|
| full prefill | 0.129 | 0.007 |
| naive reuse | 0.121 | 0.007 |
| CacheBlend HKVD | 0.153 | 0.013 |
| ProphetKV | 0.147 | 0.007 |

Interpretation: at 0.5 B the model answers Musique poorly (F1 0.13 for the
full-prefill reference itself — multi-hop questions, verbose answers), so the
accuracy of the reuse methods lands on top of the full-prefill baseline within
noise. Both reuse methods are clearly above the naive baseline, which is the
part that does reproduce the qualitative picture; the CacheBlend-vs-ProphetKV
difference is not measurable at this scale. The paper's result — 96–101 % of
full-prefill accuracy at 20 % recompute — is for 8 B–14 B models on RULER and
LongBench.

Wall-clock in this engine is dominated by Python-level bookkeeping and is not
a meaningful latency measurement (the engine is dense HF attention, not the
serving kernels); we therefore report only accuracy in the README.

## 5. Things that surprised us

* LMCache's in-process HKVD scores `K` deviation (the code variable is
  `diff_k`), while the CacheBlend paper/reference scores `V` (`||ΔV||_2`).
  A replacement must pick one deliberately; we follow the reference.
* The current vLLM path (LMCacheMPConnector + MP blend server) has no public
  client at all; a community implementation of ProphetKV for LMCache has to
  either target the legacy in-process blender or the private plugin's hook.
