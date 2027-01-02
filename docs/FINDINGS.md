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

* GPU: RTX 5080 Laptop 16 GB (sm_120). 3.7 GB free with the other workloads
  on the machine; ~12 GB free for the Qwen2.5-3B run after the co-resident
  VoxCPM TTS server was stopped (owner-approved, restarted afterwards).
* `vllm 0.32.0` venv exists; **no lmcache installed anywhere**, and the
  CacheBlend reference (torch 2.2.1 / vLLM 0.4.1 / CUDA 12.1 pinning) cannot
  build for sm_120. There is no runnable vLLM + LMCache blend stack on this
  machine, hence the HF reference engine and the "design + unit-tested
  selection, not run in a live engine" status of the integration.
* transformers 4.57.6, torch 2.12.1+cu130 — the engine only uses the standard
  Llama/Qwen2 module names, plus optional `q_norm` / `k_norm` (Qwen3 family,
  covered by `tests/test_engine_qwen3.py`; see `hf_engine.py` docstring).

## 4. Evaluation runs

`bench/run_eval.py`, prompt layout modelled on the CacheBlend drivers: static
instruction prefix + one chunk per passage (10 chunks) + `query prompt +
question + "\nAnswer:"`. The prefix string differs by a trailing double dot
and the Mistral-specific `s_start/s_end` tokens are omitted. Context lengths
5,354–7,426 Qwen2.5 tokens (median 5,954; 26/150 below 5,800), query span
38–61 tokens. Greedy, `max_new_tokens=16`.

**Qwen2.5-3B-Instruct, Musique 150 examples, p = 0.2, check_layer = 1**
(`bench/results/musique_3b_n150_p02_cudnn.json`, current-engine re-run: the
post-review engine with cuDNN masked attention and last-row `lm_head`; the
earlier run `bench/results/musique_3b_n150_p02.json` was made on the pre-fix
engine with the default attention kernel):

| mode | F1 | EM |
|---|---:|---:|
| full prefill | 0.251 | 0.133 |
| naive reuse | 0.168 | 0.027 |
| CacheBlend HKVD | 0.298 | 0.153 |
| ProphetKV | 0.315 | 0.180 |

Paired differences over the same 150 examples (mean, SE, t, p, 95 % bootstrap
CI, W/L/T, exact sign p; `bench/analyze.py`):

| comparison | ΔF1 | SE | t | p | 95 % CI | W/L/T | sign p |
|---|---:|---:|---:|---:|---|---:|---:|
| ProphetKV − naive | +0.147 | 0.030 | 4.84 | <0.001 | [+0.092, +0.202] | 45/17/88 | <0.001 |
| CacheBlend − naive | +0.131 | 0.030 | 4.39 | <0.001 | [+0.076, +0.188] | 43/16/91 | 0.001 |
| ProphetKV − CacheBlend | +0.017 | 0.021 | 0.79 | 0.428 | [−0.022, +0.059] | 18/12/120 | 0.362 |
| ProphetKV − full | +0.064 | 0.027 | 2.38 | 0.017 | [+0.012, +0.115] | 32/11/107 | 0.002 |
| CacheBlend − full | +0.047 | 0.029 | 1.66 | 0.097 | [−0.009, +0.101] | 31/15/104 | 0.026 |

The current-engine run reproduces the pre-fix run's `full` outputs exactly
(150/150 texts); against the pre-fix run the texts agree on 105/150 naive,
90/150 CacheBlend and 96/150 ProphetKV (whitespace-normalised), and the F1
means move from full 0.251, naive 0.180, CacheBlend 0.300, ProphetKV 0.315
to the table above.

Interpretation:

* ProphetKV has the highest point estimate of F1 and EM, and both reuse
  methods beat naive reuse clearly (t > 4). The ProphetKV − CacheBlend
  difference (+0.017 F1, +0.027 EM) is **not significant at n=150** — this
  run shows the implementation is competitive with CacheBlend, it does not
  show that it is better.
* **The reuse methods score at/above full prefill here** (ProphetKV − full
  +0.064, t 2.4, p 0.017, sign p 0.002; CacheBlend +0.047, t 1.66, p 0.097).
  That is the opposite of the paper, where full prefill is the ceiling, and
  it replicates on the current engine. The `full` path itself is verified:
  `p = 1.0` reproduces `full` exactly (first 50 examples,
  `bench/results/musique_3b_n50_p1.0.json`: both F1 0.2918, EM 0.16), and on
  GPU `full` logits and per-layer KV equal a plain HF forward bit for bit on
  0.5B, 1.5B and 3B example 0 (`bench/full_vs_hf.py --models
  Qwen/Qwen2.5-0.5B-Instruct,Qwen/Qwen2.5-1.5B-Instruct,Qwen/Qwen2.5-3B-Instruct
  --dataset ../ref/cacheblend-ref/inputs/musique_s.json --index 0`,
  `bench/results/full_vs_hf_example0.json`). So the gap comes from the
  partial-recompute path, not a broken baseline. The per-pair sign test
  shows the 3B excess is not a few large values: ProphetKV beats full on 32
  examples, loses on 11, ties on 107 (sign p 0.002; CacheBlend 31/15/104,
  p 0.026). In the post-fix 0.5B and 1.5B runs the same comparison is
  balanced (25/18/107, p 0.36; 24/17/109, p 0.35). Splitting by order and by
  context length gives the same picture (first 50: full 0.292, CacheBlend
  0.252, ProphetKV 0.305; last 100: 0.230 / 0.321 / 0.320; ProphetKV − full
  +0.046 on the 89 examples below 6,000 tokens and +0.090 on the 61 at or
  above). We could not pin the cause; candidates are the raw completion
  prompt leaving an instruction-tuned 3B model free to ramble after the
  answer, and single-shot F1 noise. Reported as measured, not reconciled.
* Total-variation check on ratio (pre-fix-engine files): on examples 50–79,
  `p = 0.5` (more recompute than the reuse setting;
  `bench/results/musique_3b_n30_start50_p0.5.json`) scored ProphetKV F1
  0.228 vs full 0.246, `p = 0.2` (pre-fix n150 file) scored 0.303, and
  `p = 0.1` (`musique_3b_n30_start50_p0.1.json`) scored 0.266 —
  non-monotone, consistent with noise at this sample size.

**Qwen2.5-3B-Instruct, WikiMQA (second dataset), 150 examples, p = 0.2,
check_layer = 1** (`bench/results/wikimqa_3b_n150_p02.json`, current engine
with cuDNN masked attention and last-row `lm_head`; context lengths
5,403–7,020 tokens, median 6,062; query span 39–64 tokens; 1,222 context
tokens selected on average — the same tokenised prompts as the 1.5B WikiMQA
run):

| mode | F1 | EM |
|---|---:|---:|
| full prefill | 0.365 | 0.320 |
| naive reuse | 0.232 | 0.173 |
| CacheBlend HKVD | 0.291 | 0.253 |
| ProphetKV | 0.343 | 0.287 |

Paired differences over the same 150 examples (mean, SE, t, p, 95 % bootstrap
CI, W/L/T, exact sign p; `bench/analyze.py`):

| comparison | ΔF1 | SE | t | p | 95 % CI | W/L/T | sign p |
|---|---:|---:|---:|---:|---|---:|---:|
| ProphetKV − naive | +0.111 | 0.031 | 3.62 | <0.001 | [+0.052, +0.169] | 32/11/107 | 0.002 |
| CacheBlend − naive | +0.060 | 0.031 | 1.93 | 0.053 | [+0.000, +0.121] | 26/14/110 | 0.081 |
| ProphetKV − CacheBlend | +0.051 | 0.019 | 2.75 | 0.006 | [+0.018, +0.090] | 14/4/132 | 0.031 |
| ProphetKV − full | −0.022 | 0.021 | −1.02 | 0.305 | [−0.064, +0.020] | 9/13/128 | 0.523 |
| CacheBlend − full | −0.073 | 0.026 | −2.84 | 0.004 | [−0.124, −0.023] | 6/18/126 | 0.023 |

Interpretation:

* On WikiMQA at 3B the full-prefill reference is on top (0.365): the
  raw-layout Musique excess of reuse over full does not appear on this
  dataset at 3B either (ProphetKV − full −0.022, t −1.02, p 0.31; CacheBlend
  − full −0.073, t −2.84, p 0.004 — CacheBlend is significantly below full).
* ProphetKV − CacheBlend is +0.051 (SE 0.019, t 2.75, p 0.006; 14/4/132,
  sign p 0.031) — the first n = 150 setting where the two rules separate
  nominally; on 1.5B WikiMQA the point estimate went the other way (−0.028,
  t −1.10). The five comparisons of this run are uncorrected; a
  Bonferroni-style threshold 0.05/5 = 0.01 keeps three of them —
  ProphetKV − naive (<0.001), CacheBlend − full (0.004) and ProphetKV −
  CacheBlend (0.006).
* ProphetKV beats naive reuse (+0.111, t 3.62, p < 0.001); CacheBlend −
  naive is +0.060 (t 1.93, p 0.053) — borderline, not significant at 0.05.

**Qwen2.5-0.5B-Instruct, Musique 150 examples, p = 0.2, check_layer = 1**
(`bench/results/musique_0.5b_n150_p02.json`, post-review engine):

| mode | F1 | EM |
|---|---:|---:|
| full prefill | 0.129 | 0.007 |
| naive reuse | 0.112 | 0.013 |
| CacheBlend HKVD | 0.154 | 0.027 |
| ProphetKV | 0.152 | 0.013 |

Interpretation: at 0.5 B the model answers Musique poorly (full-prefill F1
0.129 — multi-hop questions, verbose answers); the differences are small.
Both reuse modes are nominally above naive reuse (ProphetKV − naive +0.040,
t 2.16, p 0.031; CacheBlend − naive +0.043, t 2.23, p 0.026), while
ProphetKV − CacheBlend (−0.003, t −0.18) and ProphetKV − full (+0.023,
t 1.31) are not significant. Treat this row as a mechanics smoke test.

**Qwen2.5-1.5B-Instruct, Musique 150 examples, p = 0.2, check_layer = 1**
(`bench/results/musique_1.5b_n150_p02.json`, post-review engine):

| mode | F1 | EM |
|---|---:|---:|
| full prefill | 0.195 | 0.060 |
| naive reuse | 0.155 | 0.020 |
| CacheBlend HKVD | 0.210 | 0.087 |
| ProphetKV | 0.215 | 0.060 |

Paired differences over the same 150 examples (mean, SE, t, p, 95 % bootstrap
CI; from `bench/analyze.py`):

| comparison | ΔF1 | SE | t | p | 95 % CI |
|---|---:|---:|---:|---:|---|
| ProphetKV − naive | +0.060 | 0.026 | 2.27 | 0.023 | [+0.006, +0.110] |
| CacheBlend − naive | +0.055 | 0.027 | 2.04 | 0.041 | [+0.002, +0.107] |
| ProphetKV − CacheBlend | +0.005 | 0.023 | 0.22 | 0.83 | [−0.041, +0.048] |
| ProphetKV − full | +0.020 | 0.019 | 1.07 | 0.29 | [−0.016, +0.057] |
| CacheBlend − full | +0.015 | 0.023 | 0.65 | 0.52 | [−0.031, +0.062] |

Interpretation: the third model size gives the same picture as 3B, with the
same caveats: ProphetKV and CacheBlend are inside noise of each other
(+0.005 F1, p 0.83), both beat naive reuse significantly, and the
reuse-above-full gap is smaller and not significant (+0.020, t 1.07). Both
reuse modes selected 1,201 context tokens on average (bottom-up
`floor(0.2 * C)`). Mean per-example mode time (`sec_mode`, the forward pass
only; the shared chunk prefill and the greedy generation are timed
separately; HF dense engine, not a latency measurement): full 0.056 s,
naive 0.016 s, CacheBlend 0.059 s, ProphetKV 0.075 s.

*Provenance note (28 Dec 2026)*: the first 0.5B and 3B n = 150 runs were made
before the review fixes to the engine (alpha scores are now computed in
float32, not the model dtype; the Stage II mask honours query positions). The
0.5B table above is the re-run with the post-fix engine
(`musique_0.5b_n150_p02.json`; `full` outputs identical to the old run
150/150, the reuse paths shifted: old naive 0.121, CacheBlend 0.153,
ProphetKV 0.147). A further 0.5B re-run on the current engine (cuDNN
masked attention, last-row `lm_head`) is
`musique_0.5b_n150_p02_cudnn.json` (full 0.129, naive 0.112, CacheBlend
0.149, ProphetKV 0.151; outputs identical 150/150, 150/150, 112/150,
118/150; ProphetKV − CacheBlend +0.0018, p 0.89). The 1.5B run is also with the post-fix engine, but it
predates the cuDNN masked-attention default (60c8c4b) and the last-row
`lm_head` (3302660); its re-run on the current engine is
`musique_1.5b_n150_p02_cudnn.json` (full 0.195, naive 0.155, CacheBlend
0.207, ProphetKV 0.217; outputs identical 150/150, 150/150, 121/150,
129/150). The 3B n = 150 run was re-run on the current engine as well
(`musique_3b_n150_p02_cudnn.json`, the 3B section above); the 3B
ratio-check files (`musique_3b_n50_p1.0.json`,
`musique_3b_n30_start50_p0.5.json`, `musique_3b_n30_start50_p0.1.json`) are
still from the pre-fix series.

**Qwen2.5-1.5B-Instruct, WikiMQA (second dataset), 150 examples, p = 0.2,
check_layer = 1** (`bench/results/wikimqa_1.5b_n150_p02.json`; run 28 Dec with
the current engine defaults — input validation, last-row `lm_head`, cuDNN
masked attention; context lengths 5,403–7,020 Qwen2.5 tokens, median 6,062;
query span 39–64 tokens; 1,222 context tokens selected on average):

| mode | F1 | EM |
|---|---:|---:|
| full prefill | 0.306 | 0.260 |
| naive reuse | 0.206 | 0.100 |
| CacheBlend HKVD | 0.289 | 0.233 |
| ProphetKV | 0.261 | 0.213 |

Paired differences over the same 150 examples (mean, SE, t, p, 95 % bootstrap
CI, W/L/T, exact sign p; `bench/analyze.py`):

| comparison | ΔF1 | SE | t | p | 95 % CI | W/L/T | sign p |
|---|---:|---:|---:|---:|---|---:|---:|
| ProphetKV − naive | +0.055 | 0.030 | 1.82 | 0.069 | [−0.004, +0.117] | 33/16/101 | 0.021 |
| CacheBlend − naive | +0.083 | 0.031 | 2.68 | 0.007 | [+0.024, +0.145] | 32/13/105 | 0.007 |
| ProphetKV − CacheBlend | −0.028 | 0.026 | −1.10 | 0.273 | [−0.078, +0.021] | 11/14/125 | 0.690 |
| ProphetKV − full | −0.045 | 0.030 | −1.47 | 0.141 | [−0.103, +0.014] | 16/21/113 | 0.511 |
| CacheBlend − full | −0.017 | 0.027 | −0.63 | 0.530 | [−0.070, +0.035] | 14/17/119 | 0.720 |

Interpretation:

* On WikiMQA the reuse methods sit **below** the full-prefill reference, as
  in the paper's setting (ProphetKV − full −0.045, t −1.47; CacheBlend − full
  −0.017, t −0.63; neither significant at n = 150). ProphetKV − CacheBlend is
  −0.028 (SE 0.026, t −1.10, p 0.27): the two reuse rules are not
  distinguishable at n = 150, and here ProphetKV's point estimate is the
  lower of the two (on Musique 1.5B it was the higher by +0.005). This run
  does not show ProphetKV > CacheBlend on either dataset.
* Both reuse methods beat naive reuse: CacheBlend +0.083 (t 2.68, p 0.007),
  ProphetKV +0.055 (t 1.82, p 0.069; sign p 0.021).
* **The Musique anomaly (reuse ≥ full) does not replicate on WikiMQA**: full
  prefill is the top score here. That supports the earlier reading that the
  Musique excess belongs to that prompt/dataset (raw completion prompt,
  rambling) rather than to a broken full-prefill baseline.
* This run used the current engine defaults, including the cuDNN
  masked-attention path (`_partial_forward`; `full` never calls it, and the
  cuDNN kernel agrees with the default kernel to bf16 rounding:
  `bench/results/attn_microbench_0.5b.json`).

**Anomaly study — chat-template layout vs the raw completion prompt,
Qwen2.5-1.5B-Instruct, Musique n=150, p=0.2**
(`bench/results/musique_1.5b_n150_p02_chat.json`, run with `--layout chat`;
the same 150 examples as the raw-layout 1.5B run above):

| mode | raw F1 | chat F1 | chat − raw (paired) | W/L/T |
|---|---:|---:|---:|---:|
| full prefill | 0.195 | 0.240 | +0.045 (SE 0.024, t 1.93) | 30/18/102 |
| naive reuse | 0.155 | 0.187 | +0.032 (t 1.42) | 32/24/94 |
| CacheBlend HKVD | 0.210 | 0.214 | +0.004 (t 0.18) | 25/21/104 |
| ProphetKV | 0.215 | 0.246 | +0.031 (t 1.31) | 26/20/104 |

Paired differences within the chat-layout run (mean, SE, t, p, 95 % CI,
W/L/T, sign p; `bench/analyze.py`):

| comparison | ΔF1 | SE | t | p | 95 % CI | W/L/T | sign p |
|---|---:|---:|---:|---:|---|---:|---:|
| ProphetKV − naive | +0.059 | 0.024 | 2.42 | 0.016 | [+0.011, +0.106] | 27/14/109 | 0.060 |
| CacheBlend − naive | +0.027 | 0.023 | 1.19 | 0.234 | [−0.017, +0.072] | 20/13/117 | 0.296 |
| ProphetKV − CacheBlend | +0.032 | 0.019 | 1.68 | 0.094 | [−0.005, +0.068] | 15/10/125 | 0.424 |
| ProphetKV − full | +0.006 | 0.022 | 0.27 | 0.788 | [−0.037, +0.046] | 18/13/119 | 0.473 |
| CacheBlend − full | −0.026 | 0.024 | −1.06 | 0.290 | [−0.073, +0.021] | 17/16/117 | 1.000 |

Interpretation:

* The chat template lifts `full` prefill the most (+0.045, t 1.93) and
  CacheBlend almost not at all (+0.004). The raw-layout excess of the reuse
  methods over full prefill (ProphetKV − full +0.020, CacheBlend − full
  +0.015) becomes ProphetKV − full +0.006 (t 0.27) and CacheBlend − full
  −0.026 (t −1.06): under the model's own chat template full prefill is
  statistically level with the top (ProphetKV 0.246 vs full 0.240, +0.006,
  t 0.27) and above CacheBlend. The anomaly is tied to the raw completion
  prompt, as the WikiMQA run also suggested.
* ProphetKV − CacheBlend is +0.032 (SE 0.019, t 1.68, p 0.094; 15/10/125):
  still not significant at n = 150, in the same direction as the raw-layout
  Musique run (+0.005).
* The prompt layout: `bench/common.py: build_chat_example_tokens` applies
  `tokenizer.apply_chat_template` (system + user: passages + question) and
  cuts the token sequence at the chunk-text character spans, so
  `prefix + chunks + query` equals the templated token sequence exactly.
  This run used the current engine defaults (cuDNN masked attention).

**Anomaly study — first-token logit probe, Qwen2.5-1.5B-Instruct, Musique
n=150, p=0.2, raw layout** (`bench/results/first_token_1.5b_n150_p02.json`,
`bench/first_token_probe.py`; paired tables from
`bench/first_token_analyze.py`; no greedy decoding):

For each example the probe records the next-token distribution at the answer
position of every mode: top-1 probability, entropy, top-1 agreement between
modes, and the probability the mode gives to a plausible first token of the
gold answer.  "Plausible first token" is the set of token ids obtained by
tokenising each gold answer bare and with a leading space, and with its first
letter in both cases (the stored raw-layout outputs start with a space on
124/150 full, 150/150 naive, 136/150 CacheBlend, 133/150 ProphetKV and bare
on the rest; F1 is case-insensitive).  `gold_prob` is the best probability
over that set and `gold_rank` counts tokens strictly more probable than it.
Top-1 ties are broken to the lower token id (a stable sort, as
`torch.argmax` does).  The probe runs with the current engine defaults
(cuDNN masked attention, last-row `lm_head`).

| mode | mean top-1 prob | mean entropy | top-1 = gold | mean gold prob | median gold rank |
|---|---:|---:|---:|---:|---:|
| full prefill | 0.438 | 2.388 | 0.180 | 0.1119 | 15.0 |
| naive reuse | 0.357 | 3.274 | 0.133 | 0.0716 | 25.5 |
| CacheBlend HKVD | 0.399 | 2.749 | 0.147 | 0.0957 | 18.0 |
| ProphetKV | 0.469 | 2.355 | 0.147 | 0.1033 | 15.5 |

Paired differences over the 150 examples (mean, SE, t, p, 95 % CI, W/L/T,
exact sign p; nine uncorrected comparisons):

| comparison | metric | Δ | SE | t | p | 95 % CI | W/L/T | sign p |
|---|---|---:|---:|---:|---:|---|---:|---:|
| ProphetKV − full | gold prob | −0.0085 | 0.0084 | −1.01 | 0.311 | [−0.0256, +0.0068] | 75/70/5 | 0.740 |
| CacheBlend − full | gold prob | −0.0162 | 0.0102 | −1.59 | 0.112 | [−0.0359, +0.0030] | 76/73/1 | 0.870 |
| ProphetKV − CacheBlend | gold prob | +0.0077 | 0.0085 | 0.90 | 0.369 | [−0.0095, +0.0245] | 73/77/0 | 0.807 |
| ProphetKV − full | top-1 prob | +0.0302 | 0.0161 | 1.88 | 0.060 | [−0.0007, +0.0633] | 85/65/0 | 0.121 |
| CacheBlend − full | top-1 prob | −0.0391 | 0.0167 | −2.34 | 0.019 | [−0.0720, −0.0045] | 64/86/0 | 0.086 |
| ProphetKV − CacheBlend | top-1 prob | +0.0693 | 0.0132 | 5.24 | <0.001 | [+0.0438, +0.0950] | 104/46/0 | <0.001 |
| ProphetKV − full | entropy | −0.0335 | 0.0679 | −0.49 | 0.622 | [−0.1715, +0.1031] | 68/82/0 | 0.288 |
| CacheBlend − full | entropy | +0.3608 | 0.0770 | 4.68 | <0.001 | [+0.2081, +0.5131] | 99/51/0 | <0.001 |
| ProphetKV − CacheBlend | entropy | −0.3942 | 0.0598 | −6.59 | <0.001 | [−0.5099, −0.2791] | 39/111/0 | <0.001 |

Top-1 agreement: ProphetKV vs full 0.420, CacheBlend vs full 0.373,
ProphetKV vs CacheBlend 0.527.

Cross-checks (`bench/first_token_crosscheck.py`; the probe's top-1 token id
against the greedy first token id of a stored `run_eval.py` result):

* Same engine: against the current-engine 1.5B re-run
  (`musique_1.5b_n150_p02_cudnn.json`, which stores the greedy
  `first_token_id`), the probe top-1 matches **150/150 for all four modes**
  (`bench/results/first_token_1.5b_crosscheck_cudnn.json`) — the probe's
  logits are the same computation as the evaluation's greedy first step.
* Earlier engine: against the stored raw-layout 1.5B run above
  (`musique_1.5b_n150_p02.json`, made before the cuDNN masked-attention
  kernel 60c8c4b and the last-row `lm_head` 3302660), the match is 149/150
  full, 150/150 naive, 140/150 CacheBlend, 145/150 ProphetKV
  (`bench/results/first_token_1.5b_crosscheck.json`; mismatches classified
  decode-boundary 1/0/3/2, top-2 probability tie 0/0/3/0, other 0/0/4/3).
  The engine difference is visible in the re-run itself: the cuDNN masked
  attention changes the decoded text on 21/150 (ProphetKV) and 29/150
  (CacheBlend) examples but leaves full and naive identical 150/150, and the
  F1 means stay full 0.195, naive 0.155, CacheBlend 0.207 (was 0.210),
  ProphetKV 0.217 (was 0.215); the paired differences keep their signs
  (ProphetKV − CacheBlend +0.010, p 0.66; ProphetKV − full +0.023, t 1.18).

Reading:

* With the plausible gold encodings the reuse modes are not significantly
  different from full on the first gold token: ProphetKV − full −0.0085
  (t −1.01, p 0.31; 75/70/5), CacheBlend − full −0.0162 (t −1.59, p 0.11;
  76/73/1), ProphetKV − CacheBlend +0.0077 (t 0.90, p 0.37; 73/77/0).  An
  earlier version of this probe restricted the gold token to `" " + answer`
  and reported a significant deficit for both reuse modes (−0.017, p 0.009);
  that was an artefact of one encoding — in the stored outputs most answers
  start bare or with a lowercase letter (112/150 full, 122/150 CacheBlend,
  131/150 ProphetKV; naive is the exception at 34/150), so the single spaced
  capitalised encoding missed many first tokens — and is withdrawn (the
  withdrawn run's JSON is not stored).
* Sharpness separates the two rules: ProphetKV is sharper than CacheBlend
  (top-1 prob +0.069, t 5.24, p < 0.001; entropy −0.394, t −6.59, p < 0.001)
  and not significantly different from full (entropy t −0.49; top-1 prob
  +0.030, p 0.060 — not significant at 0.05).  CacheBlend is flatter than
  full (entropy +0.361, t 4.68, p < 0.001; top-1 prob −0.039, t −2.34,
  p 0.019), with a lower top-1 probability than full on 86 of 150 examples.
  With nine uncorrected tests, a Bonferroni-style threshold 0.05/9 ≈ 0.0056
  leaves only the ProphetKV − CacheBlend top-1 prob and entropy differences
  and the CacheBlend − full entropy difference.
* Reuse changes the answer's opening token: top-1 agreement with full is
  42 % (ProphetKV) and 37 % (CacheBlend), and the two reuse rules agree with
  each other on 53 % of examples.  The top-1 token is a plausible first gold
  token on 18 % of examples for full, 13 % naive, 15 % CacheBlend and 15 %
  ProphetKV.

**Anomaly study — first-token logit probe on the chat-template layout,
Qwen2.5-1.5B-Instruct, Musique n=150, p=0.2**
(`bench/results/first_token_1.5b_n150_p02_chat.json`, `--layout chat`;
gold tokens bare, first letter in both cases — no stored chat-layout output
starts with a space; same prompt/engine as the chat-layout eval above):

| mode | mean top-1 prob | mean entropy | top-1 = gold | mean gold prob | median gold rank |
|---|---:|---:|---:|---:|---:|
| full prefill | 0.578 | 1.726 | 0.213 | 0.1732 | 8.5 |
| naive reuse | 0.323 | 3.360 | 0.207 | 0.0936 | 13.0 |
| CacheBlend HKVD | 0.533 | 2.012 | 0.167 | 0.1300 | 12.0 |
| ProphetKV | 0.588 | 1.764 | 0.173 | 0.1487 | 12.0 |

Paired differences (mean, SE, t, p, 95 % CI, W/L/T, sign p; nine uncorrected
comparisons):

| comparison | metric | Δ | SE | t | p | 95 % CI | W/L/T | sign p |
|---|---|---:|---:|---:|---:|---|---:|---:|
| ProphetKV − full | gold prob | −0.0245 | 0.0153 | −1.60 | 0.109 | [−0.0556, +0.0046] | 65/84/1 | 0.140 |
| CacheBlend − full | gold prob | −0.0432 | 0.0156 | −2.76 | 0.006 | [−0.0754, −0.0130] | 62/88/0 | 0.041 |
| ProphetKV − CacheBlend | gold prob | +0.0187 | 0.0098 | 1.90 | 0.057 | [+0.0003, +0.0391] | 73/75/2 | 0.935 |
| ProphetKV − full | top-1 prob | +0.0105 | 0.0165 | 0.64 | 0.524 | [−0.0213, +0.0438] | 74/76/0 | 0.935 |
| CacheBlend − full | top-1 prob | −0.0451 | 0.0177 | −2.55 | 0.011 | [−0.0799, −0.0115] | 53/97/0 | <0.001 |
| ProphetKV − CacheBlend | top-1 prob | +0.0556 | 0.0169 | 3.30 | 0.001 | [+0.0248, +0.0886] | 92/58/0 | 0.007 |
| ProphetKV − full | entropy | +0.0378 | 0.0629 | 0.60 | 0.548 | [−0.0853, +0.1580] | 78/72/0 | 0.683 |
| CacheBlend − full | entropy | +0.2857 | 0.0724 | 3.94 | <0.001 | [+0.1456, +0.4305] | 102/48/0 | <0.001 |
| ProphetKV − CacheBlend | entropy | −0.2479 | 0.0631 | −3.93 | <0.001 | [−0.3675, −0.1259] | 47/103/0 | <0.001 |

Top-1 agreement: ProphetKV vs full 0.500, CacheBlend vs full 0.473,
ProphetKV vs CacheBlend 0.613.  Cross-check against the stored chat-layout
eval (`bench/results/first_token_1.5b_crosscheck_chat.json`, same engine,
re-tokenised text): matched 145/150 full, 144/150 naive, 141/150 CacheBlend,
143/150 ProphetKV; every mismatch is a decode-boundary case (5/6/9/7), no
ties or other.

Reading:

* Under the chat template full, CacheBlend and ProphetKV have much sharper
  first-token distributions than in the raw layout (full: top-1 prob 0.578
  vs 0.438, entropy 1.726 vs 2.388, mean gold prob 0.173 vs 0.112, median
  gold rank 8.5 vs 15.0; CacheBlend 0.533 vs 0.399, entropy 2.012 vs 2.749;
  ProphetKV 0.588 vs 0.469, entropy 1.764 vs 2.355) — the model is more
  confident at the answer position when prompted the way it was trained.
  Naive reuse is the exception: it is slightly flatter under the chat
  template (top-1 prob 0.323 vs 0.357, entropy 3.360 vs 3.274).
* The sharpness split between the two rules replicates: ProphetKV ≈ full
  (top-1 prob +0.010, t 0.64; entropy +0.038, t 0.60), CacheBlend flatter
  than full (top-1 prob −0.045, t −2.55; entropy +0.286, t 3.94, 102/48),
  ProphetKV sharper than CacheBlend (top-1 prob +0.056, t 3.30; entropy
  −0.248, t −3.93, lower entropy on 103 of 150 examples).
* Gold first-token probability: CacheBlend − full −0.043 (t −2.76, p 0.006;
  62/88, sign p 0.041), ProphetKV − full −0.024 (t −1.60, p 0.109; 65/84,
  sign p 0.140), ProphetKV − CacheBlend +0.019 (t 1.90, p 0.057; sign
  73/75, p 0.935).  Under the 0.05/9 threshold only the CacheBlend − full
  entropy, ProphetKV − CacheBlend entropy and ProphetKV − CacheBlend top-1
  prob differences survive; CacheBlend − full gold prob (p 0.006) sits on
  the line.
* Top-1 agreement is higher than in the raw layout: ProphetKV vs full 50 %,
  CacheBlend vs full 47 %, ProphetKV vs CacheBlend 61 % (raw: 42/37/53 %).
  The top-1 token is a plausible first gold token on 21 % of examples for
  full, 21 % naive, 17 % CacheBlend and 17 % ProphetKV.

**Anomaly study — first-token logit probe, Qwen2.5-0.5B-Instruct, Musique
n=150, p=0.2, raw layout** (`bench/results/first_token_0.5b_n150_p02.json`;
same probe, gold encodings and engine defaults as the 1.5B raw probe above):

| mode | mean top-1 prob | mean entropy | top-1 = gold | mean gold prob | median gold rank |
|---|---:|---:|---:|---:|---:|
| full prefill | 0.386 | 3.165 | 0.147 | 0.1043 | 20.5 |
| naive reuse | 0.296 | 3.995 | 0.100 | 0.0591 | 42.0 |
| CacheBlend HKVD | 0.426 | 2.998 | 0.153 | 0.1128 | 23.0 |
| ProphetKV | 0.409 | 3.083 | 0.153 | 0.1163 | 23.5 |

Paired differences (mean, SE, t, p, 95 % CI, W/L/T, sign p; nine uncorrected
comparisons):

| comparison | metric | Δ | SE | t | p | 95 % CI | W/L/T | sign p |
|---|---|---:|---:|---:|---:|---|---:|---:|
| ProphetKV − full | gold prob | +0.0120 | 0.0109 | 1.09 | 0.274 | [−0.0097, +0.0343] | 76/74/0 | 0.935 |
| CacheBlend − full | gold prob | +0.0085 | 0.0118 | 0.72 | 0.472 | [−0.0151, +0.0324] | 64/86/0 | 0.086 |
| ProphetKV − CacheBlend | gold prob | +0.0035 | 0.0031 | 1.13 | 0.259 | [−0.0022, +0.0095] | 75/72/3 | 0.869 |
| ProphetKV − full | top-1 prob | +0.0230 | 0.0168 | 1.37 | 0.171 | [−0.0089, +0.0549] | 84/66/0 | 0.165 |
| CacheBlend − full | top-1 prob | +0.0403 | 0.0181 | 2.22 | 0.026 | [+0.0066, +0.0755] | 83/67/0 | 0.221 |
| ProphetKV − CacheBlend | top-1 prob | −0.0174 | 0.0127 | −1.37 | 0.171 | [−0.0424, +0.0077] | 72/78/0 | 0.683 |
| ProphetKV − full | entropy | −0.0821 | 0.0905 | −0.91 | 0.364 | [−0.2530, +0.0976] | 69/81/0 | 0.369 |
| CacheBlend − full | entropy | −0.1672 | 0.0987 | −1.69 | 0.090 | [−0.3600, +0.0172] | 71/79/0 | 0.568 |
| ProphetKV − CacheBlend | entropy | +0.0851 | 0.0609 | 1.40 | 0.162 | [−0.0365, +0.2034] | 76/74/0 | 0.935 |

Top-1 agreement: ProphetKV vs full 0.493, CacheBlend vs full 0.513,
ProphetKV vs CacheBlend 0.680.  Cross-checks: against the stored 0.5B eval
(`musique_0.5b_n150_p02.json`, pre-cuDNN engine;
`bench/results/first_token_0.5b_crosscheck.json`) matched 145/150 full,
147/150 naive, 135/150 CacheBlend, 141/150 ProphetKV (mismatches
decode-boundary 5/3/7/4, tie 0/0/2/1, other 0/0/6/4); against the
current-engine re-run (`musique_0.5b_n150_p02_cudnn.json`;
`bench/results/first_token_0.5b_crosscheck_cudnn.json`) matched **150/150
for all four modes**.

Reading:

* At 0.5B the gold first-token probability differences are small and not
  significant: ProphetKV − full +0.012 (t 1.09, p 0.27), CacheBlend − full
  +0.009 (t 0.72, p 0.47), ProphetKV − CacheBlend +0.003 (t 1.13, p 0.26).
  Median gold rank: full 20.5, CacheBlend 23.0, ProphetKV 23.5.
* The sharpness split seen at 1.5B (ProphetKV sharper than CacheBlend,
  CacheBlend flatter than full) is much weaker at 0.5B and in the opposite
  direction: CacheBlend is slightly sharper than full (top-1 prob +0.040,
  t 2.22, p 0.026 uncorrected — nominal only, not under the 0.05/9
  threshold; entropy −0.167, t −1.69, p 0.090 not significant), and
  ProphetKV ≈ CacheBlend (top-1 prob −0.017, t −1.37; entropy +0.085,
  t 1.40).  The 1.5B sharpness order did not replicate at 0.5B.
* Agreement with full is higher than at 1.5B: ProphetKV vs full 49 %,
  CacheBlend vs full 51 %, ProphetKV vs CacheBlend 68 % (1.5B raw:
  42/37/53 %).  The top-1 token is a plausible first gold token on 15 % of
  examples for full, 10 % naive, 15 % CacheBlend and 15 % ProphetKV.

**Anomaly study — first-token logit probe on WikiMQA (second dataset),
Qwen2.5-1.5B-Instruct, n=150, p=0.2, raw layout**
(`bench/results/first_token_1.5b_wikimqa_n150_p02.json`; same probe, gold
encodings and engine defaults as the 1.5B raw probe above):

| mode | mean top-1 prob | mean entropy | top-1 = gold | mean gold prob | median gold rank |
|---|---:|---:|---:|---:|---:|
| full prefill | 0.424 | 2.400 | 0.340 | 0.2076 | 2.0 |
| naive reuse | 0.412 | 3.082 | 0.280 | 0.1779 | 3.5 |
| CacheBlend HKVD | 0.402 | 2.656 | 0.320 | 0.1967 | 2.0 |
| ProphetKV | 0.425 | 2.468 | 0.300 | 0.1936 | 2.0 |

Paired differences (mean, SE, t, p, 95 % CI, W/L/T, sign p; nine uncorrected
comparisons):

| comparison | metric | Δ | SE | t | p | 95 % CI | W/L/T | sign p |
|---|---|---:|---:|---:|---:|---|---:|---:|
| ProphetKV − full | gold prob | −0.0140 | 0.0103 | −1.36 | 0.173 | [−0.0351, +0.0042] | 76/74/0 | 0.935 |
| CacheBlend − full | gold prob | −0.0109 | 0.0094 | −1.16 | 0.247 | [−0.0297, +0.0067] | 78/71/1 | 0.623 |
| ProphetKV − CacheBlend | gold prob | −0.0031 | 0.0079 | −0.39 | 0.699 | [−0.0183, +0.0116] | 69/81/0 | 0.369 |
| ProphetKV − full | top-1 prob | +0.0009 | 0.0164 | 0.05 | 0.957 | [−0.0299, +0.0325] | 76/74/0 | 0.935 |
| CacheBlend − full | top-1 prob | −0.0223 | 0.0152 | −1.46 | 0.144 | [−0.0515, +0.0058] | 68/82/0 | 0.288 |
| ProphetKV − CacheBlend | top-1 prob | +0.0231 | 0.0127 | 1.81 | 0.070 | [−0.0018, +0.0484] | 84/66/0 | 0.165 |
| ProphetKV − full | entropy | +0.0680 | 0.0835 | 0.81 | 0.415 | [−0.0979, +0.2198] | 85/65/0 | 0.121 |
| CacheBlend − full | entropy | +0.2557 | 0.0751 | 3.40 | 0.001 | [+0.1098, +0.3922] | 88/62/0 | 0.041 |
| ProphetKV − CacheBlend | entropy | −0.1876 | 0.0674 | −2.78 | 0.005 | [−0.3263, −0.0635] | 63/87/0 | 0.060 |

Top-1 agreement: ProphetKV vs full 0.473, CacheBlend vs full 0.493,
ProphetKV vs CacheBlend 0.633.  Cross-check against the stored WikiMQA eval
(`wikimqa_1.5b_n150_p02.json`; `bench/results/first_token_1.5b_wikimqa_crosscheck.json`,
same engine, re-tokenised text): 149/150 matched for every mode, one
decode-boundary mismatch each, no ties or other.

Reading:

* Gold first-token probability: all three paired differences are not
  significant (ProphetKV − full −0.014, t −1.36, p 0.17; CacheBlend − full
  −0.011, t −1.16, p 0.25; ProphetKV − CacheBlend −0.003, t −0.39, p 0.70);
  the median gold rank is 2.0 for full, CacheBlend and ProphetKV (naive 3.5).
  Answers on WikiMQA are short entities, so the first token is a plausible
  gold token far more often than on Musique (top-1 = gold: 34 % full, 28 %
  naive, 32 % CacheBlend, 30 % ProphetKV; Musique raw 1.5B: 18/13/15/15 %).
* The 1.5B sharpness split replicates on this second dataset: ProphetKV ≈
  full (entropy +0.068, t 0.81; top-1 prob +0.001, t 0.05), CacheBlend
  flatter than full (entropy +0.256, t 3.40, p 0.001; top-1 prob −0.022,
  t −1.46), ProphetKV sharper than CacheBlend (entropy −0.188, t −2.78,
  p 0.005; top-1 prob +0.023, t 1.81, p 0.070).  Under the 0.05/9 threshold
  only CacheBlend − full entropy and ProphetKV − CacheBlend entropy survive.
* Summary of the sharpness ordering across the nine probes so far:

| probe | sharpness ordering (first-token distribution) |
|---|---|
| 1.5B Musique raw | ProphetKV ≈ full; CacheBlend flatter than full; ProphetKV sharper than CacheBlend |
| 1.5B Musique chat | same ordering |
| 1.5B WikiMQA raw | same ordering (entropy significant, top-1 prob direction) |
| 0.5B Musique raw | no split (reversed vs 1.5B): CacheBlend slightly sharper than full (top-1 prob +0.040, p 0.026 uncorrected); ProphetKV ≈ CacheBlend |
| 0.5B Musique chat | both reuse modes sharper than full; ProphetKV ≈ CacheBlend |
| 0.5B WikiMQA raw | weak same-direction split: ProphetKV ≈ full; CacheBlend slightly flatter than full; ProphetKV slightly sharper than CacheBlend (nominal only) |
| 1.5B WikiMQA chat | same ordering but weaker: ProphetKV ≈ full; CacheBlend flatter than full (entropy p 0.001); ProphetKV slightly sharper than CacheBlend (n.s.) |
| 3B Musique raw | reversed: ProphetKV flatter than full (top-1 prob −0.066, p 0.002; entropy +0.222, p 0.001) and flatter than CacheBlend (entropy +0.244, p < 0.001); CacheBlend ≈ full |
| 3B WikiMQA raw | no significant split: ProphetKV ≈ full, CacheBlend ≈ full, ProphetKV ≈ CacheBlend (all nine paired differences n.s.; wide CIs) |

**Anomaly study — first-token logit probe on WikiMQA, Qwen2.5-0.5B-Instruct,
n=150, p=0.2, raw layout** (`bench/results/first_token_0.5b_wikimqa_n150_p02.json`;
same probe, gold encodings and engine defaults as the other raw-layout
probes; the matching 0.5B WikiMQA eval `wikimqa_0.5b_n150_p02.json` gives
F1 full 0.163, naive 0.113, CacheBlend 0.176, ProphetKV 0.152 — CacheBlend's
point estimate is above full, not significantly: CB − full +0.012, t 0.64;
PKV − CB −0.024, t −1.33):

| mode | mean top-1 prob | mean entropy | top-1 = gold | mean gold prob | median gold rank |
|---|---:|---:|---:|---:|---:|
| full prefill | 0.521 | 2.254 | 0.260 | 0.2323 | 2.0 |
| naive reuse | 0.430 | 3.106 | 0.233 | 0.1790 | 2.0 |
| CacheBlend HKVD | 0.500 | 2.332 | 0.267 | 0.2307 | 2.0 |
| ProphetKV | 0.519 | 2.238 | 0.267 | 0.2229 | 2.0 |

Paired differences (mean, SE, t, p, 95 % CI, W/L/T, sign p; nine uncorrected
comparisons):

| comparison | metric | Δ | SE | t | p | 95 % CI | W/L/T | sign p |
|---|---|---:|---:|---:|---:|---|---:|---:|
| ProphetKV − full | gold prob | −0.0094 | 0.0094 | −0.99 | 0.320 | [−0.0286, +0.0076] | 71/76/3 | 0.742 |
| CacheBlend − full | gold prob | −0.0016 | 0.0086 | −0.19 | 0.853 | [−0.0193, +0.0135] | 73/75/2 | 0.935 |
| ProphetKV − CacheBlend | gold prob | −0.0078 | 0.0043 | −1.80 | 0.072 | [−0.0172, +0.0004] | 76/70/4 | 0.679 |
| ProphetKV − full | top-1 prob | −0.0012 | 0.0132 | −0.09 | 0.927 | [−0.0275, +0.0241] | 78/72/0 | 0.683 |
| CacheBlend − full | top-1 prob | −0.0203 | 0.0122 | −1.66 | 0.096 | [−0.0448, +0.0028] | 72/78/0 | 0.683 |
| ProphetKV − CacheBlend | top-1 prob | +0.0191 | 0.0092 | 2.07 | 0.038 | [+0.0016, +0.0377] | 87/63/0 | 0.060 |
| ProphetKV − full | entropy | −0.0161 | 0.0622 | −0.26 | 0.796 | [−0.1360, +0.1102] | 69/81/0 | 0.369 |
| CacheBlend − full | entropy | +0.0780 | 0.0577 | 1.35 | 0.177 | [−0.0330, +0.1938] | 76/74/0 | 0.935 |
| ProphetKV − CacheBlend | entropy | −0.0941 | 0.0384 | −2.45 | 0.014 | [−0.1707, −0.0223] | 71/79/0 | 0.568 |

Top-1 agreement: ProphetKV vs full 0.733, CacheBlend vs full 0.687,
ProphetKV vs CacheBlend 0.793.  Cross-check against the same-engine 0.5B
WikiMQA eval (`wikimqa_0.5b_n150_p02.json`, which stores `first_token_id`;
`bench/results/first_token_0.5b_wikimqa_crosscheck.json`): 150/150 matched
for all four modes.

Reading:

* Gold first-token probability: all three paired differences are small and
  not significant (ProphetKV − full −0.009, t −0.99, p 0.32; CacheBlend −
  full −0.002, t −0.19, p 0.85; ProphetKV − CacheBlend −0.008, t −1.80,
  p 0.072); median gold rank 2.0 for every mode; top-1 = gold 26/23/27/27 %.
* Sharpness: ProphetKV ≈ full (top-1 prob −0.001, t −0.09; entropy −0.016,
  t −0.26); CacheBlend slightly flatter than full (top-1 prob −0.020,
  t −1.66, p 0.096; entropy +0.078, t 1.35, p 0.177) and ProphetKV slightly
  sharper than CacheBlend (top-1 prob +0.019, t 2.07, p 0.038; entropy
  −0.094, t −2.45, p 0.014) — the same direction as the 1.5B split but
  weaker (nominal only, not under the 0.05/9 threshold).
* Top-1 agreement is much higher than on 0.5B Musique raw: ProphetKV vs
  full 73 %, CacheBlend vs full 69 %, ProphetKV vs CacheBlend 79 % (Musique
  raw 0.5B: 49/51/68 %).

**Anomaly study — first-token logit probe on WikiMQA with the chat-template
layout, Qwen2.5-1.5B-Instruct, n=150, p=0.2**
(`bench/results/first_token_1.5b_wikimqa_n150_p02_chat.json`, `--layout chat`;
gold tokens bare × case; the matching chat-layout eval
`wikimqa_1.5b_n150_p02_chat.json` gives F1 full 0.276, naive 0.230,
CacheBlend 0.248, ProphetKV 0.224 — full on top: ProphetKV − full −0.051
(t −1.94, p 0.052; 7/19/124), CacheBlend − full −0.028 (t −1.22, p 0.224),
ProphetKV − CacheBlend −0.024 (t −0.88, p 0.381)):

| mode | mean top-1 prob | mean entropy | top-1 = gold | mean gold prob | median gold rank |
|---|---:|---:|---:|---:|---:|
| full prefill | 0.617 | 1.564 | 0.300 | 0.2609 | 2.0 |
| naive reuse | 0.397 | 3.180 | 0.287 | 0.1836 | 3.0 |
| CacheBlend HKVD | 0.582 | 1.805 | 0.287 | 0.2560 | 2.5 |
| ProphetKV | 0.597 | 1.691 | 0.267 | 0.2360 | 2.0 |

Paired differences (mean, SE, t, p, 95 % CI, W/L/T, sign p; nine uncorrected
comparisons):

| comparison | metric | Δ | SE | t | p | 95 % CI | W/L/T | sign p |
|---|---|---:|---:|---:|---:|---|---:|---:|
| ProphetKV − full | gold prob | −0.0250 | 0.0130 | −1.91 | 0.056 | [−0.0533, +0.0007] | 64/86/0 | 0.086 |
| CacheBlend − full | gold prob | −0.0050 | 0.0110 | −0.45 | 0.651 | [−0.0259, +0.0159] | 79/71/0 | 0.568 |
| ProphetKV − CacheBlend | gold prob | −0.0200 | 0.0099 | −2.02 | 0.044 | [−0.0402, −0.0009] | 60/90/0 | 0.018 |
| ProphetKV − full | top-1 prob | −0.0201 | 0.0185 | −1.08 | 0.279 | [−0.0570, +0.0175] | 66/84/0 | 0.165 |
| CacheBlend − full | top-1 prob | −0.0356 | 0.0176 | −2.02 | 0.043 | [−0.0691, +0.0009] | 56/94/0 | 0.002 |
| ProphetKV − CacheBlend | top-1 prob | +0.0156 | 0.0153 | 1.02 | 0.309 | [−0.0152, +0.0449] | 79/71/0 | 0.568 |
| ProphetKV − full | entropy | +0.1271 | 0.0742 | 1.71 | 0.087 | [−0.0213, +0.2712] | 93/57/0 | 0.004 |
| CacheBlend − full | entropy | +0.2412 | 0.0713 | 3.38 | 0.001 | [+0.1014, +0.3876] | 98/52/0 | <0.001 |
| ProphetKV − CacheBlend | entropy | −0.1141 | 0.0641 | −1.78 | 0.075 | [−0.2402, +0.0135] | 72/78/0 | 0.683 |

Top-1 agreement: ProphetKV vs full 0.647, CacheBlend vs full 0.600,
ProphetKV vs CacheBlend 0.653.  Cross-check against the same-engine chat
eval (`wikimqa_1.5b_n150_p02_chat.json`, which stores `first_token_id`;
`bench/results/first_token_1.5b_wikimqa_crosscheck_chat.json`): 150/150
matched for all four modes.

Reading:

* Gold first-token probability: ProphetKV below full by −0.025 (t −1.91,
  p 0.056; 64/86/0, sign p 0.086), CacheBlend ≈ full (−0.005, t −0.45,
  p 0.65), and ProphetKV below CacheBlend by −0.020 (t −2.02, p 0.044;
  60/90/0, sign p 0.018).  Median gold rank 2.0 (CacheBlend 2.5, naive 3.0);
  top-1 = gold 30/29/29/27 %.
* Sharpness: CacheBlend flatter than full (entropy +0.241, t 3.38, p 0.001,
  98/52; top-1 prob −0.036, t −2.02, p 0.043); ProphetKV ≈ full (entropy
  +0.127, t 1.71, p 0.087; top-1 prob −0.020, t −1.08, p 0.28); ProphetKV
  slightly sharper than CacheBlend (entropy −0.114, t −1.78, p 0.075; top-1
  prob +0.016, t 1.02).  The same ordering direction as the other 1.5B
  settings, but weaker than Musique raw/chat.  Under the 0.05/9 threshold
  only CacheBlend − full entropy survives; the ProphetKV − CacheBlend gold
  prob (p 0.044) and CacheBlend − full top-1 prob (p 0.043) are nominal.
* Top-1 agreement: ProphetKV vs full 65 %, CacheBlend vs full 60 %, ProphetKV
  vs CacheBlend 65 %.

**Anomaly study — first-token logit probe on the chat-template layout,
Qwen2.5-0.5B-Instruct, Musique n=150, p=0.2**
(`bench/results/first_token_0.5b_n150_p02_chat.json`, `--layout chat`; gold
tokens bare × case; same prompt/engine as the 0.5B chat-layout eval
`musique_0.5b_n150_p02_chat.json`: full F1 0.150, naive 0.055, CacheBlend
0.094, ProphetKV 0.098 — full above both reuse modes on F1, and the only
setting here where that gap is nominally significant: ProphetKV − full
−0.052 (t −2.34, p 0.020), CacheBlend − full −0.056 (t −2.47, p 0.013)):

| mode | mean top-1 prob | mean entropy | top-1 = gold | mean gold prob | median gold rank |
|---|---:|---:|---:|---:|---:|
| full prefill | 0.430 | 2.529 | 0.140 | 0.0947 | 17.0 |
| naive reuse | 0.575 | 1.875 | 0.020 | 0.0194 | 48.5 |
| CacheBlend HKVD | 0.488 | 2.115 | 0.073 | 0.0633 | 19.5 |
| ProphetKV | 0.488 | 2.155 | 0.087 | 0.0692 | 23.0 |

Paired differences (mean, SE, t, p, 95 % CI, W/L/T, sign p; nine uncorrected
comparisons):

| comparison | metric | Δ | SE | t | p | 95 % CI | W/L/T | sign p |
|---|---|---:|---:|---:|---:|---|---:|---:|
| ProphetKV − full | gold prob | −0.0255 | 0.0083 | −3.08 | 0.002 | [−0.0409, −0.0099] | 52/97/1 | <0.001 |
| CacheBlend − full | gold prob | −0.0313 | 0.0086 | −3.64 | <0.001 | [−0.0478, −0.0153] | 58/92/0 | 0.007 |
| ProphetKV − CacheBlend | gold prob | +0.0058 | 0.0054 | 1.08 | 0.281 | [−0.0038, +0.0173] | 74/75/1 | 1.000 |
| ProphetKV − full | top-1 prob | +0.0580 | 0.0165 | 3.52 | <0.001 | [+0.0246, +0.0898] | 97/53/0 | <0.001 |
| CacheBlend − full | top-1 prob | +0.0578 | 0.0159 | 3.64 | <0.001 | [+0.0267, +0.0875] | 92/58/0 | 0.007 |
| ProphetKV − CacheBlend | top-1 prob | +0.0002 | 0.0118 | 0.01 | 0.988 | [−0.0216, +0.0229] | 75/75/0 | 1.000 |
| ProphetKV − full | entropy | −0.3737 | 0.0653 | −5.73 | <0.001 | [−0.5086, −0.2432] | 41/109/0 | <0.001 |
| CacheBlend − full | entropy | −0.4136 | 0.0674 | −6.14 | <0.001 | [−0.5521, −0.2839] | 44/106/0 | <0.001 |
| ProphetKV − CacheBlend | entropy | +0.0399 | 0.0387 | 1.03 | 0.303 | [−0.0368, +0.1146] | 81/69/0 | 0.369 |

Top-1 agreement: ProphetKV vs full 0.513, CacheBlend vs full 0.507,
ProphetKV vs CacheBlend 0.713.  Cross-check against the same-engine chat
eval (`musique_0.5b_n150_p02_chat.json`, which stores `first_token_id`;
`bench/results/first_token_0.5b_crosscheck_chat.json`): 150/150 matched for
all four modes.

Reading:

* At 0.5B under the chat template both reuse modes are sharper than full
  (top-1 prob +0.058 each, t 3.52 / 3.64; entropy −0.374 and −0.414,
  t −5.73 / −6.14), and ProphetKV ≈ CacheBlend (top-1 prob +0.0002, t 0.01;
  entropy +0.040, t 1.03).  The sharpness ordering therefore changes with
  model and layout: the 1.5B ordering (ProphetKV ≈ full, CacheBlend flatter)
  is not universal.
* Gold first-token probability: both reuse modes are below full — ProphetKV
  −0.0255 (t −3.08, p 0.002; 52/97/1, sign p < 0.001), CacheBlend −0.0313
  (t −3.64, p < 0.001; 58/92/0, sign p 0.007); ProphetKV − CacheBlend +0.0058
  (t 1.08, p 0.28).  Under the 0.05/9 threshold the gold-prob differences
  and the entropy / top-1-prob differences against full all survive.  This
  is the only setting here where full is above both reuse modes on F1 with
  nominal significance (see the header): the first-token probe shows the
  reuse deficit on the gold token there.  At ~65 % of full prefill the F1
  level is still far from the paper's 96–101 % of full.
* naive is the outlier: the most confident mode at the first position
  (top-1 prob 0.575, entropy 1.875) yet it gives the gold token the least
  probability (0.0194; top-1 = gold on 2 % of examples) — confidently wrong
  (F1 0.055).

**First-token statistics vs per-example F1 differences** (`bench/first_token_links.py`;
`bench/results/first_token_links_{1.5b_raw,1.5b_chat,0.5b_raw,1.5b_wikimqa_raw,0.5b_chat,0.5b_wikimqa_raw,1.5b_wikimqa_chat,3b_raw,3b_wikimqa_raw}.json`):
per example, `dF1 = F1_a − F1_b` (greedy eval, same-engine result) against
`dgold = gold_prob_a − gold_prob_b` (first-token probe, same examples); plus
the mean dF1 split by whether the two modes pick the same top-1 token id.

| setting | pair | pearson(dF1, dgold) | spearman | dF1, top-1 agree (n) | dF1, top-1 differ (n) |
|---|---|---:|---:|---:|---:|
| 1.5B Musique raw | prophetkv vs full | 0.142 | 0.186 | +0.0289 (63) | +0.0179 (87) |
| 1.5B Musique raw | cacheblend vs full | 0.362 | 0.257 | +0.0039 (56) | +0.0178 (94) |
| 1.5B Musique raw | prophetkv vs cacheblend | 0.185 | 0.041 | +0.0136 (79) | +0.0057 (71) |
| 1.5B Musique chat | prophetkv vs full | 0.371 | 0.267 | -0.0004 (75) | +0.0120 (75) |
| 1.5B Musique chat | cacheblend vs full | 0.335 | 0.234 | -0.0289 (71) | -0.0231 (79) |
| 1.5B Musique chat | prophetkv vs cacheblend | 0.530 | 0.327 | +0.0206 (92) | +0.0492 (58) |
| 0.5B Musique raw | prophetkv vs full | 0.325 | 0.124 | +0.0104 (74) | +0.0330 (76) |
| 0.5B Musique raw | cacheblend vs full | 0.341 | 0.318 | -0.0089 (77) | +0.0507 (73) |
| 0.5B Musique raw | prophetkv vs cacheblend | 0.087 | 0.072 | +0.0093 (102) | -0.0141 (48) |
| 1.5B WikiMQA raw | prophetkv vs full | 0.476 | 0.435 | -0.0258 (71) | -0.0618 (79) |
| 1.5B WikiMQA raw | cacheblend vs full | 0.412 | 0.402 | +0.0005 (74) | -0.0333 (76) |
| 1.5B WikiMQA raw | prophetkv vs cacheblend | 0.391 | 0.194 | -0.0085 (95) | -0.0621 (55) |
| 0.5B Musique chat | prophetkv vs full | 0.396 | 0.308 | -0.0265 (77) | -0.0798 (73) |
| 0.5B Musique chat | cacheblend vs full | 0.523 | 0.283 | -0.0061 (76) | -0.1074 (74) |
| 0.5B Musique chat | prophetkv vs cacheblend | 0.467 | 0.303 | -0.0032 (107) | +0.0208 (43) |
| 0.5B WikiMQA raw | prophetkv vs full | 0.451 | 0.199 | -0.0060 (110) | -0.0263 (40) |
| 0.5B WikiMQA raw | cacheblend vs full | 0.343 | 0.129 | +0.0017 (103) | +0.0360 (47) |
| 0.5B WikiMQA raw | prophetkv vs cacheblend | 0.332 | 0.258 | -0.0007 (119) | -0.1126 (31) |
| 1.5B WikiMQA chat | prophetkv vs full | 0.593 | 0.378 | -0.0160 (97) | -0.1161 (53) |
| 1.5B WikiMQA chat | cacheblend vs full | 0.543 | 0.245 | +0.0052 (90) | -0.0772 (60) |
| 1.5B WikiMQA chat | prophetkv vs cacheblend | 0.480 | 0.308 | -0.0206 (98) | -0.0293 (52) |
| 3B Musique raw | prophetkv vs full | 0.513 | 0.402 | +0.0305 (71) | +0.0943 (79) |
| 3B Musique raw | cacheblend vs full | 0.416 | 0.324 | +0.0372 (66) | +0.0552 (84) |
| 3B Musique raw | prophetkv vs cacheblend | 0.534 | 0.390 | -0.0081 (93) | +0.0575 (57) |
| 3B WikiMQA raw | prophetkv vs full | 0.492 | 0.315 | +0.0041 (85) | -0.0562 (65) |
| 3B WikiMQA raw | cacheblend vs full | 0.504 | 0.339 | +0.0208 (73) | -0.1625 (77) |
| 3B WikiMQA raw | prophetkv vs cacheblend | 0.404 | 0.233 | +0.0017 (106) | +0.1707 (44) |

Reading:

* In all 27 cells the correlation is positive: when a mode gives the first
  gold token more probability than the other mode, it tends to score a higher
  F1 on that example too.  Pearson r ranges 0.09–0.59 (with n = 150,
  |r| ≈ 0.16 is the two-sided 0.05 threshold; 27 uncorrected comparisons).
  The association is strongest in the settings where reuse is below full on
  F1 (1.5B WikiMQA 0.39–0.48; 0.5B chat 0.40–0.52; 1.5B chat 0.34–0.53; 3B
  WikiMQA 0.40–0.50) and weakest on average in 1.5B Musique raw (0.14–0.36)
  — the setting of the raw-layout F1 anomaly — so the first-token
  distribution there carries little of the small (not significant) F1
  excess of the reuse modes.  The 0.5B WikiMQA cells are 0.33–0.45
  (positive, moderate); the 1.5B WikiMQA chat cells are 0.48–0.59, the
  strongest of all settings; the 3B Musique raw cells are 0.42–0.53.  The
  lowest single cell of the table is 0.087, in 0.5B Musique raw (its three
  cells run 0.09–0.34).
* It is a moderate association, not a mechanism: the first-token statistics
  explain at most about 35 % of the per-example F1 variance (largest r
  0.593) and the probe looks at the first position only.
* Top-1 agreement gives no consistent split across settings: 1.5B Musique
  raw ProphetKV − full dF1 +0.029 when top-1 agrees vs +0.018 when it
  differs, while 1.5B WikiMQA gives −0.026 vs −0.062 and 0.5B chat −0.027 vs
  −0.080.

**ProphetKV ratio sweep, Qwen2.5-0.5B, Musique first 20 examples**
(`bench/results/musique_0.5b_n20_sweep_p{0.1,0.2,0.3,0.5,1.0}.json`,
`--modes prophetkv`):

| p | mean |T| | F1 | EM |
|---|---:|---:|---:|
| 0.1 | 591 | 0.184 | 0.050 |
| 0.2 | 1,183 | 0.191 | 0.050 |
| 0.3 | 1,775 | 0.180 | 0.050 |
| 0.5 | 2,959 | 0.225 | 0.050 |
| 1.0 | 5,918 | 0.128 | 0.050 |

At p = 1.0 the outputs equal the full prefill on all 20 examples (F1 0.128),
as the invariant requires. On the same 20 examples the post-fix full-pipeline
run gives full 0.128, naive 0.131, CacheBlend 0.185, ProphetKV (p = 0.2)
0.191. The F1 column at n = 20 is noise (0.128–0.225); the sweep's point is
the selected-count column (591 → 5,918) and the p = 1.0 identity.

**Recompute-ratio sweep, Qwen2.5-1.5B-Instruct, Musique n=150**
(`bench/results/musique_1.5b_n150_sweep_p{0.1,0.2,0.3,0.5,1.0}.json`,
`bench/results/sweep_1.5b_table.json` built with `bench/sweep_table.py`;
CacheBlend and ProphetKV at p = 0.1–0.5, ProphetKV alone at p = 1.0;
reference full prefill 0.1947 from `musique_1.5b_n150_p02_cudnn.json`):

| p | mode | mean selected | F1 | EM | ΔF1 vs full (t, p) | 95% CI |
|---:|---|---:|---:|---:|---:|---|
| 0.1 | CacheBlend | 600 | 0.2129 | 0.0733 | +0.0182 (0.84, 0.400) | [−0.0234, +0.0611] |
| 0.1 | ProphetKV | 600 | 0.2059 | 0.0533 | +0.0112 (0.56, 0.572) | [−0.0286, +0.0495] |
| 0.2 | CacheBlend | 1,201 | 0.2074 | 0.0867 | +0.0126 (0.54, 0.589) | [−0.0355, +0.0576] |
| 0.2 | ProphetKV | 1,201 | 0.2173 | 0.0600 | +0.0225 (1.18, 0.237) | [−0.0134, +0.0600] |
| 0.3 | CacheBlend | 1,802 | 0.2174 | 0.0667 | +0.0227 (1.08, 0.281) | [−0.0177, +0.0667] |
| 0.3 | ProphetKV | 1,802 | 0.2403 | 0.0800 | +0.0456 (2.36, 0.018) | [+0.0096, +0.0830] |
| 0.5 | CacheBlend | 3,004 | 0.2048 | 0.0667 | +0.0100 (0.50, 0.620) | [−0.0289, +0.0513] |
| 0.5 | ProphetKV | 3,004 | 0.2120 | 0.0733 | +0.0173 (1.08, 0.279) | [−0.0137, +0.0502] |
| 1.0 | ProphetKV | 6,008 | 0.1947 | 0.0600 | 0.0000 (identical) | [+0.0000, +0.0000] |

ProphetKV − CacheBlend paired at each p (mean, t, p, W/L/T): 0.1: −0.0070
(t −0.40, p 0.69; 16/17/117); 0.2: +0.0099 (t 0.44, p 0.66; 24/17/109);
0.3: +0.0229 (t 1.16, p 0.25; 21/14/115); 0.5: +0.0073 (t 0.32, p 0.75;
22/16/112).

Reading:

* The p = 1.0 identity holds at n = 150: with every token selected
  ProphetKV reproduces the full-prefill text on 150/150 examples (F1 0.1947
  both).
* The selected-token count grows linearly with p (600 → 3,004 → 6,008) but
  F1 does not fall with fewer recomputed tokens: across p = 0.1–0.5 every
  point estimate lies slightly above full 0.195 (ProphetKV 0.206–0.240,
  CacheBlend 0.205–0.217) and none differs significantly (p 0.24–0.62)
  except one nominal hit.  The single nominal hit is ProphetKV at p = 0.3
  (+0.046 vs full, t 2.36, p 0.018) — one of the eight vs-full comparisons
  uncorrected (0.05/8 ≈ 0.006 would not keep it) and not a trend (the
  sequence 0.206, 0.217, 0.240, 0.212 is not monotone).
* ProphetKV − CacheBlend is not significant at any p (|t| ≤ 1.16): the
  sweep does not resolve the two rules on Musique at this n.
* This is the raw-layout Musique setting, where reuse is at or above full
  prefill in F1 (the anomaly above); the sweep therefore does not test the
  paper's "accuracy falls as the recompute ratio shrinks" claim in a setting
  where reuse is below full.  The 0.5B n=20 sweep is in the section above.

**Recompute-ratio sweep, Qwen2.5-1.5B-Instruct, WikiMQA n=150**
(`bench/results/wikimqa_1.5b_n150_sweep_p{0.1,0.2,0.3,0.5,1.0}.json`,
`bench/results/sweep_wikimqa_1.5b_table.json` built with
`bench/sweep_table.py`; CacheBlend and ProphetKV at p = 0.1–0.5, ProphetKV
alone at p = 1.0; reference full prefill 0.3060 from
`wikimqa_1.5b_n150_p02.json`):

| p | mode | mean selected | F1 | EM | ΔF1 vs full (t, p) | 95% CI |
|---:|---|---:|---:|---:|---:|---|
| 0.1 | CacheBlend | 611 | 0.2849 | 0.2400 | −0.0210 (−0.71, 0.477) | [−0.0795, +0.0363] |
| 0.1 | ProphetKV | 611 | 0.2541 | 0.2067 | −0.0519 (−1.56, 0.119) | [−0.1174, +0.0091] |
| 0.2 | CacheBlend | 1,222 | 0.2893 | 0.2333 | −0.0166 (−0.63, 0.530) | [−0.0700, +0.0347] |
| 0.2 | ProphetKV | 1,222 | 0.2612 | 0.2133 | −0.0448 (−1.47, 0.141) | [−0.1034, +0.0141] |
| 0.3 | CacheBlend | 1,833 | 0.3042 | 0.2533 | −0.0017 (−0.06, 0.951) | [−0.0555, +0.0491] |
| 0.3 | ProphetKV | 1,833 | 0.2641 | 0.2133 | −0.0419 (−1.55, 0.122) | [−0.0946, +0.0095] |
| 0.5 | CacheBlend | 3,056 | 0.2999 | 0.2533 | −0.0060 (−0.28, 0.778) | [−0.0510, +0.0352] |
| 0.5 | ProphetKV | 3,056 | 0.3133 | 0.2667 | +0.0074 (0.38, 0.701) | [−0.0300, +0.0443] |
| 1.0 | ProphetKV | 6,113 | 0.3060 | 0.2600 | 0.0000 (identical) | [+0.0000, +0.0000] |

ProphetKV − CacheBlend paired at each p (mean, t, p, W/L/T): 0.1: −0.0308
(t −1.06, p 0.29; 12/16/122); 0.2: −0.0281 (t −1.10, p 0.27; 11/14/125);
0.3: −0.0402 (t −1.72, p 0.085; 7/14/129); 0.5: +0.0134 (t 0.67, p 0.50;
14/7/129).

Reading:

* The p = 1.0 identity holds at n = 150 (ProphetKV reproduces the full
  prefill text on 150/150 examples, F1 0.3060).
* On WikiMQA — the setting where reuse is below full in F1 — CacheBlend
  stays inside noise of full at every ratio (−0.021 to −0.002, t −0.71 to
  −0.06), while ProphetKV is 0.04–0.05 below full at p = 0.1–0.3 (t −1.56
  to −1.47, not significant) and at full level at p = 0.5 (+0.007, t 0.38).
* The F1 means do not fall significantly as fewer tokens are recomputed:
  CacheBlend runs 0.285, 0.289, 0.304, 0.300 and ProphetKV 0.254, 0.261,
  0.264, 0.313 across p = 0.1–0.5; both are lower at p = 0.1 than at
  p = 0.5 (CacheBlend +0.015, t 0.56, not significant).  ProphetKV's
  sequence rises monotonically with the ratio (+0.059 from p = 0.1 to 0.5,
  t 1.86, p 0.062) — not significant, and the only monotone column of this
  sweep.
* ProphetKV − CacheBlend is negative at p = 0.1–0.3 (largest at p = 0.3:
  −0.040, t −1.72, p 0.085) and near zero at p = 0.5 (+0.013, t 0.67); no
  comparison in this sweep reaches p < 0.05 (smallest p 0.085).
* Together with the Musique sweep above: in three of these four rule
  columns the F1 gain from p = 0.1 to p = 0.5 is smaller than one paired
  standard error, and in the fourth (ProphetKV here) it is 1.86 standard
  errors — so neither sweep resolves the paper's accuracy-vs-recompute
  curve.

**Recompute-ratio sweep, Qwen2.5-1.5B-Instruct, WikiMQA n=150, chat layout**
(`bench/results/wikimqa_1.5b_n150_sweep_chat_p{0.1,0.2,0.3,0.5,1.0}.json`,
`bench/results/sweep_wikimqa_1.5b_chat_table.json` built with
`bench/sweep_table.py`; CacheBlend and ProphetKV at p = 0.1–0.5, ProphetKV
alone at p = 1.0; reference full prefill 0.2758 from
`wikimqa_1.5b_n150_p02_chat.json`):

| p | mode | mean selected | F1 | EM | ΔF1 vs full (t, p) | 95% CI |
|---:|---|---:|---:|---:|---:|---|
| 0.1 | CacheBlend | 611 | 0.2323 | 0.2067 | −0.0435 (−1.66, 0.096) | [−0.0952, +0.0072] |
| 0.1 | ProphetKV | 611 | 0.2421 | 0.2067 | −0.0337 (−1.24, 0.216) | [−0.0880, +0.0164] |
| 0.2 | CacheBlend | 1,222 | 0.2481 | 0.2133 | −0.0278 (−1.22, 0.224) | [−0.0718, +0.0177] |
| 0.2 | ProphetKV | 1,222 | 0.2244 | 0.1933 | −0.0514 (−1.94, 0.052) | [−0.1035, +0.0000] |
| 0.3 | CacheBlend | 1,833 | 0.2648 | 0.2333 | −0.0110 (−0.48, 0.628) | [−0.0559, +0.0328] |
| 0.3 | ProphetKV | 1,833 | 0.2690 | 0.2333 | −0.0069 (−0.28, 0.777) | [−0.0560, +0.0423] |
| 0.5 | CacheBlend | 3,055 | 0.3038 | 0.2600 | +0.0280 (1.19, 0.233) | [−0.0187, +0.0739] |
| 0.5 | ProphetKV | 3,055 | 0.2635 | 0.2267 | −0.0123 (−0.72, 0.469) | [−0.0466, +0.0199] |
| 1.0 | ProphetKV | 6,111 | 0.2758 | 0.2400 | 0.0000 (identical) | [+0.0000, +0.0000] |

ProphetKV − CacheBlend paired at each p (mean, t, p, W/L/T): 0.1: +0.0098
(t 0.40, p 0.69; 13/10/127); 0.2: −0.0237 (t −0.88, p 0.38; 10/14/126);
0.3: +0.0042 (t 0.17, p 0.87; 11/9/130); 0.5: −0.0403 (t −1.88, p 0.060;
5/11/134).

Reading:

* The p = 1.0 identity holds at n = 150 (ProphetKV reproduces the full
  prefill text on 150/150 examples, F1 0.2758).  The p = 0.2 sweep
  file also reproduces the reference chat eval exactly for both reuse
  modes (150/150 texts and F1 equal).
* In the chat layout no reuse estimate differs significantly from full at
  any ratio: the eight vs-full estimates run from −0.0514 to +0.0280 and
  none reaches p < 0.05 (smallest p 0.052: ProphetKV at p = 0.2, −0.0514,
  t −1.94; CacheBlend at p = 0.1 −0.0435, t −1.66, p 0.096).  The one
  estimate above full is CacheBlend at p = 0.5, +0.0280 (t 1.19, p 0.233).
* ProphetKV − CacheBlend is not significant at any p (|t| ≤ 1.88;
  smallest p 0.060 at p = 0.5, −0.040).
* CacheBlend's F1 rises monotonically with the recompute ratio — 0.232,
  0.248, 0.265, 0.304 across p = 0.1–0.5, a gain of +0.072 from p = 0.1 to
  0.5 (t 3.31, p 0.001) — one of two columns in the eighteen whose gain
  exceeds three paired standard errors (the other is ProphetKV in the 0.5B
  Musique chat sweep: +0.058, t 3.14, p 0.002).  ProphetKV's sequence here
  does not (0.242, 0.224, 0.269, 0.264; +0.021, t 0.82).
* Compared with the raw-layout WikiMQA sweep above (full 0.3060): the
  chat template lowers full-prefill F1 (0.2758); reuse stays inside noise
  of full at every ratio, neither rule is separated from the other, and
  the p = 1.0 identity is exact — while CacheBlend's F1 tracks the ratio
  (the bullet above).

**Recompute-ratio sweep, Qwen2.5-0.5B-Instruct, Musique n=150**
(`bench/results/musique_0.5b_n150_sweep_p{0.1,0.2,0.3,0.5,1.0}.json`,
`bench/results/sweep_0.5b_table.json` built with `bench/sweep_table.py`;
CacheBlend and ProphetKV at p = 0.1–0.5, ProphetKV alone at p = 1.0;
reference full prefill 0.1290 from `musique_0.5b_n150_p02_cudnn.json`,
the current-engine run):

| p | mode | mean selected | F1 | EM | ΔF1 vs full (t, p) | 95% CI |
|---:|---|---:|---:|---:|---:|---|
| 0.1 | CacheBlend | 600 | 0.1450 | 0.0133 | +0.0161 (0.96, 0.337) | [−0.0149, +0.0488] |
| 0.1 | ProphetKV | 600 | 0.1564 | 0.0200 | +0.0274 (1.48, 0.140) | [−0.0079, +0.0627] |
| 0.2 | CacheBlend | 1,201 | 0.1491 | 0.0133 | +0.0201 (1.14, 0.253) | [−0.0122, +0.0560] |
| 0.2 | ProphetKV | 1,201 | 0.1508 | 0.0133 | +0.0219 (1.18, 0.237) | [−0.0129, +0.0575] |
| 0.3 | CacheBlend | 1,802 | 0.1658 | 0.0200 | +0.0368 (2.05, 0.040) | [+0.0044, +0.0718] |
| 0.3 | ProphetKV | 1,802 | 0.1745 | 0.0267 | +0.0456 (2.42, 0.016) | [+0.0108, +0.0832] |
| 0.5 | CacheBlend | 3,004 | 0.1591 | 0.0267 | +0.0301 (1.56, 0.120) | [−0.0057, +0.0686] |
| 0.5 | ProphetKV | 3,004 | 0.1438 | 0.0267 | +0.0148 (0.81, 0.416) | [−0.0185, +0.0494] |
| 1.0 | ProphetKV | 6,008 | 0.1290 | 0.0067 | 0.0000 (identical) | [+0.0000, +0.0000] |

ProphetKV − CacheBlend paired at each p (mean, t, p, W/L/T): 0.1: +0.0114
(t 1.03, p 0.30; 17/10/123); 0.2: +0.0018 (t 0.14, p 0.89; 15/16/119);
0.3: +0.0087 (t 0.71, p 0.48; 19/16/115); 0.5: −0.0153 (t −1.00, p 0.32;
15/19/116).

Reading:

* The p = 1.0 identity holds at n = 150 (150/150 texts equal, F1 0.1290
  both), and the p = 0.2 sweep file reproduces the reference run for both
  reuse modes (CacheBlend 0.1491, ProphetKV 0.1508).
* Every point estimate lies above full 0.129, from +0.0148 to +0.0456.  Two
  of the eight vs-full comparisons are nominally significant, both at
  p = 0.3 (CacheBlend +0.0368, t 2.05, p 0.040; ProphetKV +0.0456,
  t 2.42, p 0.016); neither survives the Holm adjustment over the family
  (adjusted p 0.280 and 0.128; `bench/results/holm_0.5b.json`, see the
  multiplicity section below).  This is the raw-layout Musique setting
  where reuse sits above full (the anomaly above), at the smallest model.
* ProphetKV − CacheBlend is not significant at any p (|t| ≤ 1.03) and its
  sign is not consistent (+0.0114, +0.0018, +0.0087, −0.0153).
* No monotone accuracy-vs-ratio trend appears: F1 peaks at p = 0.3 for
  both rules (0.1658, 0.1745) and is lower at p = 0.5 (0.1591, 0.1438).
  Power (`bench/results/power_0.5b.json`): paired SE 0.017–0.019 and MDE
  at 80 % power 0.047–0.054 on the vs-full rows, and in every one of the
  12 rows |mean| is below its own MDE.
* Agreement with full prefill rises with p here too, but from a low
  level: 38/150 (ProphetKV) and 22/150 (CacheBlend) at p = 0.5, against
  71 and 34 at 1.5B (the agreement section below).

**Recompute-ratio sweep, Qwen2.5-0.5B-Instruct, WikiMQA n=150**
(`bench/results/wikimqa_0.5b_n150_sweep_p{0.1,0.2,0.3,0.5,1.0}.json`,
`bench/results/sweep_wikimqa_0.5b_table.json` built with `bench/sweep_table.py`;
CacheBlend and ProphetKV at p = 0.1–0.5, ProphetKV alone at p = 1.0;
reference full prefill 0.1633 from `wikimqa_0.5b_n150_p02.json`, the
current-engine run):

| p | mode | mean selected | F1 | EM | ΔF1 vs full (t, p) | 95% CI |
|---:|---|---:|---:|---:|---:|---|
| 0.1 | CacheBlend | 611 | 0.1660 | 0.0800 | +0.0027 (0.16, 0.874) | [−0.0291, +0.0366] |
| 0.1 | ProphetKV | 611 | 0.1797 | 0.1000 | +0.0164 (0.89, 0.376) | [−0.0184, +0.0517] |
| 0.2 | CacheBlend | 1,222 | 0.1757 | 0.0867 | +0.0124 (0.64, 0.520) | [−0.0249, +0.0518] |
| 0.2 | ProphetKV | 1,222 | 0.1519 | 0.0733 | −0.0114 (−0.63, 0.527) | [−0.0456, +0.0240] |
| 0.3 | CacheBlend | 1,833 | 0.1570 | 0.0800 | −0.0063 (−0.37, 0.714) | [−0.0394, +0.0289] |
| 0.3 | ProphetKV | 1,833 | 0.1495 | 0.0667 | −0.0138 (−1.09, 0.277) | [−0.0392, +0.0108] |
| 0.5 | CacheBlend | 3,056 | 0.1715 | 0.0867 | +0.0082 (0.57, 0.570) | [−0.0198, +0.0376] |
| 0.5 | ProphetKV | 3,056 | 0.1525 | 0.0600 | −0.0109 (−0.94, 0.348) | [−0.0351, +0.0124] |
| 1.0 | ProphetKV | 6,113 | 0.1633 | 0.0600 | 0.0000 (identical) | [+0.0000, +0.0000] |

ProphetKV − CacheBlend paired at each p (mean, t, p, W/L/T): 0.1: +0.0137
(t 1.12, p 0.26; 11/11/128); 0.2: −0.0238 (t −1.33, p 0.18; 12/15/123);
0.3: −0.0075 (t −0.42, p 0.68; 10/13/127); 0.5: −0.0190 (t −1.20, p 0.23;
8/11/131).

Reading:

* The p = 1.0 identity holds at n = 150 (150/150 texts equal, F1 0.1633
  both), and the p = 0.2 sweep file reproduces the reference run for both
  reuse modes (CacheBlend 0.1757, ProphetKV 0.1519).
* No vs-full comparison is significant: the eight estimates run from
  −0.0138 to +0.0164 around full 0.1633 and the smallest raw p is 0.277
  (ProphetKV at p = 0.3); after the Holm adjustment every p is 1.000
  (`bench/results/holm_wikimqa_0.5b.json`).
* ProphetKV − CacheBlend is not significant at any p (|t| ≤ 1.33) and its
  sign is not consistent (+0.0137, −0.0238, −0.0075, −0.0190).
* No monotone accuracy-vs-ratio trend appears.  Power
  (`bench/results/power_wikimqa_0.5b.json`): paired SE 0.012–0.019 and
  MDE at 80 % power 0.033–0.054 over the 12 non-degenerate rows, and in
  every one of them |mean| is below its own MDE.
* Agreement with full prefill rises with p here too, from a low level:
  62/150 (ProphetKV) and 44/150 (CacheBlend) at p = 0.5, against 91 and 64
  at 1.5B on the same dataset (the agreement section below).

**Recompute-ratio sweep, Qwen2.5-1.5B-Instruct, Musique n=150, chat layout**
(`bench/results/musique_1.5b_n150_sweep_chat_p{}.json`,
`bench/results/sweep_musique_1.5b_chat_table.json` built with `bench/sweep_table.py`; CacheBlend and ProphetKV at p = 0.1–0.5, ProphetKV alone at p = 1.0; reference full prefill 0.2400 from `musique_1.5b_n150_p02_chat.json`):

| p | mode | mean selected | F1 | EM | ΔF1 vs full (t, p) | 95% CI |
|---:|---|---:|---:|---:|---:|---|
| 0.1 | CacheBlend | 600 | 0.2054 | 0.0933 | −0.0346 (−1.39, 0.166) | [−0.0840, +0.0137] |
| 0.1 | ProphetKV | 600 | 0.2254 | 0.0933 | −0.0147 (−0.63, 0.530) | [−0.0628, +0.0296] |
| 0.2 | CacheBlend | 1,201 | 0.2142 | 0.0867 | −0.0258 (−1.06, 0.290) | [−0.0729, +0.0211] |
| 0.2 | ProphetKV | 1,201 | 0.2459 | 0.1000 | +0.0058 (0.27, 0.788) | [−0.0367, +0.0464] |
| 0.3 | CacheBlend | 1,802 | 0.2132 | 0.0733 | −0.0269 (−1.00, 0.318) | [−0.0812, +0.0250] |
| 0.3 | ProphetKV | 1,802 | 0.2318 | 0.1000 | −0.0082 (−0.40, 0.689) | [−0.0489, +0.0288] |
| 0.5 | CacheBlend | 3,003 | 0.2211 | 0.0733 | −0.0189 (−0.75, 0.456) | [−0.0691, +0.0301] |
| 0.5 | ProphetKV | 3,003 | 0.2182 | 0.1067 | −0.0219 (−1.45, 0.146) | [−0.0513, +0.0061] |
| 1.0 | ProphetKV | 6,007 | 0.2400 | 0.1267 | 0.0000 (identical) | [+0.0000, +0.0000] |
ProphetKV − CacheBlend paired at each p (mean, t, p, W/L/T): 0.1: +0.0199
(t 0.95, p 0.345; 14/12/124); 0.2: +0.0317 (t 1.68, p 0.094; 15/10/125);
0.3: +0.0187 (t 1.02, p 0.306; 10/10/130); 0.5: −0.0030 (t −0.13, p 0.894;
12/19/119).

Reading:

* The p = 1.0 identity holds at n = 150 (150/150 texts equal, F1 0.2400
  both), and the p = 0.2 sweep file reproduces the reference run for both
  reuse modes (CacheBlend 0.2142, ProphetKV 0.2459).
* No vs-full comparison is significant: the eight estimates run from
  −0.0346 to +0.0058 and the smallest raw p is 0.146 (ProphetKV at
  p = 0.5); after the Holm adjustment every p is 1.000
  (`bench/results/holm_musique_1.5b_chat.json`).
* ProphetKV − CacheBlend is not significant at any p (|t| ≤ 1.68); its
  sign is positive at p = 0.1–0.3 and −0.003 at p = 0.5.
* The F1 means do not rise with the ratio: CacheBlend 0.2054, 0.2142,
  0.2132, 0.2211 (gain p 0.1 → 0.5 +0.0157, 0.72 SE) and ProphetKV
  0.2254, 0.2459, 0.2318, 0.2182 (−0.0072, 0.36 SE).  Power
  (`bench/results/power_musique_1.5b_chat.json`): SE 0.015–0.027, MDE
  0.042–0.075, and in all 12 rows |mean| is below its own MDE.
* Agreement with full prefill (the agreement section below) rises
  44 → 53 → 58 → 68 (CacheBlend) and 49 → 60 → 67 → 89 (ProphetKV) of 150
  from p = 0.1 to 0.5.

**Recompute-ratio sweep, Qwen2.5-0.5B-Instruct, Musique n=150, chat layout**
(`bench/results/musique_0.5b_n150_sweep_chat_p{}.json`,
`bench/results/sweep_musique_0.5b_chat_table.json` built with `bench/sweep_table.py`; CacheBlend and ProphetKV at p = 0.1–0.5, ProphetKV alone at p = 1.0; reference full prefill 0.1501 from `musique_0.5b_n150_p02_chat.json`):

| p | mode | mean selected | F1 | EM | ΔF1 vs full (t, p) | 95% CI |
|---:|---|---:|---:|---:|---:|---|
| 0.1 | CacheBlend | 600 | 0.0867 | 0.0067 | −0.0635 (−2.72, 0.007) | [−0.1086, −0.0192] |
| 0.1 | ProphetKV | 600 | 0.0838 | 0.0133 | −0.0664 (−2.99, 0.003) | [−0.1119, −0.0243] |
| 0.2 | CacheBlend | 1,201 | 0.0940 | 0.0133 | −0.0561 (−2.47, 0.013) | [−0.1011, −0.0131] |
| 0.2 | ProphetKV | 1,201 | 0.0977 | 0.0200 | −0.0524 (−2.34, 0.020) | [−0.0961, −0.0080] |
| 0.3 | CacheBlend | 1,802 | 0.1063 | 0.0333 | −0.0438 (−1.93, 0.053) | [−0.0907, +0.0006] |
| 0.3 | ProphetKV | 1,802 | 0.1285 | 0.0400 | −0.0216 (−0.97, 0.331) | [−0.0657, +0.0222] |
| 0.5 | CacheBlend | 3,003 | 0.1312 | 0.0400 | −0.0190 (−0.99, 0.324) | [−0.0572, +0.0171] |
| 0.5 | ProphetKV | 3,003 | 0.1413 | 0.0467 | −0.0088 (−0.42, 0.675) | [−0.0514, +0.0319] |
| 1.0 | ProphetKV | 6,007 | 0.1501 | 0.0533 | 0.0000 (identical) | [+0.0000, +0.0000] |
ProphetKV − CacheBlend paired at each p (mean, t, p, W/L/T): 0.1: −0.0029
(t −0.26, p 0.792; 17/20/113); 0.2: +0.0037 (t 0.23, p 0.818; 23/14/113);
0.3: +0.0223 (t 1.11, p 0.269; 22/16/112); 0.5: +0.0101 (t 0.54, p 0.591;
17/15/118).

Reading:

* The p = 1.0 identity holds at n = 150 (150/150 texts equal, F1 0.1501
  both), and the p = 0.2 sweep file reproduces the reference run for both
  reuse modes (CacheBlend 0.0940, ProphetKV 0.0977).
* Every vs-full estimate is negative, from −0.0664 to −0.0088: with the
  chat template at 0.5B reuse sits below full at every ratio.  At p = 0.1
  both rules are significantly below full — CacheBlend −0.0635 (t −2.72,
  raw p 0.007), ProphetKV −0.0664 (t −2.99, raw p 0.003) — and both
  survive the Holm adjustment over the eight comparisons (0.049 and
  0.024; `bench/results/holm_musique_0.5b_chat.json`).  At p = 0.2 the
  deficits are still nominally significant (CacheBlend −0.0561, raw
  p 0.013, Holm 0.078; ProphetKV −0.0524, raw p 0.020, Holm 0.100) and at
  p = 0.3–0.5 they shrink to −0.0438 … −0.0088 (not significant; the
  largest is CacheBlend at p = 0.3, −0.0438, t −1.93, p 0.053).
* The F1 means rise monotonically with the ratio for both rules:
  CacheBlend 0.0867 → 0.0940 → 0.1063 → 0.1312 (+0.0445 from p = 0.1 to
  0.5, t 2.50, p 0.012); ProphetKV 0.0838 → 0.0977 → 0.1285 → 0.1413
  (+0.0575, t 3.14, p 0.002).  This is the paper's qualitative picture —
  accuracy falling as the recompute ratio shrinks — at the smallest model
  in the chat layout.
* ProphetKV − CacheBlend is not significant at any p (|t| ≤ 1.11):
  −0.0029, +0.0037, +0.0223, +0.0101.
* Power (`bench/results/power_musique_0.5b_chat.json`): SE 0.011–0.023,
  MDE 0.031–0.066.  In 11 of the 12 rows |mean| is below its own MDE; the
  exception is ProphetKV − full at p = 0.1 (−0.0664 against MDE 0.0622;
  132 examples would be needed for 80 % power).

**Recompute-ratio sweep, Qwen2.5-0.5B-Instruct, WikiMQA n=150, chat layout**
(`bench/results/wikimqa_0.5b_n150_sweep_chat_p{}.json`,
`bench/results/sweep_wikimqa_0.5b_chat_table.json` built with `bench/sweep_table.py`; CacheBlend and ProphetKV at p = 0.1–0.5, ProphetKV alone at p = 1.0; reference full prefill 0.2203 from `wikimqa_0.5b_n150_p02_chat.json`):

| p | mode | mean selected | F1 | EM | ΔF1 vs full (t, p) | 95% CI |
|---:|---|---:|---:|---:|---:|---|
| 0.1 | CacheBlend | 611 | 0.1627 | 0.1133 | −0.0576 (−2.51, 0.012) | [−0.1069, −0.0153] |
| 0.1 | ProphetKV | 611 | 0.1511 | 0.0867 | −0.0692 (−3.29, 0.001) | [−0.1161, −0.0320] |
| 0.2 | CacheBlend | 1,222 | 0.1702 | 0.1133 | −0.0501 (−2.31, 0.021) | [−0.0946, −0.0099] |
| 0.2 | ProphetKV | 1,222 | 0.1741 | 0.1133 | −0.0461 (−2.23, 0.026) | [−0.0889, −0.0066] |
| 0.3 | CacheBlend | 1,833 | 0.1816 | 0.1200 | −0.0387 (−1.88, 0.059) | [−0.0817, +0.0002] |
| 0.3 | ProphetKV | 1,833 | 0.1779 | 0.1267 | −0.0424 (−2.35, 0.019) | [−0.0801, −0.0080] |
| 0.5 | CacheBlend | 3,055 | 0.1848 | 0.1333 | −0.0355 (−1.77, 0.077) | [−0.0767, +0.0023] |
| 0.5 | ProphetKV | 3,055 | 0.1867 | 0.1267 | −0.0336 (−2.15, 0.032) | [−0.0669, −0.0040] |
| 1.0 | ProphetKV | 6,111 | 0.2203 | 0.1533 | 0.0000 (identical) | [+0.0000, +0.0000] |
ProphetKV − CacheBlend paired at each p (mean, t, p, W/L/T): 0.1: −0.0116
(t −0.82, p 0.415; 13/13/124); 0.2: +0.0039 (t 0.26, p 0.794; 13/9/128);
0.3: −0.0037 (t −0.19, p 0.853; 13/16/121); 0.5: +0.0019 (t 0.10, p 0.920;
16/10/124).

Reading:

* The p = 1.0 identity holds at n = 150 (150/150 texts equal, F1 0.2203
  both), and the p = 0.2 sweep file reproduces the reference run for both
  reuse modes (CacheBlend 0.1702, ProphetKV 0.1741).
* Every vs-full estimate is negative, from −0.0692 to −0.0336: with the
  chat template at 0.5B reuse sits below full at every ratio.  ProphetKV
  at p = 0.1 is −0.0692 (t −3.29, raw p 0.001) and survives the Holm
  adjustment over the eight comparisons (0.008;
  `bench/results/holm_wikimqa_0.5b_chat.json`).  Nominally below full as
  well: CacheBlend at p = 0.1 (−0.0576, raw p 0.012, Holm 0.084),
  CacheBlend at p = 0.2 (−0.0501, 0.021, 0.114), ProphetKV at p = 0.2
  (−0.0461, 0.026, 0.114), ProphetKV at p = 0.3 (−0.0424, 0.019, 0.114)
  and ProphetKV at p = 0.5 (−0.0336, 0.032, 0.114).
* The F1 means rise monotonically with the ratio for both rules:
  CacheBlend 0.1627 → 0.1702 → 0.1816 → 0.1848 (+0.0222, t 1.17, p 0.241);
  ProphetKV 0.1511 → 0.1741 → 0.1779 → 0.1867 (+0.0356, t 2.11, p 0.035).
* ProphetKV − CacheBlend is not significant at any p (|t| ≤ 0.82):
  −0.0116, +0.0039, −0.0037, +0.0019.
* Power (`bench/results/power_wikimqa_0.5b_chat.json`): SE 0.014–0.023,
  MDE 0.040–0.064.  In 11 of the 12 rows |mean| is below its own MDE; the
  exception is ProphetKV − full at p = 0.1 (−0.0692 against MDE 0.0588;
  109 examples would be needed for 80 % power).

**Recompute-ratio sweep, Qwen2.5-3B-Instruct, Musique n=150**
(`bench/results/musique_3b_n150_sweep_p{}.json`,
`bench/results/sweep_musique_3b_table.json` built with `bench/sweep_table.py`; CacheBlend and ProphetKV at p = 0.1–0.5, ProphetKV alone at p = 1.0; reference full prefill 0.2509 from `musique_3b_n150_p02_cudnn.json`):

| p | mode | mean selected | F1 | EM | ΔF1 vs full (t, p) | 95% CI |
|---:|---|---:|---:|---:|---:|---|
| 0.1 | CacheBlend | 600 | 0.2622 | 0.1133 | +0.0113 (0.38, 0.705) | [−0.0475, +0.0691] |
| 0.1 | ProphetKV | 600 | 0.3075 | 0.1467 | +0.0566 (1.88, 0.060) | [−0.0039, +0.1126] |
| 0.2 | CacheBlend | 1,201 | 0.2982 | 0.1533 | +0.0473 (1.66, 0.097) | [−0.0090, +0.1007] |
| 0.2 | ProphetKV | 1,201 | 0.3150 | 0.1800 | +0.0641 (2.38, 0.017) | [+0.0116, +0.1153] |
| 0.3 | CacheBlend | 1,802 | 0.2932 | 0.1467 | +0.0423 (1.63, 0.104) | [−0.0094, +0.0898] |
| 0.3 | ProphetKV | 1,802 | 0.2767 | 0.1467 | +0.0258 (1.16, 0.247) | [−0.0196, +0.0674] |
| 0.5 | CacheBlend | 3,004 | 0.2988 | 0.1733 | +0.0479 (2.27, 0.023) | [+0.0063, +0.0886] |
| 0.5 | ProphetKV | 3,004 | 0.2754 | 0.1400 | +0.0245 (1.35, 0.177) | [−0.0099, +0.0621] |
| 1.0 | ProphetKV | 6,008 | 0.2509 | 0.1333 | 0.0000 (identical) | [+0.0000, +0.0000] |
ProphetKV − CacheBlend paired at each p (mean, t, p, W/L/T): 0.1: +0.0453
(t 2.11, p 0.035; 19/10/121); 0.2: +0.0168 (t 0.79, p 0.428; 18/12/120);
0.3: −0.0165 (t −0.77, p 0.440; 12/16/122); 0.5: −0.0234 (t −1.28, p 0.200;
8/19/123).

Reading:

* The p = 1.0 identity holds at n = 150 (150/150 texts equal, F1 0.2509
  both), and the p = 0.2 sweep file reproduces the reference run for both
  reuse modes (CacheBlend 0.2982, ProphetKV 0.3150).
* Every vs-full estimate is positive, from +0.0113 to +0.0641 — the
  reuse-above-full excess of the p = 0.2 run is not a single-ratio
  accident: it appears at every ratio, though at p = 0.1 and 0.3 it is
  not nominally significant.  Two of the eight are nominally above full:
  ProphetKV at p = 0.2 (+0.0641, t 2.38, raw p 0.017) and CacheBlend at
  p = 0.5 (+0.0479, t 2.27, raw p 0.023).  Neither survives the Holm
  adjustment over the eight comparisons (0.136 and 0.161;
  `bench/results/holm_musique_3b.json`).
* The sign of ProphetKV − CacheBlend flips with the ratio: +0.0453 at
  p = 0.1 (t 2.11, p 0.035; 19/10/121) and +0.0168 at p = 0.2, then
  −0.0165 at p = 0.3 and −0.0234 at p = 0.5.  The one nominal hit does
  not survive a Bonferroni-style 0.05/4 = 0.0125 threshold over the four
  ratios.
* Neither rule's F1 rises monotonically with the ratio: CacheBlend
  0.2622 → 0.2982 → 0.2932 → 0.2988 (+0.0366 from p = 0.1 to 0.5, t 1.48,
  p 0.140) and ProphetKV 0.3075 → 0.3150 → 0.2767 → 0.2754 (−0.0321,
  t −1.19, p 0.235) — ProphetKV peaks at p = 0.2 and then falls.
* Power (`bench/results/power_musique_3b.json`): SE 0.018–0.030, MDE
  0.051–0.084.  In all 12 non-degenerate rows |mean| is below its own
  MDE.

**Statistical power of the nine sweep settings (n = 150)**
(`bench/power.py` reads each sweep table and the sweep files it lists;
outputs `bench/results/power_1.5b.json`, `power_wikimqa_1.5b.json`,
`power_wikimqa_1.5b_chat.json`, `power_0.5b.json`, `power_wikimqa_0.5b.json`,
`power_musique_1.5b_chat.json`, `power_musique_0.5b_chat.json`,
`power_wikimqa_0.5b_chat.json`, `power_musique_3b.json`):

A paired comparison on n = 150 examples has standard error SE = sd(d)/√n,
0.011–0.033 across the 108 non-degenerate sweep comparisons (vs full for
each mode and ProphetKV − CacheBlend, four ratios, nine settings).  A
two-sided test at α = 0.05 reaches 80 % power only when the true effect is
at least (z₀.₉₇₅ + z₀.₈) · SE = 2.80 · SE, the minimum detectable effect
(MDE), under the normal approximation bench/stats.py uses (the t₁₄₉ factor
is 2.82, 0.7 % larger).  At n = 150:

| setting | SE range | MDE range | largest observed Δ (row) | n for that Δ | n for 0.04 | n for 0.03 |
|---|---:|---:|---|---:|---:|---:|
| Musique raw | 0.0160–0.0234 | 0.0448–0.0656 | +0.0456 (PKV−full p 0.3) | 211 | 296 | 526 |
| WikiMQA raw | 0.0192–0.0333 | 0.0538–0.0933 | −0.0519 (PKV−full p 0.1) | 485 | 529 | 940 |
| WikiMQA chat | 0.0170–0.0273 | 0.0476–0.0765 | −0.0514 (PKV−full p 0.2) | 313 | 439 | 779 |
| Musique raw 0.5B | 0.0110–0.0193 | 0.0308–0.0541 | +0.0456 (PKV−full p 0.3) | 203 | 232 | 413 |
| WikiMQA raw 0.5B | 0.0116–0.0193 | 0.0325–0.0541 | −0.0238 (PKV−CB p 0.2) | 666 | 219 | 390 |
| Musique chat | 0.0150–0.0269 | 0.0420–0.0754 | −0.0346 (CB−full p 0.1) | 615 | 355 | 631 |
| Musique chat 0.5B | 0.0110–0.0234 | 0.0308–0.0656 | −0.0664 (PKV−full p 0.1) | 132 | 345 | 614 |
| WikiMQA chat 0.5B | 0.0142–0.0230 | 0.0398–0.0644 | −0.0692 (PKV−full p 0.1) | 109 | 296 | 526 |
| Musique raw 3B | 0.0181–0.0301 | 0.0507–0.0843 | +0.0641 (PKV−full p 0.2) | 209 | 350 | 622 |

"n for 0.04" and "n for 0.03" are `required_n` at the setting's median SE
(across the 108 rows: 0.04 → 90–816; 0.03 → 159–1,451).

Reading:

* In 106 of the 108 comparisons |mean| is below its own MDE at n = 150
  (every row compared one by one).  The two exceptions are the ProphetKV
  losses at p = 0.1 in the two 0.5B chat-layout settings (−0.0664 against
  MDE 0.0622 in Musique chat, −0.0692 against 0.0588 in WikiMQA chat) —
  two of the comparisons the Holm adjustment keeps (below).  So the sweep "not
  significant" readings are what n = 150 had to say; almost none of them
  is evidence that the true difference is zero.
* To resolve a 0.04 F1 difference at 80 % power with these SDs the data
  suggest n ≈ 90–820 examples (median-SE figures 219–529 across the nine
  settings); for 0.03 F1, n ≈ 160–1,450.
* A nominal hit that does not survive Holm, the 1.5B Musique sweep at
  p = 0.3 (ProphetKV − full +0.0456, t 2.36, p 0.018), has MDE 0.0541 at
  n = 150; n ≈ 211 would be needed to detect an effect of that size with
  80 % power.  The required n is itself uncertain — the largest of many
  observed effects is biased upward — and is a planning number, not a
  verdict.

**How often does reuse change the answer? (exact-text agreement, 1.5B, n = 150)**
(`bench/agreement.py`; `bench/results/agreement_1.5b.json`; texts compared
after whitespace normalisation — the answers carry leading spaces from
tokenisation.  The four files: `musique_1.5b_n150_p02_cudnn.json` (Musique
raw, the cuDNN re-run), `musique_1.5b_n150_p02_chat.json`,
`wikimqa_1.5b_n150_p02.json`, `wikimqa_1.5b_n150_p02_chat.json`):

| setting | full–naive | full–CacheBlend | full–ProphetKV | CacheBlend–ProphetKV |
|---|---:|---:|---:|---:|
| Musique raw | 1 | 9 | 38 | 24 |
| Musique chat | 23 | 53 | 60 | 73 |
| WikiMQA raw | 2 | 34 | 55 | 46 |
| WikiMQA chat | 53 | 81 | 86 | 88 |

(Counts out of 150.  The pre-cuDNN `musique_1.5b_n150_p02.json` gives 12, 34
and 20 for the last three columns of Musique raw.)

Reading:

* In the raw layouts reuse changes most answers (63–94 %): CacheBlend
  reproduces the full-prefill answer on 9/150 (Musique) and 34/150
  (WikiMQA), ProphetKV on 38/150 and 55/150 — so 141 and 112 of 150
  answers change under CacheBlend and ProphetKV on Musique raw, 116 and
  95 on WikiMQA raw.
* In the chat layouts the agreement rises, but only WikiMQA chat has a
  majority of answers unchanged (81 and 86 of 150 for CacheBlend and
  ProphetKV; CacheBlend–ProphetKV 88).  In Musique chat 53/150
  (CacheBlend) and 60/150 (ProphetKV) match full — under half the examples.
* In all four settings ProphetKV's answer is identical to full's more
  often than CacheBlend's is (38 vs 9, 60 vs 53, 55 vs 34, 86 vs 81); the
  two reuse modes agree with each other on 24 / 73 / 46 / 88 of 150.
* Exact-text agreement is not accuracy: the agreement here is with the
  full-prefill *answer*, right or wrong, and the naive mode — which agrees
  with full on only 1–2/150 in the raw layouts — is simply wrong differently.
  A changed answer can be right or wrong; what the counts show is how
  broadly reuse alters the output, not whether it is correct.

**Agreement with full prefill across recompute ratios (n = 150)**
(`bench/agreement.py --reference`; `bench/results/agreement_sweep_1.5b.json`,
`agreement_sweep_wikimqa_1.5b.json`, `agreement_sweep_wikimqa_1.5b_chat.json`,
`agreement_sweep_0.5b.json`, `agreement_sweep_0.5b_wikimqa.json`,
`agreement_sweep_musique_1.5b_chat.json`, `agreement_sweep_musique_0.5b_chat.json`,
`agreement_sweep_wikimqa_0.5b_chat.json`, `agreement_sweep_musique_3b.json`;
the sweep files paired with their four-mode reference —
`musique_1.5b_n150_p02_cudnn.json`, `wikimqa_1.5b_n150_p02.json`,
`wikimqa_1.5b_n150_p02_chat.json`, `musique_0.5b_n150_p02_cudnn.json`,
`wikimqa_0.5b_n150_p02.json`, `musique_1.5b_n150_p02_chat.json`,
`musique_0.5b_n150_p02_chat.json`, `wikimqa_0.5b_n150_p02_chat.json`,
`musique_3b_n150_p02_cudnn.json`.  The 1.5B settings come first, the 0.5B
settings last in each layout.  Cells are counts out of 150 whose answer text
equals the full-prefill answer; the p = 1.0 files hold ProphetKV only):

| setting | p | full–CacheBlend | full–ProphetKV | CacheBlend–ProphetKV |
|---|---:|---:|---:|---:|
| Musique raw | 0.1 | 8 | 31 | 20 |
| Musique raw | 0.2 | 9 | 38 | 24 |
| Musique raw | 0.3 | 18 | 50 | 35 |
| Musique raw | 0.5 | 34 | 71 | 47 |
| Musique raw | 1.0 | – | 150 | – |
| WikiMQA raw | 0.1 | 15 | 45 | 21 |
| WikiMQA raw | 0.2 | 34 | 55 | 46 |
| WikiMQA raw | 0.3 | 51 | 72 | 65 |
| WikiMQA raw | 0.5 | 64 | 91 | 70 |
| WikiMQA raw | 1.0 | – | 150 | – |
| WikiMQA chat | 0.1 | 75 | 71 | 86 |
| WikiMQA chat | 0.2 | 81 | 86 | 88 |
| WikiMQA chat | 0.3 | 87 | 88 | 90 |
| WikiMQA chat | 0.5 | 97 | 112 | 93 |
| WikiMQA chat | 1.0 | – | 150 | – |
| Musique raw 0.5B | 0.1 | 8 | 14 | 42 |
| Musique raw 0.5B | 0.2 | 15 | 16 | 43 |
| Musique raw 0.5B | 0.3 | 16 | 18 | 30 |
| Musique raw 0.5B | 0.5 | 22 | 38 | 36 |
| Musique raw 0.5B | 1.0 | – | 150 | – |
| WikiMQA raw 0.5B | 0.1 | 18 | 25 | 52 |
| WikiMQA raw 0.5B | 0.2 | 28 | 30 | 49 |
| WikiMQA raw 0.5B | 0.3 | 30 | 39 | 55 |
| WikiMQA raw 0.5B | 0.5 | 44 | 62 | 50 |
| WikiMQA raw 0.5B | 1.0 | – | 150 | – |
| Musique chat | 0.1 | 44 | 49 | 77 |
| Musique chat | 0.2 | 53 | 60 | 73 |
| Musique chat | 0.3 | 58 | 67 | 78 |
| Musique chat | 0.5 | 68 | 89 | 75 |
| Musique chat | 1.0 | – | 150 | – |
| Musique chat 0.5B | 0.1 | 16 | 21 | 56 |
| Musique chat 0.5B | 0.2 | 25 | 32 | 49 |
| Musique chat 0.5B | 0.3 | 37 | 41 | 44 |
| Musique chat 0.5B | 0.5 | 45 | 60 | 56 |
| Musique chat 0.5B | 1.0 | – | 150 | – |
| WikiMQA chat 0.5B | 0.1 | 49 | 59 | 74 |
| WikiMQA chat 0.5B | 0.2 | 57 | 68 | 76 |
| WikiMQA chat 0.5B | 0.3 | 69 | 74 | 72 |
| WikiMQA chat 0.5B | 0.5 | 75 | 91 | 79 |
| WikiMQA chat 0.5B | 1.0 | – | 150 | – |
| Musique raw 3B | 0.1 | 7 | 9 | 18 |
| Musique raw 3B | 0.2 | 11 | 13 | 29 |
| Musique raw 3B | 0.3 | 14 | 27 | 27 |
| Musique raw 3B | 0.5 | 20 | 44 | 25 |
| Musique raw 3B | 1.0 | – | 150 | – |

Reading:

* Agreement with full rises with the recompute ratio in all nine settings
  and for both rules.  From p = 0.1 to 0.5: Musique raw ProphetKV
  31 → 38 → 50 → 71 of 150 and CacheBlend 8 → 9 → 18 → 34; WikiMQA raw
  45 → 55 → 72 → 91 and 15 → 34 → 51 → 64; WikiMQA chat 71 → 86 → 88 → 112
  and 75 → 81 → 87 → 97; Musique raw at 0.5B 14 → 16 → 18 → 38 and
  8 → 15 → 16 → 22; WikiMQA raw at 0.5B 25 → 30 → 39 → 62 and
  18 → 28 → 30 → 44; Musique chat 49 → 60 → 67 → 89 and 44 → 53 → 58 → 68;
  Musique chat at 0.5B 21 → 32 → 41 → 60 and 16 → 25 → 37 → 45; WikiMQA
  chat at 0.5B 59 → 68 → 74 → 91 and 49 → 57 → 69 → 75; Musique raw at
  3B 9 → 13 → 27 → 44 and 7 → 11 → 14 → 20.  At p = 1.0 ProphetKV
  reproduces the full answer on 150/150 in every setting (the identity).
* The ratio therefore moves the outputs towards full prefill; mean F1
  follows in only some of the columns.  From p = 0.1 to p = 0.5 the
  agreement-with-full counts rise by several times their sampling error
  in all eighteen columns (for example 8 → 34 and 31 → 71 on Musique
  raw).  The F1 means of the same runs rise monotonically in six of the
  eighteen columns: both rules in the two 0.5B chat-layout sweeps
  (Musique chat, CacheBlend 0.087 → 0.131, +0.045, t 2.50, p 0.012;
  ProphetKV 0.084 → 0.141, +0.058, t 3.14, p 0.002; WikiMQA chat,
  CacheBlend 0.163 → 0.185, +0.022, t 1.17; ProphetKV 0.151 → 0.187,
  +0.036, t 2.11, p 0.035), plus 1.5B WikiMQA raw ProphetKV (0.254 →
  0.313, +0.059, t 1.86) and 1.5B WikiMQA chat CacheBlend (0.232 → 0.304,
  +0.072, t 3.31, p 0.001); in eight columns the gain from p = 0.1 to 0.5
  is smaller than one paired standard error.  At 0.5B raw the agreement rise starts from a low level:
  even at p = 0.5 only 38/150 and 22/150 answers equal full's on Musique
  (ProphetKV and CacheBlend) and 62/150 and 44/150 on WikiMQA; with the
  chat template at 0.5B they reach 60/150 and 45/150 (Musique) and
  91/150 and 75/150 (WikiMQA).
* ProphetKV agrees with full more often than CacheBlend at every ratio in
  eight of the nine settings.  The exception is WikiMQA chat at 1.5B,
  where it trails at p = 0.1 (ProphetKV 71 vs CacheBlend 75).  The two
  rules agree with each other more as p grows in three 1.5B settings
  (Musique raw 20 → 47, WikiMQA raw 21 → 70, WikiMQA chat 86 → 93); in
  the other six their mutual agreement does not rise with p (1.5B Musique
  chat 77 → 73 → 78 → 75; 0.5B Musique raw 42 → 43 → 30 → 36; 0.5B WikiMQA
  raw 52 → 49 → 55 → 50; 0.5B Musique chat 56 → 49 → 44 → 56; 0.5B WikiMQA
  chat 74 → 76 → 72 → 79; 3B Musique raw 18 → 29 → 27 → 25).

**Multiplicity across the sweep comparisons**
(`bench/multiplicity.py`; `bench/results/holm_sweeps_1.5b.json`,
`holm_0.5b.json`, `holm_wikimqa_0.5b.json`, `holm_musique_1.5b_chat.json`,
`holm_musique_0.5b_chat.json`, `holm_wikimqa_0.5b_chat.json` and
`holm_musique_3b.json`: Holm–Bonferroni adjustment, one family per sweep
table = its eight vs-full p-values; the p = 1.0 identity row has no
p-value and is not counted):

| sweep table | smallest raw p (row) | Holm-adjusted | any Holm p < 0.05 |
|---|---:|---:|---|
| Musique raw | 0.018 (ProphetKV p 0.3) | 0.144 | no |
| WikiMQA raw | 0.119 (ProphetKV p 0.1) | 0.952 | no |
| WikiMQA chat | 0.052 (ProphetKV p 0.2) | 0.416 | no |
| Musique raw 0.5B | 0.016 (ProphetKV p 0.3) | 0.128 | no |
| WikiMQA raw 0.5B | 0.277 (ProphetKV p 0.3) | 1.000 | no |
| Musique chat | 0.146 (ProphetKV p 0.5) | 1.000 | no |
| Musique chat 0.5B | 0.003 (ProphetKV p 0.1) | 0.024 | yes |
| WikiMQA chat 0.5B | 0.001 (ProphetKV p 0.1) | 0.008 | yes |
| Musique raw 3B | 0.017 (ProphetKV p 0.2) | 0.136 | no |

Reading: of the 72 vs-full sweep comparisons, 3 remain significant after the
family-wise adjustment — all in the 0.5B chat-layout sweeps, all at p = 0.1,
and all negative (reuse below full): Musique chat 0.5B CacheBlend raw p 0.007
→ 0.049 and ProphetKV 0.003 → 0.024; WikiMQA chat 0.5B ProphetKV 0.001 →
0.008.  Among the others, the 1.5B Musique sweep's single nominal hit (raw
p 0.018) becomes 0.144; the 0.5B Musique raw sweep's two, both at p = 0.3
(0.016 and 0.040), become 0.128 and 0.280; the 0.5B WikiMQA raw and 1.5B
Musique chat sweeps have none (smallest raw p 0.277 and 0.146).  The 3B
Musique sweep's two nominal hits — ProphetKV at p = 0.2 (raw p 0.017) and
CacheBlend at p = 0.5 (0.023) — become 0.136 and 0.161, so the excess above
full there is not Holm-significant either.  This agrees with the
power reading above: at n = 150 the sweeps were not going to resolve small
effects, and the effects that do survive are the large deficits (−0.0635
to −0.0692 F1 across the three surviving comparisons) of the 0.5B chat
settings at the smallest ratio.

**Softmax domain switch (`--softmax-domain`), Qwen2.5-0.5B, Musique first 30
examples, p = 0.2** (`bench/results/musique_0.5b_n30_p02_sdfull.json` vs the
first 30 examples of `bench/results/musique_0.5b_n150_p02.json`):

| alpha domain | F1 | EM | outputs identical to the default (context-only) run |
|---|---:|---:|---:|
| context keys only (Algorithm 1, default) | 0.144 | 0.033 | — |
| full causal softmax, context columns kept as is | 0.138 | 0.033 | 18 / 30 |

The switch is wired end to end: 12 of 30 outputs differ, and the selected
count is the same by construction (mean 1187). The 0.5 B F1 difference of
−0.006 on 30 examples is noise-level; the default stays the paper's
context-only softmax (DECISIONS #1). This run is a wiring check, not evidence
for one domain over the other.

The paper's result — 96–101 % of full-prefill accuracy at 20 % recompute — is
for 8 B–14 B models on RULER and LongBench; this repo does not reproduce it.

Wall-clock (`sec_mode`, `sec_gen`) is recorded per example in the result JSON
but in this engine it is not a GPU time: `sec_mode` is `time.perf_counter`
around the mode call with no synchronize, so it stops when Python returns
while the GPU is still running (the three-clock check in the event-timing
section below quantifies it); it is not a latency measurement and is not
read as one here.

**Latency accounting from those stored fields** (`bench/latency.py`, no model
run; the derived JSONs are `bench/results/latency_account_0.5b_n150.json`,
`bench/results/latency_account_1.5b_n150.json`,
`bench/results/latency_account_3b_n150.json`,
`bench/results/latency_account_3b_n150_cudnn.json`, plus
`latency_account_{0.5b,1.5b}_n150_cudnn.json` for the `_cudnn` runs). Mean
prompt-side `sec_mode` per mode, the one-time chunk prefill (`chunks_sec`,
shared by the reuse modes), and the break-even number of queries per document
set `R* = chunks_mean / (full − mode)` (only where the mode is faster than
full):

| model (n = 149; source run) | full | naive | CacheBlend | ProphetKV | chunks, one-time | R* CacheBlend | R* ProphetKV |
|---|---:|---:|---:|---:|---:|---:|---:|
| Qwen2.5-0.5B (un-suffixed post-fix run) | 11.4 ms | 10.7 ms | 13.3 ms | 23.2 ms | 128.6 ms | never | never |
| Qwen2.5-1.5B (un-suffixed post-fix run) | 54.4 ms | 15.2 ms | 56.7 ms | 75.1 ms | 385.2 ms | never | never |
| Qwen2.5-3B (pre-fix run) | 268.8 ms | 24.9 ms | 145.5 ms | 164.2 ms | 805.5 ms | 6.5 | 7.7 |
| Qwen2.5-3B (current engine, `_cudnn`) | 232.7 ms | 26.3 ms | 120.7 ms | 126.8 ms | 750.6 ms | 6.7 | 7.1 |

How to read this:

* The table is the arithmetic of the stored `sec_mode` fields (mean over the
  149 examples left after the cold-start example is dropped; median and p90
  are in the JSON). Example 0 of each run carries the one-time CUDA kernel /
  allocator warm-up (`chunks_sec` 1.09 / 1.44 / 1.64 s on example 0 vs
  0.13 / 0.38 / 0.80 s medians; `full` 119 ms vs 11 ms at 0.5B), so
  `bench/latency.py` skips it (`--warmup 1`, default; `--warmup 0` keeps it).
  It is wall-clock `time.perf_counter` around asynchronous CUDA calls at
  batch 1 — it can under-count GPU work and includes Python overhead;
  `bench/timing.py` holds the synchronised CUDA-event numbers for 0.5B
  (full 108.9 ms, CacheBlend 54.6 ms, ProphetKV 63.4 ms — the pre-lmhead,
  pre-cuDNN baseline, below; the current-engine event timing at 0.5B, 1.5B
  and 3B is further below). The 0.5B
  and 1.5B rows come from the un-suffixed (pre-cuDNN) runs because the
  `_cudnn` runs' `sec_mode` fields move a lot without a per-shape warm-up
  (0.5B CacheBlend mean 56.3 ms vs 13.3 ms; 1.5B CacheBlend 72.4 vs 56.7 ms
  and ProphetKV 52.5 vs 75.1 ms; their accounts are stored as the `_cudnn`
  files and are not read as a retiming). The 3B current-engine row is a
  `_cudnn` run too (its `sec_mode` fields move less there: full 268.8 →
  232.7 ms, CacheBlend 145.5 → 120.7 ms, ProphetKV 164.2 → 126.8 ms) and
  carries the same un-warmed caveat.
* The ratios to full in this table are ratios of the call-only clock and
  point in opposite directions at different sizes (ProphetKV 2.03x / 1.38x
  of full at 0.5B / 1.5B, 0.55x at 3B on the current engine) because of
  where that clock stops, not because of the GPU work: the CUDA-event
  timing below puts both partial-reuse methods below full at every size
  (ProphetKV 0.41x / 0.32x / 0.31x of full at 0.5B / 1.5B / 3B, CacheBlend
  0.34x / 0.29x / 0.28x). On GPU time the two partial methods are
  2.4–3.5x faster than full prefill, not the ~5x at p = 0.2 the recompute
  ratio suggests — Stage I materialises per-layer dense float32 attention
  weights and Stage II runs a dense attention per layer — and ProphetKV
  is 1.11–1.21x the CacheBlend time at every size.
* The chunk prefill is one-time per document set: at 1.5B it is 7.08x the
  full-prefill `sec_mode` of a single query (3.00x at 3B pre-fix, 3.23x on
  the current engine). The query-only `naive` pass would pay that back after
  9.8 queries per document set at 1.5B and 3.3–3.6 at 3B (173 at 0.5B, where
  full prefill is only 11 ms); CacheBlend and ProphetKV only reach a
  break-even in the 3B runs (6.5 and 7.7 queries pre-fix; 6.7 and 7.1 on the
  current engine) and never at 0.5B/1.5B.  These are call-clock counts as
  well; on GPU time (event timing below) the chunk prefill is 1.11x /
  1.13x / 1.29x one full prefill at 3B / 1.5B / 0.5B, and the break-even
  `R* = chunks / (full − mode)` is 1.54 / 1.58 / 1.96 queries for
  CacheBlend, 1.61 / 1.66 / 2.19 for ProphetKV and 1.17 / 1.21 / 1.45 for
  naive at 3B / 1.5B / 0.5B.
* `sec_gen` (greedy decode) depends on how many tokens each mode emitted, so
  it is not comparable across modes and is only reported alongside.

**CUDA-event timing and peak memory, Qwen2.5-0.5B, Musique examples 0–2,
p = 0.2, check_layer = 1** (`bench/results/timing_0.5b_n3.json`,
`bench/timing.py`; `torch.cuda.Event` around the mode call only, each mode
warmed up once per example shape before timing; context 5,823–6,005 tokens):

| mode | mean ms | peak allocated MB |
|---|---:|---:|
| full prefill | 108.9 | 1,322 |
| naive reuse | 13.0 | 1,131 |
| CacheBlend | 54.6 | 1,563 |
| ProphetKV | 63.4 | 1,499 |

Chunk prefill (11 chunks, `chunk_kv` + `assemble_context`) averaged 140 ms and
is not part of the per-mode numbers. In this HuggingFace reference engine
ProphetKV is **not** faster than CacheBlend (its Stage I materialises
per-layer float32 attention weights over the whole context), and in that
baseline run both partial methods allocate a little more peak memory than
the full prefill because the layer state is copied (on the current engine
the order reverses: full highest, naive lowest — next section). These are
relative numbers inside this engine, not latency predictions for vLLM/LMCache.

**Where ProphetKV's time goes (Qwen2.5-0.5B, Musique example 0, p = 0.2,
warmed, 3 repeats, `bench/results/stage_profile_0.5b_example0.json`)**:
`query_pass` (Stage I) 14.9 / 14.8 / 11.6 ms; `_partial_forward` (Stage II,
1201 selected tokens) 58.5 / 55.0 / 49.6 ms; ProphetKV total 72.7 / 60.6 /
61.2 ms; CacheBlend 61.7 / 53.1 / 53.2 ms. Stage II dominates (~80 %).
CacheBlend has no Stage I but runs layer 0 and the check layer's projections
on the full prompt. Tried: GQA-grouped score matmul instead of
`repeat_interleave` of k/v in the `need_probs` path
(`bench/results/timing_0.5b_n3_after.json`) → 64.9 ms mean vs 63.4 ms before:
no speedup, reverted. Also tried: SDPA `enable_gqa=True` instead of
`repeat_interleave` in the Stage II attention
(`bench/results/timing_0.5b_n3_gqa.json`) → CacheBlend 253.8 ms / ProphetKV
265.6 ms mean vs 54.6 / 63.4 ms before, peak +~600 MB, while full (110.1) and
naive (12.3) were unchanged: the boolean-mask + GQA case falls back to a
much slower kernel on this GPU → reverted.

**Where ProphetKV's time goes at 0.5B, 1.5B and 3B (Musique example 0,
p = 0.2, check_layer = 1, current engine)** (`bench/stage_profile.py
--model Qwen/Qwen2.5-{0.5B,1.5B,3B}-Instruct --dataset
../ref/cacheblend-ref/inputs/musique_s.json --warmups 2 --repeats 10`;
`bench/results/stage_profile_{0.5b,1.5b,3b}_example0_cudnn.json`;
C = 6,005, Q = 45, 1,201 selected tokens; each op warmed twice, then 10 timed
calls; mean / median / p90 in ms):

| model | Stage I (query_pass) | select | Stage II | ProphetKV (whole) | CacheBlend (whole) |
|---|---:|---:|---:|---:|---:|
| Qwen2.5-0.5B | 12.9 / 11.9 / 17.4 | 0.18 / 0.18 / 0.18 | 35.0 / 33.6 / 39.3 | 46.3 / 43.9 / 52.3 | 38.8 / 37.3 / 43.0 |
| Qwen2.5-1.5B | 21.4 / 21.0 / 22.3 | 0.18 / 0.18 / 0.19 | 83.1 / 81.7 / 88.0 | 104.1 / 101.0 / 113.6 | 92.0 / 91.0 / 97.4 |
| Qwen2.5-3B | 36.8 / 36.6 / 37.9 | 0.19 / 0.19 / 0.20 | 168.2 / 167.2 / 176.6 | 204.7 / 204.1 / 210.4 | 183.3 / 183.3 / 189.8 |

Reading:

* Stage II (the pruned recomputation of the 1,201 selected tokens) dominates
  at every size, and its share grows with the model: 35.0 / 83.1 / 168.2 ms
  = 73 % / 79 % / 82 % of Stage I + select + Stage II (48.0 / 104.7 / 205.2
  ms at 0.5B / 1.5B / 3B).  Stage I (the query-only pass through all layers
  against the cached KV) is 12.9 / 21.4 / 36.8 ms, 27 % / 20 % / 18 %; the
  selection (Eq. 7 fusion + select_top_p) is 0.18–0.19 ms at every size.
* The three separately timed parts sum to the whole ProphetKV call within
  1.8 ms (−1.72 / −0.52 / −0.51 ms: the extra is launch latency — each
  separately timed call pays its own event-to-first-kernel gap), and the
  whole calls agree with the example-0 means of the repeat-20 timing run
  (ProphetKV 45.8 / 105.1 / 207.9 ms, CacheBlend 37.2 / 94.0 / 188.1 ms)
  within 5 % (stage profile +1.0 / −0.9 / −1.6 % for ProphetKV, +4.2 /
  −2.2 / −2.5 % for CacheBlend).
* On this example the same 1,201-token budget costs ProphetKV 1.19x /
  1.13x / 1.12x the CacheBlend time at 0.5B / 1.5B / 3B: CacheBlend runs the
  full prompt through layer 0 and the check layer and the partial forward
  through the rest, with no separate Stage I; ProphetKV pays its Stage I
  (13–37 ms) and a Stage II that attends over the same masked shape.
* The older 0.5B profile above (`stage_profile_0.5b_example0.json`, 3
  repeats, pre-lmhead, pre-cuDNN) has Stage I 11.6–14.9 ms and Stage II
  49.6–58.5 ms; the Stage II drop to 35.0 ms here is consistent with the
  two later changes (the last-row lm_head and the cuDNN masked-attention
  kernel, below), which in the single-sample timing runs cut the whole
  0.5B ProphetKV call from 63.4 ms (`timing_0.5b_n3.json`) to 47.7 ms
  (`timing_0.5b_n3_cudnn.json`).  That file came from a script that was
  not kept in the repository; `bench/stage_profile.py` is its replacement
  and records its warm-ups, repeats and engine metadata.

**Inside Stage II: attention vs MLP vs projections at 0.5B, 1.5B and 3B
(Musique example 0, p = 0.2, current engine)** (`bench/stage2_breakdown.py
--model Qwen/Qwen2.5-{0.5B,1.5B,3B}-Instruct --dataset
../ref/cacheblend-ref/inputs/musique_s.json --warmups 2 --repeats 10`;
`bench/results/stage2_breakdown_{0.5b,1.5b,3b}_example0_cudnn.json`;
C = 6,005, Q = 45, 1,201 selected tokens, 24 / 28 / 36 layers).  The tool
repeats the `_partial_forward` loop in a replica with a CUDA event at each
stage boundary; the replica's logits are `torch.equal` to the engine's own
`_partial_forward` logits on the same T_p at all three sizes (max |Δ| 0.0).
Each stage's event time is summed over the layers per call; mean ms across
10 calls after 2 warm-ups:

| stage | 0.5B ms | 1.5B ms | 3B ms |
|---|---:|---:|---:|
| attention (`_attend`, cuDNN masked) | 14.73 | 24.62 | 49.63 |
| MLP + post-attention norm + residual | 13.09 | 44.85 | 97.45 |
| q/k/v projections + input norm + RoPE | 3.08 | 6.61 | 13.08 |
| o_proj + residual | 0.93 | 2.58 | 6.36 |
| KV scatter (clone + index + cat) | 0.87 | 1.50 | 2.04 |
| setup (embed, mask, RoPE tables) | 0.45 | 0.47 | 0.70 |
| final norm + lm_head (last row) | 0.35 | 0.60 | 0.81 |
| replica total (sum of stages) | 33.50 | 81.23 | 170.06 |
| engine `_partial_forward` (one event pair) | 33.01 | 80.91 | 166.96 |

Reading:

* At 0.5B Stage II is attention-dominated: attention 14.73 ms (44.0 %) vs
  MLP 13.09 ms (39.1 %).  At 1.5B and 3B the MLP takes over: 44.85 ms
  (55.2 %) and 97.45 ms (57.3 %) vs attention 24.62 ms (30.3 %) and
  49.63 ms (29.2 %).  Attention + MLP are 83 / 86 / 86 % of Stage II at
  0.5B / 1.5B / 3B.
* The projections and data movement add up to little: q/k/v + RoPE
  9.2 / 8.1 / 7.7 %, o_proj 2.8 / 3.2 / 3.7 %, KV scatter 2.6 / 1.8 /
  1.2 %, setup and lm_head each at most 1.4 %.  After the last-row
  lm_head and the cuDNN masked-attention kernel, the remaining cost is
  the dense MLP GEMM and the masked attention itself — the two places
  where a smaller recomputed set (lower p) or a faster kernel would help.
* The replica total (sum of the stage times, which include the overhead
  of the 122 / 142 / 182 event records after the first) exceeds the
  engine's `_partial_forward` timed with one event pair by 0.49 / 0.32 /
  3.10 ms (+1.5 / +0.4 / +1.9 %).  The 1.5B and 3B runs were noisy: the
  1.5B run had one slow repeat (93.21 ms vs 77.59–83.00 ms for the
  other nine) and the 3B run three (180.24 / 186.98 / 199.40 ms vs
  158.66–164.31 ms for the other seven; 3B replica total mean 170.06,
  median 163.67, p90 188.22 ms; engine 166.96, 169.33, 175.42),
  consistent with machine load at the time.  A 1.5B re-run gave the same
  means (attention 24.59, MLP 44.82, total 81.16 ms; the re-run JSON was
  not kept).  The engine `_partial_forward` mean is 1.2–2.2 ms (0.7–5.6
  %) below the stage-profile `stage2` mean measured earlier on the same
  example (34.96 / 83.07 / 168.18 ms), within run-to-run variation.

**Inside Stage I: the dense-probs attention vs MLP vs projections at 0.5B,
1.5B and 3B (Musique example 0, current engine)** (`bench/stage1_breakdown.py
--model Qwen/Qwen2.5-{0.5B,1.5B,3B}-Instruct --dataset
../ref/cacheblend-ref/inputs/musique_s.json --warmups 2 --repeats 10`;
`bench/results/stage1_breakdown_{0.5b,1.5b,3b}_example0_cudnn.json`;
C = 6,005, Q = 45, 24 / 28 / 36 layers).  The tool repeats the `query_pass`
loop in a replica with a CUDA event at each stage boundary; the replica's
logits and alpha tensor are `torch.equal` to the engine's `query_pass`
outputs at all three sizes (max |Δ| 0.0).  Mean ms across 10 calls after 2
warm-ups:

| stage | 0.5B ms | 1.5B ms | 3B ms |
|---|---:|---:|---:|
| attention (dense probs: float32 scores, mask, softmax; bf16 probs @ V) | 6.00 | 11.50 | 20.23 |
| MLP + post-attention norm + residual | 1.66 | 4.49 | 8.57 |
| q/k/v projections + input norm + RoPE | 1.38 | 1.90 | 2.65 |
| alpha (context_attention + alpha_from_attention) | 0.98 | 1.03 | 2.09 |
| KV concat (cached context + fresh query KV) | 0.58 | 1.05 | 1.33 |
| final norm + lm_head (all Q rows) | 0.37 | 0.61 | 0.83 |
| setup (validation, embed, RoPE tables, masks) | 0.28 | 0.42 | 0.42 |
| o_proj + residual | 0.27 | 0.46 | 0.79 |
| replica total (sum of stages) | 11.51 | 21.47 | 36.91 |
| engine `query_pass` (one event pair) | 11.03 | 20.91 | 35.89 |

Reading:

* Attention is the largest stage of Stage I at every size: 6.00 / 11.50 /
  20.23 ms = 52.1 / 53.6 / 54.8 % of the replica total.  The MLP is second
  (14.4 / 20.9 / 23.2 %); the projections are 12.0 / 8.8 / 7.2 % (q/k/v +
  RoPE) and 2.3 / 2.1 / 2.1 % (o_proj); the alpha computation (context
  columns of the float32 probabilities, one score per context token) is
  8.5 / 4.8 / 5.7 %.
* Stage I is not small next to Stage II (35.0 / 83.1 / 168.2 ms in the
  stage profile): it is 12.9 / 21.4 / 36.8 ms there.  It pays the dense
  float32 `[H, Q, C+Q]` probabilities at every layer (`need_probs=True`:
  float32 matmul scores + mask + softmax, then `probs @ V` in the model
  dtype, bf16) to obtain the per-token alpha scores.
* The replica total (sum of the stage times, which include the overhead
  of the 147 / 171 / 219 event records, 146 / 170 / 218 of them after the
  first) exceeds the engine's `query_pass` timed with one event pair by
  0.48 / 0.56 / 1.02 ms (+4.4 / +2.7 / +2.8 %).
* The engine `query_pass` mean is below the `query_pass` mean measured
  earlier in the stage-profile run (12.86 / 21.41 / 36.84 ms) by 14.2 /
  2.3 / 2.6 %; the 0.5B gap is the larger run-to-run noise of a small
  stage (there `query_pass` was one of five separately timed calls).
  Same scope as the other timing tables: one example, one GPU.

**Cheaper Stage I attention? Three probes at 0.5B, 1.5B and 3B (Musique
example 0, current engine)** (`bench/stage1_alt_attention.py --model
Qwen/Qwen2.5-{0.5B,1.5B,3B}-Instruct --dataset
../ref/cacheblend-ref/inputs/musique_s.json --warmups 2 --repeats 10`;
`bench/results/stage1_alt_attention_{0.5b,1.5b,3b}_example0_cudnn.json`;
C = 6,005, Q = 45, 24 / 28 / 36 layers).  The Stage I breakdown above puts
52–55 % of the Stage I time (replica total) in the dense float32 attention
(`need_probs=True`: float32 `[H, Q, C+Q]` scores, mask and softmax, then
`probs @ V` in the model dtype) and another 5–9 % in alpha.  This probe times three alternatives for that attention + alpha
step with everything else in `query_pass` unchanged (one CUDA event pair
per call, 10 calls after 2 warm-ups) and compares each with
`engine.query_pass` on the same example (`query_pass_variant` mirrors
`query_pass`; layer 0 K/V of every variant are `torch.equal` to the
engine's):

* `sdpa_split` — attention output from the masked SDPA path (`_attend(...,
  need_probs=False)`, the path Stage II uses) and alpha from a context-only
  float32 score matmul of q against the cached context K (`[H, Q, C]`) plus
  a row softmax; with `softmax_domain="context"` that equals
  `alpha_from_attention(context_attention(probs, C))` because the context
  columns are unmasked and the softmax over them alone is the full softmax
  restricted and renormalised.  A second call without the alpha step
  (`no_alpha`; logits `torch.equal` to `sdpa_split` at all three sizes)
  gives the alpha cost.
* `dense_bf16` — the dense prob path with scores, mask, softmax and
  `probs @ V` in bf16 (the model dtype).
* `dense_bf16_mm` — bf16 score matmul only, then float32 mask, softmax and
  alpha as in the dense path.

| path, mean ms | 0.5B | 1.5B | 3B |
|---|---:|---:|---:|
| engine `query_pass` (dense float32 scores) | 10.45 | 20.12 | 34.16 |
| `sdpa_split` | 18.65 | 26.97 | 43.83 |
| `dense_bf16` | 9.25 | 15.87 | 26.46 |
| `dense_bf16_mm` | 9.62 | 16.09 | 27.75 |

Reading:

* `sdpa_split` is slower than the engine at every size (dense mean / variant
  mean 0.560 / 0.746 / 0.779).  Without the alpha step it is 15.15 / 19.87 /
  30.90 ms against 10.45 / 20.12 / 34.16 ms for the whole dense
  `query_pass`: 4.70 ms above it at 0.5B, about equal at 1.5B (0.25 ms
  below) and 3.26 ms below at 3B; the separate alpha step adds 3.50 / 7.10 /
  12.93 ms.  Its outputs are the closest to the engine: alpha max |Δ|
  0.00029 / 0.00024 / 0.00024, logits max |Δ| 1.19 / 1.41 / 1.20, argmax
  agrees on 45 / 44 / 44 of the 45 logit rows, and the p = 0.2 selection
  swaps 3 / 2 / 1 of 1,201 tokens (Jaccard 0.995 / 0.997 / 0.998; across
  p = 0.1–0.5 at most 4 swapped, Jaccard ≥ 0.993).
* `dense_bf16` is the fastest variant: 1.129 / 1.268 / 1.291x the engine's
  `query_pass` speed.  But bf16 rounds the scores too: alpha max |Δ|
  0.00167 / 0.00824 / 0.00110, logits max |Δ| 2.37 / 12.30 / 2.44, argmax
  agrees on 43 / 38 / 43 of 45 logit rows (last-row argmax equal at 1.5B and
  3B, not at 0.5B), and the p = 0.2 selection swaps 6 / 53 / 8 of 1,201
  tokens (Jaccard 0.990 / 0.916 / 0.987; across all sizes and p = 0.1–0.5
  the Jaccard range is 0.902–0.997, the worst cell 1.5B p = 0.1 with 31 of
  600 swapped).
* `dense_bf16_mm` (float32 softmax on bf16-rounded scores) is slower than
  `dense_bf16` at every size (by 0.37 / 0.22 / 1.29 ms): alpha max |Δ|
  0.00167 / 0.00825 / 0.00077, logits max |Δ| 2.37 / 12.70 / 2.06, argmax
  agrees on 43 / 41 / 42 of 45 rows, p = 0.2 swaps 6 / 46 / 5 of 1,201
  (Jaccard 0.990 / 0.926 / 0.992; across p = 0.1–0.5 Jaccard ≥ 0.923).  At
  0.5B its stored logit diffs and selection summaries equal `dense_bf16`'s
  (the 0.5B scale 1/8 is exact in bf16).
* Scale of the prize: scaling the stage-profile `query_pass` mean (12.86 /
  21.41 / 36.84 ms) by the probe's `dense_bf16` / dense sample-mean ratio
  and leaving the rest unchanged would take the stage-profile ProphetKV
  totals (46.28 / 104.14 / 204.70 ms) down by about −3.2 / −4.3 / −4.1 %.
  Since the selection itself moves by up to 53 of 1,201 tokens, adopting it
  would need an end-to-end eval (F1, first-token agreement) first; the
  engine default stays `stage1_attention="dense"`.

**Does the bf16 Stage I attention cost accuracy?  3B Musique, n = 150**
(`bench/run_eval.py --model Qwen/Qwen2.5-3B-Instruct --dataset
../ref/cacheblend-ref/inputs/musique_s.json --n 150 --p 0.2 --layout raw
--modes prophetkv --stage1-attention bf16`;
`bench/results/musique_3b_n150_p02_cudnn_bf16stage1.json` against the dense
Stage I baseline `musique_3b_n150_p02_cudnn.json` — same 150 examples, same
settings; the engine option is `BlendEngine(stage1_attention="bf16")`, the
default stays "dense").

| ProphetKV mode | dense Stage I | bf16 Stage I |
|---|---:|---:|
| F1 mean | 0.315 | 0.3124 |
| EM | 0.18 | 0.1733 |
| EM count | 27 / 150 | 26 / 150 |
| mean selected | 1,201 | 1,201 |
| first token equal to dense | — | 143 / 150 |
| decoded text equal to dense | — | 96 / 150 |

Reading:

* Per example F1: 1 win for bf16, 3 losses, 146 ties (exact two-sided sign
  test p = 0.625); EM: one example lost, none gained (27 → 26, sign test
  p = 1.0).  The F1 discordant examples are 12 (0.333 → 0), 39 (0.667 →
  0.444), 102 (0 → 0.5) and 142 (1.0 → 0.667, the lost EM); 39 and 102 also
  flip the first token, 12 and 142 do not.
* The first generated token differs from the dense run on 7 of 150 examples
  (17, 27, 39, 59, 102, 121, 146); the decoded text differs on 54 of 150.
  Of the 7 first-token flips, three keep the same answer text with a
  different leading space or token split (17, 27, 59; same F1), two change a wrong answer for
  another wrong answer (121, 146; F1 0 both) and two change the answer
  (39, 102).
* `mean_mode_sec` of `run_eval` is a call-only `perf_counter` wall time
  without a synchronize (0.1268 vs 0.1567 s here); the three-clock check
  showed call-only is far short of the GPU time, so it is not a speed
  comparison.  The GPU-time evidence stays the CUDA-event probe above
  (1.29x at 3B example 0).
* Verdict: within sampling noise on this eval (p = 0.625; one EM lost, none
  gained) — no evidence of an accuracy loss and no evidence of equality
  either.  The option stays opt-in (default "dense"); flipping the default
  would need more evals (other datasets and sizes) and a closer look at the
  probe below first.

First-token probe, same 150 examples (`bench/first_token_probe.py --model
Qwen/Qwen2.5-3B-Instruct --dataset
../ref/cacheblend-ref/inputs/musique_s.json --n 150 --p 0.2 --layout raw
--stage1-attention bf16`; `bench/results/first_token_3b_n150_p02_bf16stage1.json` against the
dense probe `first_token_3b_n150_p02.json`): `full` and `cacheblend` are
identical to the dense probe on all 150 examples, while `naive` also calls
`query_pass` and so moves with it (top-1 equal on 144 / 150).  ProphetKV's
next-token distribution stays close to the dense probe's: gold probability
+0.0003 (t 0.15, p 0.88; 61 / 63 / 26 wins/losses/ties), top-1 probability
+0.008 (t 2.03, p 0.042; sign test p 0.16), entropy −0.010 (t −0.95,
p 0.34; sign test p 0.027, lower on 89 of 150), top-1 token equal on
143 / 150.  Against full, the reversed sharpness of the dense run persists:
top-1 probability −0.058 (t −2.67, p 0.008) and entropy +0.212 (t 3.09,
p 0.002); against cacheblend −0.043 (p 0.025) and +0.235 (p < 0.001); gold
probability vs full +0.0004 (p 0.98), vs cacheblend +0.0093 (p 0.45).  Mode
means (bf16 / dense): top-1 probability 0.6006 / 0.5925, entropy 1.4505 /
1.4603, gold probability 0.1848 / 0.1845, top-1 = gold hit rate 0.2733 /
0.2733, median gold rank 8.5 / 10.0; `full` top-1 probability 0.6587,
entropy 1.2382, gold probability 0.1844.

**Unmasked-flash + query-block LSE split for Stage I attention at 0.5B, 1.5B
and 3B (Musique example 0, current engine)** (`bench/stage1_lse_split.py --model Qwen/Qwen2.5-{0.5B,1.5B,3B}-Instruct
--dataset ../ref/cacheblend-ref/inputs/musique_s.json --warmups 2 --repeats
10`;
`bench/results/stage1_lse_split_{0.5b,1.5b,3b}_example0_cudnn.json`;
C = 6,005, Q = 45, 24 / 28 / 36 layers).  The masked-SDPA split above is
slower than the dense path because SDPA with the `[Q, C+Q]` boolean mask is
slow for Q = 45 rows; unmasked it is cheap.  This probe therefore does the
context part of the Stage I attention with the unmasked flash op
(`_scaled_dot_product_flash_attention`, which returns the logsumexp of
`scale * q k^T`), adds the small causal query block as a dense float32
`[H, Q, Q]` computation, and combines the two with log-sum-exp:

    out = (o_ctx * exp(lse_ctx - m) + o_q * exp(m_q - m)) /
          (exp(lse_ctx - m) + exp(m_q - m) * l_q),  m = max(lse_ctx, m_q)

with `o_q = exp(s_q - m_q) v_q` (masked keys give 0) and `l_q` its row sum
(see the script docstring).  Alpha is the context-only softmax from a bf16
score matmul cast to float32 (the `dense_bf16_mm` score precision), and a
`no_alpha` call gives its cost (`lse_split_no_alpha_logits_equal` true at
all three sizes; layer-0 K/V `torch.equal`).  The same run times the
`dense_bf16` variant as a reference.  Mean ms:

| path, mean ms | 0.5B | 1.5B | 3B |
|---|---:|---:|---:|
| engine `query_pass` (dense float32 scores) | 10.34 | 20.28 | 35.20 |
| `lse_split` | 12.02 | 16.50 | 28.34 |
| `lse_split` without alpha | 10.91 | 13.41 | 21.31 |
| `dense_bf16` (same run) | 9.16 | 16.34 | 27.50 |

Reading:

* `lse_split` is 0.86 / 1.229 / 1.242x the dense `query_pass` speed: slower
  than dense at 0.5B (the many small ops of the query block and combine
  cost more than the dense attention saves at Q = 45) and 1.23–1.24x faster
  at 1.5B and 3B — but the all-bf16 dense path is faster in the same run
  at every size (dense / `dense_bf16` 1.128 / 1.242 / 1.280x; 9.16 vs
  12.02 ms at 0.5B, 16.34 vs 16.50 ms at 1.5B, 27.50 vs 28.34 ms at 3B).
  The alpha step costs 1.11 / 3.09 / 7.03 ms (`lse_split` minus `no_alpha`).
* Its logits stay closer to the dense ones than `dense_bf16`'s: max |Δ|
  1.16 / 1.44 / 1.84 (dense_bf16 2.37 / 12.30 / 2.44), argmax agrees on
  43 / 45 / 43 of 45 rows (dense_bf16 43 / 38 / 43), and the p = 0.2
  selection swaps 4 / 34 / 5 of 1,201 tokens (dense_bf16 6 / 53 / 8;
  Jaccard 0.993 / 0.945 / 0.992 against 0.990 / 0.916 / 0.987).  For
  `lse_split`, across p = 0.1–0.5 at most 48 swapped, at 1.5B p = 0.5
  (`dense_bf16` reaches 64 at 1.5B p = 0.5).
* Its alpha differs from the dense alpha by at most 0.00167 / 0.00825 /
  0.00077 — the same values as `dense_bf16_mm` in the other probe, since
  both use the bf16 score matmul for alpha.
* Verdict: the LSE split does not beat the simpler all-bf16 dense path on
  speed at any size on this machine (it is slower than dense at 0.5B); its
  smaller logit drift at 1.5B shows the flash attention output is more
  faithful than the bf16 dense softmax, but the selection still moves
  (34 of 1,201 tokens at 1.5B, p = 0.2).  It is a probe only: the engine
  default stays `stage1_attention="dense"`.

**Stage I aten op count per layer and an op-count cut (CPU dispatch count,
Qwen2.5-0.5B head geometry)** (`bench/stage1_opcount.py --out
bench/results/stage1_opcount_0.5b_head.json`; CPU, bfloat16 tiny Qwen2
model with the 0.5B attention geometry — hidden 896, 14 heads, 2 KV heads,
head_dim 64, vocab 256, intermediate 128 — C = 16, Q = 5; a
`TorchDispatchMode` records every aten op of `BlendEngine.query_pass`
("current") and of a local mirror of the pre-cut code ("legacy"); per-layer
counts are `(count with 3 layers - count with 1 layer) / 2`, the rest is
the fixed work of one call).  After the LSE-split probe the idea item was
that Stage I at 45 query rows is partly op-count / launch bound and that
speed work should cut ops rather than add them.  Three cuts: `torch.bmm` on the 3-D operands in place of `torch.matmul`
(which reaches the same bmm after `expand`, `view`, `expand`, `view` and
`_unsafe_view` — five view ops per product), the disallowed mask
`~allow.unsqueeze(0)` built once per call instead of once per layer, and
the RoPE broadcasts `cos[None]` / `sin[None]` built once per call.  Ops
are split into kernel ops and view ops (metadata only, `view_ops` in the
JSON):

| per Stage I layer | dense legacy | dense current | bf16 legacy | bf16 current |
|---|---:|---:|---:|---:|
| aten ops | 96 | 80 | 94 | 78 |
| kernel ops | 54 | 53 | 52 | 51 |
| view ops | 42 | 27 | 42 | 27 |
| fixed ops per `query_pass` call | 42 | 46 | 42 | 46 |

Reading:

* The 54 legacy dense kernel ops per layer are mostly small elementwise,
  copy and reduction kernels: `mul` 10, `_to_copy` 7, `add` 6, `cat` 4,
  `mm` 4, `addmm` 3, `clone` 3, `mean` 3, then `bmm`, `neg`, `pow` and
  `rsqrt` 2 each and `_softmax`, `masked_fill_`, `bitwise_not`, `sum`,
  `div` and `silu` 1 each (`per_layer_kernel_ops`).  The 42 view ops are
  `view` 10, `t` 7, `unsqueeze` 7, `expand` 6, `slice` 5, `transpose` 5
  and `_unsafe_view` 2 (`per_layer_view_ops`).
* The cut removes 16 aten ops per layer in both paths: 10 view ops (five
  per 3-D matmul, two matmuls), 1 `bitwise_not` kernel and 1 `unsqueeze`
  view for the mask, 4 `unsqueeze` views for the RoPE broadcasts.  Kernel
  ops 54 → 53 (dense) and 52 → 51 (bf16); view ops 42 → 27; fixed ops per
  call 42 → 46.  Net per `query_pass` call: 16L − 4 fewer aten ops, i.e.
  380 / 444 / 572 at 24 / 28 / 36 layers (0.5B / 1.5B / 3B) — arithmetic
  from the per-layer counts, not a timing.
* The bf16 path is 2 kernel ops lighter than dense in both formulations:
  dense pays the float32 casts `q.to(float32)` and `kr.to(float32)` (and
  casts probs back to the model dtype) where the bf16 path's attention
  casts only probs to float32 for alpha (of the 7 against 5 `_to_copy`
  per layer, the other 4 are the same in both).
* Exact: the combined cut is bit-exact — the legacy mirror and the
  engine are `torch.equal` on alpha, logits, `k_q` and `v_q` for both
  paths (`bit_exact_vs_legacy`); `tests/test_stage1_opcount.py` also
  checks the mirror on float32, bfloat16 and float64 tiny models, with
  grouped (4 query heads / 2 KV heads) and ungrouped (4 / 4) attention,
  both softmax domains and custom query positions.  A tiny model with the
  3B head geometry (hidden 2048, 16 heads, 2 KV heads, head_dim 128)
  gives the same per-layer counts for both formulations and both paths
  (legacy 96 / 94, current 80 / 78; `geometry_3b_check`).
* Not a timing: the GPU is unavailable on this machine (NVML
  driver/library mismatch, 1 Jan 2027), so whether the cut moves Stage I
  time is unmeasured — a GPU backlog item.  Of the 16 ops, only one is a
  kernel launch; the other 15 are view ops (dispatcher calls without a
  kernel).  The block-internal RMSNorms, projections and MLP belong to
  the Hugging Face layer and are not touched.  The next candidate cut, the
  GQA fold (attend without `repeat_interleave` on the KV), is counted in
  the next section (`bench/stage1_gqa_fold.py`).

**Stage I GQA fold: aten op count and bit-exactness (CPU probe,
Qwen2.5-0.5B head geometry)** (`bench/stage1_gqa_fold.py --out
bench/results/stage1_gqa_fold_0.5b_head.json`; CPU, the same bfloat16 tiny
Qwen2 model and C = 16, Q = 5 as `bench/stage1_opcount.py`; a
`TorchDispatchMode` records every aten op of `BlendEngine.query_pass`
("current") and of a local mirror that attends without `repeat_interleave`
("fold"); per-layer counts are `(count with 3 layers - count with 1 layer)
/ 2`).  `_repeat_kv` calls `repeat_interleave(n_rep, dim=0)` on `k_full`
and `v_full`, which dispatches four aten ops per tensor (unsqueeze,
expand, clone, view; the clone is a copy kernel) — 8 ops per layer — and
the dense path casts the repeated `k_full` to float32 at all H heads.  The
fold keeps the batch at the KV groups: the query heads are grouped as
`[Hkv, n_rep*Q, d]` (head `g*n_rep + r` belongs to KV head `g`), the
scores are `bmm(qg, k_full^T)` `[Hkv, n_rep*Q, S]` against the unrepeated
KV, the `~allow` mask is folded once per call to `[1, n_rep*Q, S]`
(expand + reshape: 3 fixed ops), and the probabilities and the output are
viewed back to `[H, Q, S]` / `[H, Q, d]` before the same alpha code.
After `_qkv`'s transpose and `apply_rope` the query keeps the `[Q, H, d]`
memory layout (strides `(d, H*d, 1)`), so grouping its heads needs one
copy (`reshape` = clone + `_unsafe_view`): part of the saving goes back
into that copy.

| per Stage I layer | dense current | dense fold | bf16 current | bf16 fold |
|---|---:|---:|---:|---:|
| aten ops | 80 | 76 | 78 | 74 |
| kernel ops | 53 | 52 | 51 | 50 |
| view ops | 27 | 24 | 27 | 24 |
| fixed ops per `query_pass` call | 46 | 49 | 46 | 49 |

Reading:

* The fold removes 4 aten ops per layer in both paths: the two
  `repeat_interleave` blocks (2 clone kernels, 2 unsqueeze views, 2 expand
  views, 2 views) go, and one clone kernel (`reshape` of q), one
  `_unsafe_view` and two views (`probs` back to `[H, Q, S]`, the output
  back to `[H, Q, d]`) come in (`saved_ops_per_layer`: `clone` +1,
  `expand` +2, `unsqueeze` +2, `_unsafe_view` −1; all other ops
  unchanged).  Net: 1 kernel op (a clone) and 3 view ops per layer; 4L − 3
  fewer aten ops per `query_pass` call — 93 / 109 / 141 at 24 / 28 / 36
  layers (0.5B / 1.5B / 3B) — arithmetic, not a timing.
* Dense KV cast: `k_full.to(float32)` now casts the Hkv KV heads instead
  of the H repeated heads — 774,400 against 5,420,800 elements per layer
  at C = 6,005, Q = 45 on the 0.5B head shape (7x), 1,548,800 against
  9,292,800 at 1.5B (6x) and 1,548,800 against 12,390,400 at 3B (8x).
* Exact on CPU tiny models (C = 16, Q = 5; torch 2.12.1+cu130,
  transformers 4.57.6): the fold is `torch.equal` to the engine on alpha,
  logits, `k_q` and `v_q` for both paths, in all 48 rows of the
  bit-exact matrix (the 0.5B, 1.5B and 3B GQA geometries and an ungrouped
  MHA model x float32 / bfloat16 / float64 x both softmax domains x dense
  / bf16), and with custom query positions on the 0.5B head (duplicated,
  overlapping, decreasing; bfloat16, softmax_domain context, both paths).
* Real shapes (C = 6,005, Q = 45, S = 6,050: one Stage I layer on random
  tensors with the query in the engine's `[Q, H, d]` memory layout,
  float32 and bfloat16 models, both paths, the three GQA head geometries,
  softmax_domain "context"; `real_shape_check`): the tiny-model exactness
  does **not** carry to the real shapes except the bf16 model on the bf16
  path (3 of 12 rows `torch.equal` on out and alpha).  On the default
  dense path a bf16 model differs in 9 / 24 / 16 of 40,320 / 69,120 /
  92,160 output elements (max |Δ| 2.44e-4 / 1.22e-4 / 1.22e-4 = one bf16
  step at the output scale where the grouped GEMM rounds differently) and
  alpha in 318 / 424 / 379 of 6,005 (max |Δ| 2.91e-11 / 2.91e-11 /
  4.37e-11); float32 models differ in 3,151 / 63,542 /
  84,710 output elements (max |Δ| 5.22e-8 / 5.22e-8 / 5.59e-8) and
  561 / 680 / 684 alpha entries (max |Δ| 4.37e-11 / 2.91e-11 / 4.37e-11).
  The top-p set taken from this single-layer alpha is unchanged at
  p = 0.2 (1,201 tokens) and p = 0.02 (120) in all twelve cells.  The
  grouped bmm `[Hkv, n_rep*Q, d] x [Hkv, d, S]` (per bmm call) rounds
  differently from the per-head bmm at this size (CPU MKL, one thread
  inside `build()`): the fold is an approximation at real sizes, not an
  exact rewrite.

| geometry | dtype | path | out equal (mismatch / elements) | max |Δout| | alpha equal (mismatch / elements) | max |Δalpha| | top-p set differs (p = 0.2 / 0.02) |
|---|---|---|---:|---|---:|---|---|
| 0.5B | float32 | dense | no (3,151 / 40,320) | 5.22e-8 | no (561 / 6,005) | 4.37e-11 | 0 / 0 |
| 0.5B | float32 | bf16 | no (3,151 / 40,320) | 5.22e-8 | no (561 / 6,005) | 4.37e-11 | 0 / 0 |
| 0.5B | bfloat16 | dense | no (9 / 40,320) | 2.44e-4 | no (318 / 6,005) | 2.91e-11 | 0 / 0 |
| 0.5B | bfloat16 | bf16 | yes (0 / 40,320) | 0 | yes (0 / 6,005) | 0 | 0 / 0 |
| 1.5B | float32 | dense | no (63,542 / 69,120) | 5.22e-8 | no (680 / 6,005) | 2.91e-11 | 0 / 0 |
| 1.5B | float32 | bf16 | no (63,542 / 69,120) | 5.22e-8 | no (680 / 6,005) | 2.91e-11 | 0 / 0 |
| 1.5B | bfloat16 | dense | no (24 / 69,120) | 1.22e-4 | no (424 / 6,005) | 2.91e-11 | 0 / 0 |
| 1.5B | bfloat16 | bf16 | yes (0 / 69,120) | 0 | yes (0 / 6,005) | 0 | 0 / 0 |
| 3B | float32 | dense | no (84,710 / 92,160) | 5.59e-8 | no (684 / 6,005) | 4.37e-11 | 0 / 0 |
| 3B | float32 | bf16 | no (84,710 / 92,160) | 5.59e-8 | no (684 / 6,005) | 4.37e-11 | 0 / 0 |
| 3B | bfloat16 | dense | no (16 / 92,160) | 1.22e-4 | no (379 / 6,005) | 4.37e-11 | 0 / 0 |
| 3B | bfloat16 | bf16 | yes (0 / 92,160) | 0 | yes (0 / 6,005) | 0 | 0 / 0 |

* Geometry: the 1.5B head shape (hidden 1536, 12 heads, 2 KV heads,
  head_dim 128) and the 3B head shape (hidden 2048, 16 heads, 2 KV heads,
  head_dim 128) give the same per-layer counts as the 0.5B head shape for
  both formulations (`geometry_checks`).  An ungrouped MHA model (14 query
  heads, 14 KV heads: the engine skips `_repeat_kv`, n_rep = 1) costs the
  fold 3 view ops more per layer (75 against 72 dense, 73 against 70 bf16,
  kernel counts equal; `mha_check`): the fold only pays when n_rep > 1.
* Not a timing and not in the engine: the GPU is unavailable on this
  machine (NVML driver/library mismatch, 1 Jan 2027); the fold is a probe
  and the engine default is unchanged.  Whether 1 kernel + 3 view ops per
  layer and the smaller cast move Stage I time is unmeasured — GPU timing
  is a backlog item.  Nor does the CPU check cover CUDA numerics: with the
  real-shape CPU check already showing one-bf16-step output differences on
  the dense path, any default switch would need a GPU check (and a
  decision that the rounding is acceptable), not only a timing.

**Micro-optimisation — last-row `lm_head` in Stage II, Qwen2.5-0.5B, Musique
examples 0–2** (`bench/timing.py`, `torch.cuda.Event`; before =
`bench/results/timing_0.5b_n3_before_lmhead.json`, after =
`bench/results/timing_0.5b_n3_lmhead.json`). A `torch.profiler` pass over one
ProphetKV call (C = 6,005, Q = 45, 1,201 selected) showed the single largest
`aten::mm` was a projection of all R = 1,246 rows to the 151,936-token
vocabulary (the profiler's per-kernel time was not stored) —
`_partial_forward` called `lm_head(h)` on every row although both callers
use only `logits[-1]`. Stage II now norms and projects the last
row only (`h[-1:]`); the per-row result is identical.

| mode | before ms | after ms | change | before peak MB | after peak MB |
|---|---:|---:|---:|---:|---:|
| full prefill (control) | 108.99 | 109.30 | +0.31 ms (+0.3 %) | 1336.7 | 1336.7 |
| naive reuse (control) | 13.09 | 13.12 | +0.03 ms (+0.2 %) | 1141.7 | 1141.7 |
| CacheBlend | 54.58 | 49.71 | −4.87 ms (−8.9 %) | 1587.8 | 1307.9 |
| ProphetKV | 63.56 | 59.25 | −4.31 ms (−6.8 %) | 1522.3 | 1210.7 |

The two controls run the same code path before and after (unchanged within
noise). The first 3 examples of the 0.5B n = 150 run reproduce text and F1
12/12 (all four modes) after the change
(`bench/results/musique_0.5b_n3_p02_lmhead.json`, first 3 examples, vs the
first 3 of `bench/results/musique_0.5b_n150_p02.json`); the unit suite
passes. Peak memory
drops by ~300 MB because the `[R, vocab]` logits tensor is no longer
materialised. After this, Stage II's attention and the row projections are
the remaining cost (the profiler numbers behind the earlier "~26 of ~56 ms"
reading are not stored).

**Micro-optimisation — cuDNN attention kernel for the masked Stage II call,
Qwen2.5-0.5B, Musique examples 0–2** (`bench/timing.py`; before =
`bench/results/timing_0.5b_n3_lmhead.json`, after =
`bench/results/timing_0.5b_n3_cudnn.json`). The same profiler pass attributed
most of Stage II's GPU time to the memory-efficient attention kernel
(`fmha_cutlassF`, 1.04 ms per layer for H=14, R=1246, S=6050 bf16, boolean
mask; the profiler's per-kernel times are not stored). On the same masked
call (`bench/attn_microbench.py`;
`bench/results/attn_microbench_0.5b.json`): cuDNN attention 0.55 ms (1.9×
faster), default 1.06 ms (efficient backend 1.04), MATH 9.93 ms, FLASH has
no kernel for a boolean mask, and splitting the rows into 4 / 8 buckets so
each bucket attends to a shorter key slice was slower (1.31 / 1.78 ms).
`_masked_attention` therefore tries the cuDNN
kernel first on CUDA (`masked_attention="auto"`, the default) and falls back
to the default kernel when torch rejects the call (e.g. float32);
`masked_attention="default"` restores the old path.  (That describes the
engine before the row-adaptive change: since it, `"auto"` uses the default
kernel for the 0.5B head shape at R ≤ 400 rows — see the row-adaptive
kernel section below.)

| mode | before ms | after ms | change | before peak MB | after peak MB |
|---|---:|---:|---:|---:|---:|
| full prefill (control) | 109.30 | 110.81 | +1.51 ms (+1 %) | 1336.7 | 1336.7 |
| naive reuse (control) | 13.12 | 12.68 | −0.44 ms (−3 %) | 1141.7 | 1141.9 |
| CacheBlend | 49.71 | 39.21 | −10.50 ms (−21 %) | 1307.9 | 1308.1 |
| ProphetKV | 59.25 | 47.70 | −11.55 ms (−19 %) | 1210.7 | 1202.9 |

Against the original baseline (`bench/results/timing_0.5b_n3.json`:
CacheBlend 54.6 ms, ProphetKV 63.4 ms) the two changes together give −28 %
and −25 %.

Two caveats, both measured:

* cuDNN builds an attention plan per (R, S) shape on first use: in a sweep
  over S = 5000…6000 at the same H, D (same file) the first call of each
  shape took 20.9–118.1 ms (median 21.8; the 118 ms one is the first-ever
  cuDNN call in the process) and the second call ~1 ms (median 0.97).
  `bench/timing.py` used to warm each mode once per run, so the new example
  shapes paid that first-use cost inside the timed call; it now warms each
  mode once per example shape and the table above is the steady-state
  number.
* cuDNN rounds differently from the efficient kernel at bf16: max |Δ| on the
  attention output 0.00098 (relative 0.00044), and two cuDNN calls give
  identical bits (same file). On the first 3 Musique examples 10 of 12 greedy
  outputs are identical to the stored run
  (`bench/results/musique_0.5b_n3_p02_cudnn.json` vs the first 3 of
  `bench/results/musique_0.5b_n150_p02.json`); the two differences are
  CacheBlend examples 1–2 (example 1 shares its opening sentence and
  continues further; example 2 takes another completion). A run with the
  cuDNN path is therefore not bit-identical to runs made with the default
  kernel: the un-suffixed 0.5B and 1.5B Musique n = 150 runs
  (`musique_0.5b_n150_p02.json`, `musique_1.5b_n150_p02.json`) and the
  pre-fix 3B run predate the cuDNN default (60c8c4b), while the `*_cudnn`
  re-runs and the WikiMQA and chat-layout n = 150 runs were made after it
  was in place. The stored JSONs do not record which kernel ran.

**Engine invariants on the GPU models at bfloat16: `p = 1` and
full-vs-plain are bit-identical; `p = 0` vs naive and CacheBlend(1.0) vs
full agree to kernel rounding, not bit for bit** (`bench/engine_invariants.py
--models Qwen/Qwen2.5-0.5B-Instruct,Qwen/Qwen2.5-1.5B-Instruct,Qwen/Qwen2.5-3B-Instruct
--dataset ../ref/cacheblend-ref/inputs/musique_s.json --index 0
--kernel-check`; `bench/results/engine_invariants_example0.json`; one
example, C = 6,005, Q = 45, bf16, sdpa, NVIDIA GeForce RTX 5080 Laptop
GPU, torch 2.12.1+cu130, transformers 4.57.6, `timestamp`
2027-01-01T01:03:03+07:00, loadavg [6.5, 8.64, 7.98], `stage1_attention`
dense):

* `prophetkv(p=1.0)` vs `full`: next-token logits and per-layer K/V are
  bit-identical (`torch.equal`, max |Δ| 0.0) on 0.5B, 1.5B and 3B; 6,005
  rows selected (the selection is exactly 0..6,004).  `full` vs a plain HF
  forward: next-token logits and per-layer K/V bit-identical on all three
  too (`full_vs_plain` in the same JSON; the `bench/full_vs_hf.py` result).
* `prophetkv(p=0.0)` vs `naive`: not bit-identical at bf16; max |Δlogits|
  0.5869 / 0.2949 / 0.3984 and max |ΔK| / |ΔV| 1.0 / 0.375 (0.5B),
  0.5 / 0.5942 (1.5B), 0.2617 / 0.5625 (3B); top-1 equal on 1.5B and 3B
  (1374) and different on 0.5B (prophetkv(p=0) 27729, naive 279).  With
  the masked-attention kernel forced: `default` 0.5869 (top-1 still
  different), `cudnn` 0.5 (top-1 both 279) at 0.5B; 1.5B 0.3125 / 0.2949;
  3B 0.3125 / 0.3984.  The `auto` run takes the row-adaptive kernel for
  its 45 rows (0.5B default → 0.5869; 1.5B and 3B cuDNN → 0.2949 /
  0.3984).
* `cacheblend(check_layer=1, recomp_ratio=1.0)` vs `full`: not
  bit-identical; max |Δlogits| 0.8281 / 0.2812 / 0.375; max |ΔK| 1.0 /
  0.5 / 8.7188 and max |ΔV| 0.7188 / 1.0 / 3.752; top-1 equal on all
  three (1374 / 327 / 840).  Forced kernel: 0.5B default 0.6875, cudnn
  0.8281; 1.5B 0.3125 / 0.2812; 3B 0.4375 / 0.375 (`auto` = cuDNN at
  R = 6,050 rows: 0.8281 / 0.2812 / 0.375).
* Why: the pairs that are bit-identical share the identical attention op
  with their reference — at p = 1 the Stage II rows are the whole prompt in
  order and `_partial_forward` takes the `is_causal` SDPA path, which is
  the model's own forward.  The pairs that differ do not: prophetkv(p=0)
  runs the T-empty Stage II through the masked-attention path (a
  `[Q, C+Q]` boolean mask through SDPA: default kernel at 0.5B R = 45,
  cuDNN at 1.5B / 3B), while naive is `query_pass`, whose dense Stage I
  attention computes the scores in float32 (`_attend(need_probs=True)`);
  CacheBlend(1.0) runs the check layer (layer 1) through the
  masked-attention path with a dense `[n, n]` mask (cuDNN at n = 6,050)
  instead of the model's `is_causal` SDPA, while layers 0 and 2+ are the
  `is_causal` path.  On the tiny float32 models the same identities hold
  to 1e-5 (p = 0 vs naive: 1.2e-7); at bf16 "equals" therefore means
  kernel-rounding agreement for these two pairs, and the greedy first
  token can flip (0.5B above).
* Scope: one example, one GPU; the checks are equalities, not timings.

**CUDA-event timing on the current engine at 0.5B, 1.5B and 3B (Musique
examples 0–2, p = 0.2, check_layer = 1)** (`bench/timing.py --model
Qwen/Qwen2.5-{0.5B,1.5B,3B}-Instruct --dataset
../ref/cacheblend-ref/inputs/musique_s.json --warmups 2 --repeats 20`;
`bench/results/timing_0.5b_n3_cudnn_r20.json`,
`timing_1.5b_n3_cudnn.json`, `timing_3b_n3_cudnn.json`; context 5,823–6,005
tokens, query 41–45; each mode warmed twice on the example's own shapes
(cuDNN plans build there), then 20 timed calls per example, 60 pooled
samples per mode; bf16; `masked_attention="auto"`, `softmax_domain`
context; torch 2.12.1+cu130; RTX 5080 Laptop GPU).  One-decimal cells of
the timing, three-clock and stage-profile tables are rounded half-up from
the statistic recomputed on the stored per-call samples.  Two-decimal
cells, the default-kernel difference column, the p-sweep ratio / R*
columns and derived prose shares, diffs and percentages are computed from
the stored summaries, except values not read from a summary field: the
p-sweep gap column and fit prose and the README probe ratios (recomputed
sample means); the bf16 scale-of-prize percentages (stored summary means
times a recomputed sample-mean ratio); the Stage I attention probes'
speedup fields (stored by the probes, from their unrounded samples); the
Stage II breakdown replica sample ranges (min–max of the stored per-call
samples); the 0.5B stage-profile ranges quoted for
`stage_profile_0.5b_example0.json` (min–max of its raw per-call arrays; the
file has no summary fields); the masked-attention scaling scope note
(recomputed sample means); and the three-clock shortfall and gap prose
(per-repeat clocks):

| model | mode | mean ms | median ms | p90 ms | peak allocated MB |
|---|---|---:|---:|---:|---:|
| Qwen2.5-0.5B | full prefill | 109.6 | 108.3 | 115.9 | 1,337 |
| Qwen2.5-0.5B | naive reuse | 12.1 | 11.3 | 15.6 | 1,144 |
| Qwen2.5-0.5B | CacheBlend | 37.4 | 37.0 | 38.6 | 1,312 |
| Qwen2.5-0.5B | ProphetKV | 45.1 | 44.6 | 47.0 | 1,209 |
| Qwen2.5-1.5B | full prefill | 326.9 | 329.0 | 331.2 | 3,684 |
| Qwen2.5-1.5B | naive reuse | 22.1 | 22.1 | 22.8 | 3,318 |
| Qwen2.5-1.5B | CacheBlend | 94.2 | 94.1 | 97.7 | 3,577 |
| Qwen2.5-1.5B | ProphetKV | 105.1 | 105.2 | 107.0 | 3,431 |
| Qwen2.5-3B | full prefill | 655.7 | 660.9 | 665.5 | 6,921 |
| Qwen2.5-3B | naive reuse | 37.8 | 37.8 | 38.0 | 6,461 |
| Qwen2.5-3B | CacheBlend | 186.2 | 185.4 | 192.6 | 6,774 |
| Qwen2.5-3B | ProphetKV | 206.4 | 207.4 | 209.8 | 6,583 |

Chunk prefill (`chunk_kv` + `assemble_context`), one per document set and
shared by the reuse modes: 0.5B 141.5 ms mean (median 141.6, p90 144.5),
peak 1,277 MB; 1.5B 368.7 ms (368.3, 374.2), peak 3,429 MB; 3B 724.7 ms
(719.5, 741.0), peak 6,595 MB.  Correction (round 56): these three peak
values are means over the three stored examples, and `bench/timing.py`
counted the previous example's context KV in the chunk-peak reading of
examples 1 and 2 (the context tensors stayed bound while the next example's
chunk prefill was timed; the mode peaks are not affected).  Example 0 is
clean: 1,236.9 / 3,331.1 / 6,460.8 MB; subtracting the previous example's
context KV (70.37 / 164.20 / 211.11 MiB for C = 6,005 and 68.24 / 159.22 /
204.71 MiB for C = 5,823 at 0.5B / 1.5B / 3B) from examples 1 and 2 gives
1,231 / 3,321 / 6,456 MB.  The chunk timings themselves are unaffected; the
script now drops the context KV before each example's chunk timing
(`tests/test_timing_run.py`).  Re-measured after the fix (same settings as
the stored n=3 files, warm-ups 2, 20 repeats, p = 0.2; loaded profile, full
prefill 144.46 / 423.07 / 863.08 ms = 1.26–1.29× the normal 114.35 / 328.79
/ 668.86 ms; stored timestamps 08:56:40 / 08:57:21 / 08:58:51 on 30 Dec
2026, 1-minute load average at start 5.11–7.46;
`bench/results/timing_{0.5b,1.5b,3b}_n3_chunkfix.json`; command
`bench/timing.py --model Qwen/Qwen2.5-{0.5B,1.5B,3B}-Instruct --dataset
../ref/cacheblend-ref/inputs/musique_s.json --n 3 --start 0 --modes
full,cacheblend,prophetkv --warmups 2 --repeats 20 --p 0.2`): chunk peaks
1,236.9 / 1,223.4 / 1,226.6 MB (0.5B), 3,331.1 / 3,314.5 / 3,316.7 MB
(1.5B), 6,460.8 / 6,448.0 / 6,456.1 MB (3B), means 1,229 / 3,321 / 6,455 MB.
Example 0 matches the stored value exactly in all three sizes, and the
subtraction estimate (1,231 / 3,321 / 6,456) is within 2.2 MB of the
re-measured mean.

Reading:

* On GPU time both partial-reuse methods are faster than full prefill at
  every size.  CacheBlend is 0.34x / 0.29x / 0.28x of full (2.9x / 3.5x /
  3.5x faster) and ProphetKV 0.41x / 0.32x / 0.31x (2.4x / 3.1x / 3.2x
  faster) at 0.5B / 1.5B / 3B; naive is 0.11x / 0.07x / 0.06x.  ProphetKV
  is 1.21x / 1.12x / 1.11x the CacheBlend time (+7.7 / +10.9 / +20.2 ms).
  At p = 0.2 only a fifth of the tokens are recomputed, but the partial
  methods are only 2.4–3.5x cheaper than full: Stage I materialises dense
  float32 attention weights over the whole context and Stage II runs a
  dense attention per layer (above).
* Break-even with the one-time chunk prefill on GPU time: `R* = chunks /
  (full − mode)` is 1.54 / 1.58 / 1.96 queries for CacheBlend, 1.61 / 1.66
  / 2.19 for ProphetKV and 1.17 / 1.21 / 1.45 for naive at 3B / 1.5B /
  0.5B; the chunk prefill is 1.11x / 1.13x / 1.29x a single full prefill
  at 3B / 1.5B / 0.5B.
* The `sec_mode` numbers of the n = 150 runs are not GPU times.  Example 0
  of the 3B run timed three ways with `bench/timing_sync_check.py`
  (`bench/results/timing_3b_sync_check.json`, C = 6,005, Q = 45, 5 repeats,
  2 warm-ups):

| mode | call only (`sec_mode` clock) ms | call + synchronize ms | CUDA event ms |
|---|---:|---:|---:|
| full prefill | 184.1 | 654.5 | 654.5 |
| naive reuse | 20.0 | 37.6 | 37.6 |
| CacheBlend | 96.4 | 186.9 | 186.9 |
| ProphetKV | 117.1 | 206.3 | 206.2 |
| chunk prefill | 677.8 | 703.4 | 703.3 |

  and the same example (C = 6,005, Q = 45, 5 repeats, 2 warm-ups) timed
  again at the two smaller sizes (`bench/results/timing_0.5b_sync_check.json`,
  `bench/results/timing_1.5b_sync_check.json`):

| mode | 0.5B call only | 0.5B event | 1.5B call only | 1.5B event | 3B call only | 3B event |
|---|---:|---:|---:|---:|---:|---:|
| full prefill | 7.4 | 114.1 | 24.9 | 323.7 | 184.1 | 654.5 |
| naive reuse | 8.6 | 11.3 | 10.2 | 21.9 | 20.0 | 37.6 |
| CacheBlend | 9.9 | 36.7 | 34.8 | 87.0 | 96.4 | 186.9 |
| ProphetKV | 17.8 | 43.9 | 50.9 | 108.5 | 117.1 | 206.2 |
| chunk prefill | 132.3 | 142.2 | 337.2 | 357.8 | 677.8 | 703.3 |

  `run_eval.py` reads `time.perf_counter()` around the mode call with no
  `torch.cuda.synchronize()`; CUDA launches are asynchronous, so the clock
  stops when Python returns while the GPU is still running the forward.
  The call-only clock is 24–94 % short of the GPU time for the four modes
  at every size (24.4–93.5 % at 0.5B, 53.1–92.3 % at 1.5B, 43.2–71.9 % at
  3B); the full prefill is the most under-counted at every size (93.5 /
  92.3 / 71.9 %; 7.4 vs 114.1 ms at 0.5B, 24.9 vs 323.7 ms at 1.5B).  It
  is close to the GPU time only for the chunk prefill (7.0 / 5.8 / 3.6 %
  short at 0.5B / 1.5B / 3B), whose CPU launch cadence is about the GPU
  time.  `call + synchronize` matches the event mean within 0.064 ms at
  every size (largest gap 0.036, 0.044 and 0.064 ms at 0.5B, 1.5B, 3B),
  so the event clock is the GPU time.  The event column agrees with the
  per-example means for example 0 of the timing runs above within 8 % for
  every mode except the 0.5B naive call (11.3 vs 13.8 ms).  This is why
  the call-clock ratios in the latency-accounting table (ProphetKV 2.03x /
  1.38x / 0.55x of full at 0.5B / 1.5B / 3B) differ from the event ratios
  above (0.41x / 0.32x / 0.31x): the call-only clock measures how long the
  Python path takes to return, not the GPU work.
* The 0.5B repeat-20 numbers agree with the single-sample cuDNN table
  above (full 110.81, naive 12.68, CacheBlend 39.21, ProphetKV 47.70 ms)
  within 1–6 % (mean −1 %, −5 %, −5 %, −6 %); the 3B numbers are stable
  across the three examples (per-example means: full 663.1 / 641.8 / 662.2
  ms, CacheBlend 188.1 / 182.1 / 188.4, ProphetKV 207.9 / 202.5 / 208.8).
* Peak allocated memory: full has the highest peak at every size (it
  materialises K/V for every context token at every layer), naive the
  lowest (the cached KV is built by the chunk prefill), and the two
  partial modes sit in between: at 3B full 6,921 MB, CacheBlend 6,774,
  ProphetKV 6,583, naive 6,461.  The peaks include the model weights
  (about 6.2 GB at 3B bf16).
* Scope: n = 3 examples at batch 1 in this HuggingFace reference engine on
  one GPU; relative numbers, not vLLM/LMCache serving latency.

**Masked-attention kernel: cuDNN (`auto`) vs the default SDPA kernel on the
current engine** (`bench/timing.py --model Qwen/Qwen2.5-{0.5B,1.5B,3B}-Instruct
--dataset ../ref/cacheblend-ref/inputs/musique_s.json --masked-attention
default --warmups 2 --repeats 20`, Musique examples 0–2, same shapes as the
table above;
`bench/results/timing_{0.5b,1.5b,3b}_n3_default_attn.json` against
`timing_{0.5b_n3_cudnn_r20,1.5b_n3_cudnn,3b_n3_cudnn}.json`; the JSONs
record `masked_attention` `default` and `auto`):

| model | mode | default SDPA kernel ms | cuDNN kernel ms | difference ms (%) |
|---|---|---:|---:|---:|
| Qwen2.5-0.5B | full prefill | 110.14 | 109.56 | +0.58 (+0.5 %) |
| Qwen2.5-0.5B | naive reuse | 12.01 | 12.06 | −0.05 (−0.4 %) |
| Qwen2.5-0.5B | CacheBlend | 49.10 | 37.39 | +11.71 (+31.3 %) |
| Qwen2.5-0.5B | ProphetKV | 56.64 | 45.07 | +11.57 (+25.7 %) |
| Qwen2.5-1.5B | full prefill | 328.20 | 326.87 | +1.33 (+0.4 %) |
| Qwen2.5-1.5B | naive reuse | 22.17 | 22.15 | +0.02 (+0.1 %) |
| Qwen2.5-1.5B | CacheBlend | 120.81 | 94.22 | +26.59 (+28.2 %) |
| Qwen2.5-1.5B | ProphetKV | 133.30 | 105.14 | +28.16 (+26.8 %) |
| Qwen2.5-3B | full prefill | 659.71 | 655.73 | +3.98 (+0.6 %) |
| Qwen2.5-3B | naive reuse | 37.99 | 37.75 | +0.24 (+0.6 %) |
| Qwen2.5-3B | CacheBlend | 239.27 | 186.19 | +53.08 (+28.5 %) |
| Qwen2.5-3B | ProphetKV | 260.45 | 206.40 | +54.05 (+26.2 %) |

Reading: full prefill and naive reuse do not call the masked Stage II
attention and are unchanged (within 0.7 % at every size), so the run is a
controlled comparison.  The cuDNN masked-attention kernel removes 11.6 /
28.2 / 54.1 ms from a ProphetKV call (+25.7 / +26.8 / +26.2 % on the
default kernel) and 11.7 / 26.6 / 53.1 ms from CacheBlend (+31.3 / +28.2 /
+28.5 %) at 0.5B / 1.5B / 3B.  Peak allocated memory is unchanged for
CacheBlend and the controls; ProphetKV peaks 10 MB higher on the default
kernel at 0.5B (1,219.2 vs 1,209.2 MB) and differs by at most 6.1 MB at
1.5B and 3B.  The chunk prefill does not use masked attention either:
142.41 / 370.15 / 731.38 ms on the default kernel vs 141.45 / 368.72 /
724.74 ms, within 1 %.  On the default kernel the event ratios to full
are 0.45x / 0.37x / 0.36x for CacheBlend and 0.51x / 0.41x / 0.39x for
ProphetKV (0.34x / 0.29x / 0.28x and 0.41x / 0.32x / 0.31x with cuDNN),
and ProphetKV is 1.15x / 1.10x / 1.09x the CacheBlend time (1.21x / 1.12x
/ 1.11x with cuDNN).  The kernel choice does not change the conclusion
that matters — both partial-reuse methods are faster than full on GPU
time at every size — but the cuDNN path saves about a quarter of the
partial-reuse call, which is why it is the default.

**GPU time vs p at 3B: the partial-reuse cost grows about linearly with the
number of selected tokens (Qwen2.5-3B-Instruct, Musique example 0, current
engine)**
(`bench/timing.py --model Qwen/Qwen2.5-3B-Instruct --dataset
../ref/cacheblend-ref/inputs/musique_s.json --n 1 --start 0 --modes
full,cacheblend,prophetkv --warmups 2 --repeats 20 --p {0.1,0.2,0.3,0.5}`;
`bench/results/timing_3b_n1_p{0.1,0.2,0.3,0.5}.json`; C = 6,005, Q = 45,
20 timed calls per mode and p after 2 warm-ups).  The selected token count
at each p is example 0 of the stored 3B sweep (`musique_3b_n150_sweep_p*.json`:
`selected` 600 / 1,201 / 1,801 / 3,002 for both rules):

| p | selected | full prefill ms | CacheBlend ms | ProphetKV ms | CacheBlend / full | ProphetKV / full | ProphetKV − CacheBlend ms | R* CacheBlend | R* ProphetKV |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 0.1 | 600 | 659.64 | 117.98 | 137.44 | 0.179 | 0.208 | +19.45 | 1.31 | 1.36 |
| 0.2 | 1,201 | 666.69 | 189.25 | 209.92 | 0.284 | 0.315 | +20.66 | 1.52 | 1.59 |
| 0.3 | 1,801 | 673.44 | 253.50 | 277.31 | 0.376 | 0.412 | +23.81 | 1.74 | 1.85 |
| 0.5 | 3,002 | 677.05 | 408.01 | 435.73 | 0.603 | 0.644 | +27.72 | 2.75 | 3.07 |

R* is the break-even query count against one chunk prefill (`chunks ms /
(full − mode)`; chunk prefill 709.57 / 725.97 / 732.25 / 739.82 ms at
p = 0.1 / 0.2 / 0.3 / 0.5).

Reading:

* On GPU time the partial-reuse call grows about linearly with the
  number of selected tokens across this range: least-squares slope
  120.5 ms per 1,000 selected tokens for CacheBlend and 124.1 ms per
  1,000 for ProphetKV (R² 0.9986 and 0.9988), a good fit on four points
  rather than a proof of linearity: at p = 0.3 both rules sit below the
  fitted line (CacheBlend −6.8 ms, ProphetKV −6.4 ms) and the marginal
  slopes across the three intervals are 118.6 / 107.1 / 128.7 ms per
  1,000 tokens for CacheBlend and 120.6 / 112.3 / 131.9 for ProphetKV.
  The fitted intercepts, 43.3 ms (CacheBlend) and 60.3 ms (ProphetKV),
  are extrapolations from the 600–3,002-token range — effective
  intercepts, not a measured fixed cost; ProphetKV's (60.3 ms) is larger
  than the 36.8 ms Stage I alone from the stage profile above.
* At p = 0.1 the call is 0.18x / 0.21x of full prefill (5.6x / 4.8x
  faster); even at p = 0.5 (half the context recomputed) the two rules
  are 0.60x / 0.64x of full (1.7x / 1.6x faster).  ProphetKV is 1.16x /
  1.11x / 1.09x / 1.07x the CacheBlend time at p = 0.1 / 0.2 / 0.3 / 0.5:
  the gap widens with p (+19.5 to +27.7 ms) because the ProphetKV slope
  is steeper by about 3.6 ms per 1,000 selected tokens.
* The break-even query count against the one-time chunk prefill grows
  with p: 1.31 / 1.52 / 1.74 / 2.75 queries for CacheBlend and 1.36 /
  1.59 / 1.85 / 3.07 for ProphetKV at p = 0.1 / 0.2 / 0.3 / 0.5.
* The p = 0.2 run agrees with the example-0 row of the n = 3 timing run
  (full 663.14, CacheBlend 188.11, ProphetKV 207.93, chunks 716.32 ms)
  within 1.4 %.  There is a drift across the four sequential runs: full
  prefill (which does not depend on p) rises from 659.64 to 677.05 ms
  (+2.6 %) and the chunk prefill from 709.57 to 739.82 ms (+4.3 %), so the
  ratios to the same run's full prefill are the more stable reading.
* Scope: one example, 20 repeats, one GPU; relative numbers inside this
  engine (same caveat as the timing table above).

**GPU-time p sweep at 0.5B and 1.5B: the partial-reuse slope scales with model
size (Musique example 0, current engine)**
(`bench/timing.py --model Qwen/Qwen2.5-{0.5B,1.5B}-Instruct --dataset
../ref/cacheblend-ref/inputs/musique_s.json --n 1 --start 0 --modes
full,cacheblend,prophetkv --warmups 2 --repeats 20 --p {0.1,0.2,0.3,0.5}`;
`bench/results/timing_{0.5b,1.5b}_n1_p{0.1,0.2,0.3,0.5}.json`;
C = 6,005, Q = 45, 20 timed calls per mode and p after 2 warm-ups).  The
selected token count at each p is example 0 of the stored sweep for that size
(`musique_{0.5b,1.5b}_n150_sweep_p*.json`: `selected` 600 / 1,201 / 1,801 /
3,002 for both rules, the same counts as 3B — the selected count is
`floor(p × C)`):

| model | p | selected | full prefill ms | CacheBlend ms | ProphetKV ms | CacheBlend / full | ProphetKV / full | ProphetKV − CacheBlend ms | R* CacheBlend | R* ProphetKV |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Qwen2.5-0.5B | 0.1 | 600 | 113.29 | 29.24 | 35.91 | 0.258 | 0.317 | +6.67 | 1.68 | 1.82 |
| Qwen2.5-0.5B | 0.2 | 1,201 | 114.24 | 37.18 | 45.76 | 0.325 | 0.401 | +8.59 | 1.83 | 2.06 |
| Qwen2.5-0.5B | 0.3 | 1,801 | 114.67 | 51.51 | 59.77 | 0.449 | 0.521 | +8.26 | 2.25 | 2.59 |
| Qwen2.5-0.5B | 0.5 | 3,002 | 115.14 | 77.53 | 88.30 | 0.673 | 0.767 | +10.78 | 3.79 | 5.31 |
| Qwen2.5-1.5B | 0.1 | 600 | 327.32 | 67.37 | 77.71 | 0.206 | 0.237 | +10.34 | 1.40 | 1.46 |
| Qwen2.5-1.5B | 0.2 | 1,201 | 328.27 | 93.97 | 105.55 | 0.286 | 0.322 | +11.58 | 1.56 | 1.65 |
| Qwen2.5-1.5B | 0.3 | 1,801 | 330.45 | 131.95 | 146.01 | 0.399 | 0.442 | +14.06 | 1.86 | 2.00 |
| Qwen2.5-1.5B | 0.5 | 3,002 | 331.69 | 207.75 | 224.50 | 0.626 | 0.677 | +16.75 | 2.98 | 3.45 |

R* is the break-even query count against one chunk prefill (`chunks ms /
(full − mode)`; chunk prefill 140.84 / 141.33 / 142.08 / 142.54 ms at 0.5B
and 363.65 / 366.40 / 368.50 / 369.82 ms at 1.5B, at p = 0.1 / 0.2 / 0.3 /
0.5).

Reading:

* On GPU time the partial-reuse call grows about linearly with the number
  of selected tokens at both smaller sizes, on four points as at 3B:
  least-squares slope 20.6 ms per 1,000 selected tokens for CacheBlend and
  22.2 ms per 1,000 for ProphetKV at 0.5B (R² 0.9920 and 0.9950), and 59.4
  and 62.1 ms per 1,000 at 1.5B (R² 0.9954 and 0.9957).  Against the 3B
  slopes above (120.5 and 124.1 ms per 1,000) the slope rises 2.9x and
  2.0x for CacheBlend and 2.8x and 2.0x for ProphetKV across parameter
  counts that rise 3x (0.5B to 1.5B) and 2x (1.5B to 3B).  At p = 0.3 both
  rules sit below the fitted line at both sizes (0.5B: CacheBlend −0.4 ms,
  ProphetKV −1.0 ms; 1.5B: CacheBlend −2.2 ms, ProphetKV −1.8 ms), and the
  marginal slopes across the three intervals are 13.2 / 23.9 / 21.7 ms
  per 1,000 tokens for CacheBlend and 16.4 / 23.3 / 23.8 for ProphetKV at
  0.5B, 44.3 / 63.3 / 63.1 and 46.3 / 67.4 / 65.4 at 1.5B.  The fitted
  intercepts, 14.8 / 27.2 / 43.3 ms for CacheBlend and 20.8 / 35.9 / 60.3 ms
  for ProphetKV at 0.5B / 1.5B / 3B, are extrapolations from the
  600–3,002-token range — effective intercepts, not a measured fixed cost;
  ProphetKV's is larger than the Stage I `query_pass` time alone from the
  stage profile above at every size (20.8 vs 12.9 ms at 0.5B, 35.9 vs
  21.4 ms at 1.5B, 60.3 vs 36.8 ms at 3B).
* At p = 0.1 the call is 0.26x / 0.32x of full prefill at 0.5B and 0.21x /
  0.24x at 1.5B (CacheBlend / ProphetKV; 3.9x / 3.2x and 4.9x / 4.2x
  faster); even at p = 0.5 (half the context recomputed) the two rules are
  0.67x / 0.77x of full at 0.5B (1.5x / 1.3x faster) and 0.63x / 0.68x at
  1.5B (1.6x / 1.5x faster).  ProphetKV is 1.23x / 1.23x / 1.16x / 1.14x
  the CacheBlend time at p = 0.1 / 0.2 / 0.3 / 0.5 at 0.5B and 1.15x /
  1.12x / 1.11x / 1.08x at 1.5B.  The gap widens overall with p (+6.7 to
  +10.8 ms at 0.5B, +10.3 to +16.7 ms at 1.5B) though not monotonically
  at 0.5B (+8.59 ms at p = 0.2, +8.26 ms at p = 0.3, 0.33 ms narrower);
  the slope differences are about 1.6 ms per 1,000 selected tokens at
  0.5B and 2.7 ms at 1.5B (3.6 ms at 3B).
* The break-even query count against the one-time chunk prefill grows with
  p at both sizes: 1.68 / 1.83 / 2.25 / 3.79 queries for CacheBlend and
  1.82 / 2.06 / 2.59 / 5.31 for ProphetKV at 0.5B, 1.40 / 1.56 / 1.86 /
  2.98 and 1.46 / 1.65 / 2.00 / 3.45 at 1.5B (p = 0.1 / 0.2 / 0.3 / 0.5).
* The p = 0.2 run agrees with the example-0 row of the n = 3 timing run
  (at 0.5B full 114.66, CacheBlend 37.21, ProphetKV 45.82, chunks
  142.09 ms within 0.53 %, and at 1.5B full 329.58, CacheBlend 94.04,
  ProphetKV 105.06, chunks 366.30 ms within 0.47 %).  There is a drift
  across the four sequential runs: full prefill (which does not depend on
  p) rises from 113.29 to 115.14 ms (+1.6 %) at 0.5B and from 327.32 to
  331.69 ms (+1.3 %) at 1.5B, and the chunk prefill from 140.84 to
  142.54 ms (+1.2 %) and from 363.65 to 369.82 ms (+1.7 %), so the ratios
  to the same run's full prefill are the more stable reading.
* Scope: one example, 20 repeats, one GPU; relative numbers inside this
  engine (same caveat as the timing table above).

**GPU-time p sweep below p = 0.1: the linear fit holds at 1.5B and 3B but
over-predicts the saving at 0.5B (Musique example 0, timed with cuDNN before
the row-adaptive switch)**
(`bench/timing.py --model Qwen/Qwen2.5-{0.5B,1.5B,3B}-Instruct --dataset
../ref/cacheblend-ref/inputs/musique_s.json --n 1 --start 0 --modes
full,cacheblend,prophetkv --warmups 2 --repeats 20 --p 0.02` and `--p 0.05`;
`bench/results/timing_{0.5b,1.5b,3b}_n1_p{0.02,0.05}.json`; C = 6,005,
Q = 45, 20 timed calls per mode and p after 2 warm-ups, run back to back per
size).  These runs predate the row-adaptive kernel switch, when
`masked_attention="auto"` took cuDNN at every shape: the 0.5B p = 0.02 and
p = 0.05 rows (R = 165 and 345 rows) are the cuDNN kernel's numbers, and on
the current engine `auto` takes the default kernel at those two shapes — on the
same-session default runs CacheBlend / ProphetKV are 0.164x / 0.216x of full
at p = 0.02 and 0.183x / 0.247x at p = 0.05, against 0.195x / 0.249x and
0.189x / 0.254x on the cuDNN runs paired with them (the table's own rows, an
earlier session, read 0.197x / 0.252x and 0.221x / 0.276x); the default-kernel
tables and R* on both kernels are in the R*-on-the-default-kernel section
below.  At 1.5B and 3B `auto` still takes cuDNN, so those rows are unchanged.
The selected count is `floor(p × C)`: 120 tokens at p = 0.02 and 300
at p = 0.05 for all three models (the same rule that gives the 600 / 1,201 /
1,801 / 3,002 counts of the p ≥ 0.1 sweep):

| model | p | selected | full prefill ms | CacheBlend ms | ProphetKV ms | CacheBlend / full | ProphetKV / full | ProphetKV − CacheBlend ms | R* CacheBlend | R* ProphetKV |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Qwen2.5-0.5B | 0.02 | 120 | 113.87 | 22.48 | 28.70 | 0.197 | 0.252 | +6.23 | 1.55 | 1.66 |
| Qwen2.5-0.5B | 0.05 | 300 | 114.89 | 25.42 | 31.70 | 0.221 | 0.276 | +6.27 | 1.59 | 1.71 |
| Qwen2.5-1.5B | 0.02 | 120 | 326.27 | 34.67 | 44.89 | 0.106 | 0.138 | +10.22 | 1.24 | 1.29 |
| Qwen2.5-1.5B | 0.05 | 300 | 328.73 | 45.11 | 54.99 | 0.137 | 0.167 | +9.89 | 1.29 | 1.34 |
| Qwen2.5-3B | 0.02 | 120 | 666.33 | 59.79 | 76.47 | 0.090 | 0.115 | +16.69 | 1.19 | 1.23 |
| Qwen2.5-3B | 0.05 | 300 | 670.00 | 78.54 | 97.73 | 0.117 | 0.146 | +19.19 | 1.23 | 1.27 |

R* is the break-even query count against one chunk prefill (`chunks ms /
(full − mode)`; chunk prefill 141.27 / 142.06 ms at 0.5B, 362.95 / 366.04 ms
at 1.5B and 724.14 / 729.00 ms at 3B at p = 0.02 / 0.05).

Reading:

* At 1.5B and 3B the two low-p points sit on the four-point line above:
  residuals (measured sample mean minus line) +0.34 / +0.08 ms (CacheBlend)
  and +1.58 / +0.49 ms (ProphetKV) at p = 0.02 / 0.05 at 1.5B, +2.06 /
  −0.88 and +1.30 / +0.23 ms at 3B.  The six-point fits stay close to the
  four-point ones: slopes 59.3 / 61.8 ms per 1,000 selected tokens (from
  59.4 / 62.1) at 1.5B and 120.2 / 123.8 (from 120.5 / 124.1) at 3B,
  intercepts 27.4 / 36.6 (from 27.2 / 35.9) and 43.7 / 60.8 (from 43.3 /
  60.3), R² 0.9975 / 0.9976 and 0.9992 / 0.9994.
* At 0.5B the four-point line misses the two new points: measured is +5.16 /
  +4.40 ms (CacheBlend) and +5.20 / +4.21 ms (ProphetKV) above it at
  p = 0.02 / 0.05.  The line predicts 17.32 / 21.02 ms (CacheBlend) and
  23.50 / 27.49 ms (ProphetKV) against measured 22.48 / 25.42 and 28.70 /
  31.70 ms, so at 0.5B it over-predicts the saving below 600 tokens.  The
  six-point fit absorbs this: slopes 19.0 / 20.6 ms per 1,000 selected
  tokens (from 20.6 / 22.2), intercepts 18.3 / 24.2 ms (from 14.8 / 20.8),
  R² 0.9876 / 0.9907, with residuals +1.93 / +1.45 ms (CacheBlend) and
  +2.02 / +1.30 ms (ProphetKV) at p = 0.02 / 0.05 and −3.96 / −3.22 ms at
  p = 0.2.
* At p = 0.02 the call is 0.197x / 0.252x of full prefill at 0.5B, 0.106x /
  0.138x at 1.5B and 0.090x / 0.115x at 3B (CacheBlend / ProphetKV; 5.1x /
  4.0x, 9.4x / 7.3x and 11.1x / 8.7x faster); at p = 0.05 the ratios are
  0.221x / 0.276x, 0.137x / 0.167x and 0.117x / 0.146x.  The break-even
  query count falls to 1.55 / 1.66 (0.5B), 1.24 / 1.29 (1.5B) and 1.19 /
  1.23 (3B) queries at p = 0.02, and 1.59 / 1.71, 1.29 / 1.34 and 1.23 /
  1.27 at p = 0.05.  ProphetKV is 1.28x / 1.25x (0.5B), 1.29x / 1.22x
  (1.5B) and 1.28x / 1.24x (3B) the CacheBlend time at p = 0.02 / 0.05
  (gaps +6.23 / +6.27, +10.22 / +9.89 and +16.69 / +19.19 ms).  The gap at
  p = 0.02 is close in size to the difference between the two rules'
  fitted intercepts (6.0 / 8.7 / 17.0 ms from the four-point fits; the
  deviations, from unrounded values, are +0.23 / +1.56 / −0.32 ms), and
  ProphetKV's ratio to CacheBlend is largest at the smallest p (1.28x /
  1.29x / 1.28x at
  p = 0.02 against 1.14x / 1.08x / 1.07x at p = 0.5).  The 1.5B gap is not
  monotonic at the bottom end (+10.22 ms at p = 0.02, +9.89 ms at
  p = 0.05, 0.33 ms narrower).
* The full prefill of the p = 0.02 run matches the earlier p = 0.1 run
  within 1.1 % (113.87 vs 113.29 ms at 0.5B, 326.27 vs 327.32 at 1.5B,
  666.33 vs 659.64 at 3B) and the chunk prefill within 2.1 % (141.27 vs
  140.84, 362.95 vs 363.65, 724.14 vs 709.57 ms); the p = 0.05 run's full
  prefill is within 1.6 % and its chunk prefill within 2.8 % of the same
  p = 0.1 run (the largest gaps are at 3B).  Within this session the full
  prefill rises +0.9 % / +0.8 % / +0.6 % from p = 0.02 to p = 0.05
  (113.87 → 114.89, 326.27 → 328.73, 666.33 → 670.00 ms), so the ratios to
  the same run's full prefill are the more stable reading.
* Scope: one example, 20 repeats, one GPU; relative numbers inside this
  engine (same caveat as the timing table above).

**Analytic cost accounting vs measured GPU time at 3B: the rows and pairs
counts follow the slope of the reuse call with p to about 12 %, miss its
fixed part, and the rows count puts ProphetKV below CacheBlend at every p of
the sweep where the GPU time puts it above** (`bench/cost_vs_timing.py --model
Qwen/Qwen2.5-3B-Instruct --out bench/results/cost_vs_timing_3b.json`;
reads the six stored 3B p-sweep runs
`timing_3b_n1_p{0.02,0.05,0.1,0.2,0.3,0.5}.json` and the 3B raw example-0
picks of `mask_position_musique_n30_p4.json`; result
`bench/results/cost_vs_timing_3b.json`).  Analytic counts from
`bench/cost_model.py` (L = 36, C = 6,005, Q = 45, check_layer = 1; selected
`floor(p × C)` = 120 / 300 / 600 / 1,201 / 1,801 / 3,002, the counts of the
sweep); pairs are under the uniform-spread assumption unless marked pos
(the probe's mean selected index of example 0, `n × (mean_pos + 1)` pairs
per selected row per layer); time fractions are the measured mean ms of the
mode over full prefill of the same run.  Fractions of full prefill:

| p | selected | rows CB | rows PKV | pairs CB | pairs PKV | pairs pos CB | pairs pos PKV | time CB | time PKV |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 0.02 | 120 | 0.0543 | 0.0347 | 0.0613 | 0.0493 | 0.0623 | 0.0515 | 0.0897 | 0.1148 |
| 0.05 | 300 | 0.0832 | 0.0645 | 0.0900 | 0.0789 | 0.0951 | 0.0937 | 0.1172 | 0.1459 |
| 0.1 | 600 | 0.1314 | 0.1140 | 0.1379 | 0.1281 | 0.1494 | 0.1596 | 0.1789 | 0.2084 |
| 0.2 | 1,201 | 0.2280 | 0.2134 | 0.2337 | 0.2267 | 0.2664 | 0.2875 | 0.2839 | 0.3149 |
| 0.3 | 1,801 | 0.3244 | 0.3126 | 0.3295 | 0.3251 | – | – | 0.3764 | 0.4118 |
| 0.5 | 3,002 | 0.5174 | 0.5111 | 0.5210 | 0.5221 | – | – | 0.6026 | 0.6436 |

Reading:

* Slope.  Over the six points the measured time is linear in the selected
  count: least-squares slope 120.244 ms per 1,000 tokens for CacheBlend
  and 123.789 for ProphetKV (intercept 43.747 / 60.851 ms, R² 0.99922 /
  0.99935); the four points at p ≥ 0.1 give 120.479 / 124.050 ms (43.274 /
  60.293 ms, R² 0.99864 / 0.99881), the fit quoted above, so the two
  below-0.1 points sit on the same line.  The analytic increment per
  1,000 selected tokens is 35,000 rows for CacheBlend (16.07 % of the
  217,800 full rows) and 36,000 for ProphetKV (16.53 %), and 105,105,000 /
  108,108,000 pairs (15.95 % / 16.41 % of full pairs).  Priced at the mean
  full prefill of the six runs (668.86 ms) the rows give 107.48 / 110.56
  ms per 1,000 tokens and the pairs 106.68 / 109.73 ms: the measured
  slope is 11.9 % / 12.0 % above the rows price and 12.7 % / 12.8 % above
  the pairs price.
* Level.  At every p the measured time fraction is above both analytic
  fractions, and the measured line has a fixed part the model lacks.  At
  p = 0.02 the call is 0.0897 / 0.1148 of full (59.79 / 76.47 ms of
  666.33 ms) against rows 0.0543 / 0.0347 (36.18 / 23.13 ms) and pairs
  0.0613 / 0.0493 (40.86 / 32.87 ms); at p = 0.5, 0.6026 / 0.6436
  (408.01 / 435.73 ms of 677.05 ms) against rows 0.5174 / 0.5111.  The
  six-point fit's intercepts (43.747 / 60.851 ms) are extrapolations to
  n = 0, not measured fixed costs; the analytic intercepts priced the same
  way are 23.42 / 9.95 ms (rows) and 28.22 / 19.82 ms (pairs).  So the
  measured fixed part exceeds the pairs price by 15.5 ms (CacheBlend) and
  41.0 ms (ProphetKV); the ProphetKV excess over the rows price (50.9 ms)
  exceeds CacheBlend's (20.3 ms) by 30.6 ms, about the stage profile's
  measured Stage I `query_pass` time at 3B (36.8 ms mean in its p = 0.2
  run, which puts the whole ProphetKV call at 204.7 ms against 209.92 ms
  here) less the 5.0 ms the rows model already charges Stage I's 1,620
  rows (0.74 % of full rows; its 9.77M pairs are 1.48 % of full pairs).
  Stage I reads every layer's whole KV cache with only 45 query rows —
  memory traffic the arithmetic counters do not see.
* Ranking.  The rows count puts ProphetKV below CacheBlend whenever
  n < 4,385 (p < 0.7302); at p = 0.1 that is 24,840 against 28,625 rows
  (−13.2 %).  The uniform pairs put it below for n ≤ 2,753 (p < 0.4586;
  0.1281 against 0.1379 at p = 0.1) and marginally above at p = 0.5
  (0.5221 against 0.5210).  Measured, ProphetKV is slower than CacheBlend
  at every p: +16.68 ms at p = 0.02 (1.28x), +19.46 ms at p = 0.1 (1.16x)
  and +27.72 ms at p = 0.5 (1.07x).
* Positions.  The probe's example-0 selections sit late: mean selected
  index 3,339.4 / 3,908.5 / 3,962.9 / 3,928.3 of 6,005 for ProphetKV at
  p = 0.02 / 0.05 / 0.1 / 0.2 against 3,156.9 / 3,321.5 / 3,362.3 /
  3,514.3 for CacheBlend (uniform mean 3,002), i.e. 1.112x / 1.302x /
  1.320x / 1.308x as many pairs per selected row as the uniform
  assumption for ProphetKV and 1.052x / 1.106x / 1.120x / 1.171x for
  CacheBlend.  The pair fraction becomes 0.0515 / 0.0937 / 0.1596 /
  0.2875 for ProphetKV (+4.5 % / +18.8 % / +24.6 % / +26.8 %) and 0.0623
  / 0.0951 / 0.1494 / 0.2664 for CacheBlend (+1.6 % / +5.7 % / +8.3 % /
  +14.0 %); with these positions the pair count puts ProphetKV above
  CacheBlend at p = 0.1 and 0.2 (0.1596 against 0.1494; 0.2875 against
  0.2664) but not at p = 0.02 and 0.05 (0.0515 against 0.0623; 0.0937
  against 0.0951), and it stays below the measured time fraction at all
  four p.  The row count does not depend on positions.
* Scope: one example (Musique example 0), one GPU, the six stored 3B
  p-sweep runs (full prefill 659.64–677.05 ms) and the probe's example-0
  positions (`mask_position_musique_n30_p4.json`, 3B raw); no new GPU run.
  The probe and the six timing files are separate stored runs: p = 0.02
  and 0.05 come from one session, p = 0.1–0.5 from another, the positions
  from a third run.  Pairs from the probe use the stored 1-decimal
  `mean_pos`; the analytic ms figures price rows / pairs at the mean full
  prefill (668.86 ms) or the run's own full; all of it is arithmetic, not
  a latency model.

**Analytic cost accounting vs measured GPU time at 0.5B and 1.5B: the same
picture as at 3B — the counts follow the slope to 5–18 %, miss the fixed
part, and the rows count puts ProphetKV below CacheBlend at every p of the
sweeps** (`bench/cost_vs_timing.py --model Qwen/Qwen2.5-0.5B-Instruct --out
bench/results/cost_vs_timing_0.5b.json` and the same with
`Qwen/Qwen2.5-1.5B-Instruct` and `--out bench/results/cost_vs_timing_1.5b.json`;
reads the six stored p-sweep runs `timing_{0.5b,1.5b}_n1_p{0.02,0.05,0.1,0.2,0.3,0.5}.json`
and the 0.5B / 1.5B raw example-0 picks of `mask_position_musique_n30_p4.json`).
Analytic counts from `bench/cost_model.py` (L = 24 / 28, C = 6,005, Q = 45,
check_layer = 1; selected 120 / 300 / 600 / 1,201 / 1,801 / 3,002 as at 3B);
pairs are uniform-spread unless marked pos (the probe's mean selected index,
`n × (mean_pos + 1)` pairs per selected row per layer); time fractions are
the measured mean ms of the mode over full prefill of the same run.
Fractions of full prefill:

| model | p | selected | rows CB | rows PKV | pairs CB | pairs PKV | pairs pos CB | pairs pos PKV | time CB | time PKV |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Qwen2.5-0.5B | 0.02 | 120 | 0.0678 | 0.0347 | 0.0747 | 0.0493 | 0.0735 | 0.0590 | 0.1974 | 0.2520 |
| Qwen2.5-0.5B | 0.05 | 300 | 0.0963 | 0.0645 | 0.1030 | 0.0789 | 0.1022 | 0.1058 | 0.2213 | 0.2759 |
| Qwen2.5-0.5B | 0.1 | 600 | 0.1438 | 0.1140 | 0.1502 | 0.1281 | 0.1504 | 0.1750 | 0.2581 | 0.3170 |
| Qwen2.5-0.5B | 0.2 | 1,201 | 0.2390 | 0.2134 | 0.2447 | 0.2267 | 0.2544 | 0.3046 | 0.3255 | 0.4006 |
| Qwen2.5-0.5B | 0.3 | 1,801 | 0.3341 | 0.3126 | 0.3390 | 0.3251 | – | – | 0.4492 | 0.5212 |
| Qwen2.5-0.5B | 0.5 | 3,002 | 0.5243 | 0.5111 | 0.5279 | 0.5221 | – | – | 0.6734 | 0.7669 |
| Qwen2.5-1.5B | 0.02 | 120 | 0.0620 | 0.0347 | 0.0690 | 0.0493 | 0.0692 | 0.0534 | 0.1063 | 0.1376 |
| Qwen2.5-1.5B | 0.05 | 300 | 0.0907 | 0.0645 | 0.0975 | 0.0789 | 0.0986 | 0.0954 | 0.1372 | 0.1673 |
| Qwen2.5-1.5B | 0.1 | 600 | 0.1385 | 0.1140 | 0.1449 | 0.1281 | 0.1519 | 0.1667 | 0.2058 | 0.2374 |
| Qwen2.5-1.5B | 0.2 | 1,201 | 0.2343 | 0.2134 | 0.2400 | 0.2267 | 0.2661 | 0.2971 | 0.2863 | 0.3215 |
| Qwen2.5-1.5B | 0.3 | 1,801 | 0.3299 | 0.3126 | 0.3349 | 0.3251 | – | – | 0.3993 | 0.4419 |
| Qwen2.5-1.5B | 0.5 | 3,002 | 0.5214 | 0.5111 | 0.5249 | 0.5221 | – | – | 0.6263 | 0.6768 |

Reading:

* Slope.  Over the six points the measured slope is 19.049 ms per 1,000
  selected tokens for CacheBlend and 20.628 for ProphetKV at 0.5B
  (intercept 18.260 / 24.208 ms, R² 0.98755 / 0.99066) and 59.319 / 61.785
  at 1.5B (27.360 / 36.612 ms, R² 0.99755 / 0.99762); the four points at
  p ≥ 0.1 give 20.606 / 22.165 ms at 0.5B (14.845 / 20.841 ms, R² 0.99198
  / 0.99496) and 59.392 / 62.137 ms at 1.5B (27.204 / 35.854 ms, R²
  0.99541 / 0.99569), the fits quoted in the p-sweep sections above (at
  0.5B the two cuDNN low-p points sit above the four-point line, so the
  six-point slope is the smaller).  The analytic increment per 1,000
  selected tokens is 23,000 rows for CacheBlend (15.84 % of the 145,200
  full rows) and 24,000 for ProphetKV (16.53 %), and 69,069,000 /
  72,072,000 pairs (15.72 % / 16.41 %) at 0.5B; 27,000 / 28,000 rows
  (15.94 % / 16.53 % of 169,400) and 81,081,000 / 84,084,000 pairs
  (15.82 % / 16.41 %) at 1.5B.  Priced at the mean full prefill (114.35 /
  328.79 ms) the rows give 18.11 / 18.90 ms at 0.5B and 52.40 / 54.35 ms
  at 1.5B: the four-point measured slope is 13.8 % / 17.3 % above them at
  0.5B and 13.3 % / 14.3 % at 1.5B (six-point: 5.2 % / 9.1 % and 13.2 % /
  13.7 %).  Against the pairs price the four-point slope is 14.6 % /
  18.1 % (0.5B) and 14.2 % / 15.2 % (1.5B) above it (six-point: 6.0 % /
  10.0 % and 14.0 % / 14.5 %).
* Level.  At every p the measured time fraction is above both analytic
  fractions.  At 0.5B p = 0.02 the call is 0.1974 / 0.2520 of full (22.48
  / 28.70 ms of 113.87 ms) against rows 0.0678 / 0.0347 (7.72 / 3.95 ms)
  and pairs 0.0747 / 0.0493 (8.51 / 5.62 ms); at p = 0.5, 0.6734 / 0.7669
  (77.53 / 88.30 ms of 115.14 ms) against rows 0.5243 / 0.5111.  At 1.5B
  p = 0.02: 0.1063 / 0.1376 (34.67 / 44.89 ms of 326.27 ms) against rows
  0.0620 / 0.0347 (20.23 / 11.33 ms) and pairs 0.0690 / 0.0493 (22.51 /
  16.09 ms); at p = 0.5, 0.6263 / 0.6768
  (207.75 / 224.50 ms of 331.69 ms) against rows 0.5214 / 0.5111.  The
  six-point intercepts (18.260 / 24.208 ms at 0.5B, 27.360 / 36.612 ms at
  1.5B; extrapolations to n = 0, not measured fixed costs) exceed the
  analytic n = 0 intercepts: rows 5.58 / 1.70 and 14.10 / 4.89 ms, pairs
  6.39 / 3.39 and 16.44 / 9.74 ms.  The ProphetKV excess over the rows
  price (22.5 / 31.7 ms) exceeds CacheBlend's (12.7 / 13.3 ms) by 9.8 ms
  at 0.5B and 18.5 ms at 1.5B, about the stage profile's measured Stage I
  `query_pass` time (12.86 / 21.41 ms) less the rows price of the L × Q
  Stage I rows (0.85 / 2.45 ms): 12.0 / 19.0 ms (at 3B: 30.6 against 31.8
  ms).
* Ranking.  The rows count puts ProphetKV below CacheBlend for n < 4,925
  at 0.5B and n < 4,745 at 1.5B, the uniform pairs for n ≤ 3,837 and
  n ≤ 3,475 — below at every p of both sweeps (the sweep's largest n is
  3,002; at 3B the uniform pairs put it below for n ≤ 2,753).
  Measured, ProphetKV is slower than CacheBlend at every p: at 0.5B from
  +6.22 ms at p = 0.02 (1.28x) to +10.77 ms at p = 0.5 (1.14x), at 1.5B
  from +9.88 ms at p = 0.05 (1.22x) to +16.75 ms at p = 0.5 (1.08x) (the
  largest 1.5B ratio is 1.29x at p = 0.02, +10.22 ms).
* Positions.  The probe's example-0 selections lean late for ProphetKV at
  0.5B: mean selected index 4,477.6 / 4,645.7 / 4,434.3 / 4,189.7 of 6,005
  at p = 0.02 / 0.05 / 0.1 / 0.2 (1.491x / 1.547x / 1.477x / 1.396x the
  uniform pairs per row) against CacheBlend 2,799.5 / 2,946.8 / 3,009.6 /
  3,155.8 (0.933x / 0.982x / 1.003x / 1.051x — slightly early at p = 0.02
  / 0.05); at 1.5B 3,617.2 / 4,012.4 / 4,181.7 / 4,075.1 (1.205x / 1.336x
  / 1.393x / 1.357x) against 3,039.9 / 3,073.6 / 3,223.5 / 3,414.1 (1.013x
  / 1.024x / 1.074x / 1.137x) (uniform mean 3,002).  The pair fraction
  becomes 0.0590 / 0.1058 / 0.1750 / 0.3046 for ProphetKV (+19.6 % /
  +34.2 % / +36.7 % / +34.4 %) and 0.0735 / 0.1022 / 0.1504 / 0.2544 for
  CacheBlend (−1.7 % / −0.8 % / +0.2 % / +4.0 %) at 0.5B, and 0.0534 /
  0.0954 / 0.1667 / 0.2971 (+8.2 % / +21.0 % / +30.2 % / +31.1 %) and
  0.0692 / 0.0986 / 0.1519 / 0.2661 (+0.3 % / +1.2 % / +4.8 % / +10.9 %)
  at 1.5B.  With these positions the pair count puts ProphetKV above
  CacheBlend at 0.5B p = 0.05 / 0.1 / 0.2 (0.1058 against 0.1022; 0.1750
  against 0.1504; 0.3046 against 0.2544) but not at p = 0.02, and at 1.5B
  p = 0.1 / 0.2 (0.1667 against 0.1519; 0.2971 against 0.2661) but not at
  p = 0.02 / 0.05; it stays below the measured time fraction at all four
  p at both sizes.
* Scope: 0.5B and 1.5B Musique example 0 (C = 6,005, Q = 45), one GPU,
  the six stored p-sweep runs per size (full prefill 113.29–115.14 ms at
  0.5B and 326.27–331.69 ms at 1.5B) and the probe's example-0 positions
  (`mask_position_musique_n30_p4.json`); the probe and the timing files
  are separate stored runs.  The sweep rows are the cuDNN-path numbers: at
  0.5B p = 0.02 / 0.05 the runs predate the row-adaptive switch (`auto`
  was cuDNN then; on the current engine `auto` takes the default kernel
  at those two shapes, R = 165 / 345 ≤ 400), while p ≥ 0.1 (R = 645–3,047
  rows) and every 1.5B shape take cuDNN on the current engine too.
  Pairs from the probe use the stored 1-decimal `mean_pos`; the analytic
  ms figures price rows / pairs at the mean full prefill (114.35 / 328.79
  ms) or the run's own full; all of it is arithmetic, not a latency model.
* Basis.  The fits (slopes, intercepts, R²), the gaps and the table time
  fractions quoted in this section and the 3B section above use the
  stored 2-dp summary `mean_ms` of each run, as `bench/cost_vs_timing.py`
  reads it; in the p-sweep sections the fit prose, the residuals
  ("measured sample mean minus line") and the gap column use the
  unrounded per-sample means (the mean of the per-call `samples_ms`, not
  the rounded summary).  Across the three sizes the two bases differ in
  the four- and six-point fits by at most 0.0036 ms per 1,000 in slope
  (3B ProphetKV four-point: 124.050 here against 124.054), 0.0076 ms in
  intercept (60.293 against 60.285) and 0.000009 in R² (0.5B CacheBlend
  four-point), and in the 18 gaps by at most 0.008 ms (3B p = 0.2:
  +20.67 against +20.66).  At 0.5B the four-point line gives 21.02 ms
  at p = 0.05 on the sample-mean fit (residual +4.40) and 21.03 ms on
  the summary fit (+4.39); at p = 0.02 it is 17.32 on both, residuals
  +5.16 / +5.20 either way.

**Forcing the masked-attention kernel at 0.5B: the default kernel adds
13.5 ms per 1,000 selected tokens over cuDNN, but cuDNN alone is still
13–17 % above the rows price (loaded session)** (`bench/kernel_slope.py`;
`bench/results/kernel_slope_0.5b.json`; timing files
`bench/results/timing_0.5b_n1_p{0.1,0.2,0.3,0.5}_kernelsweep_{cudnn,default}.json`;
`bench/timing.py --model Qwen/Qwen2.5-0.5B-Instruct --dataset
../ref/cacheblend-ref/inputs/musique_s.json --n 1 --start 0 --modes
full,cacheblend,prophetkv --warmups 2 --repeats 20 --p {0.1,0.2,0.3,0.5}
--masked-attention {cudnn,default}`; Musique example 0, C = 6,005, Q = 45,
24 layers, check_layer 1; eight runs 00:53:55–00:56:15 on 30 Dec 2026
(stored timestamps), 1-minute load average 10.43–14.95 (stored `loadavg`),
torch 2.12.1+cu130, RTX 5080 Laptop GPU). The same-session p sweep with
the masked-attention kernel forced:
p = 0.1 / 0.2 / 0.3 / 0.5 (selected 600 / 1,201 / 1,801 / 3,002; R = 645–
3,047 rows), each run 20 timed calls after 2 warm-ups. Full prefill was
155.57–158.00 ms in every run (mean 156.90 ms cuDNN, 157.34 ms default):
the loaded profile (normal 114.35 ms, 1.37×), so the absolute slopes are
not comparable with the normal-speed sweeps above; the kernel contrast is
within-session and the rows price is the session's own. Four-point
least-squares fits of the stored summary `mean_ms` against selected
tokens in thousands:

| kernel | rule | slope ms/1k | intercept ms | R² | rows price ms/1k | slope / rows |
|---|---|---:|---:|---:|---:|---:|
| cuDNN | CacheBlend | 29.093 | 18.713 | 0.99242 | 24.85 | 1.1706 |
| cuDNN | ProphetKV | 29.378 | 27.730 | 0.99204 | 25.93 | 1.1328 |
| default | CacheBlend | 42.611 | 14.207 | 0.99808 | 24.92 | 1.7097 |
| default | ProphetKV | 43.004 | 24.783 | 0.99867 | 26.01 | 1.6536 |

The rows price is the analytic rows of 1,000 selected tokens ((L − cl) ×
1000 or L × 1000 over 145,200 full rows) priced at the kernel's mean full
prefill.

* Difference.  Default minus cuDNN: +13.518 ms/1k (CacheBlend) and
  +13.626 ms/1k (ProphetKV); paired at each p: +2.66 / +4.33, +12.71 /
  +13.38, +20.26 / +23.45, +35.62 / +37.04 ms at p = 0.1 / 0.2 / 0.3 /
  0.5 (CacheBlend / ProphetKV).  The paired difference line is
  13.518 ms/1k with intercept −4.506 ms (R² 0.99613) for CacheBlend and
  13.626 with −2.946 ms (0.99137) for ProphetKV.
* Probe prediction.  `bench/results/masked_attn_scaling.json` (0.5B,
  C = 6,005; rows 600 / 1,246 / 3,047): per-layer mean ms cuDNN 0.56 /
  0.55 / 1.13 against default 0.63 / 1.03 / 2.35; the per-layer line
  slope is 0.2521 against 0.7094 ms per 1,000 rows, × 24 layers = 6.05
  against 17.02 ms/1k, a predicted difference of +10.97 ms/1k.  The
  measured +13.52 / +13.63 is 1.23 / 1.24× the unscaled prediction;
  scaled by the session's full-prefill inflation as if the probe ran at
  normal speed (157.12 / 114.35 = 1.37, the mean full over the eight
  runs) the prediction is 15.07 ms/1k and the measured difference 0.90×
  of it for both rules.
  The probe stores no timestamp or load average, so its own session
  state is not recorded.  Its per-layer difference (default − cuDNN) at
  rows 45 / 165 / 600 / 1,246 / 3,047 is −0.09 / −0.16 / +0.07 / +0.48 /
  +1.22 ms (× 24 = −2.16 / −3.84 / +1.68 / +11.52 / +29.28 ms): default
  is the cheaper kernel at rows 45 and 165, the direction of the
  difference line's negative intercept.
* What it says about the excess.  With cuDNN forced the slope is still
  1.1706 / 1.1328× the rows price, 17.1 % / 13.3 % above — the same band
  as the normal-speed four-point fits (1.138 / 1.173, 13.8 % / 17.3 %
  above; the two rules swap places between the sessions) — so the
  12–17 % excess over the rows price is not the default kernel: it
  persists with cuDNN forced.  Forcing default raises the slope to
  1.71 / 1.65× the rows price.  The recorded sweeps are cuDNN-path
  numbers (Scope bullet): p ≥ 0.1 (R = 645–3,047 rows) takes cuDNN on
  the current engine too, and the 0.5B p = 0.02 / 0.05 points predate
  the row-adaptive switch, while on the current engine `auto` takes the
  default kernel at R ≤ 400 (those two shapes, R = 165 / 345).  The
  probe puts default below cuDNN at rows 45 and 165 and the difference
  line has a negative intercept; the earlier whole-call checks at
  p = 0.02 and p = 0.05 put default ahead too (faster by 3.46 / 3.70 ms
  and 0.85 / 0.96 ms; sections above, separate sessions).  The four
  points here start at p = 0.1, so the difference line is not fitted
  below it; extrapolated to p = 0.02 and p = 0.05 it gives −2.88 / −0.45
  ms (CacheBlend) and −1.31 / +1.14 ms (ProphetKV), against those
  checks' −3.46 / −0.85 and −3.70 / −0.96 ms — the same sign in three of
  the four cells; the cause of the remaining cuDNN excess stays open.
* Limits.  One loaded session (full 156.90 / 157.34 ms, 1.37× the normal
  114.35 ms); one run per (p, kernel) of 20 timed calls after 2 warm-ups,
  no repeat runs; the probe and these runs are separate stored sessions
  and the probe's load is not recorded; the slopes are not calibrated to
  normal speed.

**Where the excess slope sits: the masked-attention segment (same-session
Stage II breakdown at p = 0.02 / 0.2 / 0.5; 0.5B and 1.5B, 3B mixed;
loaded session)** (`bench/stage2_breakdown.py --model
Qwen/Qwen2.5-{0.5B,1.5B,3B}-Instruct --dataset
../ref/cacheblend-ref/inputs/musique_s.json --index 0 --p {0.02,0.2,0.5}
--warmups 2 --repeats 10 --masked-attention cudnn --out
bench/results/stage2_breakdown_{0.5b,1.5b,3b}_example0_p{0.02,0.2,0.5}_cudnn_sweep.json`;
`bench/timing.py --model Qwen/Qwen2.5-{0.5B,1.5B,3B}-Instruct --dataset
../ref/cacheblend-ref/inputs/musique_s.json --n 1 --start 0 --modes
full,cacheblend,prophetkv --warmups 2 --repeats 20 --p {0.02,0.2,0.5}
--masked-attention cudnn --out
bench/results/timing_{0.5b,1.5b,3b}_n1_p{0.02,0.2,0.5}_cudnn_sweep.json`;
`bench/slope_decomp.py`; `bench/results/slope_decomp.json`).  Nine
breakdown runs 01:43:12–01:45:52 and nine whole-call timing runs
01:46:59–01:53:09 on 30 Dec 2026 (the breakdown files carry no timestamp
or load; those times are from the round's launcher log, not stored in the
repo, while the timing files' stored timestamps are 01:47:02–01:51:53),
loaded profile: full prefill 155.46–156.00
ms at 0.5B, 433.18–435.01 ms at 1.5B, 891.85–895.84 ms at 3B against the
normal-speed 114.35 / 328.79 / 668.86 ms (1.32–1.36×); the stored
timing runs' 1-minute load average 6.15–8.99; `masked_attention="cudnn"`
(`cudnn_masked` true) in every run.  Musique example 0, C = 6,005,
Q = 45, 24 / 28 / 36 layers, check_layer 1.  Every breakdown replica
reproduces the engine's `_partial_forward` logits (`torch.equal`,
max |Δ| 0.0).  The three points span two ranges of selected tokens: low
120 → 1,201 (dn = 1.081 thousand) and high 1,201 → 3,002 (dn = 1.801
thousand).  Stage II slopes in ms per 1,000 selected tokens, from the
10-repeat means of the same-session breakdown runs (jumps, bases and
ratios below use the unrounded slopes, so a jump can differ by 0.01 from
the difference of two rounded table values):

| stage | 0.5B low | 0.5B high | 1.5B low | 1.5B high | 3B low | 3B high |
|---|---:|---:|---:|---:|---:|---:|
| attention (`_attend`, cuDNN masked) | 5.83 | 12.12 | 18.04 | 26.89 | 39.13 | 44.79 |
| MLP + post-attention norm + residual | 13.89 | 14.99 | 47.74 | 50.67 | 100.34 | 106.52 |
| q/k/v projections + input norm + RoPE | 2.37 | 2.36 | 5.68 | 6.47 | 11.50 | 12.14 |
| o_proj + residual | 0.80 | 0.92 | 2.49 | 2.85 | 6.07 | 5.95 |
| KV scatter + setup + lm_head | 0.37 | 0.02 | 0.42 | 0.21 | 0.13 | 0.21 |
| replica total | 23.26 | 30.42 | 74.37 | 87.10 | 157.17 | 169.62 |

Same-session whole-call slopes over the same two ranges (`timing.py`
summary `mean_ms`), next to the breakdown replica total:

| model | CacheBlend low | CacheBlend high | ProphetKV low | ProphetKV high | replica total low | replica total high |
|---|---:|---:|---:|---:|---:|---:|
| 0.5B | 24.96 | 30.38 | 25.11 | 32.18 | 23.26 | 30.42 |
| 1.5B | 69.68 | 86.39 | 73.22 | 88.45 | 74.37 | 87.10 |
| 3B | 161.63 | 156.13 | 164.82 | 160.39 | 157.17 | 169.62 |

Reading:

* Same-session rise.  At 0.5B and 1.5B the whole-call slope rises from
  the low to the high range: CacheBlend +5.42 / +16.71 ms/1k, ProphetKV
  +7.08 / +15.23, and the replica total by nearly the same amounts
  (+7.17 / +12.74; the whole-call rise minus the replica-total rise is
  −1.75 and −0.09 ms/1k at 0.5B, +3.97 and +2.49 at 1.5B, CacheBlend
  and ProphetKV).  At 3B the same-session
  measures disagree — replica total +12.45 ± 6.65, the engine's own
  `_partial_forward` recorded in the same breakdown runs −11.81,
  whole-call timing −5.50 / −4.43 — and the normal-speed sweep's 3B rise
  is +1.71 / +1.93, so no attribution is made at 3B.
* The rise is the attention segment.  Low to high, the attention slope
  goes 5.83 → 12.12 ms/1k at 0.5B (+6.29 ± 1.23, t 5.1) and 18.04 →
  26.89 at 1.5B (+8.85 ± 0.95, t 9.3): 88 % and 70 % of the replica-total
  rise (+7.17 ± 2.68, +12.74 ± 3.06).  The MLP slope rises +1.11 ± 1.12
  and +2.93 ± 1.75 (t 1.0, 1.7); q/k/v −0.01 ± 0.22 and +0.79 ± 0.23;
  o_proj +0.11 ± 0.07 and +0.37 ± 0.10.  SEs are within-run only (sd / √10
  of the 10 repeats: a range slope combines its two endpoint runs in
  quadrature over dn; a jump uses all three runs, the p = 0.2 run shared
  by both ranges entering once with the weight 1/dn_low + 1/dn_high); the
  per-repeat samples also drift — the 0.5B p = 0.02 replica total is
  22.39–23.28 ms in its first four repeats against 18.93–19.47 in the
  last six, and 3B p = 0.2 alternates 207.37–247.52 ms — so between-run
  uncertainty is larger than these SEs.
* Probe.  The normal-speed cuDNN kernel probe (masked-attention scaling
  section) gives the attention marginal 0.67 → 7.73 ms/1k (0.5B) and
  10.62 → 17.26 (1.5B), a rise of +7.06 / +6.64: the same order as the
  attention segment's +6.29 / +8.85.  The probe's level is not comparable
  (a separate normal-speed session measuring the bare op: 0.67 against
  5.83 at the low shape).
* Normal-speed ranges and the rows price.  On the six normal-speed
  timing files the same two ranges give 15.78 → 23.62 ms/1k (0.5B
  ProphetKV), 56.11 → 66.05 (1.5B), 123.45 → 125.38 (3B); CacheBlend
  13.60 → 22.40, 54.86 → 63.18, 119.76 → 121.47.  Subtracting the probe's
  attention marginal (ProphetKV 0.67 → 7.73, 10.62 → 17.26, 24.98 →
  29.78; CacheBlend 0.64 → 7.41, 10.24 → 16.64, 24.28 → 28.96) leaves
  15.12 → 15.89, 45.49 → 48.79, 98.47 → 95.60 (ProphetKV) and 12.96 →
  15.00, 44.62 → 46.54, 95.48 → 92.51 (CacheBlend): 0.72–0.90 of the rows
  price (18.90 / 54.35 / 110.56 and 18.11 / 52.40 / 107.48) in all twelve
  cells.  The subtraction removes only the bare masked-attention op: the
  breakdown's attention segment (a separate, loaded session) is 5.83 →
  12.12 ms/1k (0.5B) and 18.04 → 26.89 (1.5B), against the probe's 0.67 →
  7.73 and 10.62 → 17.26.  Taking the loaded-session segment as measured
  leaves 5.2 → 4.4 (0.5B) and 7.4 → 9.6 (1.5B) ms/1k above the probe's
  level; divided by the session's full-prefill factor (1.36 / 1.32) the
  segment would be about 4.3 → 8.9 and 13.7 → 20.4, leaving roughly 3.6 →
  1.2 (0.5B) and 3.0 → 3.1 (1.5B) ms/1k — a scaled estimate, not a
  same-session difference (the probe's level is not comparable across
  sessions).  On this
  accounting at 0.5B and 1.5B the base under the slope is nearly constant
  across the two ranges and below the rows price, while the
  masked-attention marginal is the part that rises with selected tokens;
  at 3B the ratio is of the same order (0.86–0.89) but the same-session
  measures do not support attributing the rise there.  The four-point fits
  of the cost-vs-timing section (p ≥ 0.1) sit mostly in the range where
  that marginal is large.
* Limits.  Loaded session (full 1.32–1.36× normal); breakdown runs
  (01:43–01:46) and timing runs (01:47–01:53) are two sessions minutes
  apart; 10 (breakdown) and 20 (timing) repeats, no repeat runs;
  within-run SEs only; the probe is a separate normal-speed session
  whose load is not recorded; per-repeat samples drift inside some runs
  (above); the 3B endpoints disagree.

**3B redo of the same-session breakdown sweep: the disagreement does not
settle (two more series; rising load)** (`bench/slope_3b_redo.py`;
`bench/results/slope_3b_redo.json`; breakdown files
`bench/results/stage2_breakdown_3b_example0_p{0.02,0.2,0.5}_cudnn_{redo,r20}.json`;
`bench/stage2_breakdown.py --model Qwen/Qwen2.5-3B-Instruct --dataset
../ref/cacheblend-ref/inputs/musique_s.json --index 0 --p {0.02,0.2,0.5}
--warmups {2,4} --repeats {10,20} --masked-attention cudnn`).  The round-52
3B series above (2 warm-ups, 10 repeats, p order 0.02 / 0.2 / 0.5; load
10.80–11.52 in its launcher log) is recomputed next to two new 3B series on
30 Dec 2026: `redo`, the same settings with the p order reversed
(0.5 / 0.2 / 0.02; runs 03:45:28–03:46:57), and `r20`, longer (4 warm-ups,
20 repeats, forward order; runs 03:47:11–03:48:36).  The launcher log's
1-minute load average at run start rose 13.24 → 32.42 across the six runs
(the breakdown files carry no timestamp or load).  Musique example 0,
C = 6,005, Q = 45, 36 layers, cuDNN masked attention, replica logits
`torch.equal` to the engine in every run.  High-minus-low jumps in ms per
1,000 selected tokens: mean-based with the within-run jump SE (as in the
section above), then the same jump from the per-repeat medians (no SE):

| series (warm-ups, repeats) | replica total | engine `_partial_forward` | attention | MLP | q/k/v |
|---|---:|---:|---:|---:|---:|
| sweep (2, 10) | +12.45 ± 6.65 | −11.81 ± 8.42 | +5.66 ± 2.02 | +6.18 ± 3.83 | +0.64 ± 0.48 |
| redo (2, 10) | +11.40 ± 10.53 | +0.67 ± 9.78 | +5.25 ± 3.08 | +5.68 ± 6.24 | +0.57 ± 0.75 |
| r20 (4, 20) | −11.80 ± 9.14 | −6.48 ± 5.14 | +1.22 ± 2.72 | −1.81 ± 4.47 | −9.32 ± 5.40 |
| sweep, medians | +8.24 | −17.61 | +4.25 | +3.96 | +0.30 |
| redo, medians | −1.17 | +1.07 | +1.68 | −1.80 | −0.31 |
| r20, medians | −7.22 | −1.11 | +2.60 | +0.44 | −1.23 |

Reading (o_proj jumps, mean-based: −0.12 ± 0.24, −0.15 ± 0.37, −1.85 ± 0.77;
median-based: −0.25, −0.56, −0.90 ms/1k):

* The replica-total jump does not replicate across the three series: +12.45
  ± 6.65, +11.40 ± 10.53 and −11.80 ± 9.14 (means), +8.24, −1.17 and −7.22
  (medians).  The two 10-repeat series agree on the mean-based jumps; the
  20-repeat series under the heaviest load gives the opposite sign, and the
  medians of the same three series disagree in sign among themselves.
* The attention-segment jump is +5.66 ± 2.02 (sweep), +5.25 ± 3.08 (redo)
  and +1.22 ± 2.72 (r20); from the medians +4.25, +1.68 and +2.60.  It is
  positive in sign in every cell but never larger than twice its SE except
  in the round-52 sweep.
* Spikes.  The r20 runs (load 23–32) contain single-repeat slow samples:
  r20 p = 0.2 repeat 11 has qkv_rope 87.96 ms against its 18.29 ms median
  (total 304.04 against 237.02); r20 p = 0.02 repeat 8 has total 83.31
  against 55.28; r20 p = 0.5 repeat 10 has setup 15.11 ms against 0.94
  (repeat 1 total 579.25 against 526.80).  The r20 qkv_rope jump
  −9.32 ± 5.40 is dominated by those spikes: replacing just the 87.96 ms
  repeat by the 18.29 ms median moves it to −4.16 (the samples also have
  a right tail: 43.56, 29.88, 24.67 ms), and the median-based value is
  −1.23.  In the round-52 sweep 3B p = 0.02 the replica total itself
  moves 48.0–66.8 ms across repeats (max 66.81; the engine's own samples
  reach 78.74).
* No attribution at 3B.  Across three series and two estimators the 3B
  replica-total jumps change sign and size; the round-52 verdict stands —
  the 3B same-session breakdown does not resolve whether the slope rises
  with p on this loaded machine.

**3B same-session breakdown sweep in a normal-speed quiet session: the
replica-total point estimate is a small rise (+0.74 ± 3.47 ms/1k), no rise
of the 0.5B/1.5B size (~8–10 ms/1k) is resolved, and the breakdown and
whole-call timing agree as point estimates** (`bench/slope_3b_normal.py`; `bench/results/slope_3b_normal.json`;
breakdown files
`bench/results/stage2_breakdown_3b_example0_p{0.02,0.2,0.5}_cudnn_normal.json`;
timing files
`bench/results/timing_3b_n1_p{0.02,0.2,0.5}_cudnn_normal.json`;
`bench/stage2_breakdown.py --model Qwen/Qwen2.5-3B-Instruct --dataset
../ref/cacheblend-ref/inputs/musique_s.json --index 0 --p {0.02,0.2,0.5}
--warmups 2 --repeats 20 --masked-attention cudnn --out
bench/results/stage2_breakdown_3b_example0_p{0.02,0.2,0.5}_cudnn_normal.json`;
`bench/timing.py --model Qwen/Qwen2.5-3B-Instruct --dataset
../ref/cacheblend-ref/inputs/musique_s.json --n 1 --start 0 --modes
full,cacheblend,prophetkv --warmups 2 --repeats 20 --p {0.02,0.2,0.5}
--masked-attention cudnn --out
bench/results/timing_3b_n1_p{0.02,0.2,0.5}_cudnn_normal.json`).  The round-52
and round-53 3B series ran on a loaded machine (round 52: stored timing
load average 6.62–7.43, launcher log 10.80–11.52; round 53: load average
rising 13.24 → 32.42); these six runs on 1 Jan 2027 are the same experiment
at normal speed and low load.  Full prefill 657.27–664.22 ms at the three timing runs =
0.983–0.993× the 668.86 ms mean of the six stored normal-speed 3B timing
files (loaded round-52 3B: 891.85–895.84 ms); breakdown runs
03:16:35–03:17:05 and timing runs 03:17:33–03:19:06 (stored timestamps; the
breakdown files carry their own `timestamp` and `loadavg` since this
session), stored 1-minute load average at run start 5.26–6.11.  Musique
example 0, C = 6,005, Q = 45, 36 layers, `--masked-attention cudnn`
(`cudnn_masked` true in every timing run), 2 warm-ups, 20 repeats, forward
p order (0.02 / 0.2 / 0.5).  Replica logits `torch.equal` to the engine
(`replica_max_abs_diff` 0.0) in every breakdown run.  Stage II slopes in ms
per 1,000 selected tokens from the 20-repeat means: ranges low 120 → 1,201
selected tokens (dn = 1.081 thousand) and high 1,201 → 3,002 (dn = 1.801
thousand); within-run SEs (sd / √20 of the per-repeat samples, two endpoint
runs in quadrature over dn) and the high-minus-low jump with its SE (the
shared p = 0.2 run enters with the combined weight):

| stage | low | high | jump ± SE |
|---|---:|---:|---:|
| attention (`_attend`, cuDNN masked) | 29.93 | 31.27 | +1.35 ± 1.06 |
| MLP + post-attention norm + residual | 74.42 | 74.50 | +0.08 ± 1.98 |
| q/k/v projections + input norm + RoPE | 8.69 | 8.62 | −0.06 ± 0.26 |
| o_proj + residual | 4.70 | 4.23 | −0.47 ± 0.11 |
| KV scatter + setup + lm_head | 0.26 | 0.13 | −0.13 |
| replica total | 118.01 | 118.75 | +0.74 ± 3.47 |
| engine `_partial_forward` (event pair, same runs) | 116.85 | 119.91 | +3.06 ± 2.28 |

Same-session whole-call slopes (`timing.py` summary `mean_ms`) over the same
two ranges, next to the breakdown replica total:

| model | CacheBlend low | CacheBlend high | ProphetKV low | ProphetKV high | replica total low | replica total high |
|---|---:|---:|---:|---:|---:|---:|
| 3B | 118.55 | 119.24 | 122.36 | 123.03 | 118.01 | 118.75 |

Reading:

* No 3B rise of the 0.5B/1.5B size is resolved.  The replica-total slope
  rises +0.74 ± 3.47 ms/1k from the low to the high range (t 0.21), the
  engine's own `_partial_forward` +3.06 ± 2.28 (t 1.34) and the whole-call
  timing +0.70 ± 4.07 (CacheBlend) / +0.67 ± 4.10 (ProphetKV) ms/1k.  The
  attention jump is +1.35 ± 1.06 (t 1.27) and the MLP jump +0.08 ± 1.98;
  the only jump beyond twice its SE is o_proj −0.47 ± 0.11 ms/1k, a fall of
  0.47 ms/1k (0.4 % of the replica-total slope).  The SEs are too wide to
  call the slope flat: a replica-total rise of up to about 7.5 ms/1k (95 %
  interval) is not excluded, nor is an attention-segment rise of up to
  about 3.4 ms/1k — well below the +8.1 / +9.8 ms/1k replica-total jumps of
  0.5B and 1.5B (section below).  From the per-repeat medians the jumps are
  replica total +5.62, attention +2.70, MLP +3.04, o_proj −0.31 and engine
  −1.07 ms/1k (no SE; the mean-based jump SE is 3.47): replica total,
  attention and MLP are positive, o_proj and engine negative, and the
  median-based replica-total jump (+5.62) is 1.6× the mean-based jump SE.
  The p = 0.02 run carries a mid-run bump (samples 39.25, 46.35, 41.24,
  39.29 ms against 37.67–38.04 before it) that lifts the low-range mean,
  and the p = 0.2 run has single slow repeats up to 196.51 ms.
* The same-session measures agree.  Whole-call slopes sit above the
  replica total by a constant amount (CacheBlend +0.54 / +0.49 ms/1k low /
  high; ProphetKV +4.35 / +4.28), and the timing jumps differ from the
  replica-total jump by −0.04 ± 5.34 (CacheBlend) and −0.07 ± 5.37
  (ProphetKV) ms/1k — point estimates, not resolved at these SEs.  The
  stored normal-speed sweep's own 3B rise is +1.71 / +1.93 ms/1k
  (119.76 → 121.47, 123.45 → 125.38), the same small magnitude as this
  session's +0.70 / +0.67; against the normal-speed rises of 0.5B
  (+8.81 / +7.84) and 1.5B (+8.32 / +9.93) the 3B point estimates are a
  fraction of the size.
* Against the loaded sessions.  The loaded round-52 3B sweep gave
  replica-total slopes 157.17 → 169.62 (jump +12.45 ± 6.65), attention
  +5.66 ± 2.02, MLP +6.18 ± 3.83 and engine −11.81 ± 8.42; the normal
  session's slopes are 118.01 → 118.75, a ratio of 1.33–1.43× that
  matches the full-prefill ratio (891.85–895.84 / 668.86 = 1.33–1.34×),
  and its jump SE (3.47) is smaller than any loaded series' (6.65, 10.53,
  9.14).  On the quiet machine the three measures (replica total, engine
  call, whole-call timing) agree as point estimates: the 3B disagreement of
  rounds 52–53 did not reproduce in this session.  With one quiet session
  and these SEs, a 3B rise of the 0.5B/1.5B size (~8–10 ms/1k) is not
  resolved either way — what the session rules out is the loaded-machine
  disagreement and a rise that large in the point estimate.
* Limits.  One session, forward p order, one run per (p, tool) of 20
  repeats after 2 warm-ups; one example; cuDNN masked attention forced at
  all three p (not the row-adaptive `auto` choice; at 3B `auto` also
  selects cuDNN); same HF reference engine, not a serving stack.

**0.5B and 1.5B same-session breakdown sweep in the same normal-speed quiet
session: the round-52 attention-driven slope rise replicates at normal
speed** (`bench/slope_normal.py`; `bench/results/slope_normal.json`;
breakdown files
`bench/results/stage2_breakdown_{0.5b,1.5b}_example0_p{0.02,0.2,0.5}_cudnn_normal.json`;
timing files
`bench/results/timing_{0.5b,1.5b}_n1_p{0.02,0.2,0.5}_cudnn_normal.json`;
`bench/stage2_breakdown.py --model Qwen/Qwen2.5-{0.5B,1.5B}-Instruct --dataset
../ref/cacheblend-ref/inputs/musique_s.json --index 0 --p {0.02,0.2,0.5}
--warmups 2 --repeats 20 --masked-attention cudnn --out
bench/results/stage2_breakdown_{0.5b,1.5b}_example0_p{0.02,0.2,0.5}_cudnn_normal.json`;
`bench/timing.py --model Qwen/Qwen2.5-{0.5B,1.5B}-Instruct --dataset
../ref/cacheblend-ref/inputs/musique_s.json --n 1 --start 0 --modes
full,cacheblend,prophetkv --warmups 2 --repeats 20 --p {0.02,0.2,0.5}
--masked-attention cudnn --out
bench/results/timing_{0.5b,1.5b}_n1_p{0.02,0.2,0.5}_cudnn_normal.json`).  The
same experiment as the 3B section above and the round-52 loaded sweep, run
on the same quiet normal-speed night (1 Jan 2027): 0.5B breakdown runs
03:57:05–03:57:24 and timing runs 03:57:36–03:58:06 (full prefill
113.22–113.97 ms = 0.990–0.997× the 114.35 ms normal-sweep mean, stored load
average 4.46–4.95); 1.5B breakdown runs 03:58:23–03:58:47 and timing runs
03:59:05–03:59:59 (full 325.32–327.14 ms = 0.989–0.995× the 328.79 ms
normal-sweep mean, load average 4.95–6.11).  Musique example 0, C = 6,005,
Q = 45, 24 / 28 layers, `--masked-attention cudnn` (`cudnn_masked` true in
every timing run), 2 warm-ups, 20 repeats, forward p order; replica logits
`torch.equal` to the engine (`replica_max_abs_diff` 0.0) in every breakdown
run.  Stage II slopes in ms per 1,000 selected tokens (20-repeat means; SEs
as in the 3B section; ranges low 120 → 1,201, dn = 1.081 thousand, high
1,201 → 3,002, dn = 1.801 thousand), with the high-minus-low jump and its
SE:

| stage | 0.5B low | 0.5B high | 0.5B jump ± SE | 1.5B low | 1.5B high | 1.5B jump ± SE |
|---|---:|---:|---:|---:|---:|---:|
| attention (`_attend`, cuDNN masked) | 2.02 | 8.99 | +6.97 ± 0.42 | 12.38 | 19.44 | +7.07 ± 0.46 |
| MLP + post-attention norm + residual | 10.19 | 11.02 | +0.84 ± 0.37 | 34.97 | 36.80 | +1.83 ± 0.78 |
| q/k/v projections + input norm + RoPE | 1.53 | 1.77 | +0.24 ± 0.09 | 4.06 | 4.68 | +0.61 ± 0.12 |
| o_proj + residual | 0.57 | 0.70 | +0.13 ± 0.03 | 1.83 | 2.13 | +0.29 ± 0.05 |
| KV scatter + setup + lm_head | 0.16 | 0.10 | −0.06 | 0.17 | 0.16 | −0.01 |
| replica total | 14.46 | 22.57 | +8.11 ± 0.94 | 53.40 | 63.21 | +9.82 ± 1.43 |
| engine `_partial_forward` (event pair, same runs) | 14.38 | 22.43 | +8.05 ± 0.97 | 53.24 | 63.46 | +10.22 ± 1.60 |

Same-session whole-call slopes (`timing.py` summary `mean_ms`) over the same
two ranges, with their jumps and jump SEs (from the per-repeat mode samples,
the same shared-run formula), next to the breakdown replica total:

| model | CacheBlend low | CacheBlend high | jump ± SE | ProphetKV low | ProphetKV high | jump ± SE | replica total low | replica total high | jump ± SE |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 0.5B | 13.41 | 22.18 | +8.77 ± 0.89 | 15.57 | 22.71 | +7.14 ± 1.51 | 14.46 | 22.57 | +8.11 ± 0.94 |
| 1.5B | 54.08 | 62.41 | +8.33 ± 2.57 | 55.49 | 64.87 | +9.38 ± 2.72 | 53.40 | 63.21 | +9.82 ± 1.43 |

Reading:

* The rise replicates at normal speed, and it is the attention segment.  At
  0.5B the replica-total slope rises +8.11 ± 0.94 ms/1k (t 8.65), the
  engine's own `_partial_forward` +8.05 ± 0.97 (t 8.27) and the whole-call
  timing +8.77 ± 0.89 (CacheBlend) / +7.14 ± 1.51 (ProphetKV); the attention slope goes
  2.02 → 8.99 (+6.97 ± 0.42, t 16.44), 86 % of the replica-total jump, with
  MLP +0.84 ± 0.37 (t 2.24), q/k/v +0.24 ± 0.09 (t 2.71) and o_proj
  +0.13 ± 0.03 (t 4.39).  At 1.5B the replica-total slope rises +9.82 ± 1.43
  (t 6.89), the engine +10.22 ± 1.60 (t 6.40) and the timing +8.33 ± 2.57 / +9.38 ± 2.72;
  the attention slope goes 12.38 → 19.44 (+7.07 ± 0.46, t 15.41), 72 % of
  the replica-total jump, with MLP +1.83 ± 0.78 (t 2.33), q/k/v +0.61 ± 0.12
  (t 5.27) and o_proj +0.29 ± 0.05 (t 6.47).  From the per-repeat medians
  the jumps are replica total +9.25, attention +7.55, engine +9.06 (0.5B)
  and +9.61, +6.94, +9.92 (1.5B) ms/1k.
* Against the loaded round-52 sweep: loaded jumps 0.5B replica total
  +7.17 ± 2.68, attention +6.29 ± 1.23, MLP +1.11 ± 1.12; 1.5B +12.74 ± 3.06,
  attention +8.85 ± 0.95, MLP +2.93 ± 1.75.  The normal-speed estimates are
  consistent with them (jump differences +0.95 ± 2.84 and −2.92 ± 3.38;
  attention +0.68 ± 1.30 and −1.78 ± 1.06; the largest, −1.78 ± 1.06, is
  1.7 SE from zero), with replica-total jump SEs 2.86× (0.5B) and 2.15×
  (1.5B) smaller.  At 1.5B the loaded round-52 series is
  the one whose session-timing jump was much larger than its breakdown
  (+16.71 / +15.23 against +12.74); in this session the timing jumps
  (+8.33 / +9.38) sit within 1.5 ms/1k of the breakdown jump (+9.82).
* Levels.  The loaded slopes are larger than the normal ones by about the
  full-prefill ratio (155.46–156.00 / 114.35 = 1.36× at 0.5B,
  433.18–435.01 / 328.79 = 1.32× at 1.5B).  At 1.5B every listed stage slope
  scales ×1.34–1.46 (replica total ×1.39 / ×1.38, attention ×1.46 / ×1.38,
  MLP ×1.37 / ×1.38, q/k/v ×1.40 / ×1.38, o_proj ×1.36 / ×1.34, low / high),
  the engine's own `_partial_forward` ×1.40 / ×1.31 (74.32 and 83.24 loaded
  against 53.24 and 63.46 normal); the KV scatter slopes are 0.07–0.29
  ms/1k with loaded/normal ratios that scatter (×3.10 / ×1.46 at 1.5B,
  ×2.75 / ×1.25 at 0.5B), and the setup and lm_head slopes are at most
  0.14 ms/1k (their eight ratios run from ×0.55 to ×3.00 or a sign flip,
  two scaling a zero normal slope).  At 0.5B the five
  listed high-range slopes scale ×1.31–1.36 (replica total ×1.35, attention
  ×1.35, q/k/v ×1.34, o_proj ×1.31, MLP ×1.36) and the engine ×1.45 (32.42
  against 22.43), as does the MLP low-range slope (×1.36), while the
  low-range o_proj (×1.40), q/k/v (×1.55), replica total (×1.61), engine
  (×1.56: 22.36 against 14.38) and attention (×2.89: 5.83 loaded against
  2.02 normal) slopes scale more; that is why the loaded 0.5B attention jump
  (+6.29) is smaller than the normal one (+6.97) although its high-range
  attention slope is higher (12.12 against 8.99).
* Against the stored normal-speed sweeps and the 3B section: the six stored
  normal-speed timing files rise +8.81 / +7.84 (0.5B) and +8.32 / +9.93
  (1.5B) ms/1k (CacheBlend / ProphetKV); this session's whole-call jumps
  +8.77 ± 0.89 / +7.14 ± 1.51 and +8.33 ± 2.57 / +9.38 ± 2.72 match them,
  and differ from the replica-total jump by +0.66 ± 1.29 / −0.97 ± 1.78
  (0.5B) and −1.49 ± 2.94 / −0.44 ± 3.07 (1.5B) ms/1k — all inside one SE
  of zero.  The whole-call
  slopes sit above or below the replica total by
  −1.05 / +1.11 and +0.68 / +2.09 (low), −0.39 / +0.14 and −0.81 / +1.65
  (high) ms/1k.  With the 3B section above, the normal-speed replica-total
  jumps across the three sizes are +8.11 ± 0.94 (0.5B), +9.82 ± 1.43 (1.5B)
  and +0.74 ± 3.47 (3B); the attention segment carries 86 % and 72 % of the
  jump at 0.5B and 1.5B, and at 3B no rise of that size is resolved.
* Limits.  One session per size (1 Jan 2027, quiet), forward p order; one
  run per (p, tool) of 20 repeats after 2 warm-ups; one example; cuDNN
  masked attention forced at all three p — at 0.5B `auto` takes the default
  kernel at p = 0.02 (R = 165 rows) and p = 0.05 (R = 345), so the 0.5B
  slopes here are the forced-cuDNN slopes, not the `auto` ones; same HF
  reference engine, not a serving stack.

**0.5B row-adaptive `auto` same-session breakdown sweep in a normal-speed
session: with the default kernel at the low end the low-range slope is
steeper and the high-minus-low jump is 58 % of the forced-cuDNN one
(replica total +4.73 ± 0.96 ms/1k, attention +3.62 ± 0.43); the cuDNN high
range agrees within its SE (replica total difference +0.07 ± 0.86 ms/1k)**
(`bench/slope_auto.py`; `bench/results/slope_auto_0.5b.json`;
breakdown files
`bench/results/stage2_breakdown_0.5b_example0_p{0.02,0.05,0.1,0.2,0.5}_auto_normal.json`;
timing files
`bench/results/timing_0.5b_n1_p{0.02,0.05,0.1,0.2,0.5}_auto_normal.json`;
`bench/stage2_breakdown.py --model Qwen/Qwen2.5-0.5B-Instruct --dataset
../ref/cacheblend-ref/inputs/musique_s.json --index 0 --p
{0.02,0.05,0.1,0.2,0.5} --warmups 2 --repeats 20 --masked-attention auto
--out
bench/results/stage2_breakdown_0.5b_example0_p{0.02,0.05,0.1,0.2,0.5}_auto_normal.json`;
`bench/timing.py --model Qwen/Qwen2.5-0.5B-Instruct --dataset
../ref/cacheblend-ref/inputs/musique_s.json --n 1 --start 0 --modes
full,cacheblend,prophetkv --warmups 2 --repeats 20 --p {0.02,0.05,0.1,0.2,0.5}
--masked-attention auto --out
bench/results/timing_0.5b_n1_p{0.02,0.05,0.1,0.2,0.5}_auto_normal.json`).
The same experiment as the 0.5B/1.5B forced-cuDNN section above, with the
engine's own row-adaptive `auto` rule choosing the masked-attention kernel:
on the 0.5B head shape it takes the default SDPA kernel at R ≤ 400 rows
(p = 0.02: 120 + 45 = 165 rows; p = 0.05: 345) and cuDNN above (p = 0.1:
645; p = 0.2: 1,246; p = 0.5: 3,047).  Run on 1 Jan 2027 in a quiet
normal-speed session: breakdown runs 05:01:47–05:02:24 and timing runs
05:02:35–05:03:35, stored 1-minute load average 5.11–6.23 (loadavg[0]; the
arrays span 5.11–6.65), full prefill 113.49–114.53 ms = 0.992–1.002× the
114.35 ms normal-sweep mean.  Musique example 0, C = 6,005, Q = 45,
24 layers, 2 warm-ups, 20 repeats, forward p order; the timing files
record whether cuDNN was masked (`cudnn_masked` null = cuDNN not tried at
p = 0.02 and 0.05, the rows where the row-adaptive rule takes the default
kernel; true = cuDNN tried and used at 0.1, 0.2 and 0.5), and replica
logits are `torch.equal` to the engine (`replica_max_abs_diff` 0.0) in
every breakdown run.  Per-point means (ms):

| p | selected | R rows | kernel | replica total | attention | MLP | full prefill | CacheBlend | ProphetKV |
|---:|---:|---:|---|---:|---:|---:|---:|---:|---:|
| 0.02 | 120 | 165 | default | 15.15 | 9.44 | 2.42 | 113.49 | 18.99 | 24.88 |
| 0.05 | 300 | 345 | default | 20.28 | 12.43 | 4.19 | 113.65 | 23.88 | 30.07 |
| 0.1 | 600 | 645 | cuDNN | 25.93 | 14.58 | 7.08 | 113.97 | 29.38 | 35.97 |
| 0.2 | 1,201 | 1,246 | cuDNN | 34.51 | 15.26 | 13.45 | 114.37 | 38.04 | 45.80 |
| 0.5 | 3,002 | 3,047 | cuDNN | 75.29 | 31.48 | 33.38 | 114.53 | 79.18 | 86.70 |

Stage II slopes in ms per 1,000 selected tokens over the same two ranges
(low 120 → 1,201, dn = 1.081 thousand; high 1,201 → 3,002, dn = 1.801
thousand; 20-repeat means, SEs and jump formula as in the 3B section), next
to the forced-cuDNN normal-speed 0.5B series of the same night (03:57–03:58,
`slope_normal.json`):

| stage | auto low | auto high | auto jump ± SE | cuDNN low | cuDNN high | cuDNN jump ± SE |
|---|---:|---:|---:|---:|---:|---:|
| attention (`_attend`; default kernel at p = 0.02 / 0.05, cuDNN above) | 5.38 | 9.01 | +3.62 ± 0.43 | 2.02 | 8.99 | +6.97 ± 0.42 |
| MLP + post-attention norm + residual | 10.20 | 11.07 | +0.86 ± 0.39 | 10.19 | 11.02 | +0.84 ± 0.37 |
| q/k/v projections + input norm + RoPE | 1.56 | 1.77 | +0.21 ± 0.09 | 1.53 | 1.77 | +0.24 ± 0.09 |
| o_proj + residual | 0.57 | 0.70 | +0.13 ± 0.03 | 0.57 | 0.70 | +0.13 ± 0.03 |
| replica total | 17.91 | 22.64 | +4.73 ± 0.96 | 14.46 | 22.57 | +8.11 ± 0.94 |
| engine `_partial_forward` (event pair, same runs) | 17.75 | 22.45 | +4.70 ± 0.95 | 14.38 | 22.43 | +8.05 ± 0.97 |

KV scatter, setup and lm_head together are 0.21 / 0.08 ms/1k in the auto
series (jump −0.13).  Same-session whole-call slopes (`timing.py` summary
`mean_ms`) over the same two ranges, with their jumps and jump SEs (from
the per-repeat mode samples, the shared-run formula), against the
forced-cuDNN series:

| series | CacheBlend low | CacheBlend high | jump ± SE | ProphetKV low | ProphetKV high | jump ± SE | replica total low | replica total high | jump ± SE |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| auto | 17.62 | 22.84 | +5.22 ± 1.08 | 19.35 | 22.71 | +3.36 ± 1.47 | 17.91 | 22.64 | +4.73 ± 0.96 |
| forced cuDNN | 13.41 | 22.18 | +8.77 ± 0.89 | 15.57 | 22.71 | +7.14 ± 1.51 | 14.46 | 22.57 | +8.11 ± 0.94 |

Adjacent-point slopes of the auto series (mean differences divided by the
selected-token gap; ms per 1,000 selected tokens; breakdown rows carry
their within-run SE, the timing rows the mean slopes):

| range | dn (thousand) | replica total | attention | MLP | CacheBlend timing | ProphetKV timing |
|---|---:|---:|---:|---:|---:|---:|
| p = 0.02 → 0.05 (default → default) | 0.180 | 28.50 ± 0.16 | 16.61 ± 0.04 | 9.83 ± 0.02 | 27.17 | 28.83 |
| p = 0.05 → 0.1 (default → cuDNN) | 0.300 | 18.83 ± 0.51 | 7.17 ± 0.36 | 9.63 ± 0.10 | 18.33 | 19.67 |
| p = 0.1 → 0.2 (cuDNN → cuDNN) | 0.601 | 14.28 ± 0.90 | 1.13 ± 0.44 | 10.60 ± 0.33 | 14.41 | 16.36 |
| p = 0.2 → 0.5 (cuDNN → cuDNN) | 1.801 | 22.64 ± 0.64 | 9.01 ± 0.28 | 11.07 ± 0.28 | 22.84 | 22.71 |

Same-p differences, auto session minus the forced-cuDNN session (ms; a
between-session comparison at every p):

| p | kernel | attention | replica total | CacheBlend | ProphetKV | full prefill |
|---:|---|---:|---:|---:|---:|---:|
| 0.02 | auto default, reference cuDNN | −3.61 | −3.68 | −3.51 | −3.71 | +0.27 |
| 0.2 | cuDNN in both | +0.03 | +0.05 | +1.04 | +0.38 | +0.86 |
| 0.5 | cuDNN in both | +0.06 | +0.18 | +2.23 | +0.38 | +0.56 |

Reading:

* Same p, different kernel (p = 0.02): the default kernel puts the Stage II
  replica total at 15.15 ms against 18.83 ms forced cuDNN (engine
  `_partial_forward` 14.86 against 18.51; attention 9.44 against 13.05; the
  whole call CacheBlend 18.99 against 22.50, ProphetKV 24.88 against
  28.59).  The same-p differences are −3.68 ms replica total,
  −3.61 attention and −3.51 / −3.71 whole call (CacheBlend / ProphetKV) —
  the size of the round-61 interleaved normal-speed kernel pairs, whose
  mean default-minus-cuDNN difference at p = 0.02 was −3.46 / −3.70 ms
  (p = 0.05: −1.40 / −1.35; p = 0.1: +2.16 / +2.58).
* Same kernel (p = 0.2, 0.5): both series run cuDNN and the breakdown
  points agree (replica total +0.05 / +0.18 ms, attention +0.03 / +0.06
  ms); the high-range slopes agree within their SEs (replica total 22.64
  against 22.57, difference +0.07 ± 0.86 ms/1k; attention 9.01 against
  8.99, +0.02 ± 0.37; MLP 11.07 against 11.02, +0.04 ± 0.37; the 95 %
  interval on the replica-total difference reaches about ±1.7 ms/1k), so
  "no change is resolved" is the claim, not equality.  Whole-call timing
  at those p differs more (CacheBlend +1.04 / +2.23 ms, ProphetKV +0.38 /
  +0.38, full +0.86 / +0.56) — a difference between the two sessions, not
  between the kernels.
* The consequence for the two-range jump: the low-range slope is steeper
  under `auto` — replica total 17.91 against 14.46, attention 5.38 against
  2.02, MLP 10.20 against 10.19 — because its low end (p = 0.02, default
  kernel) sits about 3.6 ms lower (a between-session comparison at the
  same p; the interleaved normal-speed whole-call kernel pairs of the
  earlier section give the same sign and size, −3.46 / −3.70 ms at
  p = 0.02).  The jump is 58 % of the forced-cuDNN replica-total jump
  (attention 52 %): replica total +4.73 ± 0.96 (t 4.93) against
  +8.11 ± 0.94 (difference −3.38 ± 1.34, t −2.52); attention +3.62 ± 0.43
  (t 8.45) against +6.97 ± 0.42 (difference −3.35 ± 0.60, t −5.56), 77 % of
  the auto replica-total jump; the engine's own `_partial_forward`
  +4.70 ± 0.95 (t 4.96) against +8.05 ± 0.97 (difference −3.35 ± 1.36);
  MLP +0.86 ± 0.39 (t 2.22; difference +0.03 ± 0.54), q/k/v +0.21 ± 0.09
  (t 2.33) and o_proj +0.13 ± 0.03 (t 4.32).  From the per-repeat medians
  the auto jumps are replica total +5.29, engine +5.17, attention +3.97,
  MLP +1.01.
* Whole-call timing: the auto jumps are +5.22 ± 1.08 (CacheBlend, t 4.84)
  and +3.36 ± 1.47 (ProphetKV, t 2.28); minus the breakdown replica-total
  jump that is +0.49 ± 1.45 / −1.38 ± 1.76, inside one SE of zero.
  Against the forced-cuDNN session's timing jumps (+8.77 ± 0.89 /
  +7.14 ± 1.51) the differences are −3.55 ± 1.40 (t −2.54) / −3.78 ± 2.11
  (t −1.80).  The stored six-point normal-speed timing sweep (+8.81 /
  +7.84) also predates the row-adaptive switch (cuDNN at its low p).
* Where the low-range slope sits: the adjacent-point slopes show attention
  is not flat below the switch.  p = 0.02 → 0.05 (both default, 165 → 345
  rows): replica total 28.50 ± 0.16, attention 16.61 ± 0.04, MLP
  9.83 ± 0.02; p = 0.05 → 0.1 (crosses the switch, 345 → 645 rows):
  18.83 ± 0.51, 7.17 ± 0.36, 9.63 ± 0.10; p = 0.1 → 0.2 (cuDNN):
  14.28 ± 0.90, 1.13 ± 0.44, 10.60 ± 0.33; p = 0.2 → 0.5 (cuDNN):
  22.64 ± 0.64, 9.01 ± 0.28, 11.07 ± 0.28.  MLP has no attention-like
  kink across the four local ranges (9.63–11.07 ms/1k; a 15 % spread, not
  monotonic); the whole-call timing local slopes
  (CacheBlend 27.17, 18.33, 14.41, 22.84; ProphetKV 28.83, 19.67, 16.36,
  22.71) follow the same shape.  So the default kernel's attention cost
  rises steeply between 165 and 345 rows: the low-range attention slope
  5.38 ms/1k is the sum of gap-weighted adjacent-point contributions
  2.7660 (0.02 → 0.05) + 1.9889 (0.05 → 0.1) + 0.6290 (0.1 → 0.2) =
  5.3839 (each unrounded local slope × its share of the low-range gap:
  16.6111 × 0.180/1.081, 7.1667 × 0.300/1.081, 1.1314 × 0.601/1.081), and
  the two steps with a default-kernel endpoint carry 4.7549 (4.75) of it.
* Reading with the kernel pairs: the row-adaptive switch still picks the
  faster kernel at the low-p shapes (default at 165 and 345 rows), and
  this section gives its effect on the slope fits: the high-minus-low
  slope rise is not a property of the engine alone — it is 58 % (replica
  total) of the forced-cuDNN figure when the low end runs on the default
  kernel, which lowers the p = 0.02 point while the high range (cuDNN in
  both sessions) agrees within its SE (replica total difference
  +0.07 ± 0.86 ms/1k).  The 0.5B rises quoted from the forced-cuDNN
  sweeps (+8.11 ± 0.94 in `slope_normal.json`, +8.81 / +7.84 in the stored
  sweep) are forced-cuDNN numbers; on the current engine `auto` is the
  default.
* Limits.  One session (forward p order; one run per (p, tool) of 20
  repeats after 2 warm-ups); one example; the same-p differences are
  against the forced-cuDNN session from 03:57 the same night, not
  interleaved; `auto` rule and head shape = 0.5B only; same HF reference
  engine, not a serving stack.  Quoted differences, t values and
  percentages are computed from unrounded values, so a quoted difference
  can be 0.01 away from the difference of two displayed 2-dp operands
  (MLP high range 11.07 against 11.02 gives +0.04 ± 0.37; MLP jump +0.86
  against +0.84 gives +0.03 ± 0.54).

**The non-attention base of the Stage II slope at normal speed, measured
directly from the same-session breakdowns: 0.66–0.84 of the rows price in
all sixteen cells, a rise of 6.7–9.2 % across the ranges in three of the four
series, and no base change resolved between the kernel-switch series except
a 0.07 ms lower p = 0.02 point under `auto`** (`bench/base_slope.py`; `bench/results/base_slope.json`;
breakdown files
`bench/results/stage2_breakdown_0.5b_example0_p{0.02,0.05,0.1,0.2,0.5}_auto_normal.json`,
`bench/results/stage2_breakdown_{0.5b,1.5b,3b}_example0_p{0.02,0.2,0.5}_cudnn_normal.json`;
timing files
`bench/results/timing_0.5b_n1_p{0.02,0.05,0.1,0.2,0.5}_auto_normal.json`,
`bench/results/timing_{0.5b,1.5b,3b}_n1_p{0.02,0.2,0.5}_cudnn_normal.json`;
runs and commands as in the three breakdown-sweep sections above).  The
earlier base accounting (`bench/slope_decomp.py`, section above) inferred
the base as the normal-speed whole-call slope minus the probe's bare-op
attention marginal and put it at 0.72–0.90 of the rows price in all twelve
cells.  The normal-speed same-session breakdowns now stored let the base be
measured directly: the base is `replica_total` minus the `attention`
segment.  The point values (per point, slopes, jumps) are differences of
the stored summary means (`replica_total.mean_ms − attention.mean_ms`);
the SEs come from the per-repeat differences of the two stored 2-dp sample
lists (replica sample minus attention sample; the seven stage-segment
samples sum to within 0.02 ms of the replica sample in these files).  Four
series, one session each on 1 Jan 2027, Musique example 0, C = 6,005,
Q = 45, 2 warm-ups, 20 repeats, forward p order: 0.5B cuDNN (03:57–03:58,
full prefill 113.22–113.97 ms, stored 1-minute load average 4.46–4.95 =
loadavg[0], arrays to 6.24), 0.5B `auto` (05:01–05:03, 113.49–114.53 ms,
5.11–6.23, arrays to 6.65), 1.5B cuDNN (03:58–03:59, 325.32–327.14 ms,
4.95–6.11, arrays to 6.16) and 3B cuDNN (03:16–03:19, 657.27–664.22 ms,
5.26–6.11, arrays to 6.11).  The rows price is the one of `slope_decomp.py`: the analytic
rows of 1,000 selected tokens ((L − 1) × 1000 for CacheBlend, L × 1000 for
ProphetKV, over L × (C + Q) full rows: 24 / 28 / 36 × 6,050) priced at the
model's six-file normal-sweep mean full prefill (114.35 / 328.79 /
668.86 ms), i.e. 18.11 / 18.90 (0.5B), 52.40 / 54.35 (1.5B) and 107.48 /
110.56 (3B) ms per 1,000 selected tokens (CacheBlend / ProphetKV).  Base
slopes (ms per 1,000 selected tokens; within-run SEs; low 120 → 1,201,
dn = 1.081 thousand; high 1,201 → 3,002, dn = 1.801 thousand):

| series | base low ± SE | base high ± SE | base jump ± SE | replica-total jump ± SE | base / replica (low / high) | base / rows price, low (CB / PKV) | base / rows price, high (CB / PKV) |
|---|---:|---:|---:|---:|---:|---:|---:|
| 0.5B cuDNN | 12.44 ± 0.27 | 13.58 ± 0.32 | +1.14 ± 0.51 | +8.11 ± 0.94 | 0.86 / 0.60 | 0.687 / 0.658 | 0.750 / 0.719 |
| 0.5B `auto` | 12.53 ± 0.26 | 13.64 ± 0.37 | +1.11 ± 0.53 | +4.73 ± 0.96 | 0.70 / 0.60 | 0.692 / 0.663 | 0.753 / 0.721 |
| 1.5B cuDNN | 41.02 ± 0.52 | 43.77 ± 0.62 | +2.75 ± 0.97 | +9.82 ± 1.43 | 0.77 / 0.69 | 0.783 / 0.755 | 0.835 / 0.805 |
| 3B cuDNN | 88.09 ± 1.47 | 87.48 ± 1.05 | −0.61 ± 2.41 | +0.74 ± 3.47 | 0.75 / 0.74 | 0.820 / 0.797 | 0.814 / 0.791 |

Composition of the base (stage slope ms/1k and share of the base, low /
high range): MLP 10.19 / 11.02 (82 % / 81 %), q/k/v + RoPE 1.53 / 1.77
(12 % / 13 %), o_proj 0.57 / 0.70 (5 % / 5 %) at 0.5B cuDNN; 10.20 / 11.07
(81 % / 81 %), 1.56 / 1.77 (12 % / 13 %), 0.57 / 0.70 (5 % / 5 %) at 0.5B
`auto`; 34.97 / 36.80 (85 % / 84 %), 4.06 / 4.68 (10 % / 11 %), 1.83 / 2.13
(4 % / 5 %) at 1.5B; 74.42 / 74.50 (84 % / 85 %), 8.69 / 8.62 (10 % / 10 %),
4.70 / 4.23 (5 % / 5 %) at 3B.  Setup, KV scatter and lm_head together are
0.08–0.26 ms/1k (2 % or less; the sum of the unrounded stage slopes).
The adjacent-point base slopes of the 0.5B `auto` series are 11.89 ± 0.14,
11.67 ± 0.16, 13.14 ± 0.47 and 13.64 ± 0.37
ms/1k at p = 0.02 → 0.05, 0.05 → 0.1, 0.1 → 0.2 and 0.2 → 0.5.

Measured base against the inferred base of `slope_decomp.json` (ms/1k;
CacheBlend / ProphetKV):

| series | inferred low | measured − inferred, low | inferred high | measured − inferred, high |
|---|---:|---:|---:|---:|
| 0.5B cuDNN | 12.96 / 15.12 | −0.52 / −2.68 | 15.00 / 15.89 | −1.42 / −2.31 |
| 1.5B cuDNN | 44.62 / 45.49 | −3.60 / −4.47 | 46.54 / 48.79 | −2.77 / −5.02 |
| 3B cuDNN | 95.48 / 98.47 | −7.39 / −10.38 | 92.51 / 95.60 | −5.03 / −8.12 |

Reading:

* Measured directly, the non-attention base is 0.658–0.835 of the rows
  price in all sixteen cells (four series × two ranges × two rows-price
  rules; the 12 forced-cuDNN cells 0.658–0.835, the four `auto` cells
  0.663–0.753): the rows price overstates the measured base by 1.20–1.52×
  (0.5B 1.33–1.52×, 1.5B 1.20–1.32×, 3B 1.22–1.26×).  The rows price is the
  dense full-prefill time per token-row: it bundles every stage of the
  full prefill, its dense attention included (a full-prefill row attends
  over the whole context), whereas the Stage II base excludes attention by
  construction.  How much of the 1.20–1.52× is that attention share is not
  measured here — no normal-speed full-prefill stage timing is stored — so
  what this section establishes is the measured base itself, not the cause
  of the gap.
* The base rises much less than attention.  Its high-minus-low jump is
  +1.14 ± 0.51 (t 2.21) ms/1k at 0.5B cuDNN, +1.11 ± 0.53 (t 2.08) at 0.5B
  `auto`, +2.75 ± 0.97 (t 2.84) at 1.5B and −0.61 ± 2.41 (t −0.25, not
  resolved) at 3B — 14 %, 23 % and 28 % of the replica-total jump at
  0.5B cuDNN, 0.5B `auto` and 1.5B (the attention jump is the rest:
  +6.97 ± 0.42, +3.62 ± 0.43, +7.07 ± 0.46).  In relative terms the base
  rises 9.2 % (0.5B cuDNN), 8.9 % (0.5B `auto`) and 6.7 % (1.5B) from its
  low-range slope; the per-repeat median jumps are +1.70 / +1.32 / +2.67 /
  +2.92 ms/1k (0.5B cuDNN / 0.5B `auto` / 1.5B / 3B).
* Composition: the base is the MLP (81–85 % of it in every series and
  range), then q/k/v + RoPE (10–13 %), o_proj (4.5–5.3 %); setup, KV
  scatter and lm_head together are 2 % or less.  The base's own rise sits
  in the same stages: MLP +0.84 ± 0.37, q/k/v +0.24 ± 0.09 and o_proj
  +0.13 ± 0.03 at 0.5B cuDNN (MLP +0.86 ± 0.39, q/k/v +0.21 ± 0.09, o_proj
  +0.13 ± 0.03 at 0.5B `auto`).
* The kernel switch and the base: comparing the `auto` and cuDNN 0.5B
  series at the same p (different sessions: 03:57 against 05:01), the base
  is 0.07 ms lower under `auto` at p = 0.02 (5.71 against 5.78 ms; −0.07 ±
  0.03 ms, t −2.59, about 1.2 % of the base) and differs by +0.02 ± 0.41 ms
  at p = 0.2 (19.25 against 19.23) and +0.12 ± 0.78 ms at p = 0.5 (43.81
  against 43.69), neither resolved.  The base slopes differ by +0.083 ±
  0.376 ms/1k (low: 12.525 against 12.442, unrounded) and +0.056 ± 0.489
  (high: 13.637 against 13.581) and the base jumps by −0.028 ± 0.741 ms/1k:
  no base-slope or base-jump change is resolved there ("no change is
  resolved" is the claim, not equality).  The replica totals differ by
  −3.68 / +0.05 /
  +0.18 ms at the same p, so the p = 0.02 replica-total difference is
  almost all attention (−3.61 ms, 98 %); the whole-call timing pairs of
  the normal-speed low-p kernel section above give the same sign and size
  for the whole call at p = 0.02 (−3.46 / −3.70 ms default minus cuDNN):
  the whole call is not unchanged at the low shapes.
* Against the inferred base: the directly measured base is lower than the
  `slope_decomp.py` inferred base in all twelve cells, by −0.52 to
  −10.38 ms/1k.  The inferred base subtracts the probe's bare-op marginal
  (0.64–29.78 ms/1k) from the whole-call normal-sweep slope; the breakdown
  attention segment it should remove is larger than that marginal in every
  cell (by 1.26–5.65 ms/1k), less the small timing-minus-breakdown slope
  difference.  For example at 0.5B CacheBlend low: inferred 12.96 = timing
  slope 13.60 − probe marginal 0.64; measured 12.44 = replica slope 14.46
  − attention segment 2.02; the 0.52 gap is (2.02 − 0.64) + (13.60 −
  14.46).  The 0.72–0.90 figures of that accounting are therefore an
  upper bound on the base; the measured range is 0.66–0.84.
* Limits.  Four series from three sessions on one night (1 Jan 2027);
  base samples are the differences of two stored 2-dp sample lists
  (replica sample minus attention sample; the segment sum differs from the
  replica sample by at most 0.02 ms per repeat); within-run SEs only; the
  rows price uses the six-file normal-sweep mean full prefill that
  `slope_decomp.py` used (the `auto` session's own five full values average
  114.00 ms, 0.3 % below it); one example per series, one GPU, 20 repeats
  after 2 warm-ups; same HF reference engine, not a serving stack.
  Differences, t values and percentages are computed from unrounded
  summary values, so a quoted difference can differ by 0.01 from the
  difference of two displayed 2-dp operands (the 2-dp slope columns round
  12.525 to 12.53 and 12.442 to 12.44; their difference is +0.083).

**0.5B low-p kernel pairs on a calmer session: the default kernel's win
below the row-adaptive switch reproduces (p = 0.02 and 0.05 faster, p = 0.1
slower; still the loaded profile)** (`bench/lowp_kernel_pairs.py`;
`bench/results/lowp_kernel_pairs_0.5b.json`; timing files
`bench/results/timing_0.5b_n1_p{0.02,0.05,0.1}_lowp_{cudnn,default}.json`;
`bench/timing.py --model Qwen/Qwen2.5-0.5B-Instruct --dataset
../ref/cacheblend-ref/inputs/musique_s.json --n 1 --start 0 --modes
full,cacheblend,prophetkv --warmups 2 --repeats 20 --p {0.02,0.05,0.1}
--masked-attention {cudnn,default}`).  Six runs 05:10:19–05:11:48 on
30 Dec 2026 (stored timestamps; `--masked-attention cudnn` first, then
`default`, back to back per p), Musique example 0, C = 6,005, Q = 45,
24 layers; stored 1-minute load average at run start 4.49–8.13, full
prefill 153.39–155.42 ms against the normal-speed 114.35 ms (1.34–1.36×,
still the loaded profile).  Paired default-minus-cuDNN difference per p
(means; difference of the two runs' per-example mode medians,
`examples[0].modes.<rule>.median_ms`, in parentheses) and the cuDNN /
default ratio:

| p | selected | cuDNN CB / PKV ms | default CB / PKV ms | difference CB / PKV ms | median diff CB / PKV | ratio CB / PKV |
|---:|---:|---:|---:|---:|---:|---:|
| 0.02 | 120 | 27.77 / 32.21 | 21.77 / 29.48 | −6.00 / −2.73 | −6.06 / −2.72 | 1.2756 / 1.0926 |
| 0.05 | 300 | 29.01 / 38.48 | 28.32 / 37.78 | −0.69 / −0.70 | −0.66 / −0.50 | 1.0244 / 1.0185 |
| 0.1 | 600 | 36.77 / 48.93 | 40.90 / 50.54 | +4.13 / +1.61 | +3.03 / +4.29 | 0.8990 / 0.9681 |

Reading:

* Below the switch the default kernel wins: at p = 0.02 (120 selected
  tokens, R = 165 rows) default is 6.00 ms (CacheBlend) and 2.73 ms
  (ProphetKV) faster than cuDNN (medians −6.06 / −2.72); at p = 0.05 (300
  selected, R = 345 rows) by 0.69 / 0.70 ms (medians −0.66 / −0.50).
  Above it, at p = 0.1 (600 selected, R = 645 rows), default is 4.13 /
  1.61 ms slower (medians +3.03 / +4.29).  The sign flips between p = 0.05
  and p = 0.1, as the row-adaptive switch (default at R ≤ 400) assumes.
* Against the earlier pair checks: the normal-speed p = 0.02 pair of
  round 35 (auto then chose cuDNN below the switch) gave −3.46 / −3.70 ms
  (full 115.80 / 116.43 ms); round 36, a loaded session too (full
  155.62–156.64 ms), gave −0.85 / −0.96 at p = 0.05 and +4.32 / +3.49 at
  p = 0.1.  This session agrees with those signs at all three p.  The
  post-switch check of round 38 at p = 0.02 (`default_ref` minus
  `auto_rowswitch`, both the default kernel at R = 165) is +0.06 / +0.71
  ms — a same-session noise floor, not a kernel comparison.  This
  session's stored 1-minute load average at the six run starts is
  4.49–8.13.
* Two-point slopes over the endpoints p = 0.02 → 0.1 (120 → 600
  selected): cuDNN 18.75 / 34.83 ms/1k (CB / PKV), default 39.85 / 43.88,
  difference +21.10 / +9.04 ms/1k (the difference of the two kernel
  slopes; the p = 0.05 point is not in the slope).  The kernel probe's
  low rows (165 → 600 rows, 120 → 555 selected) predict a
  default-minus-cuDNN slope of +12.69 ms/1k (cuDNN 2.21, default 14.90),
  between the two rules' measured values.
* Spikes.  In the p = 0.05 and p = 0.1 runs the last samples are elevated
  in both kernels (p = 0.05 ProphetKV: cuDNN 40.46, 45.95, 49.95 ms and
  default 38.84, 43.99, 49.81; p = 0.1 CacheBlend: cuDNN 38.03, 42.72,
  47.39 and default 49.31, 51.68, 52.63): the medians are the robustness
  view and agree with the means in sign in all six cells (p = 0.02 within
  0.06 ms of the means).
* Limits.  Still the loaded profile (full 1.34–1.36× normal; no
  normal-speed session of this pair); one run per (p, kernel) of 20 timed
  calls after 2 warm-ups; the load rose during the session (1-minute
  load average 4.64 at the first start to 8.13 at the last); the probe is
  a separate stored session; same HF reference engine, not a serving
  stack.

**0.5B low-p kernel pairs in a near-normal-speed session: the default
kernel's win below the row-adaptive switch holds in all three interleaved
pairs; above it ProphetKV's cuDNN win replicates, CacheBlend's does not**
(`bench/normal_kernel_pairs.py`; `bench/results/normal_kernel_pairs_0.5b.json`;
timing files
`bench/results/timing_0.5b_n1_p{0.02,0.05,0.1}_normalpair_{cudnn,default}_r{1,2,3}.json`;
`bench/timing.py --model Qwen/Qwen2.5-0.5B-Instruct --dataset
../ref/cacheblend-ref/inputs/musique_s.json --n 1 --start 0 --modes
full,cacheblend,prophetkv --warmups 2 --repeats 20 --p {0.02,0.05,0.1}
--masked-attention {cudnn,default}`).  Musique example 0, C = 6,005,
Q = 45, 24 layers; 18 runs, stored timestamps 00:57:33–01:02:08 on
1 Jan 2027: per p three back-to-back pairs, r1 cuDNN then default, r2
default then cuDNN, r3 cuDNN then default.  Stored 1-minute load average at
the run starts 8.52–11.54; full prefill 120.28–125.67 ms = 1.052–1.099×
the normal-speed 114.35 ms (unlike the loaded `lowp_kernel_pairs_0.5b.json`
session, 153.39–155.42 ms).  Paired
default-minus-cuDNN difference of each pair's summary `mean_ms`
(CacheBlend / ProphetKV):

| p | selected | CacheBlend ms (r1 / r2 / r3) | mean | ProphetKV ms (r1 / r2 / r3) | mean |
|---:|---:|---|---:|---|---:|
| 0.02 | 120 | −6.50 / −4.68 / −9.26 | −6.81 | −2.53 / −4.43 / −3.68 | −3.55 |
| 0.05 | 300 | −1.65 / −3.62 / −4.21 | −3.16 | −0.95 / −3.24 / −1.85 | −2.01 |
| 0.1 | 600 | +1.65 / −4.87 / −3.94 | −2.39 | +2.90 / +3.88 / +1.81 | +2.86 |

Reading:

* Below the switch (R = 165 and R = 345 rows) the default kernel is faster
  in all three pairs for both rules: means −6.81 / −3.55 ms at p = 0.02
  and −3.16 / −2.01 ms at p = 0.05.  The medians agree in sign in every
  pair (means of the per-round median differences −7.44 / −3.52 and
  −3.07 / −1.88 ms).  That replicates the loaded
  `lowp_kernel_pairs_0.5b.json` session (−6.00 / −2.73 and −0.69 / −0.70
  ms) and the pre-switch p = 0.02 pair of round 35 (−3.46 / −3.70 ms,
  full 115.80 / 116.43 ms).  The p = 0.05 default win is larger here than
  in either loaded pair (−0.69 / −0.70 in that session, −0.85 / −0.96 in
  round 36).
* Above the switch (R = 645 rows, p = 0.1) ProphetKV's cuDNN win replicates
  in all three pairs: default is +2.90 / +3.88 / +1.81 ms slower (mean
  +2.86; median differences +2.11 / +3.34 / +1.10, mean +2.18), against
  +1.61 ms in that session and +3.49 ms in round 36.  CacheBlend at p = 0.1
  does not replicate: +1.65, −4.87, −3.94 ms (mean −2.39; median
  differences +1.26 / −6.46 / −5.38).  In this session the per-call
  CacheBlend samples at p = 0.1 fall into two levels inside a single run
  in the cuDNN runs (about 30–34 ms and 37–44 ms); the default-kernel runs
  are less clean (32–46 ms, with samples at 35–36.4 ms), so that cell
  carries no usable signal either way; the switch choice at p = 0.1
  (cuDNN) is supported here by the ProphetKV rule only.
* Session.  Full prefill 120.28–125.67 ms sits between the normal-speed
  pairs of round 35 (115.80–116.43 ms) and the loaded profile (152–155 ms):
  near-normal speed (1.052–1.099× the 114.35 ms normal); its three pairs
  per p have a wider spread of paired differences (p = 0.02 CacheBlend
  −6.50 to −9.26 ms) than the single pair per p of that session, so the
  sign is read from the per-p list rather than one pair.
* Limits.  One run per (p, kernel, round) of 20 timed calls after 2
  warm-ups; one example; no `auto` rows in this set (the row-adaptive
  equality checks are stored in rounds 38 and 45); same HF reference
  engine, not a serving stack.

**0.5B low-p kernel pairs in a normal-speed session (full 113.15–116.05 ms):
the default kernel's win below the row-adaptive switch and cuDNN's above it
hold in all three interleaved pairs for both rules** (`bench/normal_kernel_pairs.py
--suffix normalspeed`; `bench/results/normal_kernel_pairs_0.5b_normalspeed.json`;
timing files
`bench/results/timing_0.5b_n1_p{0.02,0.05,0.1}_normalspeed_{cudnn,default}_r{1,2,3}.json`;
`bench/timing.py --model Qwen/Qwen2.5-0.5B-Instruct --dataset
../ref/cacheblend-ref/inputs/musique_s.json --n 1 --start 0 --modes
full,cacheblend,prophetkv --warmups 2 --repeats 20 --p {0.02,0.05,0.1}
--masked-attention {cudnn,default}`).  Musique example 0, C = 6,005,
Q = 45, 24 layers; 18 runs, stored timestamps 02:25:06–02:29:21 on
1 Jan 2027, in the planned order (per p: r1 cuDNN then default, r2 default
then cuDNN, r3 cuDNN then default); stored 1-minute load average at the run
starts 7.05–15.36 (15.36 at the first start, 7.24 at the last; minimum 7.05
at the 15th start);
full prefill 113.15–116.05 ms = 0.990–1.015× the normal-speed 114.35 ms —
the normal-speed class of round 35 (full 115.80 / 116.43 ms), unlike the
near-normal session of the previous section (120.28–125.67 ms) and the
loaded sessions (152–155 ms).  Paired default-minus-cuDNN difference of
each pair's summary `mean_ms` (CacheBlend / ProphetKV):

| p | selected | CacheBlend ms (r1 / r2 / r3) | mean | ProphetKV ms (r1 / r2 / r3) | mean |
|---:|---:|---|---:|---|---:|
| 0.02 | 120 | −3.44 / −3.49 / −3.44 | −3.46 | −3.66 / −3.73 / −3.70 | −3.70 |
| 0.05 | 300 | −1.44 / −1.40 / −1.37 | −1.40 | −1.40 / −1.43 / −1.23 | −1.35 |
| 0.1 | 600 | +2.20 / +2.13 / +2.15 | +2.16 | +2.53 / +2.59 / +2.63 | +2.58 |

Reading:

* Every one of the 18 pair comparisons has the sign the row-adaptive switch
  assumes: default faster at p = 0.02 (−3.46 / −3.70 ms mean) and p = 0.05
  (−1.40 / −1.35) for CacheBlend / ProphetKV, cuDNN faster at p = 0.1
  (+2.16 / +2.58).  The per-round medians agree in sign in all 18 cells too
  (means of the per-round median differences −3.47 / −3.69, −1.36 / −1.38
  and +2.18 / +2.24 ms).  The spread is small: p = 0.02 CacheBlend −3.44 to
  −3.49 ms across the three pairs.
* The normal-speed p = 0.02 pair of round 35 gave −3.46 / −3.70 ms (full
  115.80 / 116.43 ms); this session reproduces it to 0.00 ms (−3.46 /
  −3.70).  The loaded `lowp_kernel_pairs_0.5b.json` session gave −6.00 /
  −2.73 at p = 0.02, −0.69 / −0.70 at p = 0.05 and +4.13 / +1.61 at
  p = 0.1 (round 36, loaded: −0.85 / −0.96 and +4.32 / +3.49).  The loaded
  sessions thus do not rescale the normal-speed differences uniformly:
  the loaded `lowp_kernel_pairs_0.5b.json` session overstates the
  CacheBlend difference at p = 0.02 and p = 0.1 (×1.73, ×1.91), understates
  ProphetKV at all three p (×0.74, ×0.52, ×0.62) and both rules at p = 0.05
  (×0.49, ×0.52), while round 36 (loaded) understates p = 0.05 for both
  rules (×0.61, ×0.71) and overstates p = 0.1 (×2.00, ×1.35); the sign
  pattern is the same in every loaded session.
* This session also answers the open CacheBlend cell of the near-normal
  section: at p = 0.1 CacheBlend is +2.20 / +2.13 / +2.15 ms slower on the
  default kernel (mean +2.16; cuDNN faster in all three pairs), so the
  mixed cell there is consistent with a session artifact, not a different
  kernel ranking.
* Limits.  One run per (p, kernel, round) of 20 timed calls after 2
  warm-ups; one example; no `auto` rows in this set; the load average fell
  during the session (first start 15.36, last 7.24; minimum 7.05); same HF
  reference
  engine, not a serving stack.

**Inside Stage II at p = 0.02: masked attention over the full context is the
largest stage (Musique example 0, current engine)**
(`bench/stage2_breakdown.py --model Qwen/Qwen2.5-{0.5B,1.5B,3B}-Instruct
--dataset ../ref/cacheblend-ref/inputs/musique_s.json --index 0 --p 0.02
--warmups 2 --repeats 10`;
`bench/results/stage2_breakdown_{0.5b,1.5b,3b}_example0_p0.02_cudnn.json`;
C = 6,005, Q = 45, 120 selected tokens, 24 / 28 / 36 layers; same replica as
the p = 0.2 breakdown above, whose JSONs are
`stage2_breakdown_{0.5b,1.5b,3b}_example0_cudnn.json`).  The replica's logits
are `torch.equal` to the engine's own `_partial_forward` logits on the same
T_p at all three sizes (max |Δ| 0.0).  Mean ms across 10 calls after 2
warm-ups at p = 0.02:

| stage | 0.5B ms | 1.5B ms | 3B ms |
|---|---:|---:|---:|
| attention (`_attend`, cuDNN masked) | 13.07 | 11.02 | 15.88 |
| MLP + post-attention norm + residual | 2.42 | 7.03 | 14.74 |
| q/k/v projections + input norm + RoPE | 1.52 | 2.16 | 3.29 |
| o_proj + residual | 0.35 | 0.58 | 1.14 |
| KV scatter (clone + index + cat) | 0.82 | 1.34 | 1.77 |
| setup (embed, mask, RoPE tables) | 0.38 | 0.37 | 0.44 |
| final norm + lm_head (last row) | 0.35 | 0.59 | 0.76 |
| replica total (sum of stages) | 18.91 | 23.09 | 38.02 |
| engine `_partial_forward` (one event pair) | 18.61 | 22.79 | 37.41 |

Change from the p = 0.2 breakdown above (1,201 → 120 selected tokens, same
tool and example; drop = p = 0.2 mean minus p = 0.02 mean):

| stage | drop 0.5B ms | drop 1.5B ms | drop 3B ms | share of the total drop, 0.5B / 1.5B / 3B |
|---|---:|---:|---:|---:|
| MLP + post-attention norm + residual | 10.67 | 37.82 | 82.71 | 73.1 / 65.0 / 62.6 % |
| attention (`_attend`, cuDNN masked) | 1.66 | 13.60 | 33.75 | 11.4 / 23.4 / 25.6 % |
| q/k/v projections + input norm + RoPE | 1.56 | 4.45 | 9.79 | 10.7 / 7.7 / 7.4 % |
| o_proj + residual | 0.58 | 2.00 | 5.22 | 4.0 / 3.4 / 4.0 % |
| setup (embed, mask, RoPE tables) | 0.07 | 0.10 | 0.26 | 0.5 / 0.2 / 0.2 % |
| KV scatter (clone + index + cat) | 0.05 | 0.16 | 0.27 | 0.3 / 0.3 / 0.2 % |
| final norm + lm_head (last row) | 0.00 | 0.01 | 0.05 | 0.0 / 0.0 / 0.0 % |
| replica total (sum of stages) | 14.59 | 58.14 | 132.04 | |

The 3B stage drops add to 132.05 ms, 0.01 above the replica-total row:
in the p = 0.2 3B JSON the stored stage means sum to 170.07 ms while the
stored `replica_total` is 170.06 ms.

Reading:

* At p = 0.02 the masked attention is the largest stage at every size:
  13.07 / 11.02 / 15.88 ms = 69.1 / 47.7 / 41.8 % of the replica total
  (44.0 / 30.3 / 29.2 % at p = 0.2).  MLP falls to 2.42 / 7.03 / 14.74 ms
  (12.8 / 30.4 / 38.8 %); attention + MLP are 81.9 / 78.2 / 80.5 % of the
  total and every other stage is at most 9.4 % (q/k/v 8.0 / 9.4 / 8.7 %).
  Attention still runs over all C + Q = 6,050 keys for 165 rows (120
  selected + 45 query): at 0.5B it barely falls when the rows are cut 7.6x
  (13.07 vs 14.73 ms), so there its cost is set mainly by the context
  width, not the row count; at 1.5B and 3B it drops 55.2 % and 68.0 %.
* Most of the Stage II drop from p = 0.2 to p = 0.02 is MLP
  (73.1 / 65.0 / 62.6 % of the 14.59 / 58.14 / 132.04 ms replica drop);
  attention is 11.4 / 23.4 / 25.6 %, q/k/v 10.7 / 7.7 / 7.4 %, o_proj
  4.0 / 3.4 / 4.0 %, and setup, KV scatter and lm_head together at most
  0.9 %.  Per 1,000 fewer selected tokens the replica total falls 13.5 /
  53.8 / 122.1 ms, of which MLP 9.9 / 35.0 / 76.5 ms, attention 1.5 /
  12.6 / 31.2 ms, q/k/v 1.4 / 4.1 / 9.1 ms and o_proj 0.5 / 1.9 / 4.8 ms.
  The engine's `_partial_forward` falls 14.40 / 58.12 / 129.55 ms (13.3 /
  53.8 / 119.8 ms per 1,000) — within 0.3 / 1.1 / 0.1 ms per 1,000 of the
  whole-call CacheBlend slope over the same two p points in the timing
  sweep (37.18 → 22.48, 93.97 → 34.67, 189.25 → 59.79 ms: 13.6 / 54.9 /
  119.8 ms per 1,000); the differences are taken from the stored summary means
  before display rounding.  The whole-call ProphetKV slope over those two
  points is 15.8 / 56.1 / 123.5 ms per 1,000, 2.5 / 2.3 / 3.6 ms above the
  engine `_partial_forward` slope (also computed before display rounding)
  — the Stage I
  + selection cost does not depend on p, so the two come from separate
  runs (the timing sweep and this breakdown).
* The replica total exceeds the engine `_partial_forward` by 0.30 / 0.30 /
  0.61 ms (+1.6 / +1.3 / +1.6 %) at p = 0.02 (event overhead; +0.49 / +0.32
  / +3.10 ms at p = 0.2, where the 3B run was noisy).  The 10 replica
  totals are tight at this p (18.82–19.01, 22.97–23.17, 37.63–38.44 ms),
  with no slow repeat.
* Cross-check against the sweep: the timing sweep's ProphetKV call at
  p = 0.02 is 28.70 / 44.89 / 76.47 ms; minus this run's Stage II
  `_partial_forward` (18.61 / 22.79 / 37.41 ms) it leaves 10.09 / 22.10 /
  39.06 ms for Stage I plus selection, against `query_pass` + select
  13.04 / 21.59 / 37.03 ms from the stage profile at p = 0.2 (the Stage I
  cost does not depend on p).  The assembled sum (engine `_partial_forward`
  + stage-profile `query_pass` + select: 31.65 / 44.38 / 74.44 ms) is
  +10.3 / −1.1 / −2.7 % relative to the whole call; the pieces come from
  three separate runs.
* The CacheBlend call is not this path: `cacheblend` prefills the full
  prompt through check layer 1, scores HKVD over the context and then runs
  `_partial_forward` from layer 2; its p = 0.02 time in the timing sweep
  (22.48 / 34.67 / 59.79 ms) is 3.57 / 11.58 / 21.77 ms above the Stage II
  replica total (18.91 / 23.09 / 38.02 ms).
* Scope: one example, 10 repeats, one GPU; relative numbers inside this
  engine (same caveat as the timing table above).

**How the Stage II masked attention scales with rows and context width
at 0.5B, 1.5B and 3B (kernel-level probe, Musique example 0 shapes)**
(`bench/masked_attn_scaling.py --models
Qwen/Qwen2.5-0.5B-Instruct,Qwen/Qwen2.5-1.5B-Instruct,Qwen/Qwen2.5-3B-Instruct
--dataset ../ref/cacheblend-ref/inputs/musique_s.json --index 0 --out
bench/results/masked_attn_scaling.json`;
`bench/results/masked_attn_scaling.json`; torch 2.12.1+cu130, RTX 5080
Laptop GPU, bf16, Q = 45 query rows, 3 warm-ups, 10 timed calls per shape,
seed 0).  One layer's masked SDPA call on random q/k/v of each model's real
head shape (14 × 64 at 0.5B, 12 × 128 at 1.5B, 16 × 128 at 3B; K/V repeated
to the full head count first as `_attend` does) with the `_partial_forward`
mask `allow[i, j] = col_pos[j] <= row_pos[i]` over C context columns + the
45 query columns.  Grid: C = 1,500 / 3,000 / 6,005 context keys × R = 45 /
165 / 600 / 1,246 / 3,047 rows (0 / 120 / 555 / 1,201 / 3,002 selected
context tokens + the 45 query rows; a pair with more selected tokens than C
is skipped).  The grid mask takes the selected positions as a uniform random
sample of the context; the engine's real mask on Musique example 0 is
measured separately below.  At the time of this probe cuDNN was the
kernel that `masked_attention="auto"` took
(`bench/results/timing_*_default_attn.json` against the cuDNN run; since
the row-adaptive change below, `"auto"` uses the default kernel for the
0.5B head shape at R ≤ 400 rows, the small-R rows here); the
default-kernel rows are the plain
`scaled_dot_product_attention` call that `masked_attention="default"` runs.
Mean ms per layer, cuDNN kernel:

| model | rows R | C = 1,500 | C = 3,000 | C = 6,005 |
|---|---:|---:|---:|---:|
| Qwen2.5-0.5B | 45 | 0.16 | 0.28 | 0.45 |
| Qwen2.5-0.5B | 165 | 0.17 | 0.29 | 0.52 |
| Qwen2.5-0.5B | 600 | 0.19 | 0.34 | 0.56 |
| Qwen2.5-0.5B | 1,246 | 0.20 | 0.34 | 0.55 |
| Qwen2.5-0.5B | 3,047 | — | — | 1.13 |
| Qwen2.5-1.5B | 45 | 0.12 | 0.19 | 0.34 |
| Qwen2.5-1.5B | 165 | 0.12 | 0.20 | 0.34 |
| Qwen2.5-1.5B | 600 | 0.12 | 0.20 | 0.35 |
| Qwen2.5-1.5B | 1,246 | 0.28 | 0.48 | 0.75 |
| Qwen2.5-1.5B | 3,047 | — | — | 1.86 |
| Qwen2.5-3B | 45 | 0.11 | 0.19 | 0.34 |
| Qwen2.5-3B | 165 | 0.12 | 0.20 | 0.34 |
| Qwen2.5-3B | 600 | 0.21 | 0.37 | 0.68 |
| Qwen2.5-3B | 1,246 | 0.38 | 0.68 | 1.09 |
| Qwen2.5-3B | 3,047 | — | — | 2.58 |

Mean ms per layer, default SDPA kernel:

| model | rows R | C = 1,500 | C = 3,000 | C = 6,005 |
|---|---:|---:|---:|---:|
| Qwen2.5-0.5B | 45 | 0.11 | 0.19 | 0.36 |
| Qwen2.5-0.5B | 165 | 0.12 | 0.20 | 0.36 |
| Qwen2.5-0.5B | 600 | 0.18 | 0.33 | 0.63 |
| Qwen2.5-0.5B | 1,246 | 0.28 | 0.53 | 1.03 |
| Qwen2.5-0.5B | 3,047 | — | — | 2.35 |
| Qwen2.5-1.5B | 45 | 0.14 | 0.24 | 0.45 |
| Qwen2.5-1.5B | 165 | 0.14 | 0.25 | 0.46 |
| Qwen2.5-1.5B | 600 | 0.26 | 0.47 | 0.91 |
| Qwen2.5-1.5B | 1,246 | 0.49 | 0.91 | 1.84 |
| Qwen2.5-1.5B | 3,047 | — | — | 4.65 |
| Qwen2.5-3B | 45 | 0.14 | 0.24 | 0.46 |
| Qwen2.5-3B | 165 | 0.14 | 0.24 | 0.46 |
| Qwen2.5-3B | 600 | 0.37 | 0.68 | 1.34 |
| Qwen2.5-3B | 1,246 | 0.72 | 1.35 | 2.70 |
| Qwen2.5-3B | 3,047 | — | — | 5.97 |

Real selection masks of the engine (Musique example 0, `select_top_p` on the
fused 0.5B / 1.5B / 3B `query_pass` alphas) against the uniform-mask grid at
the same (C = 6,005, R) shape:

| model | p | rows R | allowed, real mask | allowed, grid | mean selected position | cuDNN real ms | cuDNN grid ms | default real ms |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Qwen2.5-0.5B | 0.02 | 165 | 0.8101 | 0.6317 | 4,477.6 | 0.52 | 0.52 | 0.37 |
| Qwen2.5-0.5B | 0.2 | 1,246 | 0.7036 | 0.5127 | 4,189.7 | 0.55 | 0.55 | 1.03 |
| Qwen2.5-1.5B | 0.02 | 165 | 0.7067 | 0.6317 | 3,617.2 | 0.38 | 0.34 | 0.50 |
| Qwen2.5-1.5B | 0.2 | 1,246 | 0.6854 | 0.5127 | 4,075.1 | 0.77 | 0.75 | 1.84 |
| Qwen2.5-3B | 0.02 | 165 | 0.6733 | 0.6317 | 3,339.4 | 0.39 | 0.34 | 0.53 |
| Qwen2.5-3B | 0.2 | 1,246 | 0.6620 | 0.5127 | 3,928.3 | 1.22 | 1.09 | 2.73 |

Reading:

* Context-width part. At fixed rows the cuDNN time scales with C: at R = 165 it goes 0.17 / 0.12 / 0.12 → 0.29 / 0.20 / 0.20 → 0.52 / 0.34 / 0.34 ms from C = 1,500 to 3,000 to 6,005 — 0.078 / 0.049 / 0.049 ms per 1,000 context keys at 0.5B / 1.5B / 3B (from the 1,500 → 6,005 endpoints; the R = 45 rows give 0.064 / 0.049 / 0.051). The 45 query rows alone (R = 45, 0 selected) already cost 0.45 / 0.34 / 0.34 ms at C = 6,005 — 86.5 / 100.0 / 100.0 % of the R = 165 time — so the 120 selected rows of p = 0.02 add only +0.07 / +0.00 / +0.00 ms. At small rows the op is a function of the context width almost alone.
* Row-count part. At C = 6,005 the time changes little over a wide row range: at 0.5B 0.45 / 0.52 / 0.56 / 0.55 ms for R = 45 / 165 / 600 / 1,246 (0.11 ms over 27.7x the rows) and at 1.5B 0.34 / 0.34 / 0.35 ms for R = 45 / 165 / 600, then grows: from R = 165 to 3,047 the marginal slope is 0.21 / 0.53 / 0.78 ms per 1,000 rows at 0.5B / 1.5B / 3B (0.52 / 0.34 / 0.34 → 1.13 / 1.86 / 2.58 ms); over R = 1,246 → 3,047 it is 0.32 / 0.62 / 0.83 ms per 1,000 rows. The allowed (row, key) pairs grow 0.27 / 0.63 / 1.93 / 3.86 / 9.18 M over the five row counts (C = 6,005, grid mask), yet 1.5B moves 0.34 → 0.35 ms from R = 45 to 600 (7x the pairs): the cost is step-like in the shape, not a per-pair rate. Weighted by heads × head_dim the throughput is the same at R = 3,047 (8.2 / 14.1 / 18.8 G of allowed pairs × head_dim in 1.13 / 1.86 / 2.58 ms = 7.3 / 7.6 / 7.3 G per ms), but at R = 165 the 0.5B op is slower than the two larger models despite less work (1.1 / 2.8 / 3.8 G per ms): a kernel overhead at the small-row 0.5B shape.
* The real masks are denser than uniform. The engine's top-p selection biases towards later context positions: at p = 0.02 the mean selected position is 4,477.6 / 3,617.2 / 3,339.4 out of 6,005 (allowed fraction 0.8101 / 0.7067 / 0.6733 against the grid's 0.6317 / 0.6317 / 0.6317), and at p = 0.2 it is 4,189.7 / 4,075.1 / 3,928.3 (0.7036 / 0.6854 / 0.6620 against 0.5127 / 0.5127 / 0.5127).  The same op with those real masks costs 0.52 / 0.38 / 0.39 ms at p = 0.02 and 0.55 / 0.77 / 1.22 ms at p = 0.2 — +0.00 / +0.04 / +0.05 and +0.00 / +0.02 / +0.13 ms against the uniform-mask grid at the same shape (default kernel at p = 0.02: 0.37 / 0.50 / 0.53 ms; p = 0.2: 1.03 / 1.84 / 2.73 ms). The density changes the time by at most 0.13 ms per layer and leaves the shape dependence unchanged.
* Cross-check against the engine breakdown. Per-layer op × layers (24 / 28 / 36) with the real masks gives 12.48 / 10.64 / 14.04 ms at p = 0.02 and 13.20 / 21.56 / 43.92 ms at p = 0.2, which is 95.5 / 96.6 / 88.4 % and 89.6 / 87.6 / 88.5 % of the `stage2_breakdown` attention segment (13.07 / 11.02 / 15.88 and 14.73 / 24.62 / 49.63 ms); the remainder (0.02 / 0.01 / 0.05 and 0.06 / 0.11 / 0.16 ms per layer) is `_repeat_kv`, the out reshape and the event pair inside that segment, and the runs are from different sessions.  The row scaling matches: rows 1,246 → 165 cut the uniform-mask op 1.06 / 2.21 / 3.21x against the breakdown segment's 1.13 / 2.23 / 3.13x.
* Cheaper kernel. On the probe's grid the default SDPA kernel is faster than cuDNN by more than 0.01 ms only for the 0.5B shape at R = 45 or 165: at R = 165, C = 6,005 it is 0.36 vs 0.52 ms on the grid (0.69x; −0.16 ms per layer) and 0.37 vs 0.52 ms on the real p = 0.02 mask (−0.15 ms), at R = 45 0.36 vs 0.45 ms, and at C = 3,000 / 1,500 0.20 vs 0.29 and 0.12 vs 0.17 ms. If the attention segment scaled 1:1 with the op that is 3.6 ms over 24 layers on the real p = 0.02 mask — 28 % of the 13.07 ms attention segment and 19 % of the 18.91 ms Stage II replica total (3.8 ms on the grid) — and 2.2 / 2.2 / 1.2 ms at R = 45, C = 3,000, R = 165, C = 3,000 and R = 165, C = 1,500.  At 0.5B R = 600 the default kernel is 0.01 ms faster at C = 1,500 and 3,000 (0.18 vs 0.19, 0.33 vs 0.34 ms) and cuDNN wins at C = 6,005 (0.56 vs 0.63 ms); from R = 1,246 cuDNN wins at every C (default/cuDNN 1.87x at R = 1,246, 2.08x at R = 3,047).  At 1.5B and 3B cuDNN is faster at every shape, the default kernel being 1.17–2.60x slower (1.35x at R = 165, C = 6,005: 0.46 vs 0.34 ms).  The engine checks at 0.5B extend the default-kernel side to R = 345 (p = 0.05, faster by 0.85 / 0.96 ms) and find cuDNN faster at R = 645 (p = 0.1); the grid has cuDNN faster at R = 600 for C = 6,005 and from R = 1,246 at every C.
* Smaller context. At R = 165, cutting C from 6,005 to 3,000 cuts the cuDNN op to 0.56 / 0.59 / 0.59x (0.29 / 0.20 / 0.20 ms; −5.5 / −3.9 / −5.0 ms over the layers), and to C = 1,500 to 0.33 / 0.35 / 0.35x (−8.4 / −6.2 / −7.9 ms). At R = 1,246 the same halving (6,005 → 3,000) gives 0.62 / 0.64 / 0.62x (0.55 / 0.75 / 1.09 → 0.34 / 0.48 / 0.68 ms) and C = 1,500 gives 0.36 / 0.37 / 0.35x: the context-width term is present at every row count.
* Smaller p (fewer rows). From R = 1,246 to 165 at C = 6,005 the cuDNN op falls 0.03 / 0.41 / 0.75 ms per layer at 0.5B / 1.5B / 3B (0.7 / 11.5 / 27.0 ms over the layers); from R = 3,047 to 165 it falls 0.61 / 1.52 / 2.24 ms per layer (14.6 / 42.6 / 80.6 ms). At 0.5B the row part is hidden under a ~0.45 ms context-width floor at these row counts, which is why its attention barely falls from p = 0.2 to p = 0.02 in the breakdown while 1.5B and 3B fall by more than half.
* Agreement. cuDNN was deterministic on every shape (two calls `torch.equal`) and agrees with the default kernel to bf16 rounding (max |Δ| 0.0039).  The first cuDNN call on a new (R, S) shape at each model took 17.8–21.7 ms (108.2 ms once, 0.5B C = 1,500, R = 45) — the one-time plan build, paid per model since the head shape differs; the real-mask shapes reuse grid shapes, so their first call is warm.  The engine passes q as a non-contiguous [H, R, D] view (after `_qkv`'s transpose and `apply_rope`); timing the op with that layout (`bench/masked_attn_q_layout.py --models Qwen/Qwen2.5-0.5B-Instruct,Qwen/Qwen2.5-1.5B-Instruct,Qwen/Qwen2.5-3B-Instruct --out bench/results/masked_attn_q_layout.json`; `bench/results/masked_attn_q_layout.json`) differs from contiguous q by at most 0.01 ms per layer and gives `torch.equal` outputs, so the remainder above is not a q-layout effect.
* Scope: one synthetic op per layer, bf16, random q/k/v, fixed seed 0; real masks from Musique example 0 only; a kernel-level probe, not an end-to-end timing; the per-call times multiply the per-layer op by the layer count and assume the attention segment scales 1:1 with the op; derived differences and slopes subtract the stored 2-dp means and carry ±0.01 ms per layer of rounding (the 0.5B R = 1,246 → 165 drop is 0.025 ms per layer from the stored samples, 0.60 ms over 24 layers, against 0.03 ms / 0.7 ms from the stored means); one example, 10 repeats, one GPU.

**Engine check at 0.5B, p = 0.02: the default SDPA kernel is faster on
the whole call; cuDNN wins at p = 0.2** (`bench/timing.py --model
Qwen/Qwen2.5-0.5B-Instruct --dataset
../ref/cacheblend-ref/inputs/musique_s.json --n 1 --start 0 --modes
full,cacheblend,prophetkv --warmups 2 --repeats 20 --p 0.02` run with
`--masked-attention default` and with the engine default `auto` back to
back; `bench/results/timing_0.5b_n1_p0.02_auto.json`,
`bench/results/timing_0.5b_n1_p0.02_default_attn.json`; Musique example 0,
C = 6,005, Q = 45, 120 selected tokens, 20 samples per mode, auto then
default).  Mean ms per mode:

| mode | auto (cuDNN) ms | default ms | default − auto ms |
|---|---:|---:|---:|
| full prefill | 115.80 | 116.43 | +0.63 |
| CacheBlend | 22.61 | 19.15 | −3.46 |
| ProphetKV | 28.85 | 25.15 | −3.70 |

Reading: at p = 0.02 the default SDPA kernel is faster on the whole call by
3.46 ms for CacheBlend (0.85x of the cuDNN time) and
3.70 ms for ProphetKV (0.87x; 0.216x of full
against 0.249x with cuDNN).  The controls do not call the masked
attention and stay within 0.6 % (full 115.80 →
116.43 ms +0.5 %, chunk prefill
143.57 → 143.93 ms
+0.3 %), so the runs are a controlled comparison.  The saving
is close to the scaling probe's op × layers extrapolation at this shape —
3.6 ms from the real-mask op (0.52 vs 0.37 ms × 24 layers)
and 3.8 ms from the uniform grid (0.52 vs 0.36 ms) — but the match is
approximate: the controls drifted in the same direction (+0.63 ms full,
+0.36 ms chunk prefill, so the default run was slightly slower overall
and a drift-adjusted saving would be a little larger than the raw
3.46 / 3.70 ms), and CacheBlend runs 23 masked-attention layers (check
layer 1 and layers 2–23; ProphetKV 24) with an HKVD mask rather than the
probe's top-p mask.  At p = 0.2 the earlier n = 3 comparison found the
opposite sign (ProphetKV 45.07 ms with cuDNN against 56.64 ms on the default
kernel, the default 25.7 % slower), which matches the probe's crossover: at
the 1,246-row shape cuDNN is 1.87x faster, at 165 rows the default kernel is
0.69x the cuDNN time.  The same-session auto run is within 1.7 % of round
31's `timing_0.5b_n1_p0.02.json` auto run (full 115.80 vs
113.87, CacheBlend 22.61 vs
22.48, ProphetKV 28.85 vs
28.70, chunks 143.57 vs
141.27 ms).  Peak allocated memory is unchanged for
full and CacheBlend (1342.20 and
1318.70 MB); ProphetKV peaks
1.7 MB higher on the
default kernel (1171.00 vs
1169.30 MB).  No engine change was made by this measurement: the default
stayed `auto`, with a row- and model-dependent kernel choice a candidate
only — implemented later as the row-adaptive switch below.
* Scope: one example, one GPU, 20 repeats; relative numbers inside this
engine (same caveat as the timing table above).

**Engine check at 0.5B, p = 0.05 and p = 0.1: the default-kernel win ends
between the two** (`bench/timing.py --model Qwen/Qwen2.5-0.5B-Instruct
--dataset ../ref/cacheblend-ref/inputs/musique_s.json --n 1 --start 0
--modes full,cacheblend,prophetkv --warmups 2 --repeats 20 --p 0.05` and
`--p 0.1`, each run with the engine default `auto` then `--masked-attention
default` back to back; `bench/results/timing_0.5b_n1_p0.05_auto.json`,
`timing_0.5b_n1_p0.05_default_attn.json`, `timing_0.5b_n1_p0.1_auto.json`,
`timing_0.5b_n1_p0.1_default_attn.json`; Musique example 0, C = 6,005,
Q = 45, 300 / 600 selected tokens = 345 / 645 rows, 20 samples per mode; both
runs predate the row-adaptive change below, so `auto (cuDNN)` is the
kernel `auto` took then).
Mean ms per mode:

| p | mode | auto (cuDNN) ms | default ms | default − auto ms |
|---|---:|---:|---:|---:|
| 0.05 | full prefill | 155.62 | 155.89 | +0.27 |
| 0.05 | CacheBlend | 29.35 | 28.50 | −0.85 |
| 0.05 | ProphetKV | 39.49 | 38.53 | −0.96 |
| 0.1 | full prefill | 156.27 | 156.64 | +0.37 |
| 0.1 | CacheBlend | 37.23 | 41.55 | +4.32 |
| 0.1 | ProphetKV | 48.95 | 52.44 | +3.49 |

Reading: at p = 0.05 (345 rows) the default kernel is still faster on the
whole call, by 0.85 ms on CacheBlend (0.97x; −2.90 %) and 0.96 ms on
ProphetKV (0.98x; −2.43 %); at p = 0.1 (645 rows) cuDNN is faster again: the
default kernel is 4.32 ms slower on CacheBlend (1.12x) and 3.49 ms slower on
ProphetKV (1.07x). The controls stay within 0.8 % (full +0.17 / +0.24 %,
chunk prefill +0.73 / +0.04 %), so each auto/default pair is a controlled
comparison; the crossover at C = 6,005 lies between p = 0.05 and p = 0.1
(the probe's row grid bracketed it between R = 165 and 600). This session's
controls ran 35–38 % slower than round 31's auto runs (full 155.62 / 156.27
ms against 114.89 / 113.29; chunk prefill 192.84 / 193.81 against 142.06 /
140.84 ms) and the masked-attention modes 15–36 % slower (CacheBlend +15.46
/ +27.33 %, ProphetKV +24.57 / +36.31 % at p = 0.05 / 0.1): the machine was
loaded, so only the same-session pairs are compared. Peak allocated memory
is unchanged for full and CacheBlend (1342.20 and 1318.70 MB); ProphetKV
peaks 3.4 / 6.4 MB higher on the default kernel at p = 0.05 / 0.1 (1178.5 vs
1175.1, 1190.3 vs 1183.9 MB). With the p = 0.02 result (default faster by
3.46 / 3.70 ms) there is no single model-independent row threshold for a
kernel switch: at 0.5B the default kernel wins at p = 0.02 and p = 0.05 and
loses at p = 0.1 (and at p = 0.2, the earlier n = 3 run); the 1.5B and 3B
shapes showed no default-kernel win at any measured shape.
* Scope: one example, one GPU, 20 repeats, loaded machine; relative numbers
inside this session.

**Row-adaptive kernel in the engine: masked_attention="auto" uses the default
SDPA kernel for the 0.5B head shape at R ≤ 400 rows**
(`prophetkv/hf_engine.py`: `prefer_default_kernel(num_heads, num_kv_heads,
head_dim, rows)` is True when the head shape is (14, 2, 64) — Qwen2.5-0.5B —
and rows ≤ 400 (`DEFAULT_KERNEL_HEADS`, `DEFAULT_KERNEL_ROWS_MAX`);
`_cudnn_masked_usable` consults it; `masked_attention="default"` still
forces the default kernel everywhere). After the change, timed on GPU:
`bench/timing.py --model Qwen/Qwen2.5-0.5B-Instruct --dataset
../ref/cacheblend-ref/inputs/musique_s.json --n 1 --start 0 --modes
full,cacheblend,prophetkv --warmups 2 --repeats 20 --p 0.02 --out
bench/results/timing_0.5b_n1_p0.02_auto_rowswitch.json` and the same at `--p
0.05` / `--p 0.1` (`timing_0.5b_n1_p0.05_auto_rowswitch.json`,
`timing_0.5b_n1_p0.1_auto_rowswitch.json`), each paired with the
same-session `--masked-attention default` run
(`timing_0.5b_n1_p0.02_default_ref.json`,
`timing_0.5b_n1_p0.05_default_ref.json`,
`timing_0.5b_n1_p0.1_default_ref.json`); Musique example 0, C = 6,005, Q =
45, 20 samples per mode, loaded session (full ≈ 157 ms against ≈ 116 ms in
round 35). Mean ms per mode:

| p | rows R | run | full ms | CacheBlend ms | ProphetKV ms | ProphetKV peak MB |
|---:|---:|---|---:|---:|---:|---:|
| 0.02 | 165 | auto after the switch | 157.16 | 22.37 | 29.79 | 1171.0 |
| 0.02 | 165 | `--masked-attention default` | 157.73 | 22.43 | 30.50 | 1171.0 |
| 0.05 | 345 | auto after the switch | 157.84 | 28.98 | 39.26 | 1178.5 |
| 0.05 | 345 | `--masked-attention default` | 158.41 | 29.13 | 39.48 | 1178.5 |
| 0.1 | 645 | auto after the switch | 158.29 | 38.03 | 48.84 | 1183.9 |
| 0.1 | 645 | `--masked-attention default` | 158.78 | 42.32 | 52.15 | 1190.3 |

Reading:

* At R = 165 (p = 0.02) and R = 345 (p = 0.05) the post-change auto run lands on the same-session default-kernel run: CacheBlend −0.06 / −0.15 ms, ProphetKV −0.71 / −0.22 ms, while the controls are also lower in the auto pair (full −0.57 / −0.57 ms, chunk prefill −1.72 / −0.85 ms: the controls are lower in every auto run, consistent with the session drifting slightly upward during each pair), and the ProphetKV peak matches the default path (1171.0 / 1178.5 MB against 1169.3 / 1175.1 MB when cuDNN ran the op at these shapes in rounds 35 / 36). So auto now takes the default kernel at both shapes.
* At R = 645 (p = 0.1) the post-change auto run is 4.29 ms (CacheBlend) and 3.31 ms (ProphetKV) faster than the same-session default run (38.03 vs 42.32; 48.84 vs 52.15 ms) and peaks at 1183.9 instead of 1190.3 MB: cuDNN is still taken, with the same gap as round 36's back-to-back pair at this shape (4.32 / 3.49 ms).
* The expected gain is the one measured back-to-back in rounds 35–36: default faster by 3.46 / 3.70 ms at p = 0.02 (normal session) and 0.85 / 0.96 ms at p = 0.05; this session was loaded, so its absolute times do not measure the gain. Nothing changes for R > 400 or for the 1.5B / 3B head shapes (cuDNN faster at every measured shape); the threshold 400 sits between the measured default win at 345 rows and the cuDNN win at 645 rows.
* Scope: one example, one GPU, 20 repeats, loaded session; the auto and default runs of a pair are back to back in the same session.

**Forced-kernel pairs on the current engine at 0.5B, p = 0.05 and p = 0.1: the
crossover replicates in another loaded-profile session, and auto lands on
the kernel the row-adaptive rule names** (`bench/timing.py --model
Qwen/Qwen2.5-0.5B-Instruct --dataset ../ref/cacheblend-ref/inputs/musique_s.json
--n 1 --start 0 --modes full,cacheblend,prophetkv --warmups 2 --repeats 20 --p
0.05 --masked-attention {cudnn,default,auto}` and the same with `--p 0.1`;
`bench/results/timing_0.5b_n1_p{0.05,0.1}_kernel_{cudnn,default,auto}.json`;
Musique example 0, C = 6,005, Q = 45, R = 345 / 645 rows, 20 samples per mode;
at each p the three runs went cudnn, default, auto back to back).
`--masked-attention cudnn` tries the cuDNN kernel on every shape
(`masked_attention="cudnn"`, added for this check): after the row-adaptive
switch `auto` takes the default kernel at p = 0.05 (R = 345 ≤ 400) and cuDNN
at p = 0.1, so the cuDNN path at R = 345 can only be timed with the kernel
forced.  Mean ms per mode:

| p | run | full ms | CacheBlend ms | ProphetKV ms | chunks ms | R* CacheBlend | R* ProphetKV | ProphetKV peak MB |
|---:|---|---:|---:|---:|---:|---:|---:|---:|
| 0.05 | `--masked-attention cudnn` | 155.63 | 29.09 | 39.31 | 192.44 | 1.52 | 1.65 | 1175.1 |
| 0.05 | `--masked-attention default` | 155.70 | 28.54 | 37.98 | 193.70 | 1.52 | 1.65 | 1178.5 |
| 0.05 | `--masked-attention auto` | 156.25 | 28.63 | 38.13 | 194.22 | 1.52 | 1.64 | 1178.5 |
| 0.1 | `--masked-attention cudnn` | 156.51 | 37.46 | 48.89 | 194.30 | 1.63 | 1.81 | 1183.9 |
| 0.1 | `--masked-attention default` | 156.83 | 41.60 | 52.61 | 193.98 | 1.68 | 1.86 | 1190.3 |
| 0.1 | `--masked-attention auto` | 157.20 | 37.86 | 48.48 | 193.93 | 1.63 | 1.78 | 1183.9 |

Reading:

* Session: full prefill runs 155.63–157.20 ms, the loaded profile of rounds
  36 and 38 (155.62–158.78 ms), not the ~115 ms of round 35 — the machine
  was not at normal speed in this session either (load average 6–9 on 24
  cores during the runs).  This is therefore a replication of the round-36
  crossover in a new session with the kernel forced, not the normal-speed
  re-check; that re-check stays open.
* At p = 0.05 (R = 345) the default kernel is again faster: by 0.55 ms on
  CacheBlend (28.54 against 29.09 ms; 0.98x of the cuDNN time) and 1.33 ms
  on ProphetKV (37.98 against 39.31 ms; 0.97x); round 36 measured 0.85 /
  0.96 ms.  The controls move little (full +0.07 ms = +0.04 %, chunks
  +1.26 ms = +0.65 %), and the order of the pair (cudnn then default) puts
  that drift against the default run, so the saving is not a drift artefact.
* At p = 0.1 (R = 645) cuDNN is again faster: the default kernel is 4.14 ms
  slower on CacheBlend (41.60 against 37.46 ms; 1.11x the cuDNN time) and
  3.72 ms slower on ProphetKV (52.61 against 48.89 ms; 1.08x); round 36
  measured 4.32 / 3.49 ms.  Controls: full +0.32 ms (+0.20 %), chunks
  −0.32 ms (−0.16 %).
* auto lands on the kernel the row-adaptive rule names.  At p = 0.05 auto
  matches the default run (difference from default: CacheBlend +0.09 ms,
  ProphetKV +0.15 ms; ProphetKV peak 1178.5 MB, the default-path value,
  against 1175.1 MB with cuDNN forced).  At p = 0.1 auto matches the cuDNN
  run (difference from cuDNN: CacheBlend +0.40 ms, ProphetKV −0.41 ms;
  peak 1183.9 MB, the cuDNN value, against 1190.3 MB on the default path).
* In break-even terms (`R* = chunks / (full − mode)`): at p = 0.05 cuDNN
  1.52 / 1.65 and default 1.52 / 1.65 queries (default − cuDNN +0.002 /
  −0.009); at p = 0.1 cuDNN 1.63 / 1.81 and default 1.68 / 1.86 (+0.051 /
  +0.056) (CacheBlend / ProphetKV).  Three of the four signs match the
  round-43 set-1 pairs (default − cuDNN there: −0.002 / −0.005 at p = 0.05,
  +0.056 / +0.055 at p = 0.1); the fourth, p = 0.05 CacheBlend, is +0.002
  here against −0.002 there (1.5233 against 1.5208; 1.5248 against 1.5272),
  a 0.005-query swing around zero.
* Scope: one example (Musique example 0), one GPU, 20 repeats after 2
  warm-ups per mode; at each p the three runs are same-session and back to
  back in the order cudnn, default, auto; the session is the loaded profile
  (full 155.63–157.20 ms), so absolute times do not compare with round 35's
  ~115 ms session; `--masked-attention cudnn` is a forced kernel path added
  for this comparison (the engine default `auto` is unchanged).  The JSONs
  predate the `cudnn_masked`, `timestamp` and `loadavg` fields that
  `bench/timing.py` now records; that the `cudnn` rows ran on the cuDNN path
  is shown by their times (at p = 0.1, 4.14 / 3.72 ms faster than the default
  row) and by the peak memory, which matches the kernel each row names
  (1175.1 / 1183.9 MB for `cudnn`, 1178.5 / 1190.3 MB for `default`).

**Break-even query count on the default kernel: the row-adaptive switch lowers
it at the 0.5B shapes it covers; outside them the default kernel raises it**
(`R* = chunks / (full − mode)`, the number of queries per document set that
pay back the one-time chunk prefill — the definition of the R* tables above —
recomputed from the stored `mean_ms` fields of the default-kernel timing runs
and of the cuDNN runs they were paired with; arithmetic on stored runs, no new
timing).  The p-sweep R* tables above were timed on the engine before the
row-adaptive switch, when `masked_attention="auto"` took cuDNN at every shape.
Set 1: Qwen2.5-0.5B, Musique example 0 (C = 6,005, Q = 45, 20 repeats),
same-session pairs `auto` then `--masked-attention default`; the `auto` runs
are rounds 35–36, before the switch, so `auto` is cuDNN:
`bench/results/timing_0.5b_n1_p0.02_auto.json` with
`timing_0.5b_n1_p0.02_default_attn.json` (round 35, normal session),
`timing_0.5b_n1_p0.05_auto.json` with
`timing_0.5b_n1_p0.05_default_attn.json` and
`timing_0.5b_n1_p0.1_auto.json` with
`timing_0.5b_n1_p0.1_default_attn.json` (round 36, loaded session).

| p | rows R | kernel | full ms | CacheBlend ms | ProphetKV ms | chunks ms | R* CacheBlend | R* ProphetKV |
|---:|---:|---|---:|---:|---:|---:|---:|---:|
| 0.02 | 165 | cuDNN (`auto` before the switch) | 115.80 | 22.61 | 28.85 | 143.57 | 1.54 | 1.65 |
| 0.02 | 165 | default | 116.43 | 19.15 | 25.15 | 143.93 | 1.48 | 1.58 |
| 0.05 | 345 | cuDNN (`auto` before the switch) | 155.62 | 29.35 | 39.49 | 192.84 | 1.53 | 1.66 |
| 0.05 | 345 | default | 155.89 | 28.50 | 38.53 | 194.25 | 1.52 | 1.66 |
| 0.1 | 645 | cuDNN (`auto` before the switch) | 156.27 | 37.23 | 48.95 | 193.81 | 1.63 | 1.81 |
| 0.1 | 645 | default | 156.64 | 41.55 | 52.44 | 193.88 | 1.68 | 1.86 |

Set 2: p = 0.2, Musique examples 0–2 (R = 1,246 / 1,205 / 1,229 rows on
examples 0 / 1 / 2), the `--masked-attention default` runs against the cuDNN
runs of the timing table above (separate sessions):
`bench/results/timing_{0.5b,1.5b,3b}_n3_default_attn.json` against
`timing_0.5b_n3_cudnn_r20.json`, `timing_1.5b_n3_cudnn.json` and
`timing_3b_n3_cudnn.json`.

| model | kernel | full ms | CacheBlend ms | ProphetKV ms | chunks ms | R* CacheBlend | R* ProphetKV |
|---|---|---:|---:|---:|---:|---:|---:|
| Qwen2.5-0.5B | cuDNN | 109.56 | 37.39 | 45.07 | 141.45 | 1.96 | 2.19 |
| Qwen2.5-0.5B | default | 110.14 | 49.10 | 56.64 | 142.41 | 2.33 | 2.66 |
| Qwen2.5-1.5B | cuDNN | 326.87 | 94.22 | 105.14 | 368.72 | 1.58 | 1.66 |
| Qwen2.5-1.5B | default | 328.20 | 120.81 | 133.30 | 370.15 | 1.78 | 1.90 |
| Qwen2.5-3B | cuDNN | 655.73 | 186.19 | 206.40 | 724.74 | 1.54 | 1.61 |
| Qwen2.5-3B | default | 659.71 | 239.27 | 260.45 | 731.38 | 1.74 | 1.83 |

Reading:

* Inside the switch's region (0.5B head shape, R ≤ 400: p = 0.02 at R = 165
  and p = 0.05 at R = 345) the default kernel lowers the break-even by
  0.061 queries for CacheBlend and 0.074 for ProphetKV at p = 0.02 (1.54 →
  1.48, 1.65 → 1.58; −4.0 % / −4.5 %), and by 0.002 / 0.005 at p = 0.05
  (1.53 → 1.52; 1.66 → 1.66 at two decimals, 1.6606 → 1.6552; −0.15 % /
  −0.32 %).  In break-even terms the switch's gain is at most 0.075 queries.
* Outside the switch the default kernel raises R*.  At 0.5B p = 0.1
  (R = 645, above the 400-row threshold, where `auto` keeps cuDNN) by
  0.056 / 0.055 queries (1.63 → 1.68, 1.81 → 1.86; +3.5 % / +3.0 %).  At
  p = 0.2 (n = 3, R = 1,205–1,246 rows) at every size: 0.5B +0.373 / +0.469
  (1.96 → 2.33, 2.19 → 2.66; +19.0 % / +21.4 %), 1.5B +0.200 / +0.236
  (1.58 → 1.78, 1.66 → 1.90; +12.6 % / +14.2 %) and 3B +0.196 / +0.219
  (1.54 → 1.74, 1.61 → 1.83; +12.7 % / +13.6 %) (CacheBlend / ProphetKV).
  So at the p = 0.2 shapes, which the switch excludes, the default kernel
  would cost 0.20–0.47 queries of break-even, and at 0.5B p = 0.1 the
  R ≤ 400 row condition leaves cuDNN in place where the default kernel
  would cost 0.056 / 0.055 queries.
* Relation to the R* rows of the p-sweep tables above: those were timed
  with cuDNN, the kernel `auto` took before the row-adaptive switch (and
  still takes at 1.5B / 3B and at 0.5B R > 400).  The switch changes only
  the 0.5B p = 0.02 and p = 0.05 shapes (R = 165 and 345 ≤ 400); the
  same-session pairs there put the default-kernel R* lower by 0.061 / 0.074
  and 0.002 / 0.005 queries (CacheBlend / ProphetKV).  Those p-sweep rows'
  absolute values (1.55 / 1.66 at 0.5B p = 0.02, 1.59 / 1.71 at p = 0.05)
  come from a different session and one cuDNN run per p; the within-pair
  differences here are the quantity the switch changes.  Every other
  p-sweep row (0.5B p ≥ 0.1, all 1.5B and 3B rows) is unaffected.
* Across the 24 R* values of the two tables the range is 1.48 (CacheBlend,
  0.5B p = 0.02 on the default kernel) to 2.66 queries (ProphetKV, 0.5B
  p = 0.2 on the default kernel): the one-time chunk prefill pays back
  within three queries per document set at every shape in these two tables.
  The kernel choice moves R* by 0.002–0.469 queries (0.15–21.4 %).
* Scope: arithmetic on the stored `mean_ms` summaries (`R* = chunks / (full
  − mode)`), not new timing; R is the top-p selected tokens plus the Q query
  rows: 165 / 345 / 645 at p = 0.02 / 0.05 / 0.1 (example 0, Q = 45) and
  1,246 / 1,205 / 1,229 at p = 0.2 on examples 0 / 1 / 2 (Q = 45 / 41 / 42).
  In set 1 the `auto` and `default` runs of each p are same-session
  back-to-back pairs — round 35 for p = 0.02 in a normal
  session (full 115.80 ms), round 36 for p = 0.05 and 0.1 in a loaded
  session (full 155.62 / 156.27 ms) — so absolute times compare within a
  pair only.  In set 2 the cuDNN and default runs are separate sessions:
  the controls stay within 0.7 % (full, naive) and the chunk prefill within
  1 % (default / cuDNN 1.0068 / 1.0039 / 1.0092 at 0.5B / 1.5B / 3B), and
  the higher chunk prefill of the default run alone would add at most 0.02
  queries to its R* — far below the +0.20 to +0.47 query differences.  One
  example per p in set 1, three examples in set 2, one GPU, 20 repeats per
  mode.  The 0.5B n = 3 cuDNN row is `timing_0.5b_n3_cudnn_r20.json`, the
  20-repeat run (the older `timing_0.5b_n3_cudnn.json` is a single-repeat
  file and is not used).

**Same-session default / cuDNN pairs at p = 0.2, n = 3 (0.5B, 1.5B, 3B):
the default kernel raises R* at every size, as the cross-run set-2 pairs
said** (`bench/timing.py --model Qwen/Qwen2.5-{0.5B,1.5B,3B}-Instruct
--dataset ../ref/cacheblend-ref/inputs/musique_s.json --n 3 --start 0
--modes full,cacheblend,prophetkv --warmups 2 --repeats 20 --p 0.2
--masked-attention {cudnn,default}`;
`bench/results/timing_{0.5b,1.5b,3b}_n3_p0.2_kernel_{cudnn,default}.json`;
Musique examples 0–2, R = 1,246 / 1,205 / 1,229 rows, 60 samples per mode;
at each size the two runs went cudnn then default back to back in the same
session).  The set-2 pairs above were cross-run; these six runs time the
two kernels back to back on the current engine.  Mean ms per mode:

| model | kernel | full ms | CacheBlend ms | ProphetKV ms | chunks ms | R* CacheBlend | R* ProphetKV | ProphetKV peak MB |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| Qwen2.5-0.5B | `--masked-attention cudnn` | 146.30 | 50.50 | 59.52 | 189.28 | 1.98 | 2.18 | 1208.9 |
| Qwen2.5-0.5B | `--masked-attention default` | 147.72 | 64.01 | 74.04 | 191.31 | 2.29 | 2.60 | 1218.8 |
| Qwen2.5-1.5B | `--masked-attention cudnn` | 429.54 | 123.58 | 140.74 | 497.45 | 1.63 | 1.72 | 3429.0 |
| Qwen2.5-1.5B | `--masked-attention default` | 433.47 | 155.58 | 173.30 | 506.29 | 1.82 | 1.95 | 3429.8 |
| Qwen2.5-3B | `--masked-attention cudnn` | 878.07 | 251.13 | 282.04 | 1002.23 | 1.60 | 1.68 | 6582.2 |
| Qwen2.5-3B | `--masked-attention default` | 881.55 | 310.22 | 344.19 | 1007.60 | 1.76 | 1.88 | 6582.2 |

Reading:

* Session: the six runs are the slow loaded profile — full prefill
  146.30–881.55 ms and chunk prefill 189.28–1,007.60 ms against
  109.56–659.71 and 141.45–731.38 ms in the set-2 runs above (load average
  5.3–13.0 on 24 cores at the run starts, from the JSON `loadavg`).  The
  default run of each size came second and its controls are higher (full
  +1.42 / +3.93 / +3.48 ms = +0.97 % / +0.91 % / +0.40 %; chunks +2.03 /
  +8.84 / +5.37 ms = +1.07 % / +1.78 % / +0.54 %), so the absolute gaps
  (default − cuDNN) are, if anything, slightly inflated by drift, while R*
  is invariant to a common scaling; absolute times do not compare with the
  set-2 runs, the within-pair differences do.
* In break-even terms (`R* = chunks / (full − mode)`) the default kernel
  raises R* at every size and for both rules: 0.5B +0.310 / +0.415 queries
  (1.98 → 2.29, 2.18 → 2.60; +15.7 % / +19.0 %), 1.5B +0.196 / +0.224
  (1.63 → 1.82, 1.72 → 1.95; +12.1 % / +13.0 %) and 3B +0.165 / +0.194
  (1.60 → 1.76, 1.68 → 1.88; +10.3 % / +11.5 %) (CacheBlend / ProphetKV).
  The cross-run set-2 pairs gave +0.373 / +0.469, +0.200 / +0.236 and
  +0.196 / +0.219 (the set-2 cuDNN side is an `auto` run, not a forced
  kernel; at these shapes `auto` takes cuDNN): the same sign in all six
  cells and within 0.004–0.063 queries of the set-2 values (0.5B −0.063 /
  −0.053, 1.5B −0.004 / −0.013, 3B −0.031 / −0.025, same-session minus
  set 2).
* The kernel gap in absolute terms (default − cuDNN): +13.51 / +14.52 ms
  on CacheBlend / ProphetKV at 0.5B (1.27x / 1.24x the cuDNN time), +32.00
  / +32.56 ms at 1.5B (1.26x / 1.23x) and +59.09 / +62.15 ms at 3B (1.24x
  / 1.22x).
* Which kernel ran is recorded in the JSONs (round-45 metadata): all three
  `cudnn` files have `cudnn_masked` true and all three `default` files
  have it null.  The ProphetKV peak memory is 9.9 MB lower with cuDNN at
  0.5B (1208.9 against 1218.8 MB), 0.8 MB lower at 1.5B (3429.0 against
  3429.8) and the same to 0.1 MB at 3B (6582.2 MB).
* Scope: Musique examples 0–2 (C / Q = 6,005 / 45, 5,823 / 41, 5,938 /
  42; R = 1,246 / 1,205 / 1,229 rows = selected + query), one GPU, 20
  repeats after 2 warm-ups per mode, 60 samples per mode; at each size the
  `cudnn` and `default` runs are same-session and back to back (cudnn then
  default) in the loaded profile (full 146.30–881.55 ms); both are forced
  kernel paths on the current engine (`--masked-attention cudnn` /
  `default`); at R > 400 rows the default `auto` behaves as the `cudnn`
  run.

**Break-even query count R* of the 0.5B row-adaptive `auto` path at normal
speed: the default kernel at p = 0.02 lowers R* by 0.06–0.07 queries against
the same night's forced-cuDNN session, as the round-43 same-session pair
said, and the cuDNN points agree with the stored pre-switch cuDNN rows**
(`bench/rstar_auto.py`; `bench/results/rstar_auto_0.5b.json`; timing runs
`bench/results/timing_0.5b_n1_p{0.02,0.05,0.1,0.2,0.5}_auto_normal.json`
and `bench/results/timing_0.5b_n1_p{0.02,0.2,0.5}_cudnn_normal.json`;
the cross-references read
`bench/results/timing_0.5b_n1_p{0.1,0.2,0.5}.json` and
`bench/results/timing_0.5b_n1_p{0.02,0.05,0.1}_{auto,default_attn}.json`;
runs and commands as in the 0.5B auto section and the 0.5B/1.5B
forced-cuDNN section above).  `R* = chunks / (full − mode)` from the stored
summary `mean_ms` fields, as the R* tables above.  The auto runs are the
same normal-speed session as the auto sweep (1 Jan 2027, 05:02:35–05:03:35,
stored 1-minute load average 5.46–6.03 = loadavg[0], arrays to 6.63; full
prefill 113.49–114.53 ms; chunk prefill 140.70–142.20 ms); the
row-adaptive rule takes the default SDPA kernel at p = 0.02 (R = 165 rows)
and p = 0.05 (R = 345) and cuDNN at 0.1, 0.2 and 0.5 (`cudnn_masked` null
at the two default points, true at the other three).  Each R* SE is the
delta-method SE from the per-sample standard errors of the three means
(20 samples each, treated as independent: the chunk prefill and each mode
are timed in separate loops of consecutive calls); the median-based R*
uses the stored summary medians.

| p | rows R | kernel | full ms | CacheBlend ms | ProphetKV ms | chunks ms | R* CacheBlend ± SE | R* ProphetKV ± SE | median-based R* CacheBlend / ProphetKV |
|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|
| 0.02 | 165 | default | 113.49 | 18.99 | 24.88 | 140.78 | 1.49 ± 0.02 | 1.59 ± 0.02 | 1.46 / 1.56 |
| 0.05 | 345 | default | 113.65 | 23.88 | 30.07 | 140.70 | 1.57 ± 0.02 | 1.68 ± 0.02 | 1.54 / 1.65 |
| 0.1 | 645 | cuDNN | 113.97 | 29.38 | 35.97 | 141.65 | 1.67 ± 0.02 | 1.82 ± 0.02 | 1.64 / 1.78 |
| 0.2 | 1,246 | cuDNN | 114.37 | 38.04 | 45.80 | 142.20 | 1.86 ± 0.02 | 2.07 ± 0.04 | 1.80 / 1.98 |
| 0.5 | 3,047 | cuDNN | 114.53 | 79.18 | 86.70 | 141.90 | 4.01 ± 0.16 | 5.10 ± 0.27 | 3.67 / 4.45 |

Same-p differences against the same night's forced-cuDNN session (03:57–03:58;
`timing_0.5b_n1_p{0.02,0.2,0.5}_cudnn_normal.json`, cuDNN at every p;
queries):

| p | auto kernel / cuDNN | R* CacheBlend auto | cuDNN | auto − cuDNN | R* ProphetKV auto | cuDNN | auto − cuDNN |
|---:|---|---:|---:|---:|---:|---:|---:|
| 0.02 | default / cuDNN | 1.49 | 1.55 | −0.06 ± 0.02 (t −2.64) | 1.59 | 1.66 | −0.07 ± 0.02 (t −2.95) |
| 0.2 | cuDNN / cuDNN | 1.86 | 1.84 | +0.02 ± 0.03 (t 0.68) | 2.07 | 2.07 | +0.01 ± 0.05 (t 0.12) |
| 0.5 | cuDNN / cuDNN | 4.01 | 3.82 | +0.19 ± 0.23 (t 0.85) | 5.10 | 5.11 | −0.02 ± 0.40 (t −0.04) |

Reading:

* At p = 0.02 the auto run takes the default kernel and the forced-cuDNN
  run takes cuDNN: R* is lower under auto by 0.060 ± 0.023 queries for
  CacheBlend (1.55 → 1.49; −3.9 %) and 0.073 ± 0.025 for ProphetKV
  (1.66 → 1.59; −4.4 %), 2.64 and 2.95 SE.  The round-43 same-session pair
  (`--masked-attention default` against `auto` before the switch = cuDNN)
  gave −0.061 ± 0.023 (t −2.62) / −0.074 ± 0.025 (t −2.95) at p = 0.02:
  the switch's break-even gain replicates at normal speed on the current
  engine.  This comparison is between sessions (03:57 against 05:02), so
  it carries the session drift; the difference agrees within 0.002
  queries (largest gap 0.0016) with the round-43 pair's own same-session
  difference.
* At p = 0.2 and p = 0.5 both sessions run cuDNN: the same-p differences
  are +0.023 ± 0.033 (t 0.68) / +0.006 ± 0.050 (t 0.12) and +0.194 ± 0.229
  (t 0.85) / −0.016 ± 0.401 (t −0.04) — not resolved.  At p = 0.5 the
  denominator full − mode is small (35.35 ms CacheBlend, 27.83 ms
  ProphetKV) and the mode samples are spread (sd 5.93 / 6.05 ms over 20
  calls), so the SEs are 0.16 / 0.27; a +2.23 ms CacheBlend time in the
  auto session (79.18 against 76.95) moves the point estimate by +0.19.
* Across p the auto R* is 1.49 → 1.57 → 1.67 → 1.86 → 4.01 (CacheBlend)
  and 1.59 → 1.68 → 1.82 → 2.07 → 5.10 (ProphetKV): one chunk prefill
  (about 141 ms) is paid back within about two queries up to p = 0.2 (the
  largest R* there is 2.07, ProphetKV at p = 0.2) and within about 4–5
  queries at p = 0.5 (4.01 CacheBlend / 5.10 ProphetKV).
* Median-based R* (the medians of the three times instead of the means)
  is lower at every p: 1.46 / 1.56 at p = 0.02, rising to 3.67 / 4.45 at
  p = 0.5 (CacheBlend / ProphetKV).  The chunk-prefill samples have a right
  tail: median 138.0–139.2 ms against mean 140.7–142.2 ms over the five
  runs.  No SE is given for the median-based values.
* Against the stored pre-switch cuDNN p-sweep rows
  (`timing_0.5b_n1_p{p}.json`, timed with cuDNN before the row-adaptive
  switch, another normal-speed session): R* 1.68 / 1.82 at p = 0.1,
  1.83 / 2.06 at p = 0.2 and 3.79 / 5.31 at p = 0.5.  The auto session,
  which runs the same cuDNN kernel at these p, gives 1.67 / 1.82, 1.86 /
  2.07 and 4.01 / 5.10: the differences (auto minus stored) are
  −0.001 ± 0.025 (t −0.05) / −0.004 ± 0.027 (t −0.15), +0.029 ± 0.034
  (t 0.85) / +0.010 ± 0.051 (t 0.20) and +0.224 ± 0.228 (t 0.98) /
  −0.212 ± 0.419 (t −0.51) — all within one SE of zero.
* Round-43 same-session pairs at the other two p (round 36, a loaded
  session: full prefill 155.62–156.64 ms against the normal-speed
  113.49–114.53 ms here; the two runs of each pair share that session):
  at p = 0.05 default − cuDNN is −0.002 ± 0.051 (t −0.05) / −0.005 ± 0.057
  (t −0.10), inside the switch's region where the auto sweep also takes
  the default kernel (no forced-cuDNN comparator at p = 0.05 in the 05:02
  session); at p = 0.1 (cuDNN in auto) +0.056 ± 0.059 (t 0.96) / +0.055 ±
  0.074 (t 0.74).  Neither is resolved.
* Limits: one session (05:02:35–05:03:35, forward p order, one example,
  n = 1, 20 repeats after 2 warm-ups, one run per p); the cuDNN comparator
  is from a separate session about an hour earlier (03:57–03:58); the SEs
  are within-run only (no run-to-run or drift term: the chunk-prefill mean
  moved 140.70–142.20 ms over the five runs); the median-based R* has no
  SE; same HF reference engine, not a serving stack.  R* values,
  differences, SEs and percentages are computed from the stored summary
  means and the per-sample standard errors (unrounded), so a quoted value
  can differ from the one the displayed 2-dp operands give (e.g. the
  −4.4 % for ProphetKV at p = 0.02 is 1.5888 / 1.6616 − 1, −4.38 %, while
  the displayed 1.59 / 1.66 give −4.2 %).

**Selection-set overlap, Qwen2.5-0.5B, Musique first 30 examples, p = 0.2**
(`bench/results/musique_0.5b_n30_p02_indices.json`, run with
`--store-indices`; `bench/overlap.py`): mean Jaccard 0.266, mean containment
0.419 (both sets have 1,187.5 tokens on average). The two rules agree on
about a quarter of the union only — they are not proxies of each other. Mean
relative position of a selected token: ProphetKV 0.682, CacheBlend 0.555, so
on this subset ProphetKV's query-attention rule leans towards later context
tokens while HKVD's V-deviation is only slightly late (the mask-position
section below finds the same pattern across settings).

**Position bias of the selection rules across settings: ProphetKV's
fused-alpha top-p set sits late in the context everywhere; CacheBlend's HKVD
set is near uniform at p = 0.02** (`bench/mask_position.py --models
Qwen/Qwen2.5-0.5B-Instruct,Qwen/Qwen2.5-1.5B-Instruct,Qwen/Qwen2.5-3B-Instruct
--dataset ../ref/cacheblend-ref/inputs/musique_s.json --n 10 --start 0 --p
0.02,0.2 --layouts raw,chat --out bench/results/mask_position_musique.json`
and the same with `--dataset ../ref/cacheblend-ref/inputs/wikimqa_s.json
--out bench/results/mask_position_wikimqa.json`; 3 models × 10 examples × 2
layouts × 2 p × 2 rules per dataset, selections taken from the engine's own
`prophetkv` / `cacheblend` calls, no timing recorded). `rel_pos` is the mean
selected index / C (the `bench/overlap.py` metric; uniform expectation (C −
1) / (2C) = 0.500); `allow_frac` is the mean density of the Stage II mask,
against the uniform-spread expectation for the same |T| (a uniformly random
subset of the same size).

Mean relative selected position over the 10 examples (uniform 0.500; PKV
below = ProphetKV, CB = CacheBlend):

| model | dataset | layout | p = 0.02 PKV | p = 0.02 CB | p = 0.2 PKV | p = 0.2 CB |
|---|---|---|---:|---:|---:|---:|
| 0.5B | Musique | raw | 0.726 | 0.520 | 0.685 | 0.552 |
| 0.5B | Musique | chat | 0.754 | 0.506 | 0.665 | 0.549 |
| 1.5B | Musique | raw | 0.582 | 0.496 | 0.644 | 0.550 |
| 1.5B | Musique | chat | 0.622 | 0.486 | 0.617 | 0.547 |
| 3B | Musique | raw | 0.550 | 0.550 | 0.623 | 0.592 |
| 3B | Musique | chat | 0.573 | 0.521 | 0.595 | 0.581 |
| 0.5B | WikiMQA | raw | 0.736 | 0.509 | 0.675 | 0.544 |
| 0.5B | WikiMQA | chat | 0.725 | 0.499 | 0.635 | 0.542 |
| 1.5B | WikiMQA | raw | 0.586 | 0.502 | 0.634 | 0.568 |
| 1.5B | WikiMQA | chat | 0.609 | 0.493 | 0.603 | 0.561 |
| 3B | WikiMQA | raw | 0.540 | 0.536 | 0.612 | 0.579 |
| 3B | WikiMQA | chat | 0.558 | 0.521 | 0.581 | 0.569 |

Mean Stage II mask density `allow_frac` (the uniform column is the
expectation for a uniformly random subset of the same size; it is the same
for both rules):

| model | dataset | layout | p = 0.02 PKV | p = 0.02 CB | uniform | p = 0.2 PKV | p = 0.2 CB | uniform |
|---|---|---|---:|---:|---:|---:|---:|---:|
| 0.5B | Musique | raw | 0.796 | 0.649 | 0.634 | 0.692 | 0.564 | 0.515 |
| 0.5B | Musique | chat | 0.788 | 0.578 | 0.573 | 0.668 | 0.555 | 0.507 |
| 1.5B | Musique | raw | 0.693 | 0.631 | 0.634 | 0.652 | 0.562 | 0.515 |
| 1.5B | Musique | chat | 0.676 | 0.561 | 0.573 | 0.622 | 0.553 | 0.507 |
| 3B | Musique | raw | 0.670 | 0.670 | 0.634 | 0.632 | 0.603 | 0.515 |
| 3B | Musique | chat | 0.634 | 0.590 | 0.573 | 0.600 | 0.587 | 0.507 |
| 0.5B | WikiMQA | raw | 0.802 | 0.638 | 0.631 | 0.682 | 0.557 | 0.514 |
| 0.5B | WikiMQA | chat | 0.763 | 0.572 | 0.573 | 0.639 | 0.548 | 0.507 |
| 1.5B | WikiMQA | raw | 0.694 | 0.633 | 0.631 | 0.643 | 0.580 | 0.514 |
| 1.5B | WikiMQA | chat | 0.665 | 0.568 | 0.573 | 0.608 | 0.567 | 0.507 |
| 3B | WikiMQA | raw | 0.660 | 0.657 | 0.631 | 0.622 | 0.590 | 0.514 |
| 3B | WikiMQA | chat | 0.622 | 0.591 | 0.573 | 0.586 | 0.574 | 0.507 |

Reading:

* ProphetKV's fused-alpha top-p set leans late in all 24 setting cells (3 models × 2 datasets × 2 layouts × 2 p): rel_pos 0.540–0.754 against the uniform 0.500, and the upper-half share 0.559–0.782 against 0.500. All 10 examples sit above 0.500 in 22 of the 24 cells; the two exceptions are 3B WikiMQA at p = 0.02 (9 of 10 in raw and chat, the lowest example 0.469).
* On the per-model means the lean is largest at 0.5B and smallest at 3B: at p = 0.02 the cell ranges are disjoint (0.725–0.754 / 0.582–0.622 / 0.540–0.573 at 0.5B / 1.5B / 3B); at p = 0.2 the per-model means are 0.675 / 0.630 / 0.609 (Musique) and 0.655 / 0.619 / 0.596 (WikiMQA) and the cell ranges overlap slightly (0.635–0.685, 0.603–0.644, 0.581–0.623). Dataset and layout do not reverse it: raw → chat shifts rel_pos by at most 0.041 with mixed sign (0.5B Musique p = 0.02 raw 0.726 → chat 0.754; 1.5B Musique p = 0.02 raw 0.582 → chat 0.622; 0.5B WikiMQA p = 0.2 raw 0.675 → chat 0.635), and WikiMQA gives the same per-model order as Musique.
* CacheBlend's HKVD set behaves differently: at p = 0.02 it is near uniform (rel_pos 0.486–0.550; no cell has all 10 examples above 0.500), and at p = 0.2 it is mildly late in every cell (0.542–0.592; all 10 examples above 0.500 in all 12 cells). ProphetKV's set sits later than CacheBlend's in all 12 cells at p = 0.2 (gap 0.012–0.134) and in 11 of 12 at p = 0.02 (the exception a tie at 0.550, Musique 3B raw); the gap is smallest at 3B.
* The Stage II mask density follows the position lean. For ProphetKV, allow_frac exceeds the uniform-spread expectation at every cell: at p = 0.02 by +0.029 (3B WikiMQA raw, 0.660 against 0.631) to +0.215 (0.5B Musique chat, 0.788 against 0.573), and at p = 0.2 by +0.079 to +0.177. For CacheBlend at p = 0.02 the difference stays within ±0.036 of the expectation (−0.012 at 1.5B Musique chat to +0.036 at 3B Musique raw), and it is +0.041 to +0.088 at p = 0.2.
* Cross-checks. Raw example 0 is the masked-attention scaling probe's example, and its six ProphetKV (model, p) selections reproduce the stored real-mask entries exactly: mean selected position 4,477.6 / 3,617.2 / 3,339.4 at p = 0.02 and 4,189.7 / 4,075.1 / 3,928.3 at p = 0.2, allow_frac 0.8101 / 0.7067 / 0.6733 and 0.7036 / 0.6854 / 0.6620 (`masked_attn_scaling.json`). On the first 10 Musique examples at 0.5B, raw, p = 0.2 the mean rel_pos is 0.6855 (ProphetKV) / 0.5519 (CacheBlend), matching the stored 30-example indices (`musique_0.5b_n30_p02_indices.json`) over the same first 10 examples and agreeing with its 30-example means (0.682 / 0.555, the overlap paragraph above).
* Scope: 10 consecutive examples per cell from example 0 (Musique 0–9; WikiMQA 0–9; not a random sample, no uncertainty estimate), one GPU, deterministic selections (no timing recorded, no repeats); C varies 5,746–6,005 (Musique) and 5,660–6,748 (WikiMQA), Q 15–54; the uniform columns are exact expectations for a uniformly random subset of the same size, not measured baselines; rel_pos and allow_frac describe which tokens are selected and say nothing by themselves about answer quality. The n = 30 section below re-measures the same cells with a per-cell sign test; it supersedes this 10-example description where they differ (CacheBlend at p = 0.02 is slightly late at 3B there, 0.519–0.542).

**Position bias with 30 examples per cell: ProphetKV's late lean holds in all
24 cells; CacheBlend's p = 0.2 lean is largest at 3B as ProphetKV's shrinks
with model size** (`bench/mask_position.py --models
Qwen/Qwen2.5-0.5B-Instruct,Qwen/Qwen2.5-1.5B-Instruct,Qwen/Qwen2.5-3B-Instruct
--dataset ../ref/cacheblend-ref/inputs/musique_s.json --n 30 --start 0 --p
0.02,0.2 --layouts raw,chat --out
bench/results/mask_position_musique_n30.json` and the same with `--dataset
../ref/cacheblend-ref/inputs/wikimqa_s.json --out
bench/results/mask_position_wikimqa_n30.json`; the probe and settings of the n
= 10 run above with 30 consecutive examples from example 0; the first 10
examples reproduce the stored n = 10 values exactly). This section re-measures
the same cells with a per-cell sign test and supersedes the 10-example
description where the two differ: CacheBlend at p = 0.02 is slightly late at
3B here (the 0.550 Musique 3B raw mean above is the first 10 of the 30
examples, which average 0.542). Per cell, "above" counts the examples whose
rel_pos exceeds their own uniform expectation `uniform_rel_pos`, "sign p" is
the exact two-sided sign test over above vs below (`bench.stats.sign_test`; no
ties occur). The 95 % interval is the percentile bootstrap of the mean over
the 30 examples (`bench.stats.bootstrap_ci`, 2,000 resamples, seed 0); the
intervals are narrow: every ProphetKV cell's interval lies above 0.500 (lowest
bound 0.521, WikiMQA 3B raw [0.521, 0.550]) and the widest is WikiMQA 1.5B
chat [0.578, 0.623] (half-width 0.0226).

Mean relative selected position over the 30 examples (uniform 0.500; PKV below
= ProphetKV, CB = CacheBlend):

| model | dataset | layout | p = 0.02 PKV | p = 0.02 CB | p = 0.2 PKV | p = 0.2 CB |
|---|---|---:|---:|---:|---:|---:|
| 0.5B | Musique | raw | 0.727 | 0.509 | 0.682 | 0.555 |
| 0.5B | Musique | chat | 0.746 | 0.497 | 0.663 | 0.552 |
| 1.5B | Musique | raw | 0.587 | 0.494 | 0.641 | 0.560 |
| 1.5B | Musique | chat | 0.626 | 0.486 | 0.620 | 0.555 |
| 3B | Musique | raw | 0.550 | 0.542 | 0.625 | 0.595 |
| 3B | Musique | chat | 0.571 | 0.519 | 0.602 | 0.584 |
| 0.5B | WikiMQA | raw | 0.728 | 0.510 | 0.676 | 0.550 |
| 0.5B | WikiMQA | chat | 0.722 | 0.498 | 0.651 | 0.546 |
| 1.5B | WikiMQA | raw | 0.571 | 0.505 | 0.630 | 0.571 |
| 1.5B | WikiMQA | chat | 0.601 | 0.494 | 0.607 | 0.564 |
| 3B | WikiMQA | raw | 0.534 | 0.533 | 0.616 | 0.583 |
| 3B | WikiMQA | chat | 0.556 | 0.519 | 0.594 | 0.573 |

Examples above the uniform expectation (of 30) and the exact sign p:

| model | dataset | layout | p = 0.02 PKV | p = 0.02 CB | p = 0.2 PKV | p = 0.2 CB |
|---|---|---:|---:|---:|---:|---:|
| 0.5B | Musique | raw | 30/30 (<0.001) | 18/30 (0.362) | 30/30 (<0.001) | 30/30 (<0.001) |
| 0.5B | Musique | chat | 30/30 (<0.001) | 12/30 (0.362) | 30/30 (<0.001) | 30/30 (<0.001) |
| 1.5B | Musique | raw | 30/30 (<0.001) | 13/30 (0.585) | 30/30 (<0.001) | 30/30 (<0.001) |
| 1.5B | Musique | chat | 30/30 (<0.001) | 11/30 (0.200) | 30/30 (<0.001) | 30/30 (<0.001) |
| 3B | Musique | raw | 30/30 (<0.001) | 27/30 (<0.001) | 30/30 (<0.001) | 30/30 (<0.001) |
| 3B | Musique | chat | 30/30 (<0.001) | 20/30 (0.099) | 30/30 (<0.001) | 30/30 (<0.001) |
| 0.5B | WikiMQA | raw | 30/30 (<0.001) | 19/30 (0.200) | 30/30 (<0.001) | 30/30 (<0.001) |
| 0.5B | WikiMQA | chat | 30/30 (<0.001) | 16/30 (0.856) | 30/30 (<0.001) | 30/30 (<0.001) |
| 1.5B | WikiMQA | raw | 28/30 (<0.001) | 16/30 (0.856) | 30/30 (<0.001) | 30/30 (<0.001) |
| 1.5B | WikiMQA | chat | 27/30 (<0.001) | 12/30 (0.362) | 30/30 (<0.001) | 30/30 (<0.001) |
| 3B | WikiMQA | raw | 22/30 (0.016) | 25/30 (<0.001) | 30/30 (<0.001) | 30/30 (<0.001) |
| 3B | WikiMQA | chat | 25/30 (<0.001) | 21/30 (0.043) | 30/30 (<0.001) | 30/30 (<0.001) |

Reading:

* ProphetKV's fused-alpha top-p set sits late in all 24 cells: mean rel_pos
  0.534–0.746 (lowest WikiMQA 3B raw 0.534, highest Musique 0.5B chat 0.746),
  sign p ≤ 0.0162 in every cell (largest WikiMQA 3B raw, 22/30 above, p
  0.0161; Holm over the 24 ProphetKV cells leaves the largest adjusted p at
  0.0161 and the next largest at 0.00065; in a pooled 48-test family with the
  24 CacheBlend cells that cell's adjusted p would be 0.177). All 30 examples
  lie above the expectation in 20 of the 24 cells (all 12 at p = 0.2, 8 of 12
  at p = 0.02); the four partial cells are WikiMQA at p = 0.02: 1.5B raw
  28/30, 1.5B chat 27/30, 3B raw 22/30, 3B chat 25/30.

* The model-size order holds at p = 0.02: per-model means 0.731 / 0.596 /
  0.553 at 0.5B / 1.5B / 3B (mean of the four cells each) and disjoint cell
  ranges (0.722–0.746 / 0.571–0.626 / 0.534–0.571; the 1.5B bottom 0.5711 and
  the 3B top 0.5710 meet at the rounding boundary). At p = 0.2 the per-model
  means are 0.668 / 0.624 / 0.609; the 0.5B range (0.651–0.682) is above the
  1.5B range (0.607–0.641) and the 1.5B and 3B ranges overlap (3B
  0.594–0.625). Layout shifts are small and change sign with p: at p = 0.02
  raw → chat raises rel_pos in 5 of 6 (dataset, model) pairs by 0.020–0.039
  (WikiMQA 0.5B −0.005); at p = 0.2 it lowers it in all 6 pairs by
  0.019–0.025. Dataset does not change the per-model order at either p
  (Musique 0.736 / 0.606 / 0.560 and WikiMQA 0.725 / 0.586 / 0.545 at p =
  0.02; 0.673 / 0.631 / 0.613 and 0.664 / 0.618 / 0.605 at p = 0.2).

* CacheBlend's HKVD set is near uniform at p = 0.02 for 0.5B and 1.5B (8
  cells, 0.486–0.510, sign p 0.20–0.86, 11–19 of 30 examples above) and
  slightly late at 3B (4 cells, 0.519–0.542: Musique raw 27/30 and WikiMQA raw
  25/30 p < 0.001, WikiMQA chat 21/30 p 0.043, Musique chat 20/30 p 0.099). At
  p = 0.2 all 30 examples are above the expectation in all 12 cells (sign p <
  0.001), means 0.546–0.595, and the lean is largest at 3B: per-model means
  0.551 / 0.562 / 0.584 at 0.5B / 1.5B / 3B (ranges 0.546–0.555, 0.555–0.571,
  0.573–0.595; the 3B range lies above both others and the 0.5B and 1.5B
  ranges overlap slightly, 0.5555 against 0.5550), the opposite direction to
  ProphetKV's.

* ProphetKV's set sits later than CacheBlend's in all 24 cells. At p = 0.02
  the within-cell gap is 0.001–0.249 (0.217–0.249 at 0.5B, 0.066–0.140 at
  1.5B, 0.001–0.052 at 3B; the two 3B raw cells are effectively tied, 0.007
  Musique and 0.001 WikiMQA). At p = 0.2 it is 0.018–0.127 (0.105–0.127 at
  0.5B, 0.043–0.081 at 1.5B, 0.018–0.033 at 3B), smallest at 3B, where
  ProphetKV's lean is smallest and CacheBlend's largest.

* The Stage II mask density follows. ProphetKV's allow_frac exceeds the
  uniform-spread expectation in every cell: by +0.024 (WikiMQA 3B raw) to
  +0.209 (Musique 0.5B chat) at p = 0.02 and by +0.092 to +0.174 at p = 0.2.
  CacheBlend's stays within −0.012 to +0.030 of the expectation at p = 0.02 (7
  of 12 cells above) and is +0.045 to +0.091 at p = 0.2 (all 30 examples above
  in every cell).

* Cross-checks: the first 10 examples of every cell reproduce the n = 10 JSON
  fields exactly; the 0.5B Musique raw p = 0.2 mean over all 30 examples is
  0.682 (ProphetKV) / 0.555 (CacheBlend), equal to the 30-example means of the
  stored indices quoted in the overlap paragraph above (0.682 / 0.555).

* Scope: 30 consecutive examples per cell from example 0 (Musique 0–29;
  WikiMQA 0–29; not a random sample), one GPU, deterministic selections (no
  timing recorded); the sign test treats examples as independent, which
  consecutive examples may not be; C varies 5,579–6,283 (Musique) and
  5,444–6,748 (WikiMQA), Q 16–50 and 15–58; each example's uniform expectation
  is the exact (C − 1) / (2 C) for a uniformly random subset of the same size
  (0.4999 at these C; stored to 6 dp, the value compared), not a measured
  baseline; rel_pos and allow_frac say nothing by themselves about answer
  quality.

**Position bias vs recompute ratio p: ProphetKV's late lean peaks at p =
0.05–0.1, while CacheBlend's rises monotonically with p and its 3B set is the
latest at every p** (`bench/mask_position.py --models
Qwen/Qwen2.5-0.5B-Instruct,Qwen/Qwen2.5-1.5B-Instruct,Qwen/Qwen2.5-3B-Instruct
--dataset ../ref/cacheblend-ref/inputs/musique_s.json --n 30 --start 0 --p
0.02,0.05,0.1,0.2 --layouts raw,chat --out
bench/results/mask_position_musique_n30_p4.json` and the same with `--dataset
../ref/cacheblend-ref/inputs/wikimqa_s.json --out
bench/results/mask_position_wikimqa_n30_p4.json`; the same 30 consecutive
examples as the n = 30 run above, with p = 0.05 and 0.1 added; the p = 0.02
and 0.2 picks of every example equal the stored n = 30 JSONs exactly). Per
cell the sign test compares rel_pos with the example's own `uniform_rel_pos`
(exact two-sided, `bench.stats.sign_test`; no ties).

ProphetKV mean relative selected position (uniform 0.500), 30 examples per
cell:

| model | dataset | layout | p = 0.02 | p = 0.05 | p = 0.1 | p = 0.2 |
|---|---|---:|---:|---:|---:|---:|
| 0.5B | Musique | raw | 0.727 | 0.750 | 0.731 | 0.682 |
| 0.5B | Musique | chat | 0.746 | 0.748 | 0.715 | 0.663 |
| 1.5B | Musique | raw | 0.587 | 0.637 | 0.657 | 0.641 |
| 1.5B | Musique | chat | 0.626 | 0.650 | 0.642 | 0.620 |
| 3B | Musique | raw | 0.550 | 0.611 | 0.626 | 0.625 |
| 3B | Musique | chat | 0.571 | 0.609 | 0.609 | 0.602 |
| 0.5B | WikiMQA | raw | 0.728 | 0.733 | 0.720 | 0.676 |
| 0.5B | WikiMQA | chat | 0.722 | 0.718 | 0.691 | 0.651 |
| 1.5B | WikiMQA | raw | 0.571 | 0.620 | 0.642 | 0.630 |
| 1.5B | WikiMQA | chat | 0.601 | 0.629 | 0.621 | 0.607 |
| 3B | WikiMQA | raw | 0.534 | 0.597 | 0.610 | 0.616 |
| 3B | WikiMQA | chat | 0.556 | 0.599 | 0.597 | 0.594 |

CacheBlend mean relative selected position (uniform 0.500), 30 examples per
cell:

| model | dataset | layout | p = 0.02 | p = 0.05 | p = 0.1 | p = 0.2 |
|---|---|---:|---:|---:|---:|---:|
| 0.5B | Musique | raw | 0.509 | 0.519 | 0.536 | 0.555 |
| 0.5B | Musique | chat | 0.497 | 0.515 | 0.533 | 0.552 |
| 1.5B | Musique | raw | 0.494 | 0.518 | 0.534 | 0.560 |
| 1.5B | Musique | chat | 0.486 | 0.513 | 0.531 | 0.555 |
| 3B | Musique | raw | 0.542 | 0.557 | 0.575 | 0.595 |
| 3B | Musique | chat | 0.519 | 0.541 | 0.562 | 0.584 |
| 0.5B | WikiMQA | raw | 0.510 | 0.520 | 0.533 | 0.550 |
| 0.5B | WikiMQA | chat | 0.498 | 0.511 | 0.528 | 0.546 |
| 1.5B | WikiMQA | raw | 0.505 | 0.527 | 0.549 | 0.571 |
| 1.5B | WikiMQA | chat | 0.494 | 0.520 | 0.542 | 0.564 |
| 3B | WikiMQA | raw | 0.533 | 0.554 | 0.570 | 0.583 |
| 3B | WikiMQA | chat | 0.519 | 0.537 | 0.557 | 0.573 |

Reading:

* ProphetKV's lean is not monotone in p: from p = 0.02 to p = 0.05 rel_pos
  rises in 11 of 12 cells (+0.002 to +0.062; the exception WikiMQA 0.5B chat,
  −0.004), the cell maximum sits at p = 0.05 or 0.1 in 10 of 12 cells (p =
  0.02 in WikiMQA 0.5B chat, which falls at every step; p = 0.2 in WikiMQA 3B
  raw, which rises at every step), and rel_pos falls from that maximum to p =
  0.2 in 11 of 12 cells (by 0.001 to 0.084). Per-model means at p = 0.02 /
  0.05 / 0.1 / 0.2 (mean of the four cells): 0.5B 0.731 / 0.737 / 0.714 /
  0.668; 1.5B 0.596 / 0.634 / 0.640 / 0.624; 3B 0.553 / 0.604 / 0.610 / 0.609:
  the peak is at p = 0.05 for 0.5B and at p = 0.1 for 1.5B and 3B (at 3B p =
  0.05–0.2 are nearly level).

* ProphetKV is late in all 48 cells (12 cells × 4 p): rel_pos 0.534–0.750,
  sign p ≤ 0.0162 in every cell (largest WikiMQA 3B raw at p = 0.02, p 0.0161;
  Holm over the 48 cells leaves it at 0.0161). All 30 examples lie above the
  expectation in 40 of the 48 cells (8 of 12 at p = 0.02, 10 of 12 at p =
  0.05, 10 of 12 at p = 0.1, 12 of 12 at p = 0.2); the other 8 cells have
  29/30 (4 cells: WikiMQA 1.5B chat and 3B chat at p = 0.05 and 0.1), 28/30,
  27/30, 25/30 and 22/30 (the partial cells of the n = 30 section).

* Model size at each p: the per-model mean order 0.5B > 1.5B > 3B holds at
  all four p, the 0.5B range lies above the 1.5B range at every p (0.718–0.750
  against 0.620–0.650 at p = 0.05 and 0.691–0.731 against 0.621–0.657 at p =
  0.1), and the 1.5B and 3B ranges are disjoint at p = 0.05 (1.5B bottom
  0.6197 against 3B top 0.6114) and by only 0.0001 at p = 0.02 (0.5711 against
  0.5710, tied at table precision), and overlap slightly at p = 0.1 (0.6212
  against 0.6262) and p = 0.2 (0.6065 against 0.6254).

* CacheBlend's rel_pos rises monotonically with p in all 12 cells.
  Per-model means at p = 0.02 / 0.05 / 0.1 / 0.2 (0.5B / 1.5B / 3B): 0.503 /
  0.495 / 0.528, 0.516 / 0.519 / 0.547, 0.532 / 0.539 / 0.566, 0.551 / 0.562 /
  0.584. The 3B range lies above both others at every p (0.519–0.542 against
  0.486–0.510 at p = 0.02; 0.537–0.557 against 0.511–0.520 and 0.513–0.527 at
  p = 0.05; 0.573–0.595 against 0.546–0.555 and 0.555–0.571 at p = 0.2). The
  sign test reaches p < 0.05 in 3 of 12 cells at p = 0.02 (all at 3B), 9 of 12
  at p = 0.05 (largest p 0.36), and 12 of 12 at p = 0.1 (all p < 0.001; 25–30
  of 30 examples above) and 12 of 12 at p = 0.2 (all 30/30).

* ProphetKV's set is later than CacheBlend's in all 48 cells: the within-cell
  gap is 0.001–0.249 at p = 0.02 (the two 3B raw cells are effectively tied,
  0.007 and 0.001), 0.043–0.233 at p = 0.05, 0.040–0.196 at p = 0.1 and
  0.018–0.127 at p = 0.2.

* Scope: 30 consecutive examples per cell from example 0 (Musique 0–29;
  WikiMQA 0–29; not a random sample), one GPU, deterministic selections (no
  timing recorded); p = 0.05 and 0.1 are the new points and p = 0.02 and 0.2
  reproduce the n = 30 JSONs exactly; the sign tests treat examples as
  independent; C varies 5,579–6,283 (Musique) and 5,444–6,748 (WikiMQA), Q
  16–50 and 15–58; the uniform expectation is each example's exact (C − 1) /
  (2 C) (0.4999 at these C; stored to 6 dp, the value compared); rel_pos says
  nothing by itself about answer quality.

**Position bias on a second sample (examples 30–59): the p-curve directions
replicate, with ProphetKV's per-model means 0.007–0.013 higher than on the
first sample** (`bench/mask_position.py --models
Qwen/Qwen2.5-0.5B-Instruct,Qwen/Qwen2.5-1.5B-Instruct,Qwen/Qwen2.5-3B-Instruct
--dataset ../ref/cacheblend-ref/inputs/musique_s.json --n 30 --start 30 --p
0.02,0.05,0.1,0.2 --layouts raw,chat --out
bench/results/mask_position_musique_ex30_n30_p4.json` and the same with
`--dataset ../ref/cacheblend-ref/inputs/wikimqa_s.json --out
bench/results/mask_position_wikimqa_ex30_n30_p4.json`; the probe, models,
layouts and p of the p-curve section on the next 30 consecutive examples of
each dataset, indices 30–59, none shared with examples 0–29). Per cell the
sign test compares rel_pos with the example's own `uniform_rel_pos` as in the
p-curve section (exact two-sided, `bench.stats.sign_test`; no ties).

ProphetKV mean relative selected position on the second sample (uniform
0.500), 30 examples per cell:

| model | dataset | layout | p = 0.02 | p = 0.05 | p = 0.1 | p = 0.2 |
|---|---|---:|---:|---:|---:|---:|
| 0.5B | Musique | raw | 0.732 | 0.749 | 0.733 | 0.686 |
| 0.5B | Musique | chat | 0.755 | 0.758 | 0.726 | 0.677 |
| 1.5B | Musique | raw | 0.588 | 0.636 | 0.651 | 0.639 |
| 1.5B | Musique | chat | 0.636 | 0.658 | 0.649 | 0.626 |
| 3B | Musique | raw | 0.545 | 0.609 | 0.624 | 0.624 |
| 3B | Musique | chat | 0.577 | 0.619 | 0.614 | 0.604 |
| 0.5B | WikiMQA | raw | 0.731 | 0.747 | 0.732 | 0.690 |
| 0.5B | WikiMQA | chat | 0.738 | 0.745 | 0.718 | 0.673 |
| 1.5B | WikiMQA | raw | 0.579 | 0.632 | 0.654 | 0.642 |
| 1.5B | WikiMQA | chat | 0.619 | 0.654 | 0.647 | 0.627 |
| 3B | WikiMQA | raw | 0.543 | 0.610 | 0.628 | 0.629 |
| 3B | WikiMQA | chat | 0.575 | 0.627 | 0.627 | 0.617 |

CacheBlend mean relative selected position on the second sample (uniform
0.500), 30 examples per cell:

| model | dataset | layout | p = 0.02 | p = 0.05 | p = 0.1 | p = 0.2 |
|---|---|---:|---:|---:|---:|---:|
| 0.5B | Musique | raw | 0.509 | 0.518 | 0.527 | 0.546 |
| 0.5B | Musique | chat | 0.499 | 0.512 | 0.525 | 0.543 |
| 1.5B | Musique | raw | 0.506 | 0.521 | 0.540 | 0.563 |
| 1.5B | Musique | chat | 0.497 | 0.514 | 0.533 | 0.556 |
| 3B | Musique | raw | 0.533 | 0.549 | 0.571 | 0.588 |
| 3B | Musique | chat | 0.511 | 0.533 | 0.556 | 0.577 |
| 0.5B | WikiMQA | raw | 0.497 | 0.512 | 0.530 | 0.552 |
| 0.5B | WikiMQA | chat | 0.490 | 0.504 | 0.526 | 0.547 |
| 1.5B | WikiMQA | raw | 0.504 | 0.530 | 0.548 | 0.569 |
| 1.5B | WikiMQA | chat | 0.488 | 0.519 | 0.543 | 0.564 |
| 3B | WikiMQA | raw | 0.531 | 0.552 | 0.570 | 0.584 |
| 3B | WikiMQA | chat | 0.513 | 0.539 | 0.556 | 0.573 |

Reading:

* ProphetKV is late in all 48 cells on the second sample too: rel_pos
  0.543–0.758 (lowest WikiMQA 3B raw at p = 0.02, 0.5427; highest Musique 0.5B
  chat at p = 0.05, 0.7585), sign p ≤ 5.8 × 10⁻⁸ in every cell (largest the
  three 29/30 cells, all at p = 0.02: Musique 3B raw, WikiMQA 1.5B chat and
  WikiMQA 3B raw; Holm over the 48 cells leaves the largest adjusted p at
  1.7 × 10⁻⁷). All 30 examples lie above the expectation in 45 of the 48 cells
  (9 of 12 at p = 0.02, and 12 of 12 at each of p = 0.05, 0.1 and 0.2); the
  other three have 29/30.

* The p-curve shape repeats: rel_pos rises from p = 0.02 to p = 0.05 in all 12
  cells (+0.004 to +0.068), the cell maximum sits at p = 0.05 (7 cells), 0.1
  (3 cells) or 0.2 (2 cells: Musique 3B raw and WikiMQA 3B raw, which rise at
  every step; no cell peaks at p = 0.02), and rel_pos falls from that maximum
  to p = 0.2 in 10 of 12 cells (by 0.010 to 0.082). Per-model means at p =
  0.02 / 0.05 / 0.1 / 0.2 (mean of the four cells): 0.5B 0.739 / 0.750 / 0.727
  / 0.681; 1.5B 0.606 / 0.645 / 0.650 / 0.633; 3B 0.560 / 0.616 / 0.623 /
  0.618: the peak is at p = 0.05 for 0.5B and at p = 0.1 for 1.5B and 3B, as
  in the first sample.

* Model size at each p: the per-model mean order 0.5B > 1.5B > 3B holds at all
  four p, and the 0.5B range lies above the 1.5B range at every p (0.731–0.755
  against 0.579–0.636 at p = 0.02). The 1.5B and 3B ranges are disjoint at p =
  0.02, 0.05 and 0.1 (1.5B bottom 0.5795, 0.6318 and 0.6475 against 3B top
  0.5770, 0.6266 and 0.6279) and overlap slightly at p = 0.2 (0.6260 against
  0.6291); the first sample was disjoint at p = 0.05 and by only 0.0001 at p =
  0.02.

* CacheBlend's rel_pos rises monotonically with p in all 12 cells and its 3B
  range lies above both others at every p (0.511–0.533 against 0.488–0.509 at
  p = 0.02). Per-model means at p = 0.02 / 0.05 / 0.1 / 0.2 (0.5B / 1.5B /
  3B): 0.499 / 0.499 / 0.522, 0.511 / 0.521 / 0.543, 0.527 / 0.541 / 0.563,
  0.547 / 0.563 / 0.581. The sign test reaches p < 0.05 in 3 of 12 cells at p
  = 0.02 (all at 3B), 10 of 12 at p = 0.05 (largest p 0.20), 12 of 12 at p =
  0.1 (largest p 8.4 × 10⁻⁶; 27–30 of 30 examples above) and 12 of 12 at p =
  0.2 (largest p 8.7 × 10⁻⁷; 28–30 above; 8 cells all 30/30 against 12 in the
  first sample).

* ProphetKV's set is later than CacheBlend's in all 48 cells: the within-cell
  gap is 0.012–0.255 at p = 0.02 (the two 3B raw cells, effectively tied at
  0.007 and 0.001 in the first sample, are 0.0124 and 0.0115 here),
  0.059–0.246 at p = 0.05, 0.053–0.205 at p = 0.1 and 0.027–0.139 at p = 0.2.

* Sample-to-sample shift: ProphetKV's 12 per-model means (model × p) are all
  higher than on examples 0–29, by 0.007 to 0.013 (e.g. 0.5B at p = 0.05:
  0.750 against 0.737; 0.5B at p = 0.2: 0.681 against 0.668), and 40 of 48
  cell means are higher (by up to 0.030; the other 8 are lower by up to
  0.006). CacheBlend's per-model means differ by −0.006 to +0.004: lower at
  0.5B and 3B at all four p (by 0.003 to 0.006) and higher at 1.5B at all four
  p (by 0.0005 to 0.004).

* Scope: 30 consecutive examples per cell (Musique 30–59; WikiMQA 30–59; none
  shared with the 0–29 first sample; not a random sample), one GPU,
  deterministic selections (no timing recorded); the sign tests treat examples
  as independent, and the 30 examples are shared across p within a cell, so
  the cells are not independent either; C varies 5,489–6,763 (Musique) and
  5,675–7,020 (WikiMQA), Q 16–61 and 16–60; the uniform expectation is each
  example's exact (C − 1) / (2 C) (0.4999 at these C; stored to 6 dp, the
  value compared); rel_pos says nothing by itself about answer quality; same
  checkpoints and GPU as the first sample, so this repeats the probe on new
  examples, not a new engine.

**Paired tests of the p-curve steps over both samples (60 examples per cell):
ProphetKV's 0.02 → 0.05 rise is significant in 10 of 12 cells (the two 0.5B
chat cells are not), while CacheBlend rises at every adjacent step in all 12** (`bench/mask_position_paired.py --models
Qwen/Qwen2.5-0.5B-Instruct,Qwen/Qwen2.5-1.5B-Instruct,Qwen/Qwen2.5-3B-Instruct
--samples
Musique=bench/results/mask_position_musique_n30_p4.json,bench/results/mask_position_musique_ex30_n30_p4.json
WikiMQA=bench/results/mask_position_wikimqa_n30_p4.json,bench/results/mask_position_wikimqa_ex30_n30_p4.json
--out bench/results/mask_position_rise_paired.json`; CPU, reads the two stored
samples of each dataset — examples 0–29 and 30–59, 60 per cell — and takes,
per example, rel_pos(later p) − rel_pos(earlier p) on the same layout and
rule. Per cell: mean Δ, SE, t, normal-approximation p, 95 % percentile
bootstrap CI (2,000 resamples, seed 0), W/L/T and the exact sign-test p
(`bench.stats.compare`); `holm_p` adjusts the pooled p over the 12 cells of
the same (rule, step), both datasets and all models and layouts).

ProphetKV rise from p = 0.02 to p = 0.05, paired per example over both samples
(60 examples per cell; Δ = rel_pos(0.05) − rel_pos(0.02)):

| dataset | model | layout | Δ | SE | t | p | 95 % CI | W/L/T | sign p |
|---|---|---:|---:|---:|---:|---:|---|---:|---:|
| Musique | 0.5B | raw | +0.0204 | 0.0026 | +7.95 | <0.001 | [+0.0153, +0.0253] | 50/10/0 | <0.001 |
| Musique | 0.5B | chat | +0.0028 | 0.0023 | +1.25 | 0.210 | [−0.0019, +0.0072] | 37/23/0 | 0.092 |
| Musique | 1.5B | raw | +0.0490 | 0.0036 | +13.45 | <0.001 | [+0.0416, +0.0557] | 57/3/0 | <0.001 |
| Musique | 1.5B | chat | +0.0229 | 0.0029 | +7.90 | <0.001 | [+0.0170, +0.0286] | 52/8/0 | <0.001 |
| Musique | 3B | raw | +0.0628 | 0.0028 | +22.39 | <0.001 | [+0.0570, +0.0680] | 60/0/0 | <0.001 |
| Musique | 3B | chat | +0.0404 | 0.0028 | +14.27 | <0.001 | [+0.0345, +0.0460] | 57/3/0 | <0.001 |
| WikiMQA | 0.5B | raw | +0.0108 | 0.0028 | +3.84 | <0.001 | [+0.0052, +0.0162] | 46/14/0 | <0.001 |
| WikiMQA | 0.5B | chat | +0.0017 | 0.0027 | +0.65 | 0.516 | [−0.0033, +0.0070] | 35/25/0 | 0.245 |
| WikiMQA | 1.5B | raw | +0.0505 | 0.0034 | +14.83 | <0.001 | [+0.0437, +0.0574] | 59/1/0 | <0.001 |
| WikiMQA | 1.5B | chat | +0.0318 | 0.0030 | +10.58 | <0.001 | [+0.0257, +0.0377] | 55/5/0 | <0.001 |
| WikiMQA | 3B | raw | +0.0651 | 0.0032 | +20.52 | <0.001 | [+0.0590, +0.0714] | 59/1/0 | <0.001 |
| WikiMQA | 3B | chat | +0.0477 | 0.0032 | +15.04 | <0.001 | [+0.0417, +0.0540] | 59/1/0 | <0.001 |

Adjacent steps, pooled over both samples (mean Δ over 60 examples,
normal-approximation p in parentheses; PKV = ProphetKV, CB = CacheBlend):

| dataset | model | layout | PKV 0.02→0.05 | PKV 0.05→0.1 | PKV 0.1→0.2 | CB 0.02→0.05 | CB 0.05→0.1 | CB 0.1→0.2 |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| Musique | 0.5B | raw | +0.0204 (<0.001) | −0.0178 (<0.001) | −0.0480 (<0.001) | +0.0091 (<0.001) | +0.0132 (<0.001) | +0.0194 (<0.001) |
| Musique | 0.5B | chat | +0.0028 (0.21) | −0.0326 (<0.001) | −0.0503 (<0.001) | +0.0155 (<0.001) | +0.0152 (<0.001) | +0.0187 (<0.001) |
| Musique | 1.5B | raw | +0.0490 (<0.001) | +0.0175 (<0.001) | −0.0140 (<0.001) | +0.0195 (<0.001) | +0.0180 (<0.001) | +0.0243 (<0.001) |
| Musique | 1.5B | chat | +0.0229 (<0.001) | −0.0087 (<0.001) | −0.0222 (<0.001) | +0.0218 (<0.001) | +0.0188 (<0.001) | +0.0234 (<0.001) |
| Musique | 3B | raw | +0.0628 (<0.001) | +0.0147 (<0.001) | −0.0001 (0.92) | +0.0152 (<0.001) | +0.0201 (<0.001) | +0.0188 (<0.001) |
| Musique | 3B | chat | +0.0404 (<0.001) | −0.0025 (0.15) | −0.0091 (<0.001) | +0.0225 (<0.001) | +0.0214 (<0.001) | +0.0217 (<0.001) |
| WikiMQA | 0.5B | raw | +0.0108 (<0.001) | −0.0143 (<0.001) | −0.0426 (<0.001) | +0.0123 (<0.001) | +0.0155 (<0.001) | +0.0194 (<0.001) |
| WikiMQA | 0.5B | chat | +0.0017 (0.52) | −0.0271 (<0.001) | −0.0424 (<0.001) | +0.0134 (<0.001) | +0.0193 (<0.001) | +0.0198 (<0.001) |
| WikiMQA | 1.5B | raw | +0.0505 (<0.001) | +0.0223 (<0.001) | −0.0122 (<0.001) | +0.0238 (<0.001) | +0.0200 (<0.001) | +0.0216 (<0.001) |
| WikiMQA | 1.5B | chat | +0.0318 (<0.001) | −0.0073 (<0.001) | −0.0177 (<0.001) | +0.0283 (<0.001) | +0.0228 (<0.001) | +0.0217 (<0.001) |
| WikiMQA | 3B | raw | +0.0651 (<0.001) | +0.0153 (<0.001) | +0.0038 (0.036) | +0.0204 (<0.001) | +0.0174 (<0.001) | +0.0134 (<0.001) |
| WikiMQA | 3B | chat | +0.0477 (<0.001) | −0.0014 (0.53) | −0.0061 (0.0015) | +0.0217 (<0.001) | +0.0183 (<0.001) | +0.0169 (<0.001) |

Reading:

* ProphetKV's rise from p = 0.02 to p = 0.05 over 60 examples is positive in
  all 12 cells (Δ +0.002 to +0.065) and significant (normal p < 0.05) in 10;
  the exceptions are 0.5B chat (Musique 0.5B chat +0.0028, t +1.25, p 0.210,
  37/23; WikiMQA 0.5B chat +0.0017, t +0.65, p 0.516, 35/25). Holm over the 12
  cells keeps the 10 (adjusted p ≤ 0.000375; largest WikiMQA 0.5B raw, p
  0.000125 → 0.000375) and leaves the two 0.5B chat cells at 0.42 and 0.516.
  The exact sign test agrees: p < 0.05 in the same 10 cells (the two failures
  have sign p 0.092 and 0.245). The largest rises are at 3B raw (+0.063
  Musique, +0.065 WikiMQA); 59 or more of the 60 examples rise at Musique 3B
  raw (60/60), WikiMQA 1.5B raw (59/60), WikiMQA 3B raw (59/60), WikiMQA 3B
  chat (59/60).

* The two 30-example samples point the same way in 11 of 12 cells: per-sample
  Δ is positive in both everywhere except WikiMQA 0.5B chat (primary −0.0039,
  t −0.91; replication +0.0074, t +2.51). In the 10 cells that are significant
  pooled, both samples' Δ is positive with per-sample |t| ≥ 4.38 in 9, the
  exception WikiMQA 0.5B raw (primary +0.0058, t +1.17; replication +0.0159, t
  +6.37); Musique 0.5B chat is positive but small in both (+0.0017, t +0.68;
  +0.0040, t +1.05).

* The rest of the ProphetKV ladder: 0.05 → 0.1 rises in the raw cells at 1.5B
  and 3B (4 cells, +0.015 to +0.022, t +8.47 to +11.03; three of the four then
  peak at p = 0.1, WikiMQA 3B raw keeps rising to 0.2) and falls in the 0.5B
  cells (4 cells, −0.033 to −0.014, t ≤ −8.17) and in 1.5B chat (2 cells,
  −0.009 / −0.007, t −5.66 / −3.61); 3B chat is flat between 0.05 and 0.1
  (−0.0025 p 0.15; −0.0014 p 0.53). Then 0.1 → 0.2 falls in 10 of 12 cells (by
  0.006 to 0.050; |t| ≥ 3.18; Holm < 0.05 in all 10), is flat at Musique 3B
  raw (−0.0001 p 0.92) and rises slightly at WikiMQA 3B raw (+0.0038 p 0.036,
  Holm 0.0727). On the pooled 60 examples the cell peak sits at p = 0.05 in 8
  cells (0.5B, 1.5B chat, 3B chat, both datasets), p = 0.1 in 3 (both 1.5B
  raw; and Musique 3B raw, where p = 0.1 and 0.2 are level) and p = 0.2 in 1
  (WikiMQA 3B raw).

* CacheBlend rises at every adjacent step in all 12 cells: 0.02 → 0.05 by
  +0.009 to +0.028 (Holm p ≤ 0.000216), 0.05 → 0.1 by +0.013 to +0.023 (Holm p
  < 0.001) and 0.1 → 0.2 by +0.013 to +0.024 (Holm p < 0.001): p < 0.05 in all
  36 step-by-cell tests, Holm < 0.05 in all 36, and per-sample Δ has the same
  sign in both samples in 12 of 12 cells for each step.

* Scope: the pooled sample is the 60 consecutive examples per cell (indices
  0–59: the first sample 0–29 and the replication 30–59; not a random sample),
  from one GPU and the same checkpoints; the paired difference is taken within
  the same example, layout and rule; the pooled SE and CI include any shift
  between the two samples; the p column is the normal-approximation p of
  `bench.stats.compare` (a t distribution with 59 df gives slightly larger p
  in the borderline cells; the exact sign p is reported beside it in the first
  table); the sign tests treat examples as independent, which consecutive
  examples may not be; Holm is applied within each (rule, step) over the 12
  cells of both datasets, models and layouts, treating the 12 tests as
  independent though they share examples and layouts; rel_pos says nothing by
  itself about answer quality.

**Paired tests of the p-curve steps over all three samples (90 examples per
cell): ProphetKV's 0.02 → 0.05 rise is significant in 10 of 12 cells, the
same two 0.5B chat cells excepted; the third sample agrees with the
replication on WikiMQA 0.5B chat, where the pooled 90 is still not
significant** (`bench/mask_position_paired.py --models
Qwen/Qwen2.5-0.5B-Instruct,Qwen/Qwen2.5-1.5B-Instruct,Qwen/Qwen2.5-3B-Instruct
--samples
Musique=bench/results/mask_position_musique_n30_p4.json,bench/results/mask_position_musique_ex30_n30_p4.json,bench/results/mask_position_musique_ex60_n30_p4.json
WikiMQA=bench/results/mask_position_wikimqa_n30_p4.json,bench/results/mask_position_wikimqa_ex30_n30_p4.json,bench/results/mask_position_wikimqa_ex60_n30_p4.json
--out bench/results/mask_position_rise_paired90.json`; CPU, reads the three
stored samples of each dataset — examples 0–29, 30–59 and 60–89, 90 per cell —
and takes, per example, rel_pos(later p) − rel_pos(earlier p) on the same
layout and rule. Per cell: mean Δ, SE, t, normal-approximation p, 95 %
percentile bootstrap CI (2,000 resamples, seed 0), W/L/T and the exact
sign-test p (`bench.stats.compare`); `holm_p` adjusts the pooled p over the 12
cells of the same (rule, step), both datasets and all models and layouts.
The third sample's probe files are `mask_position_musique_ex60_n30_p4.json`
and `mask_position_wikimqa_ex60_n30_p4.json` (same probe, models, layouts and
p as the earlier two samples, `--n 30 --start 60`).

ProphetKV rise from p = 0.02 to p = 0.05, paired per example over all three
samples (90 examples per cell; Δ = rel_pos(0.05) − rel_pos(0.02)):

| dataset | model | layout | Δ | SE | t | p | 95 % CI | W/L/T | sign p |
|---|---|---:|---:|---:|---:|---:|---|---:|---:|
| Musique | 0.5B | raw | +0.0198 | 0.0021 | +9.44 | <0.001 | [+0.0158, +0.0237] | 75/15/0 | <0.001 |
| Musique | 0.5B | chat | +0.0001 | 0.0020 | +0.03 | 0.972 | [−0.0039, +0.0041] | 50/40/0 | 0.343 |
| Musique | 1.5B | raw | +0.0487 | 0.0027 | +18.19 | <0.001 | [+0.0432, +0.0540] | 87/3/0 | <0.001 |
| Musique | 1.5B | chat | +0.0228 | 0.0023 | +9.81 | <0.001 | [+0.0182, +0.0273] | 77/13/0 | <0.001 |
| Musique | 3B | raw | +0.0612 | 0.0023 | +26.60 | <0.001 | [+0.0567, +0.0658] | 90/0/0 | <0.001 |
| Musique | 3B | chat | +0.0401 | 0.0025 | +15.87 | <0.001 | [+0.0352, +0.0449] | 84/6/0 | <0.001 |
| WikiMQA | 0.5B | raw | +0.0132 | 0.0024 | +5.59 | <0.001 | [+0.0085, +0.0176] | 70/20/0 | <0.001 |
| WikiMQA | 0.5B | chat | +0.0037 | 0.0023 | +1.61 | 0.107 | [−0.0009, +0.0080] | 54/36/0 | 0.073 |
| WikiMQA | 1.5B | raw | +0.0529 | 0.0027 | +19.61 | <0.001 | [+0.0475, +0.0583] | 89/1/0 | <0.001 |
| WikiMQA | 1.5B | chat | +0.0337 | 0.0023 | +14.54 | <0.001 | [+0.0292, +0.0383] | 84/6/0 | <0.001 |
| WikiMQA | 3B | raw | +0.0704 | 0.0027 | +25.96 | <0.001 | [+0.0650, +0.0755] | 89/1/0 | <0.001 |
| WikiMQA | 3B | chat | +0.0507 | 0.0026 | +19.24 | <0.001 | [+0.0458, +0.0558] | 89/1/0 | <0.001 |

The two 0.5B chat cells by sample (Δ = rel_pos(0.05) − rel_pos(0.02); samples of
30 examples each; `pooled` is the 90-example result of the table above):

| dataset | model | layout | sample | examples | Δ | SE | t | p | W/L/T |
|---|---|---|---:|---|---:|---:|---:|---:|---:|
| Musique | 0.5B | chat | 1 | 0–29 | +0.0017 | 0.0026 | +0.68 | 0.499 | 18/12/0 |
| Musique | 0.5B | chat | 2 | 30–59 | +0.0040 | 0.0038 | +1.05 | 0.295 | 19/11/0 |
| Musique | 0.5B | chat | 3 | 60–89 | −0.0055 | 0.0040 | −1.38 | 0.168 | 13/17/0 |
| Musique | 0.5B | chat | pooled | 0–89 | +0.0001 | 0.0020 | +0.03 | 0.972 | 50/40/0 |
| WikiMQA | 0.5B | chat | 1 | 0–29 | −0.0039 | 0.0043 | −0.91 | 0.363 | 14/16/0 |
| WikiMQA | 0.5B | chat | 2 | 30–59 | +0.0074 | 0.0030 | +2.51 | 0.012 | 21/9/0 |
| WikiMQA | 0.5B | chat | 3 | 60–89 | +0.0075 | 0.0042 | +1.80 | 0.072 | 19/11/0 |
| WikiMQA | 0.5B | chat | pooled | 0–89 | +0.0037 | 0.0023 | +1.61 | 0.107 | 54/36/0 |

Adjacent steps, pooled over all three samples (mean Δ over 90 examples,
normal-approximation p in parentheses; PKV = ProphetKV, CB = CacheBlend):

| dataset | model | layout | PKV 0.02→0.05 | PKV 0.05→0.1 | PKV 0.1→0.2 | CB 0.02→0.05 | CB 0.05→0.1 | CB 0.1→0.2 |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| Musique | 0.5B | raw | +0.0198 (<0.001) | −0.0192 (<0.001) | −0.0470 (<0.001) | +0.0104 (<0.001) | +0.0127 (<0.001) | +0.0197 (<0.001) |
| Musique | 0.5B | chat | +0.0001 (0.97) | −0.0316 (<0.001) | −0.0501 (<0.001) | +0.0157 (<0.001) | +0.0152 (<0.001) | +0.0197 (<0.001) |
| Musique | 1.5B | raw | +0.0487 (<0.001) | +0.0178 (<0.001) | −0.0148 (<0.001) | +0.0192 (<0.001) | +0.0177 (<0.001) | +0.0240 (<0.001) |
| Musique | 1.5B | chat | +0.0228 (<0.001) | −0.0107 (<0.001) | −0.0242 (<0.001) | +0.0220 (<0.001) | +0.0193 (<0.001) | +0.0233 (<0.001) |
| Musique | 3B | raw | +0.0612 (<0.001) | +0.0144 (<0.001) | −0.0004 (0.71) | +0.0182 (<0.001) | +0.0197 (<0.001) | +0.0189 (<0.001) |
| Musique | 3B | chat | +0.0401 (<0.001) | −0.0026 (0.058) | −0.0108 (<0.001) | +0.0234 (<0.001) | +0.0208 (<0.001) | +0.0219 (<0.001) |
| WikiMQA | 0.5B | raw | +0.0132 (<0.001) | −0.0149 (<0.001) | −0.0450 (<0.001) | +0.0133 (<0.001) | +0.0139 (<0.001) | +0.0183 (<0.001) |
| WikiMQA | 0.5B | chat | +0.0037 (0.11) | −0.0273 (<0.001) | −0.0453 (<0.001) | +0.0160 (<0.001) | +0.0166 (<0.001) | +0.0190 (<0.001) |
| WikiMQA | 1.5B | raw | +0.0529 (<0.001) | +0.0216 (<0.001) | −0.0140 (<0.001) | +0.0260 (<0.001) | +0.0200 (<0.001) | +0.0207 (<0.001) |
| WikiMQA | 1.5B | chat | +0.0337 (<0.001) | −0.0062 (<0.001) | −0.0192 (<0.001) | +0.0299 (<0.001) | +0.0220 (<0.001) | +0.0211 (<0.001) |
| WikiMQA | 3B | raw | +0.0704 (<0.001) | +0.0167 (<0.001) | +0.0029 (0.033) | +0.0207 (<0.001) | +0.0171 (<0.001) | +0.0142 (<0.001) |
| WikiMQA | 3B | chat | +0.0507 (<0.001) | +0.0002 (0.91) | −0.0063 (<0.001) | +0.0236 (<0.001) | +0.0189 (<0.001) | +0.0174 (<0.001) |

Reading:

* ProphetKV 0.02 → 0.05 over 90: positive in 12 of 12 cells, p < 0.05 and
  Holm < 0.05 in 10. The ten significant cells rise by +0.0132 to +0.0704
  (t +5.59 to +26.60; Holm p ≤ 6.75e-08, the largest the WikiMQA 0.5B raw
  cell) — the same ten as at 60 examples. The two 0.5B chat cells stay
  insignificant: Musique +0.0001 (t +0.03, p 0.972, 50/40/0) and WikiMQA
  +0.0037 (t +1.61, p 0.107, 54/36/0, sign p 0.073).
* The sign flip between the first two samples in WikiMQA 0.5B chat is
  followed by a third sample that agrees with the replication: the sample
  means are −0.0039 (p 0.363), +0.0074 (p 0.012) and +0.0075 (p 0.072). Two of the three samples are
  positive and of similar size, but the pooled 90-example mean +0.0037 is
  still not significant (p 0.107; sign p 0.073). Musique 0.5B chat is near
  zero in all three samples (+0.0017, +0.0040, −0.0055; pooled +0.0001).
  Per sample, the sign of Δ agrees in all three samples in 10 of 12 cells
  (every cell except these two); in the ten cells significant at 90, all
  three samples are individually significant (p < 0.05) in 9 — the exception
  is WikiMQA 0.5B raw (sample p 0.242, 1.91e-10, 1.99e-05; pooled +0.0132).
* 0.05 → 0.1 over 90: rises in the four raw 1.5B / 3B cells (+0.0144 to
  +0.0216, p < 0.001), falls in the 0.5B cells (4) and the 1.5B chat cells
  (2) (−0.0062 to −0.0316) and is flat at 3B chat (Musique −0.0026, p 0.058;
  WikiMQA +0.0002, p 0.905); p < 0.05 and Holm < 0.05 in 10 of 12 cells.
* 0.1 → 0.2 over 90: negative and significant in 10 of 12 cells (by 0.0063
  to 0.0501; |t| ≥ 4.08; Holm < 0.05 in 10); another is negative but flat
  (Musique 3B raw, −0.0004, p 0.706) and WikiMQA 3B raw rises slightly
  (+0.0029, p 0.033, Holm 0.066).
* Pooled over 90 examples the ProphetKV rel_pos peak sits at p = 0.05 in 7
  cells, p = 0.1 in 4 and p = 0.2 in 1. Against the 60-example peak counts
  (8 / 3 / 1) one cell moves: WikiMQA 3B chat, from 0.05 to 0.1, where
  p = 0.05 and 0.1 are level (0.6138 against 0.6140).
* CacheBlend rises at every adjacent step in all 12 cells: 0.02 → 0.05 by
  +0.010 to +0.030 (Holm p ≤ 2.74e-06), 0.05 → 0.1 by +0.013 to +0.022 (Holm
  p < 0.001) and 0.1 → 0.2 by +0.014 to +0.024 (Holm p < 0.001): p < 0.05 in
  all 36 step-by-cell tests, Holm < 0.05 in all 36, and per-sample Δ has the
  same sign in all three samples in 12 of 12 cells for each step.
* Scope: the pooled sample is the 90 consecutive examples per cell (indices
  0–89: three samples of 30, not a random sample), from one GPU and the same
  checkpoints; the paired difference is taken within the same example, layout
  and rule; the pooled SE and CI include any shift between the samples; the p
  column is the normal-approximation p of `bench.stats.compare` (the exact
  sign p is reported beside it in the first table); the sign tests treat
  examples as independent, which consecutive examples may not be; Holm is
  applied within each (rule, step) over the 12 cells of both datasets, models
  and layouts, treating the 12 tests as independent though they share
  examples and layouts; rel_pos says nothing by itself about answer quality.

**Anomaly study — first-token logit probe, Qwen2.5-3B-Instruct, Musique
n=150, p=0.2, raw layout** (`bench/results/first_token_3b_n150_p02.json`,
`bench/first_token_probe.py`; paired tables from
`bench/first_token_analyze.py`; same gold encodings and engine defaults as
the 1.5B raw probe above; the matching current-engine eval
`musique_3b_n150_p02_cudnn.json` gives F1 full 0.251, naive 0.168,
CacheBlend 0.298, ProphetKV 0.315):

| mode | mean top-1 prob | mean entropy | top-1 = gold | mean gold prob | median gold rank |
|---|---:|---:|---:|---:|---:|
| full prefill | 0.659 | 1.238 | 0.213 | 0.1844 | 6.0 |
| naive reuse | 0.629 | 1.487 | 0.147 | 0.1375 | 13.5 |
| CacheBlend HKVD | 0.644 | 1.216 | 0.233 | 0.1755 | 11.0 |
| ProphetKV | 0.593 | 1.460 | 0.273 | 0.1845 | 10.0 |

Paired differences over the 150 examples (mean, SE, t, p, 95 % CI, W/L/T,
exact sign p; nine uncorrected comparisons):

| comparison | metric | Δ | SE | t | p | 95 % CI | W/L/T | sign p |
|---|---|---:|---:|---:|---:|---|---:|---:|
| ProphetKV − full | gold prob | +0.0001 | 0.0190 | 0.01 | 0.994 | [−0.0377, +0.0368] | 65/73/12 | 0.551 |
| CacheBlend − full | gold prob | −0.0089 | 0.0172 | −0.52 | 0.604 | [−0.0430, +0.0250] | 61/78/11 | 0.175 |
| ProphetKV − CacheBlend | gold prob | +0.0090 | 0.0121 | 0.75 | 0.454 | [−0.0141, +0.0343] | 86/48/16 | 0.001 |
| ProphetKV − full | top-1 prob | −0.0662 | 0.0217 | −3.05 | 0.002 | [−0.1079, −0.0267] | 59/91/0 | 0.011 |
| CacheBlend − full | top-1 prob | −0.0150 | 0.0222 | −0.67 | 0.501 | [−0.0578, +0.0273] | 66/84/0 | 0.165 |
| ProphetKV − CacheBlend | top-1 prob | −0.0512 | 0.0193 | −2.65 | 0.008 | [−0.0875, −0.0144] | 65/85/0 | 0.121 |
| ProphetKV − full | entropy | +0.2221 | 0.0689 | 3.22 | 0.001 | [+0.0936, +0.3533] | 93/57/0 | 0.004 |
| CacheBlend − full | entropy | −0.0224 | 0.0766 | −0.29 | 0.769 | [−0.1683, +0.1288] | 81/69/0 | 0.369 |
| ProphetKV − CacheBlend | entropy | +0.2445 | 0.0655 | 3.73 | <0.001 | [+0.1207, +0.3747] | 95/55/0 | 0.001 |

Top-1 agreement: ProphetKV vs full 0.473, CacheBlend vs full 0.440,
ProphetKV vs CacheBlend 0.620. Cross-check against the stored current-engine
eval (`musique_3b_n150_p02_cudnn.json`, which stores the greedy
`first_token_id`): matched **150/150 for all four modes**
(`bench/results/first_token_3b_crosscheck.json`) — the probe's top-1 token id
is the evaluation's greedy first step.

Reading:

* Gold first-token probability does not separate the modes at 3B:
  ProphetKV − full +0.0001 (t 0.01, p 0.99), CacheBlend − full −0.0089
  (t −0.52, p 0.60), ProphetKV − CacheBlend +0.0090 (t 0.75, p 0.45).
  Median gold rank: full 6.0, naive 13.5, CacheBlend 11.0, ProphetKV 10.0;
  top-1 = gold on 21 % (full), 15 % (naive), 23 % (CacheBlend), 27 %
  (ProphetKV).
* Sharpness is the reverse of the 1.5B order among the reuse rules:
  ProphetKV is flatter than full — top-1 prob −0.066 (t −3.05, p 0.002;
  59/91) and entropy +0.222 (t 3.22, p 0.001; 93/57) — and flatter than
  CacheBlend (top-1 prob −0.051, t −2.65, p 0.008; entropy +0.244, t 3.73,
  p < 0.001). CacheBlend is level with full on sharpness (top-1 prob −0.015,
  t −0.67; entropy −0.022, t −0.29). Naive is flatter still on entropy
  (1.487 vs ProphetKV 1.460; its top-1 prob 0.629 lies between ProphetKV's
  0.593 and full's 0.659). Under the 0.05/9 threshold the
  ProphetKV − full and ProphetKV − CacheBlend entropy differences and the
  ProphetKV − full top-1 prob difference survive; the ProphetKV − CacheBlend
  top-1 prob difference (p 0.008) is nominal. The 1.5B sharpness ordering
  (ProphetKV ≈ full, CacheBlend flatter) therefore does not extend to 3B:
  on Musique raw at 3B the reuse modes' F1 is at or above full's (§4, 3B
  section) while ProphetKV's first-token distribution is flatter than
  full's.
* Top-1 agreement with full is 47 % (ProphetKV) and 44 % (CacheBlend),
  similar to the 1.5B raw layout (42/37 %).

**Anomaly study — first-token logit probe, Qwen2.5-3B-Instruct, WikiMQA
n=150, p=0.2, raw layout** (`bench/results/first_token_3b_wikimqa_n150_p02.json`,
`bench/first_token_probe.py`; paired tables from
`bench/first_token_analyze.py`; same gold encodings and engine defaults as
the 3B Musique raw probe above; the matching current-engine eval
`wikimqa_3b_n150_p02.json` gives F1 full 0.365, naive 0.232, CacheBlend
0.291, ProphetKV 0.343):

| mode | mean top-1 prob | mean entropy | top-1 = gold | mean gold prob | median gold rank |
|---|---:|---:|---:|---:|---:|
| full prefill | 0.658 | 1.119 | 0.400 | 0.3112 | 2.0 |
| naive reuse | 0.679 | 1.279 | 0.327 | 0.3016 | 1.0 |
| CacheBlend HKVD | 0.671 | 1.077 | 0.320 | 0.2859 | 2.0 |
| ProphetKV | 0.668 | 1.117 | 0.373 | 0.2970 | 2.0 |

Paired differences over the 150 examples (mean, SE, t, p, 95 % CI, W/L/T,
exact sign p; nine uncorrected comparisons):

| comparison | metric | Δ | SE | t | p | 95 % CI | W/L/T | sign p |
|---|---|---:|---:|---:|---:|---|---:|---:|
| ProphetKV − full | gold prob | −0.0142 | 0.0166 | −0.85 | 0.395 | [−0.0467, +0.0188] | 72/70/8 | 0.933 |
| CacheBlend − full | gold prob | −0.0253 | 0.0174 | −1.46 | 0.145 | [−0.0591, +0.0086] | 74/67/9 | 0.614 |
| ProphetKV − CacheBlend | gold prob | +0.0112 | 0.0086 | 1.30 | 0.194 | [−0.0052, +0.0279] | 75/66/9 | 0.501 |
| ProphetKV − full | top-1 prob | +0.0103 | 0.0186 | 0.56 | 0.578 | [−0.0264, +0.0474] | 79/71/0 | 0.568 |
| CacheBlend − full | top-1 prob | +0.0131 | 0.0191 | 0.69 | 0.493 | [−0.0240, +0.0510] | 84/66/0 | 0.165 |
| ProphetKV − CacheBlend | top-1 prob | −0.0028 | 0.0153 | −0.18 | 0.857 | [−0.0343, +0.0268] | 70/80/0 | 0.463 |
| ProphetKV − full | entropy | −0.0017 | 0.0587 | −0.03 | 0.977 | [−0.1254, +0.1136] | 74/76/0 | 0.935 |
| CacheBlend − full | entropy | −0.0420 | 0.0588 | −0.72 | 0.474 | [−0.1589, +0.0712] | 66/84/0 | 0.165 |
| ProphetKV − CacheBlend | entropy | +0.0404 | 0.0512 | 0.79 | 0.430 | [−0.0584, +0.1474] | 85/65/0 | 0.121 |

Top-1 agreement: ProphetKV vs full 0.567, CacheBlend vs full 0.487,
ProphetKV vs CacheBlend 0.707. Cross-check against the stored current-engine
eval (`wikimqa_3b_n150_p02.json`, which stores the greedy `first_token_id`):
matched **150/150 for all four modes**
(`bench/results/first_token_3b_wikimqa_crosscheck.json`) — the probe's top-1
token id is the evaluation's greedy first step.

Reading:

* Gold first-token probability does not separate the modes at 3B on WikiMQA
  either: ProphetKV − full −0.014 (t −0.85, p 0.395), CacheBlend − full
  −0.025 (t −1.46, p 0.145), ProphetKV − CacheBlend +0.011 (t 1.30,
  p 0.194).
  Median gold rank: full 2.0, naive 1.0, CacheBlend 2.0, ProphetKV 2.0;
  top-1 = gold on 40 % (full), 33 % (naive), 32 % (CacheBlend), 37 %
  (ProphetKV).
* No sharpness split at all: all nine paired differences are
  non-significant.  ProphetKV ≈ full (top-1 prob +0.010, t 0.56; entropy
  −0.002, t −0.03), CacheBlend ≈ full (top-1 prob +0.013, t 0.69; entropy
  −0.042, t −0.72), ProphetKV ≈ CacheBlend (top-1 prob −0.003, t −0.18;
  entropy +0.040, t 0.79).  The 3B Musique raw reversal (ProphetKV flatter
  than full) is therefore not a property of the 3B model alone: on WikiMQA
  at 3B no mode separates significantly from full on sharpness (though the
  intervals are wide: CacheBlend − full entropy 95 % CI [−0.159, +0.071],
  ProphetKV − full [−0.125, +0.114]).  Naive is flatter than full on
  entropy (1.279 vs 1.119) while its median gold rank is 1.0.
* Top-1 agreement with full is 57 % (ProphetKV) and 49 % (CacheBlend),
  higher than in the 3B Musique raw probe (47/44 %) and lower than in the
  0.5B WikiMQA raw probe (73/69 %).

## 5. Things that surprised us

* LMCache's in-process HKVD scores `K` deviation (the code variable is
  `diff_k`), while the CacheBlend paper/reference scores `V` (`||ΔV||_2`).
  A replacement must pick one deliberately; we follow the reference.
* In the current vLLM path (LMCacheMPConnector + MP blend server) the blend
  RPCs have no public client: the public MP connector does prefix reuse
  only, and the blend client is the private plugin (`lmcache_cacheblend`;
  §1). A community implementation of ProphetKV for LMCache has to either
  target the legacy in-process blender or the private plugin's hook.

## 6. Production insertion path: the LMCache MP blend server and the vLLM v1 connector (research, 1 Jan 2027)

Snapshots: LMCache main `04f6f00` (24 Dec 2026), vLLM main `145e89d`
(27 Dec 2026).  A read-only research pass over the vendored trees; the
citations below were spot-checked against the files (1 Jan 2027).

### 6.1 The MP blend server (`lmcache/v1/multiprocess/modules/blend/`)

* **RPCs.** `CB_UNIFIED_LOOKUP(key, tp_size, engine_id)` returns the prefix
  coverage, the matched non-prefix chunk ranges and segmented-prefix ranges
  (`blend/lookup.py`; types in `v1/common/custom_types.py`);
  `CB_RETRIEVE_PRE_COMPUTED(key, cb_match_result[], gpu_block_ids, instance_id,
  event_ipc)` scatters the matched rows into paged KV (K-only re-RoPE of
  shifted matches; all-or-nothing with reason codes, `blend/retrieve.py`);
  `CB_REGISTER_ROPE(instance_id, cos_sin_ipc[], head_size, is_neox,
  group_to_cache[], group_rot[][], group_head_size[], kv_quant)` registers the
  RoPE tables per engine group (`blend/registration.py:56`); `CB_REORDER_PLAN`
  and the store side live in `blend/module.py` / `blend/store.py`.  The module
  is built only for `lmcache server --engine-type blend` (`blend/module.py:86-92`);
  its blend RPCs have no in-tree caller outside tests (§1).
* **Sliding-window groups.** `GroupKind = attention | recurrent | aux`
  (`v1/common/attn_window.py`); `KernelGroupInfo.sw_size_tokens` is the window
  in tokens, -1 = not sliding-window (`v1/common/kv_layer_groups.py:209-211`);
  object groups bucket attention layers by cross-chunk window, so a model
  mixing full-attention and sliding-window layers registers one attention
  object group per window (`kv_layer_groups.py`, `blend/read_set.py`).  Both
  the prefix leg and the blend leg read every attention group; the blend leg
  reads attention + the connector-private aux group and never recurrent state,
  the prefix leg reads attention + recurrent state (`blend/read_set.py`;
  `ref/lmcache/tests/v1/multiprocess/test_blend_store.py:614-635`).
* **Window handling in the blend leg.** The sparse prefetch keys over the
  blend groups with every row forced to `FULL_ATTENTION_WINDOW_CHUNKS = -1`
  (`blend/lookup.py:222-232`): whole matched chunks of a sliding-window group
  are fetched and locked without a window trim.  The segmented-prefix path is
  forced off when any prefix group is windowed (`blend/lookup.py:569-579`).
  Retrieve bounds the scatter slots by the smallest group (under HMA the
  sliding group has fewer blocks; `blend/retrieve.py:996-999`).
* **The connector-private aux group** is a page pool declared by registering
  a KV tensor named `cb.aux_pool.<tokens_per_block>`
  (`lmcache/integration/vllm/kv_cache_groups.py:425-467`); its kind is derived
  server-side (`aux`; the group's `extra_object_group_tag` itself is an
  `EngineGroupInfo` wire field, `transport/grpc/protos/common.proto:64`).
  The blend leg reads it — the lookup's sparse prefetch and lock and the
  retrieve's scatter key over `read.blend_gids` = attention + aux
  (`blend/read_set.py:22-32,87`; `blend/lookup.py:220-232`;
  `blend/retrieve.py:139-147,196-219,651-654,802-807`; the store-side chunk
  mask at `blend/store.py:106-113` also uses `blend_gids`) — while the prefix
  leg and the stock transfer retrieve skip it.  Nothing in-tree says what
  bytes it stores.
* **Tests.** Hybrid / sliding-window blend is covered only as read-set
  classification (`ref/lmcache/tests/v1/multiprocess/test_blend_store.py:614-635`)
  and layer-group bucketing
  (`ref/lmcache/tests/v1/test_kv_layer_groups_manager.py`); no test runs
  lookup/retrieve/scatter of the blend leg over a sliding-window layout.

### 6.2 The vLLM v1 connector API (`vllm/distributed/kv_transfer/kv_connector/v1/base.py`)

* A connector implements `start_load_kv`, `wait_for_layer_load`,
  `save_kv_layer`, `wait_for_save`, `get_num_new_matched_tokens`,
  `update_state_after_alloc`, `build_connector_meta` (optional
  `register_kv_caches`, `finish_forward`, ...).  Layerwise loading exists:
  `maybe_transfer_kv_layer` (`vllm/model_executor/layers/attention/kv_transfer_utils.py:15`)
  wraps each attention forward and calls `wait_for_layer_load` on entry and
  `save_kv_layer` on exit (no-ops without bound metadata).  There is no hook
  to skip rows or to run an extra forward.
* `get_num_new_matched_tokens` must return **the largest prefix** of prompt
  tokens whose KV is available (base.py:662-695); the scheduler sets
  `num_computed_tokens = local + external` and schedules the rest.  So a
  connector can express "context `0..C-1` came from cache, compute the rest"
  (prefix reuse) but has no generic hook to skip rows or recompute an arbitrary
  subset of loaded tokens (ProphetKV Stage II rows `T_p ∪ query`) or to run a
  second pass -- those need an attention-backend / model-layer change.  Two
  related vLLM mechanisms exist and neither is a row-subset recompute: the
  range-load / window-group API (`KVLoadRange`, base.py:88-103;
  `get_loadable_window_group_ids`, base.py:649-660; `supports_load_range` /
  `load_range_alignment` / `update_state_after_alloc_for_range`,
  base.py:742-780) assigns absolute token ranges and restores whole SWA
  windows, and the opt-in SWA bounded replay (`requests_sliding_window_replay`,
  base.py:295-305; the scheduler's block-floor and small-hit-cancel paths,
  scheduler.py:1330-1345 and 1401-1430; the replay itself,
  scheduler.py:1474-1511, and `_mark_prefix_replay`, scheduler.py:4131-4149:
  "the replayed tokens are the hit's last window"; the LMCache connector's
  override is `lmcache/integration/vllm/lmcache_mp_connector.py:2089-2106`,
  opt-in via `lmcache.mp.rebuild_sliding_window`) reconstructs a fixed
  trailing window after a prefix hit, not an arbitrary row subset.  vLLM
  main has no attention-backend CacheBlend implementation
  (literal `cacheblend` grep: 0 hits), but its bundled LMCache adapter
  (`vllm/distributed/kv_transfer/kv_connector/v1/lmcache_integration/vllm_v1_adapter.py:17,509-510,620-628,869-877`)
  still imports the legacy `LMCBlenderBuilder` and calls `self.blender.blend`
  inside the `use_layerwise` branch when `enable_blending` is set; that is
  the `use_native=True` branch of
  `LMCacheConnectorV1` (`lmcache_connector.py:94-112`), whose legacy
  `lmcache.v1.compute.blend` package is in neither LMCache 0.5.8 nor main (§1).
* The default branch of `LMCacheConnectorV1` dispatches to a module that is in
  neither LMCache 0.5.8 nor main (§1; the `use_native=True` branch is the
  bundled legacy adapter above); the in-tree `LMCacheMPConnector` does prefix
  reuse with SWA window / bounded-replay support and has no blend path, its
  `wait_for_layer_load` is `return`
  (`lmcache/integration/vllm/lmcache_mp_connector.py:1251-1262`).
* LMCache's SGLang integration (`lmcache/integration/sglang/`) has no blend
  path (no `blend` / `cb_` reference): prefix / hierarchical cache only.

### 6.3 What a ProphetKV production connector needs

* Scorer: `integration/lmcache/prophetkv_selection.py` -- no LMCache server
  change is needed for the scoring itself (the blend server scatters whatever
  matches the client sends).
* A vLLM connector (`KVConnectorBase_V1` + `SupportsHMA`) that sends
  `CB_REGISTER_ROPE`, `CB_UNIFIED_LOOKUP`, `CB_RETRIEVE_PRE_COMPUTED` and
  drives lookup/retrieve per block-alloc round.
* An attention / model patch (no generic connector hook; the SWA bounded
  replay is a fixed trailing window only): per-layer capture of the Stage I
  query-only attention `q_query · k_ctx^T`, and the Stage II row-subset
  attention for `T_p ∪ query`.
* Unknowns that need a GPU run: whether a hybrid sliding-window + global
  request with non-prefix blended KV can be scheduled at all under the
  prefix-only `get_num_new_matched_tokens`; whether the blend retrieve plan
  builds for a Muse-Glimmer layout (39 sliding + 13 global layers, two engine
  groups with different block-table lengths, the min-slot bound); the Stage I
  cost on a GPU; selection quality on Muse-Glimmer; the GQA 32 / 2 head
  mapping in a live engine.

## 7. Production track P2: Muse-Glimmer-1.5-30B geometry and cost (CPU probe, 1 Jan 2027)

**Muse-Glimmer-1.5-30B geometry and cost (P2, CPU probe)**. The input is the
public `config.json` of `meta-models/Muse-Glimmer-1.5-30B` (fetched 1 Jan
2027, 5,179 bytes, sha256
`31b40c168a3f00c9ad4c4c480733b3329a11223fdd50b95d286350b3098cb30e`), stored
as `bench/results/glimmer_1_5_config.json`; `bench/glimmer_geometry.py --out bench/results/glimmer_geometry.json`
computes the tables below with integer counts and rounded float ratios on that
config and runs one tiny-replica check — no pretrained weights, no GPU. The
text model is a hybrid: 52
layers with `layer_types` repeating [sliding, sliding, sliding, full] — 39
sliding-window layers (window `W = 2048`, the engine's mask `col > row - W`)
and 13 global layers (indices 3, 7, 11, …, 51); 32 query heads, 2 KV heads,
head_dim 128 (q_dim 4096 inside a 6,656-wide hidden state), bfloat16,
max_position_embeddings 1,048,576. The 13 global layers are also the NoPE
layers (`layer_rope_theta` 0 there, 500000 on the 39 sliding layers); the
engine and the tiny replica model this per-layer RoPE flag (round 77, P1c:
a zero entry is a NoPE layer, a nonzero entry must equal the shared rotary
table's theta).

**KV cache.** Per layer per token a KV head holds K and V of `head_dim`:
2 x 2 x 128 = 512 values (1,024 bytes in bfloat16, 512 in fp8). A global
layer keeps all C tokens; a sliding layer keeps at most `W = 2048` of them.
The all-full column is the same 52 layers without windows — 26,624 values
(53,248 bytes) per token. The Stage I column is `Q = 45` query rows at
positions C..C+44: a full layer has `Q*C + Q(Q+1)/2` pairs; a sliding
layer's row i sees the `W - 1 - i` context columns inside its window plus
the query triangle, so once `C >= W - 1` its count is `Q*W` = 92,160 pairs
whatever C is.

| C | hybrid KV values per token | bfloat16 bytes per token | % of all-full | Stage I pairs, % of all-full |
|---:|---:|---:|---:|---:|
| 512 | 26,624 | 53,248 | 100.0 % | 100.0 % |
| 2,048 | 26,624 | 53,248 | 100.0 % | 99.2 % |
| 4,096 | 16,640 | 33,280 | 62.5 % | 62.3 % |
| 6,005 | 13,466.07 | 26,932.14 | 50.6 % | 50.5 % |
| 8,192 | 11,648 | 23,296 | 43.8 % | 43.7 % |
| 32,768 | 7,904 | 15,808 | 29.7 % | 29.7 % |
| 131,072 | 6,968 | 13,936 | 26.2 % | 26.2 % |
| 1,048,576 | 6,695 | 13,390 | 25.1 % | 25.1 % |

At C = 6,005 the hybrid cache is 80,863,744 values (13 global layers
39,969,280 + 39 sliding layers 40,894,464) against 159,877,120 all-full.
The Stage I totals at C = 6,005 are 271,260 pairs in a full layer and
92,160 (34.0 % of a full layer) in a sliding layer — 7,120,620 pairs over
the 52 layers (mean 136,935 per layer) against 14,105,520 all-full. Both
hybrid shares fall toward 25 % as C grows: the sliding layers' cache is
bounded by the window and their Stage I pair count is constant, while the
13 global layers keep every token and every query row. The Stage I row at
C = 1,048,576 places the 45 query rows at positions up to 1,048,620, past
the config's max_position_embeddings (1,048,576); the context-only KV row is
unaffected.

**Alpha layer composition** (C = 6,005, Q = 45). The fused score is the
uniform mean over the 52 layers. A sliding layer's alpha is exactly 0 on
every column outside the window of every query row; the earliest row (i = 0)
has the widest window (`t >= C - (W - 1)`), so the 3,958 old columns
(`t < C - 2,047`) receive votes from the 13 global layers only — layer
weight 0.25 with sliding 0.0 — while the 2,047 in-window columns (34.1 % of
the context) can receive all 52 layer votes (global 0.25, sliding 0.75).
The per-row old-column count runs from 3,958 (row 0) to 4,002 (row 44).
The top-p set has size `floor(p*C)`: 120 / 300 / 600 / 1,201 / 3,002 /
6,005 at p = 0.02 / 0.05 / 0.1 / 0.2 / 0.5 / 1.0. Only the 2,047 in-window
columns can receive sliding-layer votes, so for p <= 0.2 the set can fit
inside the window (0 old columns required), whereas at p = 0.5 at least 955
of the 3,002 tokens are old columns whatever alpha is (3,958 at p = 1.0).
With the 39 sliding layers zeroed the fused alpha equals the hybrid one on
the 3,958 old columns and is smaller on the 2,047 in-window columns: adding
the sliding layers back can only raise in-window columns. On the tiny
Muse-Glimmer replica ([sliding, sliding, sliding, full], window 4, C = 16,
Q = 5, seed 0) the identities hold on the engine's numbers: sliding-layer
alpha on the 13 old columns is at most 0.0 (exactly zero), the fused alpha
there equals `alpha_full / 4` bit for bit (`torch.equal`, and equals the
fused score with the sliding layers zeroed), and the in-window excess over
the zeroed score is positive on every in-window column (min 0.0604).

What it means for ProphetKV on Glimmer (P3/P4 design inputs, not a
measurement on the real model): a sliding layer's Stage I needs only the
last `W` positions, so the 13 global layers carry the growing share of the
Stage I cost at long context (their pair share is 49.5 % at C = 6,005 and
84.2 % at 32,768, from the same rows). The fused score is decided by the 13
global layers on the old columns (65.9 % of the context at C = 6,005,
99.8 % at 1,048,576) and by all 52 layers on the most recent 2,047 tokens
only. The halved KV cache at 6k context (50.6 %) and the 25.1 % floor at
1M are properties of the model's hybrid layout that a serving engine's
hybrid KV manager exploits; they are the budget ProphetKV's cached context
sits in, not a saving ProphetKV adds. Whether the sliding-window layers'
75 % weight share on the newest tokens helps or hurts selection quality on
the trained weights is unknown until P4.

## 8. Registered test: does ProphetKV score like a full re-read? (2 Jan 2027)

`docs/PARITY.md` fixed the question, the data and the decision rule before any
model saw the questions (the commit was pushed before the first run; the
amendment list is in that file).  What was run: 1,500 held-out HotpotQA
distractor questions, each padded with its top Okapi BM25 matches from the
other questions' paragraphs to 5,800 tokens and packed on paragraph boundaries
into chunks of at most 512 tokens, except that a single paragraph longer than
512 tokens is its own chunk (112 chunks in 107 questions, max 1,992 tokens;
median 5,871 tokens, 14 chunks;
`bench/results/parity_dataset_description.json`); Qwen2.5-1.5B-Instruct and
Qwen2.5-3B-Instruct, raw and chat layout (four settings); bf16 on the RTX
5080 Laptop GPU; `full`, `naive`, `cacheblend` (check layer 1) and
`prophetkv`, both reuse rules re-reading p = 30 % of the context; greedy, at
most 16 new tokens; SQuAD token F1.  Analysis: `bench/parity.py`, margin
±0.02, 90 % interval; H1 holds only if the interval of the per-question mean
over the four settings lies inside ±0.02 **and** every setting's lower bound
lies above −0.04, with the `naive` control demonstrably worse (upper bound
below −0.02).

**Result: H1 does not hold.  ProphetKV at p = 0.3 is 0.0585 F1 below full
re-reading** (`bench/results/parity_hotpot_p03_prophetkv.json`): mean
F1(prophetkv) − F1(full) = −0.0585, 90 % CI t [−0.0681, −0.0488] (bootstrap
[−0.0680, −0.0492]), SD 0.2266 over 1,500 questions.  The whole interval is
below −0.02 and below −0.04: every setting is below full.

| setting | F1 full | F1 prophetkv | diff (90 % CI) | exact text | same first line |
|---|---:|---:|---|---:|---:|
| 1.5B raw | 0.3558 | 0.3026 | −0.0533 [−0.0674, −0.0392] | 629/1500 | 716/1500 |
| 1.5B chat | 0.3893 | 0.3346 | −0.0546 [−0.0698, −0.0395] | 789/1500 | 803/1500 |
| 3B raw | 0.4591 | 0.3876 | −0.0716 [−0.0876, −0.0555] | 297/1500 | 868/1500 |
| 3B chat | 0.4303 | 0.3759 | −0.0544 [−0.0690, −0.0397] | 888/1500 | 929/1500 |

**Control shows the test can see a difference.** `naive` reuse is 0.2373
below full: −0.2373, 90 % CI [−0.2507, −0.2238] (SD 0.3154)
(`bench/results/parity_hotpot_p03_naive.json`), demonstrably worse by the
registered criterion.  ProphetKV recovers about three quarters of what
re-reading buys over naive reuse: (prophetkv − naive)/(full − naive) = 0.754.
So the test separates them: reusing everything stale loses 0.237 F1, and
ProphetKV still loses 0.0585 of it (about a quarter of the naive gap).

**CacheBlend at the same ratio is further below full**: −0.0994, 90 % CI
[−0.1107, −0.0880] (`bench/results/parity_hotpot_p03_cacheblend.json`).
ProphetKV is 0.0409 above CacheBlend on the same questions (difference of
their means, not a separate test).

**Subsets** (`bench/results/parity_hotpot_p03_subsets.json`): excluding the 97
yes/no questions and the 123 whose answer appears in the question (n = 1,280):
−0.0688 [−0.0796, −0.0580]; the 1,396 questions whose supporting paragraphs
sit in different chunks: −0.0580 [−0.0680, −0.0480].  Neither subset changes
the conclusion.

**Why the earlier sweeps did not show this.** On the n = 150 Musique/WikiMQA
sweeps (their 10 retrieved passages as context) the same p = 0.3 pooled
difference was −0.0017 [−0.020, +0.017] over five settings.  This test's
contexts are padded with BM25 matches that are on topic throughout, and all
four settings point one way.  That exploratory interval is narrow: on those
contexts it rules out a −0.06 gap, so the registered gap is not a matter of
interval width.  It is the context: the registered contexts are padded with
on-topic BM25 matches, and there all four settings point one way.  The five
older sweeps also disagreed with one another (means +0.046, +0.026, −0.008,
−0.042, −0.007), so pooling them hid opposite signs.  Random
padding would have made the task easier for a question-guided selector; the
pre-run review rejected it for that reason (see `docs/PARITY.md`).

**What this settles.** "ProphetKV at p = 0.3 shows no meaningful difference
from full recomputation" is not supported on this test: the registered claim
was conditional on H1 holding, and it does not.  ProphetKV is better than no
re-reading (0.179 F1 above naive) and better than CacheBlend (0.041 above),
but at 30 % it gives up about a seventh of full re-reading's F1 (12.6–15.6 %
in the four settings; 0.0585 of 0.36–0.46).  These are these models, prompts and questions.

**The paper's ratio, p = 0.2, is further below full**
(`bench/results/parity_hotpot_p02_prophetkv.json`, 1,500 questions, `full`
and `prophetkv` only): mean −0.0800, 90 % CI [−0.0907, −0.0694] — 1.5B raw
−0.0748 [−0.0900, −0.0595], 1.5B chat −0.0784 [−0.0951, −0.0617], 3B raw
−0.0932 [−0.1100, −0.0763], 3B chat −0.0739 [−0.0903, −0.0574]; exact text
520 / 683 / 198 / 760 of 1,500, same first line 614 / 696 / 765 / 797.
Re-reading less loses more: −0.0800 at p = 0.2 against −0.0585 at p = 0.3,
in every setting.

**Latency** (`bench/results/parity_timing_1.5B_p03.json`,
`parity_timing_1.5B_p02.json`, `parity_timing_3B_p03.json`,
`parity_timing_3B_p02.json`): the mode call only, CUDA events, mean of 60
samples (the first 3 test questions × 20 repeats after 1 warmup, one process
per model and ratio, RTX 5080 Laptop, load average ~20):

| run | full ms | cacheblend ms | prophetkv ms | prophetkv vs full |
|---|---:|---:|---:|---:|
| 1.5B, p = 0.3 | 346.4 | 145.1 | 160.4 | 2.16× faster |
| 1.5B, p = 0.2 | 358.2 | 111.7 | 125.3 | 2.86× faster |
| 3B, p = 0.3 | 718.0 | 284.7 | 310.2 | 2.31× faster |
| 3B, p = 0.2 | 722.8 | 214.0 | 236.9 | 3.05× faster |

The document prefill (reading the chunks once: `chunk_kv` per chunk +
`assemble_context`, mean of 60) took 412.4 / 422.8 / 803.6 / 810.7 ms in the
same four runs.  ProphetKV is 2.2–3.1× faster than full re-reading on the
mode call and 9–12 % slower than CacheBlend at the same ratio (160.4 vs
145.1 and 310.2 vs 284.7 at p = 0.3; 125.3 vs 111.7 and 236.9 vs 214.0 at
p = 0.2); CacheBlend is also further below full in F1 at p = 0.3 (−0.0994
against −0.0585).  Mean peak memory allocated during the mode call: full
3,698 MB (1.5B) / 6,947 MB (3B), prophetkv 3,477 / 6,669 MB at p = 0.3
and 3,458 / 6,617 MB at p = 0.2.  These are the
HuggingFace reference engine's numbers on one GPU, not a serving engine's.

**Server smoke (real model).**  `prophetkv/serve.py` with
Qwen2.5-0.5B-Instruct on the GPU (`bench/results/serve_smoke_0.5b.json`, run
2 Jan 2027): two documents read once (68 and 52 tokens, one chunk each), the
question "How tall is the Eiffel Tower?" answered "The Eiffel Tower is 330
metres tall." by `prophetkv` at p = 0.3 (42 of 141 context tokens
recomputed), `full` (141) and `naive` (0); `/health` then reported 2
documents and 120 cached tokens.  One cold call per mode: its timings
(first_token_ms 1,067.4 for prophetkv, 11.5 for full, 14.0 for naive in the
stored run) include warmup and are not a benchmark.
