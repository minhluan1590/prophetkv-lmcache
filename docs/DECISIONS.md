# Decisions on the points the paper leaves open

The ProphetKV paper is 17 pages with no released code; the main text prints
Algorithm 1 (Appendix A) and a paragraph on the recomputation pass (Appendix
F), but several conventions are not stated. Each entry: what the paper says,
the choice made here, the reason.

| # | question | paper | choice here | why |
|---|---|---|---|---|
| 1 | softmax domain of `alpha_l(t)` | Alg. 1 writes `Softmax(Q_s K'^T / sqrt(d_k))` over the `C` context keys only | context keys only: take the full causal attention of the query pass, keep the context columns and renormalise per (head, query token) | softmax over a subset is the full softmax restricted to it, renormalised; `softmax_domain="full"` keeps the un-renormalised columns as an option |
| 2 | head aggregation | not stated in main text; App. F (idealised eval) says mean over batch and head dims | mean over query heads (after GQA head expansion) | App. F; the paper's own evaluation procedure |
| 3 | query token aggregation | Sec. 4.2 defines a mean over `|Q_s|`; Alg. 1/Fig. 5 use a column sum | mean over query tokens | identical ranking (constant factor `|Q_s|`) |
| 4 | layer fusion | Eq. 7: mean `(1/L) sum_l alpha_l`; Alg. 1 prints the sum | mean | Eq. 7; ranking identical |
| 5 | size of `T_p` | `Top-p_{t <= C} alpha_bar(t)`; no rounding rule | `floor(p*C + 1e-9)`, clamped to `[1, C]` for `p>0`; 0 for `p<=0`; `C` for `p>=1` | simple, deterministic; the epsilon keeps exact-integer `p*C` from flooring down; `p=1` ⇒ full prefill (tested), `p=0` ⇒ naive (tested) |
| 6 | ties at the top-p boundary | not stated | lower token index wins (stable argsort) | deterministic |
| 7 | candidate set `C` | "context tokens `t <= C`", concatenated chunk tokens; template tokens not discussed | every token of the context segment: the static prefix chunk + all retrieved chunks; query span excluded | the engine's `context` is exactly the tokens covered by the chunk-wise KV cache |
| 8 | Stage II forward structure | Alg. 1 comment says "independent across layers"; App. F says hidden states / positional embeddings / mask are pruned to the selected tokens and the selected indices are passed to attention | one sequential forward over rows `T_p ∪ query`, layer by layer | a transformer's selected-token states at layer `l` depend on layer `l-1`; "independent" is read as "one fixed token set for all layers, KV update per layer" |
| 9 | attention mask in Stage II | not printed | row at absolute position `p` attends to every column with position `<= p`; columns are `[context | query]` in absolute position order | causal; equals full prefill when `T_p = C` (tested) |
| 10 | query KV | Alg. 1 computes `K̂_Qs, V̂_Qs` inside the Stage II loop; App. F prunes to `T_p` only | query tokens are rows of the Stage II pass; their KV is read off the same pass | consistent with `K̂` by construction; the alternative readings are equivalent once the query attends to the final cache |
| 11 | RoPE on cached keys | "applied to the old Key cache only once, before cache replacement" | chunk keys are stored without RoPE (inverse-rotated after isolated prefill) and rotated once at runtime positions | equals CacheBlend's re-rotation (App. A); for scaled RoPE (e.g. YaRN) the inverse divides by `cos²+sin²`, so the round-trip stays exact; tests vs. a forward with offset `position_ids` (unscaled) and a YaRN round-trip at positions 0..L-1 |
| 12 | prompt layout | App. B: `{prefix}\n\n{Chunk 1}\n\n...\n\n{query}{User Query}{suffix}` | the CacheBlend driver layout: static prefix (chunk 0), one chunk per passage, query span = `QUERY_PROMPT + question + "\nAnswer:"` | identical to the baseline we compare against; query at the prompt end (Sec. 3.2) |
| 13 | what counts as "suffix" that is always recomputed | CacheBlend forces its suffix tokens; ProphetKV does not discuss it | all query-span tokens are rows of Stage II, so they are always computed | the query always attends to everything and its KV must be fresh |
| 14 | CacheBlend baseline check layer | paper leaves the index open; reference repo defaults `check_layers=[1]` (0-based) | `check_layer=1` (second layer) | the reference implementation's default |
| 15 | CacheBlend HKVD score | paper: `Delta_kv` "absolute difference", norm not specified; ProphetKV Table 3: `||Delta V_t||_2` | squared L2 of the **V** deviation, summed over KV heads and head dim (float32) | reference `xformers.py`: `sum((value - value_old)**2, dim=[1,2])`; note LMCache v0.5.0's in-process blender scored K (`diff_k`) instead — we follow the reference repo |
| 16 | CacheBlend attention at the check layer | not printed | selected rows attend over the fresh full K/V at the check layer; layers above use the cache with selected rows replaced | reference implementation behaviour |
| 17 | CacheBlend causal mask for selected rows | reference uses a bottom-right triangular mask (approximation) | exact causal mask (position ≤ row position) | correctness; documented divergence |
| 18 | reference model precision | HF Transformers, eval mode | fp32 reference tests on CPU; bf16 on GPU | same as the paper's framework choice |
| 19 | input validation of engine parameters | not specified | `ValueError` for malformed context KV (layer count, shape, dtype, device), query ids / positions, `ctx_ids` length, `p` outside [0, 1], `recomp_ratio` outside [0, 1]; `p=0` (naive-equivalent) and `p=1` (full-equivalent) stay valid; `top_p_count` keeps its clamping | fail early with a message naming the field, not an obscure torch shape error deep in the model |
| 20 | Stage II masked attention kernel | default SDPA picks the memory-efficient kernel on the boolean mask | `masked_attention="auto"` (default) tries the cuDNN kernel on CUDA first (1.9x faster on the benchmark shape), falls back to the default kernel if torch rejects the call; `"default"` restores the old path; from row 22 `"auto"` uses the default kernel instead on the 0.5B head shape at R ≤ 400 rows | speed on the measured GPU; the cuDNN path has a one-time plan build per (R, S) shape and bf16 rounding that can flip a greedy token (FINDINGS §4) |
| 21 | precision of the Stage I attention | exact softmax attention described; no implementation precision stated | default `stage1_attention="dense"`: float32 `[H, Q, C+Q]` scores, mask and softmax, then `probs @ V` in the model dtype; opt-in `"bf16"` runs the same dense probability path in the model dtype (float32 on a float32 model, float64 on a float64 model) with alpha from the probabilities cast to float32 (float64 for a float64 model) | opt-in only: 1.13–1.29x faster in the probe but moves the top-p selection (6–53 of 1,201 tokens on example 0); 3B Musique n=150 ProphetKV F1 0.3124 vs 0.3150 (sign p 0.625), EM 26 vs 27 of 150 (FINDINGS §4) |
| 22 | masked Stage II kernel at small row counts | not stated | `masked_attention="auto"` uses the default SDPA kernel for the Qwen2.5-0.5B head shape (H = 14, Hkv = 2, d = 64) at R ≤ 400 rows and cuDNN otherwise; `"default"` still forces the default kernel | measured crossover: default faster by 3.46 / 3.70 ms at R = 165 (p = 0.02), 0.85 / 0.96 ms at R = 345 (p = 0.05); cuDNN faster by 4.32 / 3.49 ms at R = 645 (p = 0.1) and 11.57 ms on ProphetKV at p = 0.2 (difference of the n = 3 summary means 56.64 vs 45.07, R 1,205–1,246; per example 11.97 / 10.70 / 12.07 ms); cuDNN faster at every measured 1.5B / 3B shape (FINDINGS §4) |

## Not decided / limitations

* The paper's evaluation uses RULER and LongBench with 8 B–14 B models; this
  repo ships the CacheBlend datasets (Musique / 2WikiMQA / SAMSum) and small
  models instead (see `docs/FINDINGS.md`).
* Gradual filtering (CacheBlend §4.3) is not implemented in the CacheBlend
  reference repo and not here: a single top-k at the check layer.
* No batching, paged KV, or CUDA kernels.
