# Method → code

ProphetKV (arXiv:2602.02579) has two stages. This file maps each step to the
code in `prophetkv/` and records the arithmetic for the conventions that the
paper only names.

Notation: context tokens `1..C` (the cached chunk tokens, at runtime positions
`0..C-1`), query tokens `Q_s` at positions `C..C+Q-1`, `L` layers, `H` query
heads, `H_kv` KV heads, head dim `d`.

## Stage I — query-only pass (`BlendEngine.query_pass`)

For each layer `l = 1..L`:

1. The query hidden states `h` enter the layer. At layer 0 they are the
   embeddings of the query tokens; afterwards they are the ordinary transformer
   outputs of the previous layer (attention output + MLP, residuals as usual).
2. `q, k, v = q_proj(h), k_proj(h), v_proj(h)`, RoPE at positions `C..C+Q-1`.
3. Attention rows are the `Q` query tokens; the keys are the cached context KV
   of this layer concatenated with the query's own keys:
   `K = [K'_ctx ; k_query]` (`[H_kv, C+Q, d]`), same for `V`.
4. Dense attention `A = softmax(q K^T / sqrt(d))` (float32 softmax, cast back).
   The causal mask lets every query token attend to all `C` context columns
   and to query columns `0..i` for row `i`.
5. `alpha_l(t)` for context token `t` (Algorithm 1, line 5):

       alpha_l(t) = mean_{head h, query token q}  A[h, q, t] / sum_{t' <= C} A[h, q, t']

   i.e. the post-softmax attention over the **context keys only**: the full
   softmax restricted to the context columns and renormalised (this equals
   `Softmax(Q_s K'_ctx^T / sqrt(d))` — softmax over a subset of keys is the
   full softmax restricted to that subset, renormalised; `scoring.context_attention`).
6. The attention output uses the full distribution (including the query keys)
   and updates `h` for the next layer, as any causal transformer layer would.

`softmax_domain="full"` (constructor option) skips the renormalisation and uses
the raw context columns of the full softmax.

## Fusion and selection (`prophetkv/scoring.py`)

* Eq. 7: `alpha_bar(t) = (1/L) sum_l alpha_l(t)` — `fuse_layer_scores`.
* `T_p = Top-p_{t <= C} alpha_bar(t)` — `select_top_p`, with
  `p_count = floor(p*C)` clamped to `[1, C]` for `p > 0`, ties to the lower
  index (the `1e-9` is an epsilon so `p*C` at an exact integer is not
  floored down by float noise). `p = 1` gives all context tokens, `p = 0`
  gives none.

## Stage II — pruned recomputation (`BlendEngine._partial_forward`)

Rows are `[context tokens in T_p (sorted); all query tokens]`, `R = |T_p| + Q`.

```
h = embed(rows_ids)                         # [R, hidden]
for l in layers:
    q, k, v = qkv(layer, input_layernorm(h)) ; RoPE at the rows' positions
    full_K = ctx_K[l].clone(); full_K[:, T] = k_ctx_rows      # scatter the fresh K of T
    full_V = ctx_V[l].clone(); full_V[:, T] = v_ctx_rows
    full_K = cat([full_K, k_query_rows]); full_V = cat([full_V, v_query_rows])
    out = attention(q_rows, full_K, full_V, causal by absolute position)
    h = h + o_proj(out);  h = h + mlp(post_attention_layernorm(h))
```

* Every row attends to all columns whose absolute position is ≤ its own:
  all context columns before it and the earlier query tokens. Unselected
  context tokens are served from the cached KV, selected ones from the fresh
  KV — this is the `K̂ = K'_{[C]\T} ∪ K̂_T` union of Algorithm 1.
* The query tokens are rows of the same pass, so their KV (and the
  next-token logits) come out of Stage II directly — the paper's "user query
  KV cache".
* The output `k/v` per layer (`[H_kv, C+Q, d]`) is a complete cache ready for
  decode (`greedy_generate`).
* For `|T_p| = C` the rows are all prompt tokens in order and the mask is the
  standard lower-triangular causal mask (the engine switches to
  `scaled_dot_product_attention(is_causal=True)` in that case).

## Positions and RoPE (`prophetkv/rope.py`)

Chunks are prefilled in isolation at local positions `0..L_i-1`. Before use
the key of each chunk is un-rotated with its local positions and rotated with
its runtime positions (`chunk_kv` stores the un-rotated key; `assemble_context`
applies `apply_rope` at the runtime positions `0..C-1`). Values are untouched.
This is ProphetKV footnote 1 / Appendix F ("positional embeddings should be
applied to the old Key cache only once, before cache replacement").

## The CacheBlend baseline (`BlendEngine.cacheblend`)

Mirrors the CacheBlend reference implementation (`YaoJiayi/CacheBlend`,
`vllm/attention/backends/xformers.py`):

1. Layers `0..check_layer` are prefilled over the whole prompt (layer 0 full
   prefill; the check layer computes Q, K, V for every token, but its
   attention and MLP run only on the selected rows).
2. At the check layer, per context token, HKVD =
   `sum_{kv_heads, d} (V_new - V_cached)^2` (`scoring.hkvd_scores`,
   float32). Top-`floor(r*C)` context tokens are selected and the query rows
   are appended → `T ∪ query` (CacheBlend forces the suffix).
3. The check layer's attention for the selected rows uses the fresh full K/V
   (as the reference does); layers above the check layer scatter the selected
   rows' fresh KV into the cached KV and run only the selected rows.

Two deliberate divergences from the reference code, both documented in
`docs/DECISIONS.md`: the causal mask is exact (the reference used a bottom
right block mask for the selected rows) and the suffix is the whole query span.

## What is deliberately *not* here

* CUDA kernels / paged KV / vLLM integration — the engine is a dense
  HuggingFace implementation, like the paper's own evaluation ("HF
  Transformers to isolate algorithmic performance from CUDA kernels").
* Cache loading, chunk hashing, storage: the engine takes the chunk KV as
  given (`chunk_kv`, `assemble_context`).
