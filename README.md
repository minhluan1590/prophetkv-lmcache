# ProphetKV for LMCache

A reference implementation of **ProphetKV** — *User-Query-Driven Selective
Recomputation for Efficient KV Cache Reuse in RAG* (arXiv:2602.02579) — and the
replacement of **CacheBlend**'s HKVD token selection in the LMCache / vLLM
KV-reuse ("blending") path.

ProphetKV is training-free and position-independent. Retrieved chunks are
prefilled once in isolation; at request time a **query-only pass** through all
layers against the precomputed (imprecise) chunk KV gives, per layer,
`alpha_l(t)` — the query tokens' attention on each context token. The layers
are fused with a uniform mean, one global top-`p` token set `T_p` is selected
(`p = 20%` in the paper), and only those tokens' KV are recomputed (Stage II);
everything else keeps the cached KV.

CacheBlend instead selects tokens by the **KV deviation** (HKVD,
`||V_new - V_cached||^2`) measured at one check layer after a full prefill of
that layer. ProphetKV replaces exactly that scoring step with query→context
attention accumulated over **all** layers.

## What is in the repo

| path | what |
|---|---|
| `prophetkv/scoring.py` | `alpha_l(t)`, Eq. 7 fusion, top-p selection; HKVD score for the baseline |
| `prophetkv/rope.py` | RoPE helpers: un-rotate / re-rotate a cached chunk key to new positions |
| `prophetkv/hf_engine.py` | HuggingFace-transformers reference engine with four procedures: `full`, `naive`, `cacheblend`, `prophetkv` |
| `tests/` | CPU invariants on a tiny random Qwen2 model (22 tests) |
| `bench/` | evaluation script and stored results |
| `integration/lmcache/` | the LMCache-side replacement of `LMCBlender`'s HKVD block + design note |
| `docs/` | `METHOD.md` (algorithm ↔ code), `DECISIONS.md` (every convention the paper leaves open), `FINDINGS.md` (what LMCache/vLLM look like today) |

## Quick start

Requirements: Python ≥3.10, `torch`, `transformers` (tested with torch 2.12.1
and transformers 4.57.6).

```bash
# 1. unit + invariant tests (CPU, ~5 s)
python -m unittest discover -s tests -v

# 2. a single-example GPU smoke (or CPU) on your own data
python bench/run_eval.py --dataset /path/to/musique_s.json --n 3 --p 0.2
```

`musique_s.json` / `wikimqa_s.json` are the evaluation inputs shipped with the
CacheBlend reference implementation
(<https://github.com/YaoJiayi/CacheBlend>, `inputs/`).

The tests that make the engine trustworthy:

* `prophetkv(p=1.0)` equals a full prefill — logits and all per-layer KV
  (every context token is recomputed ⇒ the partial pass *is* the full pass);
* `prophetkv(p=0)` equals `naive` — no token is recomputed;
* `naive` equals a HuggingFace forward that is given the same prefilled KV
  cache;
* `cacheblend(ratio=1.0)` equals a full prefill;
* re-rotating a chunk prefilled at positions `0..L-1` to positions `100..L+99`
  equals a forward of the same chunk with those `position_ids`;
* greedy generation equals `model.generate(do_sample=False)`.

## Evaluation

`bench/run_eval.py` runs the four procedures on the same prompt. Prompt layout
follows the CacheBlend drivers: a static instruction prefix (chunk 0), one
chunk per retrieved passage, then `query prompt + question + "\nAnswer:"` as the
query span. Each chunk is prefilled in isolation and re-positioned; the
question is the same for every mode and only the KV-reuse logic differs.

Results are stored in `bench/results/` (full per-example outputs, F1 and
per-mode wall time). **Qwen2.5-0.5B-Instruct**, Musique (150 examples),
`p = 0.20`, `check_layer = 1`, greedy, 16 new tokens:

| mode | F1 | EM |
|---|---:|---:|
| full prefill | 0.129 | 0.007 |
| naive reuse (no recompute) | 0.121 | 0.007 |
| CacheBlend (HKVD) | 0.153 | 0.013 |
| ProphetKV | 0.147 | 0.007 |

This 0.5 B model is far below the 8 B–14 B models the paper uses: its answers
are verbose and often wrong, the full-prefill F1 is only 0.13 and the
differences between the reuse methods are inside the noise. Treat this as a
mechanics smoke test, not as a reproduction of the paper's Table 1 (which
reports 96–101 % of full-prefill accuracy at 20 % recompute for 8 B–14 B
models). A larger-model run is noted in `docs/FINDINGS.md`.

## LMCache integration

`integration/lmcache/` replaces the HKVD block of the legacy LMCache
in-process blender (`LMCBlender.process_qkv`, LMCache ≤ 0.5.0 and the
`LMCache_inprocess` package) with ProphetKV's query-attention selection, and
`integration/lmcache/DESIGN.md` records where the *current* LMCache (0.5.8+,
vLLM main) would take the same scorer: the MP-mode blend server has no scoring
code, the check-layer selection lives in a private plugin, so the legacy
in-process blender is the only public, editable CacheBlend selection today.

The selection math is factored into `integration/lmcache/prophetkv_selection.py`
and unit-tested; the patched blender file has **not** been run end-to-end in a
live vLLM/LMCache process (see DESIGN.md for the exact boundary).

## Conventions and decisions

Every point the paper leaves open is listed in `docs/DECISIONS.md`:
context-only softmax for `alpha` (recovered by renormalising the full causal
attention over the context columns), mean over query heads and query tokens,
uniform layer mean, `|T_p| = floor(p·C)` clamped to `[1, C]`, one sequential
pruned forward for Stage II, query KV computed in the same pass, RoPE applied
once to the cached keys.

## Credit

* ProphetKV — Wang et al., arXiv:2602.02579.
* CacheBlend — Yao et al., arXiv:2405.16444; reference implementation
  `YaoJiayi/CacheBlend` (the HKVD score and the prompt layout follow it).
* LMCache — `LMCache/LMCache` (the legacy `LMCBlender` interface).

License: Apache-2.0 (see `LICENSE`, `NOTICE`).
