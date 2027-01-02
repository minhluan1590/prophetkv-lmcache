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
that layer. ProphetKV changes what is scored and where the score comes from:
query→context attention accumulated over **all** layers in a cheap query-only
pass, then one global top-`p` set for every layer.

## What is in the repo

| path | what |
|---|---|
| `prophetkv/scoring.py` | `alpha_l(t)`, Eq. 7 fusion, top-p selection; HKVD score for the baseline |
| `prophetkv/rope.py` | RoPE helpers: un-rotate / re-rotate a cached chunk key to new positions |
| `prophetkv/hf_engine.py` | HuggingFace-transformers reference engine with four procedures: `full`, `naive`, `cacheblend`, `prophetkv` (Llama/Qwen2-style blocks, plus optional Qwen3-style `q_norm`/`k_norm`; full-attention and hybrid sliding-window layers via `layer_types` + `sliding_window`, per-layer window masks; Muse-Glimmer-style blocks — sandwich norms, weightless fp32 QK-norm, query pre-scale, output gate, embedding RMSNorm, per-layer `layer_rope_theta` (0 = NoPE) — on the `tests/glimmer_tiny.py` replica) |
| `prophetkv/serve.py` | local RAG server over cached document KV: a document is read once into an LRU KV cache and questions are answered with ProphetKV (`POST /v1/documents`, `POST /v1/chat/completions`, `GET /health`; 127.0.0.1:8077); a single-machine tool, not a serving engine |
| `tests/` | CPU tests (892): tensor math, RoPE, float64 parity, invariants on tiny Qwen2/Qwen3 models, hybrid sliding-window models and a tiny Muse-Glimmer-style replica, LMCache selector + simulation + patch, MP blend layout facts + connector call-sequence trace, vLLM Muse-Glimmer attention/model patch anchors + Stage II row-subset runs + runner-step sketch anchors + the end-to-end join, bench tools |
| `bench/` | evaluation script and stored results |
| `integration/lmcache/` | ProphetKV replacement for the HKVD selection block of the legacy LMCache in-process blender (`LMCBlender.process_qkv`): tested selection helper, hybrid layout facts + connector call-sequence trace for the LMCache MP blend path, the vLLM Muse-Glimmer attention/model patch sketch (anchors + Stage II row-subset runs), design note (no patched blender or vLLM file is shipped) |
| `docs/` | `METHOD.md` (algorithm ↔ code), `DECISIONS.md` (every convention the paper leaves open), `FINDINGS.md` (what LMCache/vLLM look like today), `PARITY.md` (the registered ProphetKV-vs-full test), `CONTRIBUTING.md` (adding a model family / dataset) |

## Quick start

Requirements: Python ≥3.10, `torch`, `transformers>=4.57,<5` (tested with
torch 2.12.1 and transformers 4.57.6; the engine uses the 4.57-era cache API).

The same unit suite runs in GitHub Actions on CPU (`.github/workflows/tests.yml`,
ubuntu-latest, torch CPU + transformers).

```bash
# 1. unit + invariant tests (CPU)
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
* float64 parity (`tests/test_engine_float64.py`): on a tiny float64 model the
  identities above hold to 1e-9, and layer-0 `alpha` equals the context-only
  softmax computed straight from the definition.
* On the bfloat16 GPU models (`bench/engine_invariants.py`,
  `bench/results/engine_invariants_example0.json`) `prophetkv(p=1.0)` vs
  `full` and `full` vs a plain HF forward are bit-identical; `prophetkv(p=0)`
  vs `naive` and `cacheblend(1.0)` vs `full` agree only to bf16 kernel
  rounding (max |Δlogits| 0.28–0.83; top-1 equal on 2/3 and 3/3 sizes),
  because the two sides use different attention implementations (dense
  float32-score matmul vs SDPA / the masked-attention kernel; FINDINGS §4).

## Walkthrough: clone to first result

```bash
git clone https://github.com/minhluan1590/prophetkv-lmcache && cd prophetkv-lmcache
python -m pip install "torch" "transformers>=4.57,<5"      # CPU is enough
python -m unittest discover -s tests                        # 892 tests, 10–200 s depending on machine load
```

1. **Get a dataset.** `musique_s.json` from the CacheBlend reference repo
   (`https://github.com/YaoJiayi/CacheBlend`, `inputs/`), or any JSON list of
   `{question, answers, ctxs: [{title, text}]}` examples.
2. **One tiny run** (GPU if present, else CPU — CPU is slow at 6k tokens):

   ```bash
   python bench/run_eval.py --model Qwen/Qwen2.5-0.5B-Instruct        --dataset /path/to/musique_s.json --n 3 --out bench/results/smoke.json
   ```

   It prints per-example lines and a `summary:` with F1/EM per mode and
   writes the per-example result JSON.
3. **Read the tables** (per-mode means, paired differences, SE, t, 95 % CI):

   ```bash
   python bench/analyze.py bench/results/smoke.json
   ```
4. **No-GPU checks** — the cost accounting and the unit suite need no GPU:

   ```bash
   python bench/cost_model.py --L 36 --C 5954 --Q 45 --p 0.2 --check-layer 1
   ```
5. **GPU timing** (`torch.cuda.Event`, peak memory): `bench/timing.py`, see
   the 0.5B numbers in FINDINGS §4.
6. **Latency accounting** from the timing fields already stored in a result
   JSON (no GPU): `python bench/latency.py bench/results/smoke.json`
   — mean / median / p90 `sec_mode` per mode, the one-time chunk prefill and
   the break-even reuse count (table in FINDINGS §4).
7. **Where to look next:** `docs/METHOD.md` (algorithm ↔ code),
   `docs/DECISIONS.md` (every convention the paper leaves open),
   `docs/FINDINGS.md` (measured results and the LMCache/vLLM map),
   `integration/lmcache/DESIGN.md` (what an LMCache patch would change).

## Evaluation

`bench/run_eval.py` runs the four procedures on the same prompt. Prompt layout
follows the CacheBlend drivers: a static instruction prefix (chunk 0), one
chunk per retrieved passage, then `query prompt + question + "\nAnswer:"` as the
query span. Each chunk is prefilled in isolation and re-positioned; the
question is the same for every mode and only the KV-reuse logic differs.
`--layout chat` re-formats the same pieces with the model's chat template
(`build_chat_example_tokens` in `bench/common.py`) instead of the raw
completion prompt.

Results are stored in `bench/results/` (full per-example outputs, F1, EM and
per-mode wall time). Musique, 150 examples, `p = 0.20`, `check_layer = 1`,
greedy, 16 new tokens. Context lengths 5,354–7,426 tokens (median 5,954).

**A registered test on 1,500 held-out HotpotQA questions padded with BM25
matches does not support "no meaningful difference from full recomputation"**
(`docs/PARITY.md`, `docs/FINDINGS.md` §8): at p = 0.3 ProphetKV is 0.0585 F1
below full re-reading (90 % CI −0.0681 to −0.0488; naive reuse is 0.2373
below), at p = 0.2 it is 0.0800 below; it is 2.2–3.1× faster than full
re-reading on the mode call and 9–12 % slower than CacheBlend at the same
ratio.  The n = 150 sweeps below are a different, easier context (the
datasets' own retrieved passages).

**What the measurements show at a glance** (n = 150 per setting; exact
figures, confidence intervals and caveats are in `docs/FINDINGS.md` §4):

- *Recompute ratio → outputs.* The share of answers identical to full
  prefill rises with the recompute ratio in every n = 150 sweep — on
  Qwen2.5-1.5B / Musique ProphetKV 31 → 38 → 50 → 71 of 150 at
  p = 0.1 / 0.2 / 0.3 / 0.5. Mean F1 follows in only six of the eighteen
  rule columns (both rules in the two 0.5B chat-layout sweeps, plus two
  1.5B columns); in eight the change from p = 0.1 to 0.5 is smaller than
  its standard error.
- *3B / Musique sweep.* Every vs-full estimate is positive, from +0.011
  to +0.064: the reuse-above-full excess of the p = 0.2 run appears at
  every ratio (ProphetKV +0.057, +0.064, +0.026, +0.025; CacheBlend
  +0.011, +0.047, +0.042, +0.048 at p = 0.1–0.5). Two are nominally
  significant (ProphetKV at p = 0.2, raw p 0.017; CacheBlend at p = 0.5,
  0.023); neither survives Holm (0.136, 0.161). ProphetKV − CacheBlend
  flips sign: +0.045 at p = 0.1 (t 2.11, p 0.035), +0.017 at 0.2, −0.017
  at 0.3, −0.023 at 0.5 (FINDINGS §4).
- *Reuse below full at small ratios (0.5B, chat layout).* With the chat
  template at 0.5B the paper's pattern appears: at p = 0.1 ProphetKV is
  0.066–0.069 F1 below full and survives the Holm adjustment in both
  settings (Musique −0.066, WikiMQA −0.069; adjusted p 0.024, 0.008).
  CacheBlend is 0.058–0.064 below full and survives Holm only in Musique
  chat (−0.064, adjusted p 0.049; WikiMQA −0.058, 0.084). F1 rises
  monotonically with the ratio for both rules in both sweeps.
- *p = 1.0 is full prefill.* With every token selected, ProphetKV
  reproduces the full-prefill answer on 150/150 examples in every sweep.
- *Against naive reuse.* With 20 % of the tokens recomputed, CacheBlend
  scores above naive reuse in all ten n = 150 evaluations below and
  ProphetKV in nine (1.5B / WikiMQA: CacheBlend +0.083, ProphetKV
  +0.055); the exception is 1.5B / WikiMQA with the chat template, where
  ProphetKV is level with naive reuse (−0.006).
- *ProphetKV vs CacheBlend.* Across the sixteen ratio pairs of the 1.5B
  sweeps |t| ≤ 1.88, and for those pairs the minimum detectable effect at
  80 % power is 0.049–0.082 F1. In nine of the ten n = 150 evaluations at
  p = 0.2 the ProphetKV − CacheBlend difference is not significant; the
  exception is 3B / WikiMQA (ProphetKV +0.051, SE 0.019, t 2.75, p 0.006,
  one of five comparisons — three of the five pass 0.05/5 = 0.01). Nothing
  here establishes a general accuracy ordering of the two rules.
- *First-token distribution.* ProphetKV keeps full prefill's sharpness
  (top-1 probability, entropy) in the four 1.5B settings probed; CacheBlend
  is flatter. At 3B (Musique raw) the order reverses: ProphetKV is flatter
  than full (entropy +0.222 vs full, p 0.001) and than CacheBlend, while
  CacheBlend is level with full — the 1.5B sharpness ordering does not
  extend to 3B. On the second dataset at 3B (WikiMQA raw) there is no
  significant split: all nine paired differences are non-significant
  (the confidence intervals are wide), so ProphetKV, CacheBlend and full
  are statistically indistinguishable in first-token sharpness (FINDINGS §4).

**Qwen2.5-3B-Instruct** (`bench/results/musique_3b_n150_p02_cudnn.json`, current engine):

| mode | F1 | EM |
|---|---:|---:|
| full prefill | 0.251 | 0.133 |
| naive reuse (no recompute) | 0.168 | 0.027 |
| CacheBlend (HKVD) | 0.298 | 0.153 |
| ProphetKV | 0.315 | 0.180 |

*Provenance note (28 Dec 2026): this is the current-engine re-run (post-review
engine, cuDNN masked attention, last-row `lm_head`). It reproduces the earlier
pre-fix run's `full` outputs 150/150 and agrees with it on 105/150 naive,
90/150 CacheBlend and 96/150 ProphetKV outputs; the earlier table was full
0.251, naive 0.180, CacheBlend 0.300, ProphetKV 0.315 (`docs/FINDINGS.md` §4).*

**Qwen2.5-3B-Instruct, second dataset — WikiMQA** (`bench/results/wikimqa_3b_n150_p02.json`, current engine):

| mode | F1 | EM |
|---|---:|---:|
| full prefill | 0.365 | 0.320 |
| naive reuse (no recompute) | 0.232 | 0.173 |
| CacheBlend (HKVD) | 0.291 | 0.253 |
| ProphetKV | 0.343 | 0.287 |

On WikiMQA at 3B full prefill is on top (0.365): ProphetKV − full −0.022
(t −1.02, p 0.31), CacheBlend − full −0.073 (t −2.84, p 0.004), and
ProphetKV − CacheBlend +0.051 (SE 0.019, t 2.75, p 0.006) — the first
n = 150 setting where the two rules separate nominally; ProphetKV beats
naive reuse (+0.111, t 3.62), CacheBlend − naive +0.060 (t 1.93, p 0.053).

**Qwen2.5-0.5B-Instruct** (`bench/results/musique_0.5b_n150_p02.json`, post-review engine):

| mode | F1 | EM |
|---|---:|---:|
| full prefill | 0.129 | 0.007 |
| naive reuse (no recompute) | 0.112 | 0.013 |
| CacheBlend (HKVD) | 0.154 | 0.027 |
| ProphetKV | 0.152 | 0.013 |

That run predates the cuDNN masked-attention default (60c8c4b) and the last-row
`lm_head` change (3302660). A re-run on the current engine
(`bench/results/musique_0.5b_n150_p02_cudnn.json`) gives full 0.129,
naive 0.112, CacheBlend 0.149, ProphetKV 0.151 — full and naive outputs are
identical 150/150, the reuse paths differ on 38/150 (CacheBlend) and 32/150
(ProphetKV) outputs, ProphetKV − CacheBlend +0.002 (p 0.89).

**Qwen2.5-1.5B-Instruct** (`bench/results/musique_1.5b_n150_p02.json`, post-review engine):

| mode | F1 | EM |
|---|---:|---:|
| full prefill | 0.195 | 0.060 |
| naive reuse (no recompute) | 0.155 | 0.020 |
| CacheBlend (HKVD) | 0.210 | 0.087 |
| ProphetKV | 0.215 | 0.060 |

That run predates the cuDNN masked-attention default (60c8c4b) and the last-row
`lm_head` change (3302660). A re-run on the current engine
(`bench/results/musique_1.5b_n150_p02_cudnn.json`) gives full 0.195,
naive 0.155, CacheBlend 0.207, ProphetKV 0.217 — full and naive outputs are
identical 150/150, the reuse paths differ on 29/150 (CacheBlend) and 21/150
(ProphetKV) outputs, and the paired differences keep their signs (FINDINGS §4).

**Qwen2.5-1.5B-Instruct, second dataset — WikiMQA** (`bench/results/wikimqa_1.5b_n150_p02.json`, current engine with cuDNN masked attention):

| mode | F1 | EM |
|---|---:|---:|
| full prefill | 0.306 | 0.260 |
| naive reuse (no recompute) | 0.206 | 0.100 |
| CacheBlend (HKVD) | 0.289 | 0.233 |
| ProphetKV | 0.261 | 0.213 |

On WikiMQA the reuse methods are **below** the full-prefill reference, as in
the paper (ProphetKV − full −0.045, SE 0.030, t −1.5; CacheBlend − full
−0.017, t −0.6), and ProphetKV − CacheBlend is −0.028 (SE 0.026, t −1.1) —
none of the three differences is significant at n = 150. Both beat naive reuse (CacheBlend
+0.083, t 2.7; ProphetKV +0.055, t 1.8). The Musique anomaly (reuse ≥ full)
does not replicate here.

**Qwen2.5-0.5B-Instruct, second dataset — WikiMQA** (`bench/results/wikimqa_0.5b_n150_p02.json`, current engine):

| mode | F1 | EM |
|---|---:|---:|
| full prefill | 0.163 | 0.060 |
| naive reuse (no recompute) | 0.113 | 0.020 |
| CacheBlend (HKVD) | 0.176 | 0.087 |
| ProphetKV | 0.152 | 0.073 |

On the 0.5B model on WikiMQA the CacheBlend point estimate is the highest,
not significantly above full prefill (CacheBlend − full +0.012, t 0.64);
ProphetKV − CacheBlend is −0.024 (t −1.33).

**Qwen2.5-0.5B-Instruct, WikiMQA with the chat-template layout** (`bench/results/wikimqa_0.5b_n150_p02_chat.json`, `--layout chat`, current engine):

| mode | F1 | EM |
|---|---:|---:|
| full prefill | 0.220 | 0.153 |
| naive reuse (no recompute) | 0.128 | 0.067 |
| CacheBlend (HKVD) | 0.170 | 0.113 |
| ProphetKV | 0.174 | 0.113 |

Under the chat template at 0.5B full prefill is the top mode: both reuse
modes sit 0.05 below full (CacheBlend −0.050, t −2.31; ProphetKV −0.046,
t −2.23) and above naive reuse (CacheBlend +0.043, t 1.42; ProphetKV
+0.047, t 1.65); ProphetKV − CacheBlend +0.004 (t 0.26).

**Qwen2.5-1.5B-Instruct, WikiMQA with the chat-template layout** (`bench/results/wikimqa_1.5b_n150_p02_chat.json`, `--layout chat`, current engine):

| mode | F1 | EM |
|---|---:|---:|
| full prefill | 0.276 | 0.240 |
| naive reuse (no recompute) | 0.230 | 0.180 |
| CacheBlend (HKVD) | 0.248 | 0.213 |
| ProphetKV | 0.224 | 0.193 |

Under the chat template on WikiMQA every mode except naive lands lower than
in the raw layout (naive rises 0.206 → 0.230; EM 0.100 → 0.180); full stays
on top, ProphetKV − full −0.051 (t −1.94, p 0.052), ProphetKV − CacheBlend
−0.024 (t −0.88).

**Qwen2.5-1.5B-Instruct, Musique with the chat-template layout** (`bench/results/musique_1.5b_n150_p02_chat.json`, `--layout chat`, current engine):

| mode | F1 | EM |
|---|---:|---:|
| full prefill | 0.240 | 0.127 |
| naive reuse (no recompute) | 0.187 | 0.067 |
| CacheBlend (HKVD) | 0.214 | 0.087 |
| ProphetKV | 0.246 | 0.100 |

Under the chat template the raw-layout excess of the reuse methods over full
prefill shrinks to zero: ProphetKV − full +0.006 (t 0.27), CacheBlend − full
−0.026 (t −1.06), ProphetKV − CacheBlend +0.032 (SE 0.019, t 1.68, p 0.09),
ProphetKV − naive +0.059 (t 2.42, p 0.016) — FINDINGS §4, anomaly study.

**Qwen2.5-0.5B-Instruct, Musique with the chat-template layout** (`bench/results/musique_0.5b_n150_p02_chat.json`, `--layout chat`, current engine):

| mode | F1 | EM |
|---|---:|---:|
| full prefill | 0.150 | 0.053 |
| naive reuse (no recompute) | 0.055 | 0.000 |
| CacheBlend (HKVD) | 0.094 | 0.013 |
| ProphetKV | 0.098 | 0.020 |

On the 0.5B model the chat template puts full prefill on top (0.150) and both
reuse methods below it (ProphetKV 0.098, CacheBlend 0.094; ProphetKV −
CacheBlend +0.004, t 0.23); naive drops to 0.055.

Reproduce any table (per-mode means, paired differences, standard errors, t and a
95% percentile bootstrap CI) with
`python bench/analyze.py bench/results/musique_3b_n150_p02_cudnn.json`.
Selection-set overlap between the two rules is reported by `bench/overlap.py`
on a result written with `--store-indices` (0.5B, 30 examples: mean Jaccard
0.266, containment 0.419; FINDINGS §4).
Selection positions across settings (`bench/mask_position.py`: 3 models × Musique / WikiMQA × raw / chat × p = 0.02, 0.2, 10 examples each; `mask_position_musique.json`, `mask_position_wikimqa.json`) show ProphetKV's fused-alpha top-p set leaning late in the context in every setting (mean relative position 0.540–0.754 against 0.500 uniform), most at 0.5B (0.725–0.754 at p = 0.02) and least at 3B (0.540–0.573 at p = 0.02), while CacheBlend's HKVD set is near uniform at p = 0.02 (0.486–0.550) and mildly late at p = 0.2 (0.542–0.592; ProphetKV's set sits later in all 12 cells at p = 0.2 and in 11 of 12 at p = 0.02); ProphetKV's Stage II mask is therefore denser than a uniform sample of the same size (allow_frac +0.029 to +0.215 above the uniform-spread expectation at p = 0.02). On 30 consecutive examples per cell (`mask_position_musique_n30.json`, `mask_position_wikimqa_n30.json`; per-cell sign tests, which supersede the 10-example description where the two differ) every ProphetKV cell is still late (0.534–0.746; exact sign test p ≤ 0.0162 in all 24 ProphetKV cells, Holm over those 24 cells ≤ 0.0162), the lean shrinks with model size at p = 0.02 (per-model means 0.731 / 0.596 / 0.553) while CacheBlend's p = 0.2 lean is largest at 3B (0.551 / 0.562 / 0.584) and its p = 0.02 set is uniform at 0.5B / 1.5B (0.486–0.510) but slightly late at 3B (0.519–0.542). Across p = 0.02 / 0.05 / 0.1 / 0.2 on the same 30 examples (`mask_position_musique_n30_p4.json`, `mask_position_wikimqa_n30_p4.json`) ProphetKV's lean is not monotone in p: per-model means are 0.731 / 0.737 / 0.714 / 0.668 (0.5B), 0.596 / 0.634 / 0.640 / 0.624 (1.5B) and 0.553 / 0.604 / 0.610 / 0.609 (3B), peaking at p = 0.05–0.1, while CacheBlend's rel_pos rises monotonically with p in all 12 cells (per-model means 0.503 / 0.495 / 0.528 at p = 0.02 to 0.551 / 0.562 / 0.584 at p = 0.2). On the next 30 examples of each dataset (indices 30–59; `mask_position_musique_ex30_n30_p4.json`, `mask_position_wikimqa_ex30_n30_p4.json`) the same probe gives the same directions: ProphetKV is late in all 48 cells (0.543–0.758, sign p < 0.001), its per-model means 0.739 / 0.750 / 0.727 / 0.681 (0.5B), 0.606 / 0.645 / 0.650 / 0.633 (1.5B) and 0.560 / 0.616 / 0.623 / 0.618 (3B) are 0.007–0.013 above those of examples 0–29 and peak at p = 0.05 (0.5B) and p = 0.1 (1.5B, 3B), CacheBlend's rel_pos rises monotonically in all 12 cells with 3B latest at every p, and ProphetKV is later than CacheBlend in all 48 cells. In the paired test over both samples (`bench/mask_position_paired.py`, `mask_position_rise_paired.json`), ProphetKV's rel_pos rise from p = 0.02 to 0.05 is positive in all 12 cells and significant in 10 (Holm 10; the two 0.5B chat cells are not: normal p 0.21 and 0.52), while CacheBlend rises at every adjacent step in all 12 cells (36 of 36 tests, Holm < 0.05 in all). Over all three samples (indices 0–89, 90 per cell; `mask_position_rise_paired90.json`, the third sample in `mask_position_musique_ex60_n30_p4.json` / `mask_position_wikimqa_ex60_n30_p4.json`) the same test keeps the same ten significant cells for ProphetKV (0.02 → 0.05 positive in 12 of 12, Holm < 0.05 in 10; the two 0.5B chat cells: pooled +0.0001, p 0.97 and +0.0037, p 0.11, with sample means +0.0017, +0.0040, −0.0055 for Musique and −0.0039, +0.0074, +0.0075 for WikiMQA), 0.05 → 0.1 rising only in the four raw 1.5B / 3B cells, 0.1 → 0.2 negative and significant in 10 cells, while CacheBlend rises at every adjacent step in 12 of 12 cells (36 of 36, Holm < 0.05 in all).

How to read the 3B Musique row (paired over the same 150 examples):

* Point estimate of ProphetKV is the highest F1 and EM. Against naive reuse
  the gain is clear: +0.147 F1 (paired SE 0.030, t 4.8). Against CacheBlend
  the difference is +0.017 (SE 0.021, t 0.79) — **not significant at n=150**;
  the run does not establish ProphetKV > CacheBlend.
* **Anomaly, reported as measured**: both reuse methods score at/above the
  full-prefill reference (ProphetKV − full = +0.064, SE 0.027, t 2.4, p 0.017;
  CacheBlend − full = +0.047, SE 0.029, t 1.7, p 0.097) on the current engine.
  In the paper full prefill is the
  ceiling. The full path itself checks out: `p = 1.0` (every token recomputed
  through the same engine) reproduces `full` exactly (F1 0.2918 both on the
  first 50; `bench/results/musique_3b_n50_p1.0.json`), and the unit tests
  compare `full` against a plain HF forward (on a tiny model). Two candidate
  explanations we could not separate with these data: the raw completion
  prompt leaves the instruction-tuned 3B model free to ramble after the
  answer (several outputs start a new turn), and F1 over 150 single-shot
  answers is noisy. This is a small-scale harness result, not a reproduction
  of the paper's Table 1 (96–101 % of full-prefill accuracy at 20 % recompute
  on 8B–14B models, RULER/LongBench).
* At 0.5B the model answers poorly (full-prefill F1 0.13) and the differences
  are small: treat that row as a mechanics smoke test only.
* At 1.5B (post-review engine) the picture matches 3B: ProphetKV − CacheBlend
  = +0.005 (SE 0.023, p 0.83, 95% CI [−0.041, +0.048]) — inside noise; both
  reuse methods beat naive (+0.060, t 2.27 and +0.055, t 2.04); ProphetKV −
  full is +0.020 (t 1.07, not significant).

The prompt layout follows the CacheBlend drivers (static instruction prefix,
one chunk per retrieved passage, `query prompt + question + "\nAnswer:"`);
the prefix string differs by a trailing double dot and the Mistral-specific
`s_start/s_end` tokens are omitted. Wall-clock is recorded per example in the
JSON but it is the clock around an asynchronous call without a synchronize
(it stops before the GPU work finishes) and is **not** a latency measurement
(FINDINGS §4, event timing).

## Compute accounting (analytic)

`bench/cost_model.py` counts, for the benchmark shape, the token-rows that go
through a layer and the query-key attention pairs evaluated under the causal
mask (pure arithmetic on `L, C, Q, p, check_layer`; no timing). L=36, C=5954,
Q=45, p=0.2, check_layer=1, selected set assumed uniformly spread:

| method | token-rows | rows / full | attn pairs | pairs / full |
|---|---:|---:|---:|---:|
| full prefill | 215,964 | 100.0% | 647,892,000 | 100.0% |
| naive reuse | 1,620 | 0.8% | 9,682,740 | 1.5% |
| ProphetKV | 46,080 | 21.3% | 146,921,580 | 22.7% |
| CacheBlend | 49,224 | 22.8% | 151,423,650 | 23.4% |

This is arithmetic, not latency — kernels and memory bandwidth decide wall
time, and the engine's stored timings are dominated by Python. A selected row
still attends to every earlier column, so the attention-pair fraction tracks
the row fraction instead of collapsing to the Stage I cost.
Compared with the stored 3B GPU-time p sweep (`bench/cost_vs_timing.py`,
`bench/results/cost_vs_timing_3b.json`, Musique example 0; FINDINGS §4), the
analytic counts follow the slope of the reuse call with p (measured 120.24 /
123.79 ms per 1,000 selected tokens against 107.48 / 110.56 ms priced from
the rows and 106.68 / 109.73 ms from the pairs) but not its level (measured
fit intercepts 43.75 / 60.85 ms against 23.42 / 9.95 ms rows and 28.22 /
19.82 ms pairs), and the rows count ranks ProphetKV below CacheBlend at
every p of the sweep where the measured GPU time ranks it above. At 0.5B
and 1.5B (`cost_vs_timing_0.5b.json`, `cost_vs_timing_1.5b.json`) the
picture is the same: the four-point measured slopes are 13.8 % / 17.3 %
(0.5B) and 13.3 % / 14.3 % (1.5B) above the rows price, the measured
intercepts 18.26 / 24.21 and 27.36 / 36.61 ms against analytic 5.58 / 1.70
and 14.10 / 4.89 ms (rows), and the rows count ranks ProphetKV below
CacheBlend at every p of both sweeps where the GPU time ranks it above.
With the masked-attention kernel forced at 0.5B (`bench/kernel_slope.py`,
`kernel_slope_0.5b.json`; a loaded session, full ≈ 157 ms), the default
kernel adds 13.5 / 13.6 ms per 1,000 selected tokens over cuDNN (42.61 /
43.00 against 29.09 / 29.38 ms/1k; the kernel probe predicts +10.97),
while cuDNN alone stays 17.1 % / 13.3 % above the rows price: the excess
is not the kernel choice. A same-session Stage II breakdown at p = 0.02 /
0.2 / 0.5 (`bench/slope_decomp.py`, `slope_decomp.json`; loaded session)
puts the rise of the slope from the low to the high range at 0.5B and
1.5B in the masked-attention segment (+6.29 ± 1.23 and +8.85 ± 0.95
ms/1k, 88 % and 70 % of the replica-total rise +7.17 / +12.74; the kernel
probe's attention marginal rises +7.06 / +6.64 ms/1k), and subtracting
the probe's level marginal (ProphetKV 0.67 → 7.73 and 10.62 → 17.26;
CacheBlend 0.64 → 7.41 and 10.24 → 16.64 ms/1k) from
the normal-speed slopes leaves a base of 0.72–0.90 of the rows price in
all twelve cells; at 3B the same-session measures disagree. A 3B redo
(`bench/slope_3b_redo.py`, `slope_3b_redo.json`: the round-52 sweep
recomputed, the same settings with the p order reversed, and a 20-repeat
series under rising load) gives replica-total jumps +12.45 ± 6.65,
+11.40 ± 10.53 and −11.80 ± 9.14 ms/1k (sweep, redo, r20; per-repeat
medians +8.24, −1.17, −7.22) and attention jumps +5.66 ± 2.02, +5.25 ± 3.08
and +1.22 ± 2.72, so 3B stays unattributed. In a quiet normal-speed session
on 1 Jan 2027 (full 657.27–664.22 ms = 0.983–0.993× the 668.86 ms normal-sweep
mean, load average 5.26–6.11; `bench/slope_3b_normal.py`, `slope_3b_normal.json`)
the 3B same-session measures agree as point estimates: replica total
118.01 → 118.75 ms/1k (+0.74 ± 3.47), engine `_partial_forward` 116.85 → 119.91
(+3.06 ± 2.28), whole-call timing 118.55 → 119.24 CacheBlend / 122.36 → 123.03
ProphetKV (+0.70 ± 4.07 / +0.67 ± 4.10); no 3B rise of the 0.5B/1.5B size is
resolved (the SEs do not exclude one up to about 7.5 ms/1k) — against the
stored normal-speed sweep's own rise of +1.71 / +1.93, and +8.81 / +7.84 at
0.5B and +8.32 / +9.93 at 1.5B. The same
night's 0.5B and 1.5B sweeps (`bench/slope_normal.py`, `slope_normal.json`; full
113.22–113.97 ms = 0.990–0.997× and 325.32–327.14 ms = 0.989–0.995× normal)
replicate round 52's attention-driven rise at normal speed: replica total
+8.11 ± 0.94 and +9.82 ± 1.43 ms/1k, of which attention +6.97 ± 0.42 (86 %) and
+7.07 ± 0.46 (72 %), with whole-call timing jumps +8.77 ± 0.89 / +7.14 ± 1.51
(CacheBlend / ProphetKV) and +8.33 ± 2.57 / +9.38 ± 2.72. In the same night's row-adaptive `auto` 0.5B sweep (`bench/slope_auto.py`, `slope_auto_0.5b.json`; full 113.49–114.53 ms = 0.992–1.002× normal, the default kernel at p = 0.02 and 0.05 and cuDNN above), the high range agrees with the forced-cuDNN one within its SE (replica total difference +0.07 ± 0.86 ms/1k, attention +0.02 ± 0.37) and the low range is steeper (17.91, 5.38), so the replica-total jump is 58 % of the forced-cuDNN one: +4.73 ± 0.96 ms/1k with attention +3.62 ± 0.43 (77 % of it), and whole-call timing +5.22 ± 1.08 CacheBlend / +3.36 ± 1.47 ProphetKV. Measured directly in the same-session breakdowns (`bench/base_slope.py`, `base_slope.json`: replica total minus the attention segment), the non-attention base is 0.66–0.84 of the rows price in all sixteen cells — 0.5B cuDNN 12.44 → 13.58 ms/1k (jump +1.14 ± 0.51), 0.5B auto 12.53 → 13.64 (+1.11 ± 0.53), 1.5B 41.02 → 43.77 (+2.75 ± 0.97), 3B 88.09 → 87.48 (−0.61 ± 2.41) — is 81–85 % MLP; the kernel-switch comparison (0.5B `auto` against cuDNN, different sessions) gives base differences of −0.07 ± 0.03 ms at p = 0.02 (t −2.59, about 1.2 % of the base; the replica total differs by −3.68 ms, almost all of it attention), +0.02 ± 0.41 at p = 0.2 and +0.12 ± 0.78 at p = 0.5, and base-slope differences of +0.08 ± 0.38 (low) / +0.06 ± 0.49 (high) ms/1k — no base-slope change is resolved there. In break-even terms (`bench/rstar_auto.py`, `rstar_auto_0.5b.json`: R* = chunks / (full − mode) from the summary means, SE by the delta method), the auto sweep's R* is 1.49 → 1.57 → 1.67 → 1.86 → 4.01 (CacheBlend) and 1.59 → 1.68 → 1.82 → 2.07 → 5.10 (ProphetKV) across p = 0.02 → 0.5; at p = 0.02 the default kernel lowers R* by 0.06 ± 0.02 / 0.07 ± 0.02 queries against the same night's forced-cuDNN session (the round-43 same-session pair gave −0.061 / −0.074), while at the cuDNN points p = 0.2 and 0.5 the same-p differences (+0.02 / +0.01 and +0.19 / −0.02) are not resolved. On a calmer-load session still
at the loaded profile (full 1.34–1.36× normal), 0.5B low-p kernel pairs
(`bench/lowp_kernel_pairs.py`, `lowp_kernel_pairs_0.5b.json`) give
default-minus-cuDNN differences of −6.00 / −2.73 ms at p = 0.02 (120
selected tokens), −0.69 / −0.70 at p = 0.05 (300) and +4.13 / +1.61 at
p = 0.1 (600) for CacheBlend / ProphetKV (medians −6.06 / −2.72,
−0.66 / −0.50, +3.03 / +4.29)
— the sign the row-adaptive switch assumes, against −3.46 / −3.70 at normal
speed and −0.85 / −0.96 and +4.32 / +3.49 in the earlier loaded pairs. In a
near-normal-speed session on 1 Jan 2027 (full 120.28–125.67 ms = 1.052–1.099×
normal), three interleaved back-to-back pairs per p (`bench/normal_kernel_pairs.py`,
`normal_kernel_pairs_0.5b.json`) keep the default kernel's win below the switch
in all three pairs — mean default-minus-cuDNN −6.81 / −3.55 ms at p = 0.02 and
−3.16 / −2.01 at p = 0.05 (CacheBlend / ProphetKV). At p = 0.1 ProphetKV's
cuDNN win replicates (+2.86 ms mean, all three pairs positive) while the
CacheBlend cell is mixed (+1.65, −4.87, −3.94 ms; its per-call samples show
two levels in this session). In a normal-speed session later (full
113.15–116.05 ms = 0.990–1.015× normal,
`normal_kernel_pairs_0.5b_normalspeed.json`) all 18 paired comparisons have the
sign the switch assumes — mean default-minus-cuDNN −3.46 / −3.70 ms at
p = 0.02, −1.40 / −1.35 at p = 0.05 and +2.16 / +2.58 at p = 0.1 (CacheBlend /
ProphetKV), reproducing the round-35 p = 0.02 pair (−3.46 / −3.70); the
near-normal CacheBlend p = 0.1 cell is consistent with a session artifact.

`bench/timing.py` records `torch.cuda.Event` timings and peak allocated memory
for the four modes (GPU); the stored 0.5B run (`bench/results/timing_0.5b_n3.json`,
3 Musique examples) has full 108.9 ms, CacheBlend 54.6 ms, ProphetKV 63.4 ms,
naive 13.0 ms — in this HF engine ProphetKV is not faster than CacheBlend
(Stage I materialises dense float32 attention weights); reported as measured,
not as a latency claim. Two measured changes since then: Stage II projects
only the last row through `lm_head` → CacheBlend 49.7 ms, ProphetKV 59.3 ms,
~300 MB less peak memory (`bench/results/timing_0.5b_n3_lmhead.json`); and
the masked Stage II attention uses the cuDNN kernel on CUDA
(`masked_attention="auto"`) → CacheBlend 39.2 ms, ProphetKV 47.7 ms
(`bench/results/timing_0.5b_n3_cudnn.json`; FINDINGS §4). Both are relative
numbers inside this HF engine; the cuDNN path also has a one-time plan build
per context shape. Since the row-adaptive change, `masked_attention="auto"` uses the default
SDPA kernel instead for the 0.5B head shape at R ≤ 400 rows (FINDINGS §4).
On the break-even query count against one chunk prefill (`R* = chunks / (full − mode)`), the default
kernel lowers R* (CacheBlend / ProphetKV) by 0.061 / 0.074 queries at p = 0.02 (R = 165) and
0.002 / 0.005 at p = 0.05 (R = 345) but raises it by 0.056 / 0.055 at p = 0.1 (R = 645) and by
0.20–0.47 queries at p = 0.2 (n = 3, all three sizes) (FINDINGS §4).
With the kernel forced (`--masked-attention cudnn`), another loaded-profile session (full 155.6–157.2 ms) replicates the crossover: the default kernel is faster by 0.55 / 1.33 ms at p = 0.05 (R = 345) and cuDNN is faster by 4.14 / 3.72 ms at p = 0.1 (R = 645), with `auto` matching the default run at p = 0.05 and the cuDNN run at p = 0.1; the normal-speed re-check (~115 ms session) is still open (FINDINGS §4). Three same-session default / cuDNN pairs at p = 0.2 (n = 3, all three sizes; `bench/results/timing_{0.5b,1.5b,3b}_n3_p0.2_kernel_{cudnn,default}.json`) confirm the direction of the cross-run set-2 pairs in the loaded profile: the default kernel raises R* at every size by 0.310 / 0.415 (0.5B), 0.196 / 0.224 (1.5B) and 0.165 / 0.194 (3B) queries (CacheBlend / ProphetKV) (FINDINGS §4).

On the current engine, timed to completion (`bench/timing.py --model
Qwen/Qwen2.5-{0.5B,1.5B,3B}-Instruct --dataset
../ref/cacheblend-ref/inputs/musique_s.json --warmups 2 --repeats 20`, 3
Musique examples, 60 pooled samples per mode;
`bench/results/timing_{0.5b,1.5b,3b}_n3_cudnn*.json`): at 0.5B / 1.5B / 3B
full prefill is 109.6 / 326.9 / 655.7 ms, CacheBlend 37.4 / 94.2 / 186.2,
ProphetKV 45.1 / 105.1 / 206.4, naive 12.1 / 22.1 / 37.8 — so on GPU time
both partial-reuse methods are 2.4–3.5x faster than full at every size,
ProphetKV is 11–21 % slower than CacheBlend, and the chunk prefill
(141 / 369 / 725 ms) pays back after 1.5–2.2 queries for the two
partial-reuse methods (1.2–1.5 for naive). The `sec_mode` clock of
`run_eval.py` on example 0 reads only 184 ms for the 3B full prefill against
654 ms of GPU time (the n = 150 mean is 232.7 ms; no `synchronize` before
the clock stops; `bench/timing_sync_check.py`,
`bench/results/timing_{0.5b,1.5b,3b}_sync_check.json`); at 0.5B and 1.5B it
reads 7.4 of 114.1 ms and 24.9 of 323.7 ms, and the call-only clock is
24–94 % short of GPU time for the four modes at every size, so the
sec_mode-based ratios in FINDINGS §4 are not GPU-time ratios. Stage
profile on example 0 (`bench/stage_profile.py`): ProphetKV's Stage II is
35.0 / 83.1 / 168.2 ms (73 / 79 / 82 % of Stage I + select + Stage II)
and Stage I 12.9 / 21.4 / 36.8 ms at 0.5B / 1.5B / 3B. With the default
SDPA kernel instead of the cuDNN masked-attention path
(`--masked-attention default`; `timing_{0.5b,1.5b,3b}_n3_default_attn.json`)
a ProphetKV call costs 11.6 / 28.2 / 54.1 ms more (+25.7 / +26.8 /
+26.2 %) and CacheBlend
11.7 / 26.6 / 53.1 ms more (+31.3 / +28.2 / +28.5 %), while full prefill
and naive reuse are unchanged (within 0.7 %). Inside Stage II
(`bench/stage2_breakdown.py`; replica logits `torch.equal` to
`_partial_forward`): attention 14.7 / 24.6 / 49.6 ms (44.0 / 30.3 /
29.2 %) and MLP 13.1 / 44.9 / 97.5 ms (39.1 / 55.2 / 57.3 %) at 0.5B /
1.5B / 3B; every other stage is at most 9.2 % of the Stage II time. Inside
Stage I (`bench/stage1_breakdown.py`; replica logits and alpha `torch.equal`
to `query_pass`): the dense-probs attention is 6.0 / 11.5 / 20.2 ms (52.1 /
53.6 / 54.8 %) and the MLP 1.7 / 4.5 / 8.6 ms (14.4 / 20.9 / 23.2 %) at
0.5B / 1.5B / 3B; projections and alpha are each at most 12.0 %. Three
cheaper Stage I attention probes (`bench/stage1_alt_attention.py`,
example 0): masked-SDPA output plus context-only float32 alpha is slower
than the engine (0.56 / 0.75 / 0.78x), while the all-bf16 dense path is
1.13 / 1.27 / 1.29x faster and swaps 6 / 53 / 8 of the 1,201 p = 0.2
selected tokens. An opt-in `BlendEngine(stage1_attention="bf16")` option
(`bench/run_eval.py --stage1-attention bf16`) implements that path; on 3B
Musique n = 150 its ProphetKV F1 is 0.3124 against 0.3150 for the dense
Stage I (EM 26 vs 27 of 150, 1 F1 win / 3 losses, sign test p = 0.625;
first token equal on 143 / 150 examples), so the default stays dense. A
first-token probe on the same examples agrees: gold probability +0.0003
(p 0.88) and top-1 token equal on 143 / 150 against the dense probe. An
unmasked-flash plus query-block LSE split (`bench/stage1_lse_split.py`,
example 0) is 0.86 / 1.23 / 1.24x the dense `query_pass` speed and
0.16 / 0.84 ms behind the all-bf16 path at 1.5B / 3B (slower than dense at
0.5B), with smaller logit drift (max |Δ| 1.16 / 1.44 / 1.84). Counting the aten ops of one Stage I layer on a CPU tiny model with the 0.5B head geometry (`bench/stage1_opcount.py`, `stage1_opcount_0.5b_head.json`) gives the dense path 80 aten ops per layer (53 kernel, 27 view) after an op-count cut, down from 96 (54 kernel, 42 view), and the bf16 path 78 (51, 27) from 94 (52, 42), plus 46 fixed ops per call, up from 42: `torch.bmm` on the 3-D operands replaces `torch.matmul`'s five view ops per product and the mask and RoPE broadcasts are built once per call, bit-exact (`torch.equal`); the cut is not timed (op count only). A GQA-fold probe (`bench/stage1_gqa_fold.py`, `stage1_gqa_fold_0.5b_head.json`) attends without `repeat_interleave` — query heads grouped per KV head, the mask folded once per call — and counts 76 aten ops per layer dense (52 kernel, 24 view) against 80 (53, 27), bf16 74 (50, 24) against 78 (51, 27), with the dense `k_full` float32 cast 7x / 6x / 8x smaller at 0.5B / 1.5B / 3B; the fold is bit-exact on CPU tiny models (48 dtype / domain / path / geometry rows) but at the real C = 6,005, Q = 45 shapes only a bf16 model on the bf16 path stays `torch.equal` (dense path with a bf16 model: 9 / 24 / 16 of 40,320 / 69,120 / 92,160 output elements differ by one bf16 step at the output scale, alpha by ≤ 4.37e-11, top-p set unchanged); an MHA model (nothing to fold) costs 3 view ops more, and the fold is not timed and not in the engine. On 3B
example 0 a GPU-time `p` sweep (`timing_3b_n1_p{0.1,0.2,0.3,0.5}.json`) puts
CacheBlend at 0.18 / 0.28 / 0.38 / 0.60x of full prefill and ProphetKV at
0.21 / 0.31 / 0.41 / 0.64x (600 / 1,201 / 1,801 / 3,002 selected tokens);
both grow roughly linearly with the selected count (120–124 ms per 1,000
tokens, R² > 0.998), and the break-even against chunk prefill rises from
1.31 / 1.36 to 2.75 / 3.07 queries.
The same sweep at 0.5B and 1.5B (`timing_{0.5b,1.5b}_n1_p{0.1,0.2,0.3,0.5}.json`)
puts ProphetKV at 0.32 / 0.40 / 0.52 / 0.77x of full at 0.5B and 0.24 / 0.32 /
0.44 / 0.68x at 1.5B (CacheBlend 0.26 / 0.33 / 0.45 / 0.67x and 0.21 / 0.29 /
0.40 / 0.63x); slopes 22.2 and 62.1 ms per 1,000 selected tokens (CacheBlend
20.6 and 59.4), and the ProphetKV break-even rises from 1.82 to 5.31 queries at
0.5B and 1.46 to 3.45 at 1.5B.
Two low-`p` points (`timing_{0.5b,1.5b,3b}_n1_p{0.02,0.05}.json`, 120 / 300
selected tokens) put ProphetKV at 0.25 / 0.28x of full at 0.5B, 0.14 / 0.17x
at 1.5B and 0.11 / 0.15x at 3B (timed with cuDNN before the row-adaptive switch; on the current engine `auto` takes the
default kernel at the two 0.5B shapes: ProphetKV 0.216x / 0.247x of full, CacheBlend 0.164x / 0.183x; FINDINGS §4).  The six-point linear fit barely moves at
1.5B and 3B (slopes 59.3 / 61.8 and 120.2 / 123.8 ms per 1,000 selected
tokens) but at 0.5B the two low points sit 4.2–5.2 ms above the four-point
line (six-point slope 19.0 / 20.6 ms per 1,000, R² 0.9876 / 0.9907).
A Stage II breakdown at p = 0.02
(`stage2_breakdown_{0.5b,1.5b,3b}_example0_p0.02_cudnn.json`) shows the masked
attention over the full context as the largest stage: 13.07 / 11.02 / 15.88 ms
of the 18.91 / 23.09 / 38.02 ms Stage II total (69.1 / 47.7 / 41.8 %), while
MLP is 73.1 / 65.0 / 62.6 % of the drop from p = 0.2 (1,201 → 120 selected
tokens).

A kernel-level probe of the Stage II masked attention (`bench/masked_attn_scaling.py`, one layer's SDPA op) over context widths C = 1,500 / 3,000 / 6,005 and row counts R = 45 / 165 / 600 / 1,246 / 3,047 shows why the 0.5B attention barely falls with p: at C = 6,005 the 45 query rows alone take 0.45 / 0.34 / 0.34 ms per layer (86.5 / 100.0 / 100.0 % of the R = 165 time, 0.52 / 0.34 / 0.34 ms), and above R = 1,246 the marginal row cost is 0.32 / 0.62 / 0.83 ms per 1,000 rows at 0.5B / 1.5B / 3B. Halving the context (6,005 → 3,000) cuts the R = 165 op to 0.56 / 0.59 / 0.59x. On the probe's grid the default SDPA kernel is faster than cuDNN by more than 0.01 ms only at 0.5B for R = 45 or 165 (0.36 vs 0.52 ms on the grid at R = 165, 0.37 vs 0.52 on the real p = 0.02 mask → 3.6 ms over 24 layers on the real mask and 3.8 ms on the grid if the attention segment scales 1:1; the engine check below extends this to R = 345 at p = 0.05 and finds cuDNN faster from R = 645 at p = 0.1); at 1.5B and 3B cuDNN is faster at every shape (1.17–2.60x slower). The engine's real top-p masks are denser than the grid's uniform selection (0.81 / 0.71 / 0.67 against 0.63 allowed at R = 165) and cost up to +0.13 ms per layer more. An engine-level back-to-back check at 0.5B p = 0.02 (`timing_0.5b_n1_p0.02_auto.json` against `timing_0.5b_n1_p0.02_default_attn.json`) confirms the trade: the default kernel is faster on the whole call by 3.46 ms on CacheBlend (0.85x) and 3.70 ms on ProphetKV (0.87x) at p = 0.02, while at p = 0.2 cuDNN was faster on ProphetKV by 11.57 ms (n = 3 examples, R 1,205–1,246; the difference of the summary means 56.64 vs 45.07 ms, per example 11.97 / 10.70 / 12.07 ms; the default kernel 25.7 % slower). A crossover check at p = 0.05 and 0.1 (`timing_0.5b_n1_p0.05_auto.json` / `_default_attn.json`, `timing_0.5b_n1_p0.1_auto.json` / `_default_attn.json`) puts the switch between them: the default kernel still wins at p = 0.05 (0.85 / 0.96 ms on CacheBlend / ProphetKV) and loses at p = 0.1 (4.32 / 3.49 ms slower, 1.12x / 1.07x), so a kernel switch would be only for p ≤ 0.05 at 0.5B (the 1.5B and 3B shapes showed no default-kernel win at any measured shape). The engine implements the row form of that rule: `prefer_default_kernel` in `prophetkv/hf_engine.py` sends `masked_attention="auto"` to the default kernel for the 0.5B head shape (14, 2, 64) at R ≤ 400 rows; after the change, auto matches same-session `--masked-attention default` runs at p = 0.02 and p = 0.05 and stays on cuDNN at p = 0.1 (`timing_0.5b_n1_p{0.02,0.05,0.1}_auto_rowswitch.json` against `..._default_ref.json`).

## LMCache integration

`integration/lmcache/` holds the LMCache side of the replacement. Today the
only public, editable CacheBlend selection is the HKVD block of the legacy
in-process blender (`LMCBlender.process_qkv`, LMCache ≤ 0.5.0 and the
`LMCache_inprocess` package); the *current* LMCache (0.5.8+, vLLM main)
MP-mode blend server has no scoring code and its check-layer selection lives
in a private plugin (map in `docs/FINDINGS.md` §1).

* `prophetkv_selection.py` — `ProphetKVSelector`: the Stage I accumulation
  (`update(q_query, k_context)` per layer, with an optional sliding `window`
  and `query_positions` for hybrid models) + Eq. 7 fusion + top-p
  (`finalize()`), a standalone module with no LMCache import. Unit-tested in
  `tests/test_lmcache_selection.py` (21 tests, incl. the hybrid Glimmer and
  Qwen2 loops against the engine).
* `prophetkv_blend_layout.py` — hybrid layout facts for LMCache's MP blend
  path: attention object groups, the engine's `kv_cache_groups` under vLLM's
  default grouping (`engine_kv_cache_groups`: four for Muse-Glimmer — three
  sliding groups of 13 layers, reach 2,047, and one full group, reach 0),
  prefix lock windows clamped to the key's chunk range, blend prefetch
  windows, segmented-prefix gate, scatter bound
  (`tests/test_lmcache_blend_layout.py`, 14 tests).
* `prophetkv_connector_trace.py` — the connector call sequence over a fake
  MP blend server built on those facts: registration, lookup polling, the
  largest-prefix-only contract, per-block-alloc retrieve rounds with one
  block table per engine group (four for Glimmer) and the all-or-nothing
  defer / fail rules, the cached context length after a round
  (`covered_context_len`), Stage II row set `T_p ∪ query`
  (`tests/test_lmcache_connector_trace.py`, 17 tests).
* `prophetkv_vllm_patch.py` — the attention / model patch sketch for the
  vendored vLLM Muse-Glimmer forward (`ref/vllm`, vLLM main `145e89d`): 31
  anchored source lines in 8 files (one insertion point — the Stage I
  capture line in `MuseGlimmerAttention.forward` — plus 30 reference
  anchors for the per-layer window / NoPE / connector facts and the Stage
  II chunked-prefill facts), the Stage I sliding-window bounds (earliest
  query row sees `W - 1` = 2,047 context columns when C ≥ W - 1; union
  2,047; 3,958 old columns at C = 6,005), the hook sketch and the connector
  contract (`CONNECTOR_NEEDS`, 10 entries), and the Stage II rows
  `T_p ∪ query` as chunked-prefill runs (`stage2_runs`, `stage2_metadata`,
  `chunked_prefill_keys`; `tests/test_lmcache_vllm_patch.py`, 27 tests, the
  two anchor checks skip when `ref/` is absent).
* `prophetkv_runner_step.py` — the runner-side half of the Stage II sketch
  (P3e), spanning the vendored GPU model runner (`vllm/v1/worker/gpu/`) and
  the scheduler: 25 anchored source lines in 6 files (the scheduling path, `execute_model` →
  `prepare_inputs` → `prepare_attn` → `model_state.prepare_attn` → forward
  → `finish_forward` → `ExecuteModelState` → `sample_tokens`/`sample`), the
  trigger point (right after `finish_forward`, before `ExecuteModelState`),
  the stock slot rule `stock_slot` (the vendored kernel's
  `block_table[pos // bs] * bs + pos % bs`), the row-subset batch in the
  runner's field names (`stage2_step_fields`), and the sampler-row
  replacement (`stage1_logits_row`, `stage2_step_plan`,
  `apply_replacement`; `tests/test_lmcache_runner_step.py`, 21 tests, the
  two anchor checks skip when `ref/` is absent).
* `tests/test_lmcache_e2e_join.py` (P3f) — the end-to-end join on the tiny
  Muse-Glimmer replica: connector trace → `covered_context_len` → Stage I
  selector → `stage2_rows` → `stage2_step_plan` → sampler-row replacement,
  the plan's masks checked against the engine's `_partial_forward` masks
  (6 tests).
* `prophetkv_hybrid_blocks.py` (P3g) — the Stage II row-subset batch under a
  hybrid KV cache: one block-table row, slot-mapping row and null-below
  count per KV-cache group (`stage2_group_fields`, `num_null_blocks`; the
  null-below rule with the per-run first position;
  `tests/test_lmcache_hybrid_blocks.py`, 12 tests).
* `tests/test_lmcache_multirequest.py` (P3h) — two requests: the connector
  trace interleaved (two requests on one fake server, per-request state)
  and two concurrent requests in one Stage I step of the tiny Glimmer join
  (per-request plans and replacements; 3 tests).
* `DESIGN.md` — the diff sketch for `process_qkv` (drop the HKVD lines, use
  the selector at the check layer) and the one engine change it needs (a
  query-only Stage I pass through all layers), plus where the current MP path
  would take the same scorer; §11 is the vLLM Muse-Glimmer attention/model
  patch sketch (P3d), §12 the runner-side Stage II step (P3e), §13 the
  end-to-end join on the tiny Glimmer replica (P3f), §14 the row-subset batch
  per KV-cache group (P3g), §15 two requests (P3h).

**Not done**: no patched blender file is shipped and nothing here has been run
inside a live vLLM/LMCache process — there is no runnable vLLM + LMCache blend
stack on the development machine (see `DESIGN.md` §6 and `docs/FINDINGS.md`
§3). The HF engine in `prophetkv/` is where the algorithm itself is evaluated.

**Production target — Muse-Glimmer-1.5-30B.** The engine supports the
model's hybrid block shape (39 sliding-window layers, window 2048, and 13
global layers; Muse-Glimmer-style norms, QK-norm, query pre-scale, output
gate, per-layer `layer_rope_theta` with 0 = NoPE); it is exercised on the
`tests/glimmer_tiny.py` replica (FINDINGS §7).
`bench/glimmer_geometry.py` (`bench/results/glimmer_geometry.json`, from the
stored config `bench/results/glimmer_1_5_config.json`) computes the layout's
cost: at C = 6,005 the hybrid KV cache is 13,466.07 values per token
(50.6 % of the same 52 layers all full-attention) and the Stage I query pass
(Q = 45) touches 7,120,620 pairs (50.5 % of all-full); by the engine's window
mask, sliding-layer alpha is exactly zero on the 3,958 old columns outside
the window, so the 13 global layers alone vote there.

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
