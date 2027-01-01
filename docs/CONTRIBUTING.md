# Contributing

Small, tested changes. One idea per commit, a test that can fail, a number
that comes from a stored result file.

## Setup and checks

```bash
python -m pip install "torch" "transformers>=4.57,<5"   # CPU is enough
python -m unittest discover -s tests -v                  # 729 tests, 10–200 s depending on machine load
python bench/analyze.py bench/results/musique_3b_n150_p02_cudnn.json   # tables
```

CI runs the same unit suite on CPU (`.github/workflows/tests.yml`).
GPU-only scripts (`bench/run_eval.py`, `bench/timing.py`) need CUDA and a
model; they write their evidence to `bench/results/*.json`.

## Rules the code follows

* Every convention the papers leave open is recorded in `docs/DECISIONS.md`;
  changing one means changing that table and the test that pins it.
* No claim beyond the evidence: quotes come from `bench/results/*.json`,
  timing numbers from the HF reference engine are relative only.
* The LMCache helper (`integration/lmcache/prophetkv_selection.py`) is
  standalone — no `prophetkv` or `lmcache` import — so it can be copied into
  an LMCache checkout; the subprocess test enforces that.
* Positive and negative controls: an invariant test should also show the
  check is sensitive (see `test_qkv_applies_qk_norm`).

## Adding a model family

`BlendEngine` only touches the standard module names (docstring of
`prophetkv/hf_engine.py`):

* `model.model.layers[i]`: `input_layernorm`, `self_attn` (`q_proj`,
  `k_proj`, `v_proj`, `o_proj`, `scaling`, `head_dim`),
  `post_attention_layernorm`, `mlp`;
* `model.model.embed_tokens`, `model.model.rotary_emb`, `model.model.norm`,
  `model.lm_head`.

Optional per-head projection norms `self_attn.q_norm` / `k_norm` (Qwen3)
are applied on the `[rows, heads, head_dim]` view before RoPE.

To add a family, write a tiny random config of it (a few layers, small
hidden size) and copy the invariant set from `tests/test_engine_qwen3.py`:

1. `full` == a plain `model(input_ids=..., logits_to_keep=1)` forward;
2. `prophetkv(p=1.0)` == `full` (logits and per-layer K/V);
3. `prophetkv(p=0.0)` == `naive`;
4. `naive` == a HF forward given the prefilled cache at offset positions;
5. `cacheblend(ratio=1.0)` == `full`;
6. `query_pass` alpha sums to 1 per layer (context domain).

Sliding-window layers (round 74): a `layer_types` entry `sliding_attention`
uses `config.sliding_window` (a positive integer); a config with
`sliding_window` and no `layer_types` list (Mistral) applies the window to
every layer.  A sliding layer attends keys at positions `> row_position -
window` (transformers' `sliding_window_overlay`: the row itself plus the
`window - 1` previous positions); Stage I, Stage II and the baselines use the
per-layer mask, and a query row that sees no context column contributes 0 to
`alpha`.  On a hybrid model transformers' sliding-layer cache keeps only the
last `window - 1` tokens, so `chunk_kv` and `full` run the engine's own layer
loop (`_causal_forward`) to return full-length KV; `tests/test_engine_hybrid.py`
checks the invariants on a tiny [sliding, sliding, sliding, full] Qwen2 model
and on a sliding-window Mistral.

Muse-Glimmer-style blocks (round 75): the engine also runs the
Muse-Glimmer-1.5-30B block shape, replicated in `tests/glimmer_tiny.py`
(transformers 4.57 has no MuseGlimmer class; the replica follows
`ref/vllm/vllm/models/muse_glimmer/common/model.py`): Gemma-style sandwich
norms (`input_layernorm`, `post_attention_layernorm(attn_out)`,
`pre_feedforward_layernorm`, `post_feedforward_layernorm(mlp)`), a weightless
fp32 QK-norm over head_dim for q and k (`self_attn.qk_norm`), the query
pre-scaled by `self_attn.scale_query_by` (config `qk_scale_factor`) before
RoPE, an attention output gate `sigmoid(output_gate_proj(x)) * attn`, and a
weightless RMSNorm on the token embeddings (`model.embed_norm`).  The engine
recognises the style from those module attributes; `tests/test_engine_glimmer.py`
checks `prophetkv(p=1) == full`, `prophetkv(p=0) == naive`, single-chunk
`naive == full`, the sliding-window alpha and `cacheblend(1.0) == full` on a
[sliding, sliding, sliding, full] tiny model.  Per-layer RoPE (iRoPE, round
77): `config.layer_rope_theta` lists one theta per layer; a zero entry is a
NoPE layer that skips RoPE (vLLM: `use_rope = bool(layer_rope_theta[idx])`),
a nonzero entry must equal the shared table's theta (`rope_theta` or
`rope_parameters["rope_theta"]`) — a different per-layer theta is refused;
`chunk_kv` un-rotates and `assemble_context` re-rotates only the RoPE
layers; `GlimmerNoRopeTest` checks the invariants with the full layer NoPE.
Not in the replica: the packed qkv gate.

Known limits (not supported today): a config whose `layer_types` is not a
non-empty list of strings, names a layer type other than `full_attention` /
`sliding_attention`, or marks a layer `sliding_attention` without a positive
integer `config.sliding_window`; a block with Gemma2 / Gemma3-style sandwich
norms (`pre_feedforward_layernorm` / `post_feedforward_layernorm`) that is
not a Muse-Glimmer-style block (no `self_attn.qk_norm` / `output_gate_proj` /
`scale_query_by`; Gemma2 / Gemma3 attention soft-capping is not implemented);
MLA (multi-head latent attention); models whose rotary embedding is not
`model.model.rotary_emb` (e.g. mRoPE variants, or per-layer rotary modules
with distinct tables; `config.layer_rope_theta` covers only 0 = NoPE or the
shared table's theta).

## Adding a dataset

`bench/run_eval.py` reads the CacheBlend format: a JSON list of examples,
each with `question`, `answers` (list of gold strings) and `ctxs`
(`[{title, text}, ...]`). Prompt layout and F1 follow `bench/common.py`.

## Where things live

| path | what to touch |
|---|---|
| `prophetkv/scoring.py`, `rope.py` | pure tensor math and selection |
| `prophetkv/hf_engine.py` | the four procedures on a HF model |
| `integration/lmcache/` | the LMCache-side selection helper + design |
| `bench/` | evaluation, statistics, cost model, timing |
| `docs/` | method ↔ code map, decisions, findings |
| `tests/` | CPU invariants (no GPU, no network) |
