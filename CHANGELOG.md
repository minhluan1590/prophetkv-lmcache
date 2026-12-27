# Changelog

One line per commit on `main` (newest first; dates are commit dates).

## 2026-12-28

- `3df235c` docs: test count 201 after the first-token probe, analyzer, crosscheck and stored-evidence tests
- `96bd7c8` tests: stored evidence for the first-token probe and crosscheck
- `1725ea5` docs: FINDINGS — first-token logit probe from the anomaly study
- `d51132e` results: probe top-1 vs stored greedy first token (147/146/138/145 of 150)
- `f513eb0` tests: first-token crosscheck counts
- `e4ca700` bench: first-token crosscheck against the stored greedy result
- `85447fb` results: first-token logit probe, Qwen2.5-1.5B Musique n=150 p=0.2 (raw layout)
- `de11fe3` tests: first-token analyzer (paired metric, table, CLI output)
- `a38b36e` bench: paired analysis of first-token probe results
- `c17b953` tests: first-token probe helpers (gold ids, logit stats, summary)
- `2bac3a9` bench: first-token logit probe for the anomaly study
- `3628106` results: anomaly study — Musique with chat-template layout (1.5B, n=150, p=0.2)
- `49fd4db` bench: --layout chat prompt builder for the anomaly study (chat template)
- `3befe8e` results: Qwen2.5-1.5B-Instruct on WikiMQA n=150 p=0.2 (second dataset)
- `1b4a330` stats: win/loss/tie counts and exact sign test in analyze.py
- `8887780` bench: attn_microbench.py + stored n=3 evidence for the cuDNN and lm_head claims
- `7b36359` bench: latency accounting drops the cold-start example (--warmup, default 1)
- `63bced6` engine: validate ctx_ids dtype and full() inputs; share _validate_ids helper
- `48a3d90` engine: guard SDPBackend.CUDNN_ATTENTION (torch < 2.5) and cover cuDNN branches in tests
- `c9e3a81` docs: refresh CHANGELOG snapshot (37 commits, through 60c8c4b)
- `60c8c4b` engine: cuDNN attention kernel for the masked Stage II call (masked_attention=auto)
- `d7dcbea` bench: timing.py warms each mode once per example shape
- `3302660` engine: Stage II projects only the last row through lm_head
- `d4b30b3` bench: latency accounting from stored sec_mode / sec_gen / chunks_sec fields
## 2026-12-27

- `3673927` results: Qwen2.5-1.5B-Instruct on Musique n=150 p=0.2 (third model point)
- `9c97485` engine: validate inputs at every entry point (ValueError naming the field)
- `2156ef2` docs: test count 128 after the added tests
- `2e8e579` docs: review fixes — DESIGN §6 patch wording, DECISIONS #11 test scope, store 3B ratio-check JSONs and cite them
- `1c479d7` tests: strengthen qwen3 identity, CI python-version and incomplete-pair checks; fix stale test counts (review findings)
- `08292bf` bench/overlap: accept a plain-list JSON (was AttributeError on .get); test
- `b455ae8` tests: README result tables pinned to the stored JSON means (3 decimals)
- `c6d93c0` perf: SDPA enable_gqa tried for Stage II — 4x slower on this GPU, reverted; evidence + finding
- `1a8f706` tests: every repo path cited in README/docs exists (guards against renames)
- `92f4ef7` tests: bench/common.py (prompt layout with a fake tokenizer, normalisation, F1, EM)
- `d3a2216` integration: unified patch sketch against LMCache v0.5.0 process_qkv + fixture + apply test
- `10d2d44` docs: README walkthrough from clone to first result (datasets, run_eval, analyze, cost model)
- `86906ff` eval: 0.5B n=150 re-run with post-review engine; p-sweep (n=20); provenance notes; 3B n=150 re-run queued
- `d796b30` bench: --store-indices + overlap.py (Jaccard/containment/relative position); 0.5B n=30 overlap result
- `d70c7a4` docs: CONTRIBUTING.md (setup, rules, adding a model family or dataset) + README link
- `3c9a8c6` docs: CHANGELOG.md generated from the commit history
- `8f284fc` ci: GitHub Actions unit-test workflow (CPU torch + transformers) with workflow-file tests
- `94d853d` tests: fake-metadata simulation of the LMCache v0.5.0 process_qkv call pattern (legacy HKVD and ProphetKV variant)
- `44a26cf` integration: ProphetKVSelector.reset(); tests for top-p edges, MQA/GQA mapping, empty context, reset
- `175b135` perf: record Stage I/II profile; negative result for GQA grouping (reverted, no speedup)
- `c5925db` bench: CUDA-event timing + peak memory per mode (0.5B, n=3), warm-up before timing; findings
- `6bfa3ff` bench: --softmax-domain option, CLI tests, and a 0.5B 30-example comparison of context vs full domain
- `e12581f` tests: CacheBlend HKVD equals cached-V deviation at the check layer (independently recomputed)
- `52cb008` bench: analytic cost model (token-rows, attention pairs) for the four procedures + tests
- `452c5c2` tests: sinusoidal_tables matches the model rotary_emb (theta, positions) and is sensitive to theta
- `629a112` tests: greedy_generate EOS cases (first, middle, max_new_tokens=1, none)
- `1e8ec5b` parity: float64 invariants at 1e-9 + independent alpha reference; float64 need_probs path
- `aeb744c` tests: top-p boundary/clamp cases (p<0, exact integer p*C, C=0/1, equal scores)
- `c5b1095` tests: CacheBlend check_layer edge cases (0, last, out of range)
- `6cd983e` engine: apply optional q_norm/k_norm per-head projection norms (Qwen3-style) + tiny Qwen3 tests
- `646bfd0` bench: paired stats (SE, t, bootstrap CI) and analyze.py summary tool + tests
- `33ebbe8` Add Qwen2.5-3B results, review fixes (scaled RoPE, Stage-II query positions, eager path), 32 tests
- `26d55b3` ProphetKV reference implementation and LMCache HKVD selection replacement
