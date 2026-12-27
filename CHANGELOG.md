# Changelog

One line per commit on `main` (newest first; dates are commit dates).

## 2026-12-27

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
