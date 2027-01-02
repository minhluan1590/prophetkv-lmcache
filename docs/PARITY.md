# Does ProphetKV score like a full re-read? A pre-registered test

Registered 1 Jan 2027, before any model was run on the test questions: the
commit that adds this file, pushed to the public repository, precedes every
result file it names.  This is the revised registration: a pre-run review (one
agent, 1 Jan 2027) found the first draft's random padding would have made the
task easier for a question-guided selector, and that a pooled mean alone could
hide a loss in one setting.  Padding is now BM25-matched (below) and H1 has a
per-setting floor.  No model had been run on these questions when either draft
was written.  Edits made after the commit, before the analysis was run, are
listed under Amendments at the end; the decision rule is unchanged.

## Why

Stored n = 150 sweeps suggest that ProphetKV re-reading 30 % of the context
scores about like full recomputation on Qwen2.5-1.5B and 3B.  Pooled by
question over five settings (Musique 1.5B raw and chat, Musique 3B raw,
WikiMQA 1.5B raw and chat; 3B was swept at p = 0.3 only on Musique raw), the
token-F1 difference is −0.0017 (90 % interval −0.020 to +0.017, 300
questions; `bench/results/parity_exploratory_p03.json`).  (A p = 0.2 run on
WikiMQA 3B also exists: there ProphetKV scored 0.343 against 0.365 for full.)  That cannot decide the question:
the interval is too wide, the ratio 30 % was chosen after looking at the
sweeps, the five settings pull in opposite directions (the WikiMQA raw setting
is 0.042 below full; with the per-setting rule below its lower bound −0.087
fails), and averaging can hide a loss in one setting.  So: new questions, a
fixed plan.

## Design

* **Questions.** HotpotQA, distractor setting, validation split
  (`hotpotqa/hotpot_qa` on Hugging Face, CC BY-SA 4.0; parquet SHA-256
  `c20b638ca82b21d04fe12e14ff417ad05153d4d215a65de54497fca4e972f7c6`; kept
  outside git at `../ref/hotpot-long/validation.parquet`, downloaded with
  `curl -L -o validation.parquet https://huggingface.co/datasets/hotpotqa/hotpot_qa/resolve/main/distractor/validation-00000-of-00001.parquet`),
  none of them used anywhere in this repository before.  1,500 questions
  sampled with seed 20270101.
* **Padding is on-topic, as in a real RAG context.** Each question keeps its
  10 paragraphs (2 supporting + 8 distractors) and is padded with paragraphs
  from *other, non-sampled* questions, taken in the order of an Okapi BM25
  ranking of the whole pool against the question (k1 1.5, b 0.75, lower-case
  alphanumeric tokens over title + text, Lucene idf, ties by pool order;
  titles the question already has are skipped), until the passages reach 5,800
  tokens.  So the added passages are the question's best lexical matches (top
  three in the context for 600 of 600 checked question/slot pairs), not random
  ones: the context is on-topic throughout.  This makes the supporting
  paragraphs harder, not impossible, to tell apart: a BM25 ranker fitted to
  each question's own context puts them at median rank 2, with 31 of 50 in the
  top 3 (first 25 questions; `bench/results/parity_dataset_description.json`).
  BM25 here de-duplicates query terms and splits on lower-case ASCII
  alphanumerics only.
* **Packing.** All paragraphs shuffled and packed on paragraph boundaries into
  chunks of at most 512 tokens (the paper splits its contexts into 512-token
  segments), except that a single paragraph longer than 512 tokens is its own
  chunk: 112 chunks in 107 questions, max 1,992 tokens (disclosed in the
  Amendments).  Built by `bench/make_hotpot_long.py` (median 5,871 passage
  tokens [5,800, 6,588], median 14 chunks [10, 16], median 43 paragraphs
  [25, 70]; `bench/results/parity_dataset_description.json`); the built file
  is not committed, its SHA-256 is
  `9f9f8821bfbd6d3b73381507157d2e9889149a5753f88950f4d6d10863e5789d`.  Each
  question records `supporting_titles` and `supporting_chunks`.
* **Disclosed scoring limits** (they affect every method alike): 97 answers
  are yes/no; 123 other answers appear in the question as a SQuAD-normalised
  substring (mostly "which of X or Y"; exact case-sensitive substring 113,
  lower-case 116); 66 answers are longer than 5 words after normalisation
  while the prompt asks for "within 5 words".  For 104 of 1,500 questions
  both supporting paragraphs fall in the same chunk (easier for reuse); the
  other 1,396 are the cross-chunk subset, reported separately.
* **Settings.** Qwen2.5-1.5B-Instruct and Qwen2.5-3B-Instruct, bf16 on the RTX
  5080 Laptop GPU, each with the raw completion layout (CacheBlend's) and the
  model's chat template: four settings (1.5b-raw, 1.5b-chat, 3b-raw,
  3b-chat).  0.5B is left out in advance: its chat-layout sweeps showed drops
  against full recomputation.
* **Environment.** The repository's test venv: Python 3.12, torch 2.12.1+cu130,
  transformers 4.57.6.  The GPU's installed user-space library is newer than
  its loaded kernel driver, so runs go through a launcher that points the
  dynamic loader at the matching 620.73.04 libraries (no driver or system
  change).  Every run records device, GPU name, torch, transformers, git
  commit, the dataset's SHA-256 and any cuDNN warning, and `--require-cuda`
  refuses to fall back to the CPU.
* **Procedures** on every question: `full`, `naive`, `cacheblend`
  (check layer 1) and `prophetkv`, both reuse rules at p = 0.3.  Greedy, at
  most 16 new tokens, SQuAD token F1 against the HotpotQA answer.  The
  auxiliary settings are equal across all runs: max_new_tokens 16, check_layer
  1, softmax_domain context, stage1_attention dense.
* **Runs** are split into segments of 500 questions (`--start 0/500/1000`),
  indices 0..1499.

## Primary outcome and decision rule

* For each question, the mean over the four settings of
  F1(`prophetkv`) − F1(`full`).
* **H1 holds if both:**
  1. the 90 % t interval of that mean lies inside (−0.02, +0.02): two
     one-sided tests at level 0.05;
  2. every setting's own 90 % lower bound lies above −0.04 (twice the
     margin), so that averaging cannot hide a real loss in one setting.
* Why ±0.02: on the 0–1 F1 scale it is about a third of the gap between the
  two model sizes with full recomputation on the earlier data (Musique 0.251
  vs 0.195, WikiMQA 0.365 vs 0.306): choosing ProphetKV should cost much less
  quality than choosing the smaller model.
* **Positive control:** `naive` reuse against `full` must be *demonstrably
  worse*: its 90 % interval's upper bound must be below −0.02.  If it is not,
  the questions cannot tell the methods apart and H1 is not interpreted.  The
  control is the same study with `--mode naive` (same reference, alpha,
  margin, expectations and inputs).  The share of the benefit kept is
  reported beside it: (prophetkv − naive) / (full − naive).
* **Power** at n = 1,500 (per-question SD from the exploratory data 0.194;
  the SD on HotpotQA is not known, the 0.25 row shows the sensitivity).
  n stays 1,500 whatever the observed SD.  The table bounds condition 1 only;
  condition 2 (four per-setting floors) can only lower it.

  | per-question SD | true diff 0 | true diff −0.005 | true diff −0.01 |
  |---|---|---|---|
  | 0.194 | 98 % | 91 % | 64 % |
  | 0.25 | 85 % | 74 % | 46 % |

## Secondary (reported, not used for the claim)

* Each setting's difference and interval; exact-text agreement with `full`;
  normalised first-line agreement (SQuAD-normalised first line identical);
  exact-match counts.
* Non-inferiority as a named secondary result: the 90 % lower bound of the
  primary mean above −0.02.
* `cacheblend` against `full` with the same test.
* ProphetKV at p = 0.2 (the paper's ratio): `full` and `prophetkv` on the same
  questions and settings, same test.
* Sensitivity: the primary mean excluding the 97 yes/no questions and the 123
  whose answer appears in the question.
* Cross-chunk subset: the primary mean on the 1,396 questions whose supporting
  paragraphs are in different chunks.
* GPU latency after the study, `bench/timing.py` on three of the test
  questions, p = 0.3 and p = 0.2, modes `full,cacheblend,prophetkv`, 20
  repeats, one session per model.

## Rules

* Each run happens once.  The sample, padding, margin, p and analysis are
  fixed now; no interim result changes them.
* Crash rule: a segment that crashes (no output file written) is re-run with
  the same command; logs are kept; partial F1 is not inspected before
  deciding to re-run.  A cuDNN warning (PyTorch then switches kernels for the
  rest of the process) is recorded in the run and noted in the report.
* No driver, library or software change mid-study; if the GPU becomes
  unavailable the study pauses rather than moving.
* If H1 holds and the positive control is demonstrated, the claim is "no
  meaningful difference from re-reading everything (within ±0.02 F1, no
  setting more than 0.04 below full on its 90 % lower bound), on these
  questions and models", never "no difference", always with the first-line
  agreement rate beside it and the note that 0.5B was excluded because it
  showed drops.  If H1 fails, that is
  what gets reported.  Equal mean F1 is not identical answers.

## Commands

Data (once, from the repo root; the parquet is at `../ref/hotpot-long/validation.parquet`):

```sh
python bench/make_hotpot_long.py --source ../ref/hotpot-long/validation.parquet \
    --tokenizer Qwen/Qwen2.5-1.5B-Instruct --n 1500 --out ../ref/hotpot-long/hotpot_long_1500.json
```

Primary runs, one per segment (S in 1.5B 3B; L in raw chat; START in 0 500 1000):

```sh
python bench/run_eval.py --model Qwen/Qwen2.5-1.5B-Instruct --dataset ../ref/hotpot-long/hotpot_long_1500.json \
    --n 500 --start 0 --p 0.3 --layout raw --modes full,naive,cacheblend,prophetkv --require-cuda \
    --out bench/results/parity_hotpot_1.5B_raw_p03_s0.json
```

and the same line with `${S}` in the model name and in the file name
(`Qwen/Qwen2.5-${S}-Instruct`, `parity_hotpot_${S}_${L}_p03_s${START}.json`) for
the other 11 segments: `parity_hotpot_1.5B_raw_p03_s500.json`,
`parity_hotpot_1.5B_raw_p03_s1000.json`, `parity_hotpot_1.5B_chat_p03_s0.json`,
`parity_hotpot_1.5B_chat_p03_s500.json`, `parity_hotpot_1.5B_chat_p03_s1000.json`,
`parity_hotpot_3B_raw_p03_s0.json`, `parity_hotpot_3B_raw_p03_s500.json`,
`parity_hotpot_3B_raw_p03_s1000.json`, `parity_hotpot_3B_chat_p03_s0.json`,
`parity_hotpot_3B_chat_p03_s500.json`, `parity_hotpot_3B_chat_p03_s1000.json`.

Secondary p = 0.2 runs: the same line with `--p 0.2 --modes full,prophetkv`
and `p02` in the name.

Analysis — positive control first (its JSON is the `--control` of the primary):

```sh
python bench/parity.py --mode naive \
    --setting 1.5b-raw=bench/results/parity_hotpot_1.5B_raw_p03_s0.json,bench/results/parity_hotpot_1.5B_raw_p03_s500.json,bench/results/parity_hotpot_1.5B_raw_p03_s1000.json \
    --setting 1.5b-chat=bench/results/parity_hotpot_1.5B_chat_p03_s0.json,bench/results/parity_hotpot_1.5B_chat_p03_s500.json,bench/results/parity_hotpot_1.5B_chat_p03_s1000.json \
    --setting 3b-raw=bench/results/parity_hotpot_3B_raw_p03_s0.json,bench/results/parity_hotpot_3B_raw_p03_s500.json,bench/results/parity_hotpot_3B_raw_p03_s1000.json \
    --setting 3b-chat=bench/results/parity_hotpot_3B_chat_p03_s0.json,bench/results/parity_hotpot_3B_chat_p03_s500.json,bench/results/parity_hotpot_3B_chat_p03_s1000.json \
    --expect-n 1500 --expect-p 0.3 --expect-dataset-sha256 9f9f8821bfbd6d3b73381507157d2e9889149a5753f88950f4d6d10863e5789d \
    --expect-setting Qwen/Qwen2.5-1.5B-Instruct:raw --expect-setting Qwen/Qwen2.5-1.5B-Instruct:chat \
    --expect-setting Qwen/Qwen2.5-3B-Instruct:raw --expect-setting Qwen/Qwen2.5-3B-Instruct:chat \
    --margin 0.02 --out bench/results/parity_hotpot_p03_naive.json
```

Primary (the registered test):

```sh
python bench/parity.py --mode prophetkv \
    --setting 1.5b-raw=bench/results/parity_hotpot_1.5B_raw_p03_s0.json,bench/results/parity_hotpot_1.5B_raw_p03_s500.json,bench/results/parity_hotpot_1.5B_raw_p03_s1000.json \
    --setting 1.5b-chat=bench/results/parity_hotpot_1.5B_chat_p03_s0.json,bench/results/parity_hotpot_1.5B_chat_p03_s500.json,bench/results/parity_hotpot_1.5B_chat_p03_s1000.json \
    --setting 3b-raw=bench/results/parity_hotpot_3B_raw_p03_s0.json,bench/results/parity_hotpot_3B_raw_p03_s500.json,bench/results/parity_hotpot_3B_raw_p03_s1000.json \
    --setting 3b-chat=bench/results/parity_hotpot_3B_chat_p03_s0.json,bench/results/parity_hotpot_3B_chat_p03_s500.json,bench/results/parity_hotpot_3B_chat_p03_s1000.json \
    --expect-n 1500 --expect-p 0.3 --expect-dataset-sha256 9f9f8821bfbd6d3b73381507157d2e9889149a5753f88950f4d6d10863e5789d \
    --expect-setting Qwen/Qwen2.5-1.5B-Instruct:raw --expect-setting Qwen/Qwen2.5-1.5B-Instruct:chat \
    --expect-setting Qwen/Qwen2.5-3B-Instruct:raw --expect-setting Qwen/Qwen2.5-3B-Instruct:chat \
    --control bench/results/parity_hotpot_p03_naive.json \
    --margin 0.02 --out bench/results/parity_hotpot_p03_prophetkv.json
```

Secondary CacheBlend test: the primary command with `--mode cacheblend` and
`--out bench/results/parity_hotpot_p03_cacheblend.json` (no `--control`).
Secondary p = 0.2 test: the primary command with the `p02` files
(`parity_hotpot_${S}_${L}_p02_s${START}.json`), `--expect-p 0.2`, no
`--control`, and `--out bench/results/parity_hotpot_p02_prophetkv.json`.

Secondary subset analyses (yes/no + answer-in-question excluded; cross-chunk
questions):

```sh
python bench/parity_subsets.py --dataset ../ref/hotpot-long/hotpot_long_1500.json \
    --setting 1.5b-raw=bench/results/parity_hotpot_1.5B_raw_p03_s0.json,bench/results/parity_hotpot_1.5B_raw_p03_s500.json,bench/results/parity_hotpot_1.5B_raw_p03_s1000.json \
    --setting 1.5b-chat=bench/results/parity_hotpot_1.5B_chat_p03_s0.json,bench/results/parity_hotpot_1.5B_chat_p03_s500.json,bench/results/parity_hotpot_1.5B_chat_p03_s1000.json \
    --setting 3b-raw=bench/results/parity_hotpot_3B_raw_p03_s0.json,bench/results/parity_hotpot_3B_raw_p03_s500.json,bench/results/parity_hotpot_3B_raw_p03_s1000.json \
    --setting 3b-chat=bench/results/parity_hotpot_3B_chat_p03_s0.json,bench/results/parity_hotpot_3B_chat_p03_s500.json,bench/results/parity_hotpot_3B_chat_p03_s1000.json \
    --out bench/results/parity_hotpot_p03_subsets.json
```

Data description (chunk sizes, answer flags, padding BM25 ranks):

```sh
python bench/parity_padding_check.py --dataset ../ref/hotpot-long/hotpot_long_1500.json \
    --source ../ref/hotpot-long/validation.parquet --tokenizer Qwen/Qwen2.5-1.5B-Instruct \
    --out bench/results/parity_dataset_description.json
```

## Amendments (after the registered commit, before any result was analysed)

All dated 2 Jan 2027 (round 82), from the fresh-eyes review of the registered
commit (5d4f03a..5717c04).  None changes the decision rule, the data or the
registered primary outcome.

1. **Packing disclosure.** "chunks of at most 512 tokens" is false for 112
   chunks in 107 questions (max 1,992 tokens): the builder gives a single
   paragraph longer than 512 tokens its own chunk.  Disclosed, not rebuilt.
2. **Claim wording narrowed.** The rule bounds each setting's *lower* side
   only, so the claim reads "no setting more than 0.04 below full on its 90 %
   lower bound", not "every setting within 0.04".
3. **Stricter analysis checks** (`bench/parity.py`, before any analysis ran):
   `--expect-setting MODEL:LAYOUT` pins the exact set of four (model, layout)
   pairs (so a dropped or substituted setting fails); under `--expect-n` the
   analysis refuses `--allow-unbalanced`, margin ≠ 0.02, alpha ≠ 0.05 and
   reference ≠ full, and requires `--expect-p`; the positive control must be
   `--mode naive` with the same reference, alpha, margin, expectations and
   inputs; the output JSON records `allow_unbalanced`, the environment fields
   (device, torch, transformers, dtype, git commit, cuDNN warnings) and
   `non_inferior` (90 % lower bound above −0.02).
4. **Lexical check of the padding.** A BM25 ranker fitted to each question's
   own context ranks the supporting paragraphs at median 2 (31 of 50 in the
   top 3, first 25 questions): the padding does not hide them from a lexical
   ranker.
5. **Public timestamp.** The push of `80d3a0c` is recorded by GitHub Actions
   run 98 (created 2027-01-01T16:02:05Z); the first run segment started at
   23:02:49 local (UTC+7).  The runs record `git_commit` `5717c04`, which
   differs from `80d3a0c` only outside the evaluation code (`serve.py`, tests,
   README, CHANGELOG): `git diff --stat 80d3a0c..5717c04 -- bench/run_eval.py
   bench/common.py prophetkv/hf_engine.py` is empty.
6. **3B wording corrected** (`Why`): 3B was swept at p = 0.3 only on Musique
   raw; a WikiMQA 3B p = 0.2 run exists (ProphetKV 0.343, full 0.365).
7. **Subset definitions fixed** (`bench/parity_subsets.py`): answer-in-question
   is the SQuAD-normalised substring (123 questions; exact case-sensitive 113,
   lower-case 116); the 97 yes/no questions are excluded from that count.
8. **Power table** bounds condition 1 only.
9. **Known recording limits of the runs** (disclosed in the report): `dtype`
   is not recorded by the runs (the runner's default `--dtype bfloat16` is
   what ran; the launcher passes no `--dtype`); `git_commit` was read at the
   end of a run, not its start; a cuDNN kernel fallback inside the engine
   raises no Python warning, so an empty `cudnn_warnings` does not prove no
   fallback happened.
10. **Runner fields added after the study** (2 Jan 2027, `bench/run_eval.py`):
    later runs record `dtype` (the dtype the model was loaded in), `git_commit`
    and `git_dirty` (tracked files differ from HEAD) read at the start of the
    run, and the engine's `masked_attention` and `cudnn_masked` state, which
    closes the three limits in amendment 9.  `bench/parity.py` carries the new
    fields in its `environment`; the four stored registered analyses
    (`parity_hotpot_p03_{naive,cacheblend,prophetkv}.json`,
    `parity_hotpot_p02_prophetkv.json`) were regenerated and differ only by
    the new empty lists, while the exploratory analysis
    (`parity_exploratory_p03.json`) was not regenerated and keeps its 7-key
    environment.  The study's own 24 segment files (1–2 Jan 2027) are
    unchanged and keep the limits of amendment 9.
11. **Latency ran as four processes, not one session per model.** The plan
    above says "one session per model"; the stored timing files are four
    separate runs, one per model and ratio (`bench/timing.py` invoked once
    each: timestamps 05:23:23, 05:24:47, 05:26:03, 05:28:32 local, 2 Jan
    2027), each the first 3 test questions × 20 repeats after 1 warmup on
    the same GPU.  The three `full,cacheblend,prophetkv` modes and the
    question window are as registered; the analysis reads the four files
    together.
