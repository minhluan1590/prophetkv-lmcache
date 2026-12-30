#!/usr/bin/env python3
"""GPU timing and peak memory per procedure with ``torch.cuda.Event``.

Usage (from the repo root):

    python bench/timing.py --model Qwen/Qwen2.5-0.5B-Instruct \
        --dataset ../ref/cacheblend-ref/inputs/musique_s.json --n 3 \
        --out bench/results/timing_0.5b_n3.json

For each example it records the CUDA-event time of the chunk prefill
(``chunk_kv`` per chunk + ``assemble_context``) and, per mode, the mode call
only (not the greedy decode) plus ``torch.cuda.max_memory_allocated`` during
that call.

``--warmups`` (default 1) untimed calls per mode on each example's own shapes
precede the timed calls: cuDNN attention builds a plan per (R, S) shape on
first use and the allocator is cold before the first call, so a single cold
call is not a steady-state number.  ``--repeats`` (default 1) timed calls per
mode and for the chunk prefill give a distribution: each mode stores every
sample (``samples_ms``) with mean (``ms``), median and p90, and the summary
pools all timed calls of a mode across the examples (from the stored 2-dp
samples, so the summary statistics can be recomputed from the JSON).  With
the defaults (``--warmups 1 --repeats 1``) each mode has one timed call and
``ms`` equals that sample, so the numbers and the earlier keys match the
single-sample ``timing_*.json`` files; the added keys repeat the sample
(``median_ms``, ``p90_ms``, ``samples_ms``) and record the engine
(``warmups``, ``repeats``, ``layout``, ``softmax_domain``,
``stage1_attention``, ``masked_attention``, ``torch``, ``gpu``).  Files
written before ``stage1_attention`` was recorded ran the dense default.

``--masked-attention {auto,default,cudnn}`` (default ``auto``) chooses the
Stage II masked-attention path: ``auto`` uses the cuDNN kernel when it applies
(the engine default, with the row-adaptive default-kernel exception for the
0.5B head shape at <= 400 rows), ``default`` forces the default SDPA kernel and
``cudnn`` tries cuDNN on CUDA at every shape; if torch rejects the cuDNN call
(RuntimeError) the engine falls back to the default kernel for good, so the
JSON records the option under ``masked_attention`` and what became of it under
``cudnn_masked`` (None = cuDNN not tried, e.g. no CUDA call reached the masked
attention; True = cuDNN ran; False = rejected, default kernel used).  The JSON
also records the wall-clock start (``timestamp``) and the 1/5/15-minute load
average at the start (``loadavg``).

Scope: these are relative numbers inside this HuggingFace reference engine on
one GPU; they are not latency predictions for a vLLM/LMCache serving stack
(kernels, batching and page management are different there).
"""

from __future__ import annotations

import argparse
import datetime
import json
import os
import pathlib
import statistics
import sys

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

ROOT = pathlib.Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from bench.common import build_example_tokens, parse_modes, select_examples  # noqa: E402
from bench.latency import percentile  # noqa: E402
from prophetkv.hf_engine import BlendEngine  # noqa: E402

MODES = ("full", "naive", "cacheblend", "prophetkv")
MB = 1024.0 * 1024.0


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model", default="Qwen/Qwen2.5-0.5B-Instruct")
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--n", type=int, default=3)
    ap.add_argument("--start", type=int, default=0)
    ap.add_argument("--p", type=float, default=0.2)
    ap.add_argument("--check-layer", type=int, default=1)
    ap.add_argument("--modes", default=",".join(MODES))
    ap.add_argument("--warmups", type=int, default=1,
                    help="untimed calls per mode on each example's shapes before timing")
    ap.add_argument("--repeats", type=int, default=1,
                    help="timed calls per mode (and per chunk prefill)")
    ap.add_argument("--stage1-attention", choices=("dense", "bf16"), default="dense",
                    help="Stage I attention path of BlendEngine.query_pass: dense "
                         "float32 probabilities (default) or bf16 (opt-in probe "
                         "path; records the choice in the JSON as stage1_attention)")
    ap.add_argument("--masked-attention", choices=("auto", "default", "cudnn"), default="auto",
                    help="Stage II masked-attention kernel: auto = cuDNN when it "
                         "applies (engine default), default = the default SDPA kernel, "
                         "cudnn = cuDNN tried on every shape (the JSON's cudnn_masked "
                         "says whether it ran)")
    ap.add_argument("--out", default="")
    args = ap.parse_args(argv)
    if args.repeats < 1:
        ap.error("--repeats must be >= 1")
    if args.warmups < 0:
        ap.error("--warmups must be >= 0")
    if args.n < 1:
        ap.error("--n must be >= 1")
    if args.start < 0:
        ap.error("--start must be >= 0")
    try:
        parse_modes(args.modes, MODES)
    except ValueError as e:
        ap.error(str(e))
    if not (0.0 <= args.p <= 1.0):
        ap.error("--p must be in [0, 1]")
    if args.check_layer < 0:
        ap.error("--check-layer must be >= 0")
    return args


def _event_time(fn, device) -> tuple[float, int]:
    """Run ``fn()`` timed with CUDA events; return (ms, peak_alloc_bytes)."""
    torch.cuda.synchronize(device)
    torch.cuda.reset_peak_memory_stats(device)
    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    start.record()
    fn()
    end.record()
    torch.cuda.synchronize(device)
    return float(start.elapsed_time(end)), int(torch.cuda.max_memory_allocated(device))


def sample_stats(samples: list[float]) -> dict:
    """Mean, median and p90 (linear-interpolated) of timed call samples, ms."""
    if not samples:
        raise ValueError("no timing samples")
    return {
        "mean": statistics.fmean(samples),
        "median": percentile(samples, 0.5),
        "p90": percentile(samples, 0.9),
    }


def _time_repeated(fn, device, repeats: int) -> tuple[list[float], int]:
    """Time ``fn()`` ``repeats`` times; return ([ms, ...], worst peak bytes)."""
    samples, peak = [], 0
    for _ in range(repeats):
        ms, alloc = _event_time(fn, device)
        samples.append(ms)
        peak = max(peak, alloc)
    return samples, peak


def run_metadata(engine, started: str, loadavg) -> dict:
    """Run-level fields of the timing JSON: the masked-attention option and
    whether the cuDNN kernel was actually used (``cudnn_masked``: None = not
    tried, True = in use, False = rejected and the default kernel used), the
    wall-clock start and the load average at the start."""
    return {
        "masked_attention": engine.masked_attention,
        "cudnn_masked": engine._cudnn_masked,
        "timestamp": started,
        "loadavg": [round(float(x), 2) for x in loadavg],
    }


def run(args) -> dict:
    if not torch.cuda.is_available():
        raise SystemExit("timing.py needs CUDA (torch.cuda.is_available() is False)")
    started = datetime.datetime.now().astimezone().isoformat(timespec="seconds")
    loadavg = os.getloadavg()
    device = torch.device("cuda")
    modes = parse_modes(args.modes, MODES)
    # Read and slice the dataset before loading the model, so a bad window
    # (--start past the end) fails fast instead of after the model load.
    with open(args.dataset) as f:
        data = json.load(f)
    try:
        data = select_examples(data, args.start, args.n)
    except ValueError as e:
        raise SystemExit(str(e))
    tok = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForCausalLM.from_pretrained(args.model, dtype=torch.bfloat16).to(device)
    model.eval()
    engine = BlendEngine(model, masked_attention=args.masked_attention,
                         stage1_attention=args.stage1_attention)

    records = []
    for i, ex in enumerate(data):
        # Drop the previous example's context KV before the chunk timing
        # below: _time_repeated resets the peak-memory counter, and the old
        # KV (still bound here) would be counted in this example's
        # chunks_peak_mb (examples after the first were inflated by it).
        ctx_k = ctx_v = None
        prefix_ids, chunk_ids, query_ids = build_example_tokens(ex, tok)
        prefix_ids = prefix_ids.to(device)
        chunk_ids = [c.to(device) for c in chunk_ids]
        query_ids = query_ids.to(device)
        ctx_ids = torch.cat([prefix_ids] + chunk_ids)
        c = int(ctx_ids.numel())
        q = int(query_ids.numel())

        def chunk_prefill():
            states = [engine.chunk_kv(prefix_ids)] + [engine.chunk_kv(ch) for ch in chunk_ids]
            return engine.assemble_context(states)

        # untimed warm-ups of the chunk prefill + full path (allocator, kernels)
        for _ in range(args.warmups):
            chunk_prefill()
            engine.full(ctx_ids, query_ids)
        if args.warmups:
            torch.cuda.synchronize(device)
            torch.cuda.empty_cache()

        chunk_samples, chunks_peak = _time_repeated(chunk_prefill, device, args.repeats)
        chunk_stats = sample_stats(chunk_samples)
        ctx_k, ctx_v = chunk_prefill()
        torch.cuda.empty_cache()

        out = {}
        for mode in modes:
            if mode == "full":
                fn = lambda: engine.full(ctx_ids, query_ids)
            elif mode == "naive":
                fn = lambda: engine.naive(ctx_k, ctx_v, query_ids)
            elif mode == "cacheblend":
                fn = lambda: engine.cacheblend(
                    ctx_k, ctx_v, ctx_ids, query_ids,
                    check_layer=args.check_layer, recomp_ratio=args.p,
                )
            elif mode == "prophetkv":
                fn = lambda: engine.prophetkv(ctx_k, ctx_v, ctx_ids, query_ids, p=args.p)
            else:
                raise ValueError(mode)
            # First call of a mode on THIS example's shapes pays one-time
            # kernel/allocator setup (the un-warmed 0.5B naive call showed
            # 678 ms vs 12 ms; the cuDNN attention path builds a plan per
            # (R, S) shape: ~20-230 ms once, ~1 ms after).  Warm it on the
            # example's own shapes and discard before timing.
            for _ in range(args.warmups):
                fn()
            torch.cuda.synchronize(device)
            if args.warmups:
                torch.cuda.empty_cache()
            samples, peak = _time_repeated(fn, device, args.repeats)
            st = sample_stats(samples)
            out[mode] = {
                "ms": round(st["mean"], 2),
                "median_ms": round(st["median"], 2),
                "p90_ms": round(st["p90"], 2),
                "samples_ms": [round(x, 2) for x in samples],
                "peak_mb": round(peak / MB, 1),
            }
        rec = {
            "index": args.start + i, "C": c, "Q": q,
            "chunks_ms": round(chunk_stats["mean"], 2),
            "chunks_median_ms": round(chunk_stats["median"], 2),
            "chunks_p90_ms": round(chunk_stats["p90"], 2),
            "chunks_samples_ms": [round(x, 2) for x in chunk_samples],
            "chunks_peak_mb": round(chunks_peak / MB, 1),
            "modes": out,
        }
        records.append(rec)
        print(f"[{rec['index']}] C={c} Q={q} " +
              " ".join(f"{m}={out[m]['ms']:.1f}ms/{out[m]['peak_mb']:.0f}MB" for m in modes), flush=True)

    summary = {}
    for m in modes:
        pooled = [x for r in records for x in r["modes"][m]["samples_ms"]]
        st = sample_stats(pooled)
        summary[m] = {
            "mean_ms": round(st["mean"], 2),
            "median_ms": round(st["median"], 2),
            "p90_ms": round(st["p90"], 2),
            "n_samples": len(pooled),
            "mean_peak_mb": round(sum(r["modes"][m]["peak_mb"] for r in records) / len(records), 1),
        }
    pooled_chunks = [x for r in records for x in r["chunks_samples_ms"]]
    cst = sample_stats(pooled_chunks)
    summary["chunks"] = {
        "mean_ms": round(cst["mean"], 2),
        "median_ms": round(cst["median"], 2),
        "p90_ms": round(cst["p90"], 2),
        "n_samples": len(pooled_chunks),
    }
    result = {
        "model": args.model, "dataset": str(args.dataset), "n": len(records),
        "start": args.start, "p": args.p, "check_layer": args.check_layer,
        "warmups": args.warmups, "repeats": args.repeats,
        "layout": "raw", "softmax_domain": engine.softmax_domain,
        "stage1_attention": engine.stage1_attention,
        **run_metadata(engine, started, loadavg),
        "torch": torch.__version__, "gpu": torch.cuda.get_device_name(device),
        "timing": "torch.cuda.Event around the mode call only (no greedy decode); "
                   "median/p90 pooled over all timed calls of a mode across the examples",
        "summary": summary, "examples": records,
    }
    if args.out:
        outp = pathlib.Path(args.out)
        outp.parent.mkdir(parents=True, exist_ok=True)
        outp.write_text(json.dumps(result, indent=1))
        print("wrote", outp)
    print("summary:", json.dumps(summary))
    return result


if __name__ == "__main__":
    run(parse_args())
