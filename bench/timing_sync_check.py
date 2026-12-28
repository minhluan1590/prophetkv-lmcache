#!/usr/bin/env python3
"""Three clocks around the same warmed engine call, on one example.

``run_eval.py`` records ``sec_mode`` as ``time.perf_counter()`` around the mode
call with no ``torch.cuda.synchronize()`` (bench/run_eval.py:90-104).  CUDA
kernel launches are asynchronous, so that clock can stop while the GPU is
still running the forward pass.  This tool measures, on the same warmed call
and the same example, (a) the CUDA-event time between two events on the
stream (what bench/timing.py reports), (b) ``perf_counter`` around the call
only (what ``sec_mode`` is) and (c) ``perf_counter`` around the call followed
by ``torch.cuda.synchronize`` (wall clock until the GPU is done), for each
mode and the chunk prefill.

Usage (from the repo root, GPU):

    python bench/timing_sync_check.py --model Qwen/Qwen2.5-3B-Instruct \
        --dataset ../ref/cacheblend-ref/inputs/musique_s.json --index 0 \
        --repeat 5 --out bench/results/timing_3b_sync_check.json
"""

from __future__ import annotations

import argparse
import json
import pathlib
import statistics
import sys
import time

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

ROOT = pathlib.Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from bench.common import build_example_tokens  # noqa: E402
from prophetkv.hf_engine import BlendEngine  # noqa: E402

MODES = ("full", "naive", "cacheblend", "prophetkv")


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model", default="Qwen/Qwen2.5-3B-Instruct")
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--index", type=int, default=0)
    ap.add_argument("--repeat", type=int, default=5)
    ap.add_argument("--p", type=float, default=0.2)
    ap.add_argument("--check-layer", type=int, default=1)
    ap.add_argument("--warmups", type=int, default=2)
    ap.add_argument("--out", default="")
    args = ap.parse_args(argv)
    if args.repeat < 1:
        ap.error("--repeat must be >= 1")
    if args.warmups < 0:
        ap.error("--warmups must be >= 0")
    return args


def three_clocks(fn, device) -> dict:
    """One warmed call timed three ways (all in ms)."""
    torch.cuda.synchronize(device)
    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    t0 = time.perf_counter()
    start.record()
    fn()
    t1 = time.perf_counter()
    end.record()
    torch.cuda.synchronize(device)
    t2 = time.perf_counter()
    return {
        "event_ms": float(start.elapsed_time(end)),
        "call_only_ms": (t1 - t0) * 1000.0,
        "call_plus_sync_ms": (t2 - t0) * 1000.0,
    }


def mean_clocks(samples: list[dict]) -> dict:
    return {k: round(statistics.fmean(s[k] for s in samples), 2)
            for k in ("event_ms", "call_only_ms", "call_plus_sync_ms")}


def run(args) -> dict:
    if not torch.cuda.is_available():
        raise SystemExit("timing_sync_check.py needs CUDA")
    device = torch.device("cuda")
    tok = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForCausalLM.from_pretrained(args.model, dtype=torch.bfloat16).to(device)
    model.eval()
    engine = BlendEngine(model)
    with open(args.dataset) as f:
        ex = json.load(f)[args.index]
    prefix_ids, chunk_ids, query_ids = build_example_tokens(ex, tok)
    prefix_ids = prefix_ids.to(device)
    chunk_ids = [c.to(device) for c in chunk_ids]
    query_ids = query_ids.to(device)
    ctx_ids = torch.cat([prefix_ids] + chunk_ids)

    def chunk_prefill():
        states = [engine.chunk_kv(prefix_ids)] + [engine.chunk_kv(ch) for ch in chunk_ids]
        return engine.assemble_context(states)

    fns = {
        "chunks": chunk_prefill,
        "full": lambda: engine.full(ctx_ids, query_ids),
    }
    ctx_k = ctx_v = None

    # chunk prefill first: the reuse modes need its context KV
    for _ in range(args.warmups):
        chunk_prefill()
    torch.cuda.synchronize(device)
    if args.warmups:
        torch.cuda.empty_cache()
    ctx_k, ctx_v = chunk_prefill()
    samples = {"chunks": [three_clocks(chunk_prefill, device) for _ in range(args.repeat)]}
    fns["naive"] = lambda: engine.naive(ctx_k, ctx_v, query_ids)
    fns["cacheblend"] = lambda: engine.cacheblend(ctx_k, ctx_v, ctx_ids, query_ids,
                                                  check_layer=args.check_layer,
                                                  recomp_ratio=args.p)
    fns["prophetkv"] = lambda: engine.prophetkv(ctx_k, ctx_v, ctx_ids, query_ids, p=args.p)
    for mode in MODES:
        fn = fns[mode]
        for _ in range(args.warmups):
            fn()
        torch.cuda.synchronize(device)
        if args.warmups:
            torch.cuda.empty_cache()
        samples[mode] = [three_clocks(fn, device) for _ in range(args.repeat)]

    summary = {mode: mean_clocks(s) for mode, s in samples.items()}
    result = {
        "model": args.model, "dataset": str(args.dataset), "index": args.index,
        "C": int(ctx_ids.numel()), "Q": int(query_ids.numel()),
        "p": args.p, "check_layer": args.check_layer,
        "warmups": args.warmups, "repeat": args.repeat,
        "softmax_domain": engine.softmax_domain,
        "masked_attention": engine.masked_attention,
        "torch": torch.__version__, "gpu": torch.cuda.get_device_name(device),
        "note": "event_ms = CUDA events on the stream; call_only_ms = perf_counter around "
                "the call with no synchronize (what run_eval sec_mode measures); "
                "call_plus_sync_ms = perf_counter until torch.cuda.synchronize returns",
        "summary": summary,
        "examples": {mode: [{k: round(v, 2) for k, v in s.items()} for s in ss]
                     for mode, ss in samples.items()},
    }
    if args.out:
        pathlib.Path(args.out).write_text(json.dumps(result, indent=1))
        print("wrote", args.out)
    print(json.dumps(summary, indent=1))
    return result


if __name__ == "__main__":
    run(parse_args())
