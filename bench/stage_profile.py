#!/usr/bin/env python3
"""Where ProphetKV's time goes: Stage I, selection, Stage II, and the whole
ProphetKV / CacheBlend calls, timed with ``torch.cuda.Event`` on one example.

Usage (from the repo root, GPU):

    python bench/stage_profile.py --model Qwen/Qwen2.5-3B-Instruct \
        --dataset ../ref/cacheblend-ref/inputs/musique_s.json --index 0 \
        --warmups 2 --repeats 10 --out bench/results/stage_profile_3b_example0.json

Per repeat this times, after ``--warmups`` untimed calls of each op on the
example's own shapes:

* ``query_pass`` — Stage I: the query tokens through all layers against the
  cached context KV, returning the per-layer alpha scores;
* ``select`` — Eq. 7 fusion of the alphas and the global top-p choice T_p;
* ``stage2`` — ``_partial_forward`` with T_p taken from a warmed query pass
  (the pruned recomputation of the selected tokens);
* ``prophetkv`` — the whole ``engine.prophetkv`` call (query_pass + fuse +
  select_top_p + Stage II);
* ``cacheblend`` — the whole ``engine.cacheblend`` call.

``prophetkv`` and the sum ``query_pass + select + stage2`` agree within
about 2 ms: the three separately timed calls each pay their own CPU launch
gap between the start event and the first kernel, so their sum slightly
exceeds the whole call.  The chunk prefill is not timed here; see
``bench/timing.py``.
"""

from __future__ import annotations

import argparse
import json
import pathlib
import statistics
import sys

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

ROOT = pathlib.Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from bench.common import build_example_tokens  # noqa: E402
from bench.latency import percentile  # noqa: E402
from prophetkv.hf_engine import BlendEngine  # noqa: E402
from prophetkv.scoring import fuse_layer_scores, select_top_p  # noqa: E402

STAGES = ("query_pass", "select", "stage2", "prophetkv", "cacheblend")


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model", default="Qwen/Qwen2.5-3B-Instruct")
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--index", type=int, default=0)
    ap.add_argument("--p", type=float, default=0.2)
    ap.add_argument("--check-layer", type=int, default=1)
    ap.add_argument("--warmups", type=int, default=2)
    ap.add_argument("--repeats", type=int, default=10)
    ap.add_argument("--out", default="")
    args = ap.parse_args(argv)
    if args.repeats < 1:
        ap.error("--repeats must be >= 1")
    if args.warmups < 0:
        ap.error("--warmups must be >= 0")
    return args


def stage_summary(samples: dict) -> dict:
    """Mean / median / p90 (ms) of each stage's timed samples."""
    out = {}
    for k in STAGES:
        xs = samples[k]
        if not xs:
            raise ValueError(f"no samples for {k}")
        out[k] = {
            "mean_ms": round(statistics.fmean(xs), 2),
            "median_ms": round(percentile(xs, 0.5), 2),
            "p90_ms": round(percentile(xs, 0.9), 2),
        }
    return out


def _event_ms(fn, device) -> float:
    torch.cuda.synchronize(device)
    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    start.record()
    fn()
    end.record()
    torch.cuda.synchronize(device)
    return float(start.elapsed_time(end))


def run(args) -> dict:
    if not torch.cuda.is_available():
        raise SystemExit("stage_profile.py needs CUDA")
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

    chunk_prefill()
    ctx_k, ctx_v = chunk_prefill()
    torch.cuda.synchronize(device)

    qp = engine.query_pass(ctx_k, ctx_v, query_ids)
    T = select_top_p(fuse_layer_scores(qp["alpha"]), args.p)
    n_selected = int(T.numel())
    fns = {
        "query_pass": lambda: engine.query_pass(ctx_k, ctx_v, query_ids),
        "select": lambda: select_top_p(fuse_layer_scores(qp["alpha"]), args.p),
        "stage2": lambda: engine._partial_forward(ctx_k, ctx_v, ctx_ids, T, query_ids,
                                                  None, start_layer=0),
        "prophetkv": lambda: engine.prophetkv(ctx_k, ctx_v, ctx_ids, query_ids, p=args.p),
        "cacheblend": lambda: engine.cacheblend(ctx_k, ctx_v, ctx_ids, query_ids,
                                                check_layer=args.check_layer,
                                                recomp_ratio=args.p),
    }
    for fn in fns.values():
        for _ in range(args.warmups):
            fn()
    torch.cuda.synchronize(device)
    samples = {k: [] for k in STAGES}
    for _ in range(args.repeats):
        for k in STAGES:
            samples[k].append(_event_ms(fns[k], device))
    result = {
        "model": args.model, "dataset": str(args.dataset), "index": args.index,
        "C": int(ctx_ids.numel()), "Q": int(query_ids.numel()),
        "p": args.p, "check_layer": args.check_layer,
        "warmups": args.warmups, "repeats": args.repeats,
        "softmax_domain": engine.softmax_domain,
        "masked_attention": engine.masked_attention,
        "torch": torch.__version__, "gpu": torch.cuda.get_device_name(device),
        "n_selected": n_selected,
        "timing": "torch.cuda.Event around each call, after --warmups untimed calls "
                  "of each op; one example",
        "summary": stage_summary(samples),
        "samples_ms": {k: [round(x, 2) for x in samples[k]] for k in STAGES},
    }
    if args.out:
        pathlib.Path(args.out).write_text(json.dumps(result, indent=1))
        print("wrote", args.out)
    print(json.dumps({"n_selected": n_selected, "summary": result["summary"]}, indent=1))
    return result


if __name__ == "__main__":
    run(parse_args())
