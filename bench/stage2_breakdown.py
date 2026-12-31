#!/usr/bin/env python3
"""Where Stage II's time goes: a labelled CUDA-event timeline inside a
replica of ``BlendEngine._partial_forward`` on one example.

Usage (from the repo root, GPU):

    python bench/stage2_breakdown.py --model Qwen/Qwen2.5-3B-Instruct \
        --dataset ../ref/cacheblend-ref/inputs/musique_s.json --index 0 \
        --warmups 2 --repeats 10 --out bench/results/stage2_breakdown_3b_example0.json

Stage II (``_partial_forward``) runs, for every layer from 0 to the last, the
rows of T_p plus the query tokens through: input LayerNorm + q/k/v projections
+ RoPE; scattering the fresh K/V into the cached context; the masked
attention; the output projection + residual; and the MLP + residual.  Then a
final LayerNorm and the last-row ``lm_head``.  This tool repeats that loop in
a stand-alone function (``timed_partial_forward``) with a CUDA event recorded
at each stage boundary, so one call yields the GPU time of each stage; the
per-repeat stage times are summed over the layers and the summary reports
mean / median / p90 across repeats.

The epilogue has no timing: after the warm-ups the run checks that the
replica's logits are identical (``torch.equal``) to the engine's own
``_partial_forward`` logits on the same T_p, and also times the engine call
itself with one event pair as a reference (``engine_partial``).  The replica
total is the sum of its stage times in the same call, so it includes the
event overhead.

The chunk prefill and the query pass are not timed here; see
``bench/timing.py`` and ``bench/stage_profile.py``.

The engine is built with the default ``masked_attention="auto"`` unless
``--masked-attention`` is given: ``cudnn`` forces the cuDNN masked kernel at
every shape (the replica's ``_attend`` then calls it at every layer, also at
0.5B rows <= 400 where ``auto`` takes the default kernel), ``default``
forces the default SDPA kernel, ``auto`` keeps the engine's row-adaptive
choice.  The stored JSON records the setting under ``masked_attention``, the
wall-clock start under ``timestamp`` and the 1/5/15-minute load average at
the start under ``loadavg`` (as ``bench/timing.py`` does).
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

from bench.common import build_example_tokens  # noqa: E402
from bench.latency import percentile  # noqa: E402
from prophetkv.hf_engine import BlendEngine  # noqa: E402
from prophetkv.rope import apply_rope  # noqa: E402
from prophetkv.scoring import fuse_layer_scores, select_top_p  # noqa: E402

SEGMENTS = ("setup", "qkv_rope", "kv_scatter", "attention", "o_proj", "mlp",
            "lm_head")


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model", default="Qwen/Qwen2.5-3B-Instruct")
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--index", type=int, default=0)
    ap.add_argument("--p", type=float, default=0.2)
    ap.add_argument("--warmups", type=int, default=2)
    ap.add_argument("--repeats", type=int, default=10)
    ap.add_argument("--masked-attention", choices=("auto", "cudnn", "default"),
                    default="auto")
    ap.add_argument("--out", default="")
    args = ap.parse_args(argv)
    if args.repeats < 1:
        ap.error("--repeats must be >= 1")
    if args.warmups < 0:
        ap.error("--warmups must be >= 0")
    return args


def _stats(xs: list[float]) -> dict:
    if not xs:
        raise ValueError("no samples")
    return {
        "mean_ms": round(statistics.fmean(xs), 2),
        "median_ms": round(percentile(xs, 0.5), 2),
        "p90_ms": round(percentile(xs, 0.9), 2),
    }


def segment_summary(samples: dict) -> dict:
    """Mean / median / p90 (ms) of each stage's per-repeat samples."""
    out = {}
    for k in SEGMENTS:
        out[k] = _stats(samples[k])
    return out


@torch.no_grad()
def timed_partial_forward(engine: BlendEngine, ctx_k, ctx_v, ctx_ids, T, query_ids):
    """Mirror of ``BlendEngine._partial_forward`` (``query_positions=None``,
    ``start_layer=0``, ``h_rows=None``) with a CUDA event at each stage
    boundary.  Returns ``(logits, {segment: ms})``; the ms of a segment is
    the event time between its two boundaries, summed over the layers."""
    device = ctx_k[0].device
    bounds: list = []

    def mark():
        e = torch.cuda.Event(enable_timing=True)
        e.record()
        bounds.append(e)

    labels: list[str] = []
    mark()
    c = engine._validate_context(ctx_k, ctx_v)
    engine._check_ctx_ids(ctx_ids, c, device)
    engine._validate_query(query_ids, None, device)
    q_len = query_ids.numel()
    T = T.to(device=device, dtype=torch.long)
    n_t = int(T.numel())
    query_positions = torch.arange(c, c + q_len, device=device)
    rows_ids = torch.cat([ctx_ids[T], query_ids])
    h = engine.embed(rows_ids)
    row_pos = torch.cat([T, query_positions])
    col_pos = torch.cat([torch.arange(c, device=device), query_positions])
    allow = col_pos.unsqueeze(0) <= row_pos.unsqueeze(1)
    default_q_pos = torch.arange(c, c + q_len, device=device)
    is_causal = n_t == c and bool(torch.equal(T, col_pos[:c])) and bool(
        torch.equal(query_positions, default_q_pos)
    )
    cos, sin = engine.rope_tables(row_pos)
    mark()
    labels.append("setup")
    for l in range(engine.num_layers):
        layer = engine.layers[l]
        x = layer.input_layernorm(h)
        q, k, v = engine._qkv(layer, x)
        q = apply_rope(q, cos[None], sin[None])
        k = apply_rope(k, cos[None], sin[None])
        mark()
        labels.append("qkv_rope")
        full_k = ctx_k[l].clone()
        full_v = ctx_v[l].clone()
        if n_t:
            full_k[:, T, :] = k[:, :n_t, :]
            full_v[:, T, :] = v[:, :n_t, :]
        full_k = torch.cat([full_k, k[:, n_t:, :]], dim=1)
        full_v = torch.cat([full_v, v[:, n_t:, :]], dim=1)
        mark()
        labels.append("kv_scatter")
        out, _ = engine._attend(q, full_k, full_v, allow, is_causal=is_causal)
        mark()
        labels.append("attention")
        h = h + layer.self_attn.o_proj(out)
        mark()
        labels.append("o_proj")
        h = h + layer.mlp(layer.post_attention_layernorm(h))
        mark()
        labels.append("mlp")
    h_last = engine.model.model.norm(h[-1:])
    logits = engine.model.lm_head(h_last)
    mark()
    labels.append("lm_head")
    torch.cuda.synchronize(device)
    segs = {k: 0.0 for k in SEGMENTS}
    for i, lab in enumerate(labels):
        segs[lab] += float(bounds[i].elapsed_time(bounds[i + 1]))
    return logits, segs


def _event_ms(fn, device) -> float:
    torch.cuda.synchronize(device)
    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    start.record()
    fn()
    end.record()
    torch.cuda.synchronize(device)
    return float(start.elapsed_time(end))


def engine_for(model, masked_attention):
    """The reference engine with the CLI's masked-attention setting (the one
    place run() builds it, so a CPU test can check the setting gets through)."""
    return BlendEngine(model, masked_attention=masked_attention)


def run_metadata(started, loadavg) -> dict:
    """Run-level provenance stored in the breakdown JSON: the wall-clock
    start (``timestamp``) and the load average at the start (``loadavg``)."""
    return {"timestamp": started, "loadavg": [round(float(x), 2) for x in loadavg]}


def run(args) -> dict:
    if not torch.cuda.is_available():
        raise SystemExit("stage2_breakdown.py needs CUDA")
    started = datetime.datetime.now().astimezone().isoformat(timespec="seconds")
    loadavg = os.getloadavg()
    device = torch.device("cuda")
    tok = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForCausalLM.from_pretrained(args.model, dtype=torch.bfloat16).to(device)
    model.eval()
    engine = engine_for(model, args.masked_attention)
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

    for _ in range(args.warmups):
        engine._partial_forward(ctx_k, ctx_v, ctx_ids, T, query_ids, None, start_layer=0)
        timed_partial_forward(engine, ctx_k, ctx_v, ctx_ids, T, query_ids)
    torch.cuda.synchronize(device)

    ref_logits, _, _ = engine._partial_forward(ctx_k, ctx_v, ctx_ids, T, query_ids,
                                               None, start_layer=0)
    rep_logits, _ = timed_partial_forward(engine, ctx_k, ctx_v, ctx_ids, T, query_ids)
    equal = bool(torch.equal(ref_logits, rep_logits))
    max_abs = float((ref_logits.float() - rep_logits.float()).abs().max())

    samples = {k: [] for k in SEGMENTS}
    totals, esamples = [], []
    for _ in range(args.repeats):
        esamples.append(_event_ms(
            lambda: engine._partial_forward(ctx_k, ctx_v, ctx_ids, T, query_ids,
                                             None, start_layer=0), device))
        _, segs = timed_partial_forward(engine, ctx_k, ctx_v, ctx_ids, T, query_ids)
        for k in SEGMENTS:
            samples[k].append(segs[k])
        totals.append(sum(segs.values()))

    result = {
        "model": args.model, "dataset": str(args.dataset), "index": args.index,
        "C": int(ctx_ids.numel()), "Q": int(query_ids.numel()),
        "p": args.p, "warmups": args.warmups, "repeats": args.repeats,
        "softmax_domain": engine.softmax_domain,
        "masked_attention": engine.masked_attention,
        **run_metadata(started, loadavg),
        "torch": torch.__version__, "gpu": torch.cuda.get_device_name(device),
        "n_selected": n_selected, "n_layers": engine.num_layers,
        "replica_logits_equal": equal, "replica_max_abs_diff": max_abs,
        "segments": list(SEGMENTS),
        "timing": "torch.cuda.Event at each stage boundary inside a replica of "
                  "_partial_forward; stage ms summed over the layers per call",
        "summary": segment_summary(samples),
        "replica_total": _stats(totals),
        "engine_partial": _stats(esamples),
        "samples_ms": {k: [round(x, 2) for x in samples[k]] for k in SEGMENTS},
        "replica_total_samples_ms": [round(x, 2) for x in totals],
        "engine_partial_samples_ms": [round(x, 2) for x in esamples],
    }
    if args.out:
        pathlib.Path(args.out).write_text(json.dumps(result, indent=1))
        print("wrote", args.out)
    print(json.dumps({"n_selected": n_selected, "equal": equal,
                      "summary": result["summary"],
                      "replica_total": result["replica_total"]["mean_ms"],
                      "engine_partial": result["engine_partial"]["mean_ms"]}, indent=1))
    return result


if __name__ == "__main__":
    run(parse_args())
