#!/usr/bin/env python3
"""Where Stage I's time goes: a labelled CUDA-event timeline inside a replica
of ``BlendEngine.query_pass`` on one example.

Usage (from the repo root, GPU):

    python bench/stage1_breakdown.py --model Qwen/Qwen2.5-3B-Instruct \
        --dataset ../ref/cacheblend-ref/inputs/musique_s.json --index 0 \
        --warmups 2 --repeats 10 --out bench/results/stage1_breakdown_3b_example0.json

Stage I (``query_pass``) runs the query tokens through every layer against
the cached context KV: input LayerNorm + q/k/v projections + RoPE; the
concatenation of the cached context KV with the fresh query KV; the dense
attention with probabilities (``need_probs=True``: float32 scores
``[H, Q, C+Q]``, mask, softmax, ``probs @ V``); the per-layer alpha score
from the context columns of those probabilities; the output projection +
residual; and the MLP + residual.  Then a final LayerNorm and ``lm_head``.

This tool repeats that loop in a stand-alone function
(``timed_query_pass``) with a CUDA event at each stage boundary, so one call
yields the GPU time of each stage; the per-repeat stage times are summed
over the layers and the summary reports mean / median / p90 across repeats.

After the warm-ups the run checks that the replica's logits and alpha tensor
are identical (``torch.equal``) to the engine's own ``query_pass`` outputs
on the same example, and also times the engine call itself with one event
pair as a reference (``engine_query_pass``).  The replica total is the sum
of its stage times in the same call, so it includes the event overhead.

The chunk prefill and Stage II are not timed here; see ``bench/timing.py``,
``bench/stage_profile.py`` and ``bench/stage2_breakdown.py``.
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
from prophetkv.rope import apply_rope  # noqa: E402
from prophetkv.scoring import alpha_from_attention, context_attention  # noqa: E402

SEGMENTS = ("setup", "qkv_rope", "kv_cat", "attention", "alpha", "o_proj", "mlp",
            "lm_head")


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model", default="Qwen/Qwen2.5-3B-Instruct")
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--index", type=int, default=0)
    ap.add_argument("--warmups", type=int, default=2)
    ap.add_argument("--repeats", type=int, default=10)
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
def timed_query_pass(engine: BlendEngine, ctx_k, ctx_v, query_ids):
    """Mirror of ``BlendEngine.query_pass`` (``query_positions=None``) with
    a CUDA event at each stage boundary.  Returns
    ``(alphas, logits, {segment: ms})``; the ms of a segment is the event
    time between its two boundaries, summed over the layers."""
    device = ctx_k[0].device
    bounds: list = []

    def mark():
        e = torch.cuda.Event(enable_timing=True)
        e.record()
        bounds.append(e)

    labels: list[str] = []
    mark()
    c = engine._validate_context(ctx_k, ctx_v)
    engine._validate_query(query_ids, None, device)
    q_len = query_ids.numel()
    query_positions = torch.arange(c, c + q_len, device=device)
    h = engine.embed(query_ids)
    cos, sin = engine.rope_tables(query_positions)
    qmask = torch.ones(q_len, q_len, dtype=torch.bool, device=device).tril_()
    ctx_mask = torch.ones(q_len, c, dtype=torch.bool, device=device)
    allow = torch.cat([ctx_mask, qmask], dim=1)  # [Q, C+Q]
    mark()
    labels.append("setup")
    alphas, k_q, v_q = [], [], []
    for l, layer in enumerate(engine.layers):
        x = layer.input_layernorm(h)
        q, k, v = engine._qkv(layer, x)
        q = apply_rope(q, cos[None], sin[None])
        k = apply_rope(k, cos[None], sin[None])
        mark()
        labels.append("qkv_rope")
        k_q.append(k)
        v_q.append(v)
        k_full = torch.cat([ctx_k[l], k], dim=1)  # [Hkv, C+Q, d]
        v_full = torch.cat([ctx_v[l], v], dim=1)
        mark()
        labels.append("kv_cat")
        out, probs = engine._attend(q, k_full, v_full, allow, need_probs=True)
        mark()
        labels.append("attention")
        # [H, Q, C] context columns of the full causal softmax
        if engine.softmax_domain == "context":
            w_ctx = context_attention(probs, c)
        else:
            w_ctx = probs[:, :, :c]
        alphas.append(alpha_from_attention(w_ctx))  # [C]
        mark()
        labels.append("alpha")
        h = h + layer.self_attn.o_proj(out)
        mark()
        labels.append("o_proj")
        h = h + layer.mlp(layer.post_attention_layernorm(h))
        mark()
        labels.append("mlp")
    h = engine.model.model.norm(h)
    logits = engine.model.lm_head(h)
    mark()
    labels.append("lm_head")
    torch.cuda.synchronize(device)
    segs = {k: 0.0 for k in SEGMENTS}
    for i, lab in enumerate(labels):
        segs[lab] += float(bounds[i].elapsed_time(bounds[i + 1]))
    return torch.stack(alphas, dim=0), logits, segs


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
        raise SystemExit("stage1_breakdown.py needs CUDA")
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

    for _ in range(args.warmups):
        engine.query_pass(ctx_k, ctx_v, query_ids)
        timed_query_pass(engine, ctx_k, ctx_v, query_ids)
    torch.cuda.synchronize(device)

    ref = engine.query_pass(ctx_k, ctx_v, query_ids)
    rep_alpha, rep_logits, _ = timed_query_pass(engine, ctx_k, ctx_v, query_ids)
    alpha_equal = bool(torch.equal(ref["alpha"], rep_alpha))
    logits_equal = bool(torch.equal(ref["logits"], rep_logits))
    max_abs = float((ref["logits"].float() - rep_logits.float()).abs().max())

    samples = {k: [] for k in SEGMENTS}
    totals, esamples = [], []
    for _ in range(args.repeats):
        esamples.append(_event_ms(lambda: engine.query_pass(ctx_k, ctx_v, query_ids), device))
        _, _, segs = timed_query_pass(engine, ctx_k, ctx_v, query_ids)
        for k in SEGMENTS:
            samples[k].append(segs[k])
        totals.append(sum(segs.values()))

    result = {
        "model": args.model, "dataset": str(args.dataset), "index": args.index,
        "C": int(ctx_ids.numel()), "Q": int(query_ids.numel()),
        "warmups": args.warmups, "repeats": args.repeats,
        "softmax_domain": engine.softmax_domain,
        "masked_attention": engine.masked_attention,
        "torch": torch.__version__, "gpu": torch.cuda.get_device_name(device),
        "n_layers": engine.num_layers,
        "replica_logits_equal": logits_equal, "replica_alpha_equal": alpha_equal,
        "replica_max_abs_diff": max_abs,
        "segments": list(SEGMENTS),
        "timing": "torch.cuda.Event at each stage boundary inside a replica of "
                  "query_pass; stage ms summed over the layers per call",
        "summary": segment_summary(samples),
        "replica_total": _stats(totals),
        "engine_query_pass": _stats(esamples),
        "samples_ms": {k: [round(x, 2) for x in samples[k]] for k in SEGMENTS},
        "replica_total_samples_ms": [round(x, 2) for x in totals],
        "engine_query_pass_samples_ms": [round(x, 2) for x in esamples],
    }
    if args.out:
        pathlib.Path(args.out).write_text(json.dumps(result, indent=1))
        print("wrote", args.out)
    print(json.dumps({"logits_equal": logits_equal, "alpha_equal": alpha_equal,
                      "summary": result["summary"],
                      "replica_total": result["replica_total"]["mean_ms"],
                      "engine_query_pass": result["engine_query_pass"]["mean_ms"]}, indent=1))
    return result


if __name__ == "__main__":
    run(parse_args())
