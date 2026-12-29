#!/usr/bin/env python3
"""Probe: cheaper Stage I attention variants vs the engine's dense float32 path.

Usage (from the repo root, GPU):

    python bench/stage1_alt_attention.py --model Qwen/Qwen2.5-3B-Instruct \
        --dataset ../ref/cacheblend-ref/inputs/musique_s.json --index 0 \
        --warmups 2 --repeats 10 \
        --out bench/results/stage1_alt_attention_3b_example0_cudnn.json

The engine's ``query_pass`` attends with ``need_probs=True`` (dense path in
``BlendEngine._attend``): float32 scores ``[H, Q, C+Q]``, mask, softmax,
``probs @ V`` in the model dtype, then the context columns of the same
probabilities are renormalised for alpha.  The Stage I breakdown
(``bench/stage1_breakdown.py``) measured that dense attention at 52-55 % of
``query_pass`` and the alpha step at another 5-9 %.

This probe times three alternatives for the attention + alpha of
``query_pass`` on one example (warm-ups first, one CUDA event pair per call
per repeat; everything else in the loop is unchanged):

* ``sdpa_split`` -- attention output from the masked SDPA path
  (``_attend(..., need_probs=False)``; cuDNN with ``masked_attention="auto"``)
  and alpha from a context-only float32 score matmul of q against the cached
  context K (``[H, Q, C]``) followed by a row softmax: with
  ``softmax_domain="context"`` that equals ``alpha_from_attention(
  context_attention(probs, C))`` because the context columns are unmasked and
  the softmax over them alone is the full softmax restricted and renormalised.
  A second call without the alpha step (``no_alpha``) gives the alpha cost
  (alpha is not used in the forward, so its logits are ``torch.equal``).
* ``dense_bf16`` -- the dense prob path with the score matmul, mask, softmax
  and ``probs @ V`` all in the model dtype (bf16 on the GPU run, against
  float32 scores, mask and softmax in the dense path).
* ``dense_bf16_mm`` -- bf16 score matmul, then float32 mask + softmax and
  ``probs @ V`` as in the dense path (keeps the float32 softmax and alpha).

Each variant is compared with ``engine.query_pass`` on the same example:
alpha and logit max/mean absolute differences, argmax agreement per logit
row, and the overlap of the top-p selection T
(``select_top_p(fuse_layer_scores(alpha), p)``) for p in 0.1, 0.2, 0.3, 0.5.
The variants are probes only: the engine default is unchanged.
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
from prophetkv.scoring import (  # noqa: E402
    alpha_from_attention,
    context_attention,
    fuse_layer_scores,
    select_top_p,
)

P_VALUES = (0.1, 0.2, 0.3, 0.5)
VARIANTS = ("sdpa_split", "dense_bf16", "dense_bf16_mm")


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


def compare_outputs(dense: dict, split: dict, p_values=P_VALUES) -> dict:
    """Numerics of a variant against the dense path (tensors on any device)."""
    da = dense["alpha"].float()
    sa = split["alpha"].float()
    dl = dense["logits"].float()
    sl = split["logits"].float()
    adiff = (da - sa).abs()
    ldiff = (dl - sl).abs()
    d_arg = dl.argmax(dim=-1)
    s_arg = sl.argmax(dim=-1)
    fd = fuse_layer_scores(da)
    fs = fuse_layer_scores(sa)
    top_p = {}
    for p in p_values:
        td = set(select_top_p(fd, p).tolist())
        ts = set(select_top_p(fs, p).tolist())
        inter = len(td & ts)
        union = len(td | ts)
        top_p[str(p)] = {
            "selected": len(td),
            "overlap": inter,
            "swapped": len(td) - inter,
            "jaccard": round(inter / union, 4) if union else 1.0,
        }
    return {
        "alpha_max_abs_diff": round(float(adiff.max()), 8),
        "alpha_mean_abs_diff": round(float(adiff.mean()), 8),
        "logits_max_abs_diff": round(float(ldiff.max()), 8),
        "logits_mean_abs_diff": round(float(ldiff.mean()), 8),
        "logits_rows": int(dl.shape[0]),
        "logits_argmax_agree_rows": int((d_arg == s_arg).sum()),
        "last_row_argmax_equal": bool(d_arg[-1] == s_arg[-1]),
        "top_p": top_p,
    }


@torch.no_grad()
def query_pass_variant(
    engine: BlendEngine,
    ctx_k,
    ctx_v,
    query_ids,
    mode: str,
    with_alpha: bool = True,
    query_positions=None,
) -> dict:
    """Mirror of ``BlendEngine.query_pass`` with one attention variant.

    ``mode`` is one of ``VARIANTS`` (see the module docstring).  Everything
    outside the attention + alpha step is identical to ``query_pass``,
    including the optional ``query_positions``.  The mask here is "every
    context key + the query lower triangle", which equals the engine's
    absolute-position mask for strictly increasing positions >= C (the
    default and every stored probe); ``sdpa_split`` alpha also assumes the
    context keys are never masked, so do not use these mirrors with
    overlapping or decreasing positions.  With ``with_alpha=False`` the
    alpha computation is skipped (``alpha`` is None); alpha is not used in
    the forward, so the logits are the same.
    """
    if mode not in VARIANTS:
        raise ValueError(f"unknown mode {mode!r}")
    if with_alpha and mode == "sdpa_split" and engine.softmax_domain != "context":
        raise ValueError(
            "the sdpa_split alpha path implements softmax_domain='context' only"
        )
    c = engine._validate_context(ctx_k, ctx_v)
    device = ctx_k[0].device
    engine._validate_query(query_ids, query_positions, device)
    q_len = query_ids.numel()
    if query_positions is None:
        query_positions = torch.arange(c, c + q_len, device=device)
    h = engine.embed(query_ids)
    cos, sin = engine.rope_tables(query_positions)
    qmask = torch.ones(q_len, q_len, dtype=torch.bool, device=device).tril_()
    ctx_mask = torch.ones(q_len, c, dtype=torch.bool, device=device)
    allow = torch.cat([ctx_mask, qmask], dim=1)  # [Q, C+Q]
    alphas, k_q, v_q = [], [], []
    for l, layer in enumerate(engine.layers):
        x = layer.input_layernorm(h)
        q, k, v = engine._qkv(layer, x)
        q = apply_rope(q, cos[None], sin[None])
        k = apply_rope(k, cos[None], sin[None])
        k_q.append(k)
        v_q.append(v)
        k_full = torch.cat([ctx_k[l], k], dim=1)  # [Hkv, C+Q, d]
        v_full = torch.cat([ctx_v[l], v], dim=1)
        acc = torch.float64 if q.dtype == torch.float64 else torch.float32
        if mode == "sdpa_split":
            out, _ = engine._attend(q, k_full, v_full, allow, need_probs=False)
            if with_alpha:
                kr_ctx = engine._repeat_kv(ctx_k[l])  # [H, C, d]
                score = torch.matmul(
                    q.to(acc), kr_ctx.to(acc).transpose(-1, -2)
                ) * engine.scaling
                alphas.append(alpha_from_attention(torch.softmax(score, dim=-1)))
        elif mode == "dense_bf16":
            kr = engine._repeat_kv(k_full)
            vr = engine._repeat_kv(v_full)
            score = torch.matmul(q, kr.transpose(-1, -2)) * engine.scaling
            score.masked_fill_(~allow.unsqueeze(0), float("-inf"))
            probs = torch.softmax(score, dim=-1)
            out = torch.matmul(probs, vr)
            out = out.transpose(0, 1).contiguous().view(q_len, engine.num_heads * engine.head_dim)
            if with_alpha:
                pf = probs.to(acc)
                w_ctx = (context_attention(pf, c) if engine.softmax_domain == "context"
                         else pf[:, :, :c])
                alphas.append(alpha_from_attention(w_ctx))
        else:  # dense_bf16_mm
            kr = engine._repeat_kv(k_full)
            vr = engine._repeat_kv(v_full)
            score = torch.matmul(q, kr.transpose(-1, -2)).to(acc) * engine.scaling
            score.masked_fill_(~allow.unsqueeze(0), float("-inf"))
            probs = torch.softmax(score, dim=-1)
            out = torch.matmul(probs.to(q.dtype), vr)
            out = out.transpose(0, 1).contiguous().view(q_len, engine.num_heads * engine.head_dim)
            if with_alpha:
                w_ctx = (context_attention(probs, c) if engine.softmax_domain == "context"
                         else probs[:, :, :c])
                alphas.append(alpha_from_attention(w_ctx))
        h = h + layer.self_attn.o_proj(out)
        h = h + layer.mlp(layer.post_attention_layernorm(h))
    h = engine.model.model.norm(h)
    logits = engine.model.lm_head(h)
    return {
        "alpha": torch.stack(alphas, dim=0) if with_alpha else None,
        "logits": logits,
        "k_q": k_q,
        "v_q": v_q,
    }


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
        raise SystemExit("stage1_alt_attention.py needs CUDA")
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

    def dense():
        return engine.query_pass(ctx_k, ctx_v, query_ids)

    def variant(mode, with_alpha=True):
        return query_pass_variant(engine, ctx_k, ctx_v, query_ids, mode, with_alpha=with_alpha)

    for _ in range(args.warmups):
        dense()
        for m in VARIANTS:
            variant(m)
        variant("sdpa_split", with_alpha=False)
    torch.cuda.synchronize(device)

    d_ref = dense()
    v_ref = {m: variant(m) for m in VARIANTS}
    na_ref = variant("sdpa_split", with_alpha=False)
    checks = {
        "sdpa_split_no_alpha_logits_equal": bool(
            torch.equal(v_ref["sdpa_split"]["logits"], na_ref["logits"])),
        # layer 0 sees the same hidden state in every path; deeper layers see
        # the slightly different attention outputs
        "layer0_k_q_equal": {m: bool(torch.equal(d_ref["k_q"][0], v_ref[m]["k_q"][0]))
                             for m in VARIANTS},
        "layer0_v_q_equal": {m: bool(torch.equal(d_ref["v_q"][0], v_ref[m]["v_q"][0]))
                             for m in VARIANTS},
    }

    dsamples = []
    vsamples = {m: [] for m in VARIANTS}
    nasamples = []
    for _ in range(args.repeats):
        dsamples.append(_event_ms(dense, device))
        for m in VARIANTS:
            vsamples[m].append(_event_ms(lambda m=m: variant(m), device))
        nasamples.append(_event_ms(lambda: variant("sdpa_split", with_alpha=False), device))

    dmean = statistics.fmean(dsamples)
    results = {}
    for m in VARIANTS:
        r = {
            "query_pass": _stats(vsamples[m]),
            "samples_ms": [round(x, 2) for x in vsamples[m]],
            "numerics": compare_outputs(d_ref, v_ref[m]),
            "speedup_vs_dense_mean": round(dmean / statistics.fmean(vsamples[m]), 3),
        }
        if m == "sdpa_split":
            r["no_alpha_query_pass"] = _stats(nasamples)
            r["no_alpha_samples_ms"] = [round(x, 2) for x in nasamples]
            r["alpha_cost_ms_mean"] = round(
                statistics.fmean(vsamples[m]) - statistics.fmean(nasamples), 2)
        results[m] = r

    result = {
        "model": args.model, "dataset": str(args.dataset), "index": args.index,
        "C": int(ctx_ids.numel()), "Q": int(query_ids.numel()),
        "warmups": args.warmups, "repeats": args.repeats,
        "softmax_domain": engine.softmax_domain,
        "masked_attention": engine.masked_attention,
        "torch": torch.__version__, "gpu": torch.cuda.get_device_name(device),
        "n_layers": engine.num_layers,
        "timing": "torch.cuda.Event pair around each full query_pass call "
                  "(dense: engine.query_pass; variants: query_pass_variant); one "
                  "call per repeat; speedup_vs_dense_mean = dense mean / variant "
                  "mean (above 1 = faster than the dense path)",
        "variants": list(VARIANTS),
        "checks": checks,
        "dense_query_pass": _stats(dsamples),
        "dense_samples_ms": [round(x, 2) for x in dsamples],
        "results": results,
    }
    if args.out:
        pathlib.Path(args.out).write_text(json.dumps(result, indent=1))
        print("wrote", args.out)
    print(json.dumps({
        "checks": checks,
        "dense_query_pass": result["dense_query_pass"]["mean_ms"],
        "variants": {m: {"mean_ms": results[m]["query_pass"]["mean_ms"],
                         "speedup_vs_dense_mean": results[m]["speedup_vs_dense_mean"],
                         "alpha_max_abs_diff": results[m]["numerics"]["alpha_max_abs_diff"],
                         "logits_max_abs_diff": results[m]["numerics"]["logits_max_abs_diff"],
                         "logits_argmax_agree_rows": results[m]["numerics"]["logits_argmax_agree_rows"],
                         "top_p_0.2": results[m]["numerics"]["top_p"]["0.2"]}
                     for m in VARIANTS},
        "sdpa_split_alpha_cost_ms_mean": results["sdpa_split"]["alpha_cost_ms_mean"],
    }, indent=1))
    return result


if __name__ == "__main__":
    run(parse_args())
