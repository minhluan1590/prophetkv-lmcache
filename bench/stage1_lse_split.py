#!/usr/bin/env python3
"""Probe: Stage I attention as unmasked flash attention over the context keys
plus a tiny dense causal query block, combined with log-sum-exp.

Usage (from the repo root, GPU):

    python bench/stage1_lse_split.py --model Qwen/Qwen2.5-3B-Instruct \
        --dataset ../ref/cacheblend-ref/inputs/musique_s.json --index 0 \
        --warmups 2 --repeats 10 \
        --out bench/results/stage1_lse_split_3b_example0_cudnn.json

``bench/stage1_alt_attention.py`` measured the masked-SDPA output path
(``sdpa_split``) slower than the dense ``query_pass`` at Q = 45 rows: the
boolean ``[Q, C+Q]`` mask makes SDPA slow for so few rows.  Without a mask
the same attention call is cheap.  This probe keeps the context attention
unmasked and adds the query block afterwards:

For query row i the Stage I mask allows every context key (C) and the query
keys 0..i (the lower-triangular ``qmask``), which is BlendEngine's
absolute-position mask (position <= row position) when ``query_positions``
is strictly increasing and >= C (the default C..C+Q-1, and every stored
probe); this split attention assumes the context is never masked.  With the
context part done by
unmasked attention, ``(o_ctx, lse_ctx)`` = flash attention of q against the
cached context K/V (``_scaled_dot_product_flash_attention``, which returns the
logsumexp of ``scale * q k^T``), the query block is a tiny dense ``[H, Q, Q]``
computation in float32:

    s_q  = q k_q^T * scale, masked to j <= i   (float32)
    m_q  = row max(s_q);  e_q = exp(s_q - m_q);  l_q = sum_j e_q;  o_q = e_q v_q
    m    = max(lse_ctx, m_q)
    out  = (o_ctx * exp(lse_ctx - m) + o_q * exp(m_q - m)) /
           (exp(lse_ctx - m) + exp(m_q - m) * l_q)

alpha is the context-only softmax (``softmax_domain="context"``): the probe
computes it from a bf16 score matmul ``q @ ctx_k^T`` cast to float32, scaled
and softmaxed over the context columns (the score precision of
``dense_bf16_mm`` in the other probe).  ``with_alpha=False`` skips that step
(logits must be ``torch.equal``; alpha is not used in the forward).

The run times, with one CUDA event pair per call: the engine's dense
``query_pass``, ``lse_split`` (and its ``no_alpha`` control), and the
``dense_bf16`` variant of ``bench/stage1_alt_attention.py`` as a same-run
reference.  Each is compared with the dense outputs (alpha and logit diffs,
argmax agreement, top-p selection overlap).  The variant is a probe only:
the engine default is unchanged.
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
from bench.stage1_alt_attention import compare_outputs, query_pass_variant  # noqa: E402
from prophetkv.hf_engine import BlendEngine  # noqa: E402
from prophetkv.rope import apply_rope  # noqa: E402
from prophetkv.scoring import alpha_from_attention  # noqa: E402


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


def _ctx_attention_lse(engine: BlendEngine, q, k_ctx, v_ctx, scale, acc):
    """Unmasked attention of ``q`` ``[H, Q, d]`` over the context keys only.

    Returns ``(out [H, Q, d], lse [H, Q])`` in ``acc`` dtype.  On CUDA with a
    bf16/fp16 query the flash-attention op does the work and returns its
    logsumexp; elsewhere (CPU tests, float32/float64 models) a reference
    computation in ``acc`` dtype is used.
    """
    kk = engine._repeat_kv(k_ctx)
    vv = engine._repeat_kv(v_ctx)
    if q.is_cuda and q.dtype in (torch.bfloat16, torch.float16):
        res = torch.ops.aten._scaled_dot_product_flash_attention(
            q.unsqueeze(0), kk.unsqueeze(0), vv.unsqueeze(0),
            0.0, False, False, scale=scale,
        )
        return res[0][0].to(acc), res[1][0].to(acc)
    s = torch.matmul(q.to(acc), kk.to(acc).transpose(-1, -2)) * scale
    return torch.matmul(torch.softmax(s, dim=-1), vv.to(acc)), torch.logsumexp(s, dim=-1)


@torch.no_grad()
def query_pass_lse_split(
    engine: BlendEngine,
    ctx_k,
    ctx_v,
    query_ids,
    with_alpha: bool = True,
    query_positions=None,
) -> dict:
    """Mirror of ``BlendEngine.query_pass`` with the LSE split attention.

    Attention output: unmasked flash attention over the cached context KV
    plus the dense float32 causal query block combined with log-sum-exp.
    Alpha: context-only softmax from a bf16 score matmul cast to float32
    (``softmax_domain="context"`` only).  With ``with_alpha=False`` the
    alpha step is skipped (``alpha`` is None); the logits are the same.
    """
    if with_alpha and engine.softmax_domain != "context":
        raise ValueError("the lse_split alpha path implements softmax_domain='context' only")
    c = engine._validate_context(ctx_k, ctx_v)
    device = ctx_k[0].device
    engine._validate_query(query_ids, query_positions, device)
    q_len = query_ids.numel()
    if query_positions is None:
        query_positions = torch.arange(c, c + q_len, device=device)
    h = engine.embed(query_ids)
    cos, sin = engine.rope_tables(query_positions)
    qmask = torch.ones(q_len, q_len, dtype=torch.bool, device=device).tril_()
    alphas, k_q, v_q = [], [], []
    for l, layer in enumerate(engine.layers):
        x = layer.input_layernorm(h)
        q, k, v = engine._qkv(layer, x)
        q = apply_rope(q, cos[None], sin[None])
        k = apply_rope(k, cos[None], sin[None])
        k_q.append(k)
        v_q.append(v)
        acc = torch.float64 if q.dtype == torch.float64 else torch.float32
        out_f, lse = _ctx_attention_lse(engine, q, ctx_k[l], ctx_v[l], engine.scaling, acc)
        kq = engine._repeat_kv(k)
        vq = engine._repeat_kv(v)
        sq = torch.matmul(q.to(acc), kq.to(acc).transpose(-1, -2)) * engine.scaling
        sq.masked_fill_(~qmask.unsqueeze(0), float("-inf"))
        mq = sq.amax(dim=-1, keepdim=True)  # [H, Q, 1]
        eq = torch.exp(sq - mq)  # masked keys -> 0
        lq = eq.sum(dim=-1)  # [H, Q]
        oq = torch.matmul(eq, vq.to(acc))  # [H, Q, d]
        m = torch.maximum(lse, mq.squeeze(-1))  # [H, Q]
        w_ctx = torch.exp(lse - m)
        w_q = torch.exp(mq.squeeze(-1) - m)
        outf = (out_f * w_ctx.unsqueeze(-1) + oq * w_q.unsqueeze(-1)) / (
            w_ctx + w_q * lq).unsqueeze(-1)
        out = outf.to(q.dtype).transpose(0, 1).contiguous().view(
            q_len, engine.num_heads * engine.head_dim)
        if with_alpha:
            kc = engine._repeat_kv(ctx_k[l])
            score = torch.matmul(q, kc.transpose(-1, -2)).to(acc) * engine.scaling
            alphas.append(alpha_from_attention(torch.softmax(score, dim=-1)))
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
        raise SystemExit("stage1_lse_split.py needs CUDA")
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

    def lse(with_alpha=True):
        return query_pass_lse_split(engine, ctx_k, ctx_v, query_ids, with_alpha=with_alpha)

    def dense_bf16():
        return query_pass_variant(engine, ctx_k, ctx_v, query_ids, "dense_bf16")

    for _ in range(args.warmups):
        dense()
        lse()
        lse(with_alpha=False)
        dense_bf16()
    torch.cuda.synchronize(device)

    d_ref = dense()
    l_ref = lse()
    na_ref = lse(with_alpha=False)
    b_ref = dense_bf16()
    checks = {
        "lse_split_no_alpha_logits_equal": bool(torch.equal(l_ref["logits"], na_ref["logits"])),
        # layer 0 sees the same hidden state in every path; deeper layers see
        # the slightly different attention outputs
        "layer0_k_q_equal": bool(torch.equal(d_ref["k_q"][0], l_ref["k_q"][0])),
        "layer0_v_q_equal": bool(torch.equal(d_ref["v_q"][0], l_ref["v_q"][0])),
    }

    dsamples, lsamples, nasamples, bsamples = [], [], [], []
    for _ in range(args.repeats):
        dsamples.append(_event_ms(dense, device))
        lsamples.append(_event_ms(lambda: lse(True), device))
        nasamples.append(_event_ms(lambda: lse(False), device))
        bsamples.append(_event_ms(dense_bf16, device))

    dmean = statistics.fmean(dsamples)
    lmean = statistics.fmean(lsamples)
    namean = statistics.fmean(nasamples)
    bmean = statistics.fmean(bsamples)
    result = {
        "model": args.model, "dataset": str(args.dataset), "index": args.index,
        "C": int(ctx_ids.numel()), "Q": int(query_ids.numel()),
        "warmups": args.warmups, "repeats": args.repeats,
        "softmax_domain": engine.softmax_domain,
        "masked_attention": engine.masked_attention,
        "torch": torch.__version__, "gpu": torch.cuda.get_device_name(device),
        "n_layers": engine.num_layers,
        "timing": "torch.cuda.Event pair around each full query_pass call "
                  "(dense: engine.query_pass; lse_split: flash context attention + "
                  "float32 query block + LSE combine, bf16-score alpha; no_alpha: "
                  "lse_split without alpha; dense_bf16: stage1_alt_attention variant); "
                  "one call per repeat; speedup_vs_dense_mean = dense mean / variant "
                  "mean (above 1 = faster than the dense path)",
        "checks": checks,
        "dense_query_pass": _stats(dsamples),
        "dense_samples_ms": [round(x, 2) for x in dsamples],
        "results": {
            "lse_split": {
                "query_pass": _stats(lsamples),
                "samples_ms": [round(x, 2) for x in lsamples],
                "numerics": compare_outputs(d_ref, l_ref),
                "speedup_vs_dense_mean": round(dmean / lmean, 3),
                "no_alpha_query_pass": _stats(nasamples),
                "no_alpha_samples_ms": [round(x, 2) for x in nasamples],
                "alpha_cost_ms_mean": round(lmean - namean, 2),
            },
            "dense_bf16": {
                "query_pass": _stats(bsamples),
                "samples_ms": [round(x, 2) for x in bsamples],
                "numerics": compare_outputs(d_ref, b_ref),
                "speedup_vs_dense_mean": round(dmean / bmean, 3),
            },
        },
    }
    if args.out:
        pathlib.Path(args.out).write_text(json.dumps(result, indent=1))
        print("wrote", args.out)
    print(json.dumps({
        "checks": checks,
        "dense_query_pass": result["dense_query_pass"]["mean_ms"],
        "lse_split": {"mean_ms": result["results"]["lse_split"]["query_pass"]["mean_ms"],
                      "speedup": result["results"]["lse_split"]["speedup_vs_dense_mean"],
                      "no_alpha_ms": result["results"]["lse_split"]["no_alpha_query_pass"]["mean_ms"],
                      "alpha_cost_ms": result["results"]["lse_split"]["alpha_cost_ms_mean"],
                      "numerics": result["results"]["lse_split"]["numerics"]},
        "dense_bf16": {"mean_ms": result["results"]["dense_bf16"]["query_pass"]["mean_ms"],
                       "speedup": result["results"]["dense_bf16"]["speedup_vs_dense_mean"]},
    }, indent=1))
    return result


if __name__ == "__main__":
    run(parse_args())
