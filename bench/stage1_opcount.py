#!/usr/bin/env python3
"""Aten-dispatch op count of one Stage I layer (CPU only).

Usage (from the repo root, CPU):

    python bench/stage1_opcount.py --out bench/results/stage1_opcount_0.5b_head.json

Stage I (``BlendEngine.query_pass``) issues many small aten ops per
layer, and its time is partly op-count / launch bound on this machine
(the LSE-split probe, ``bench/stage1_lse_split.py``, adds small ops per
layer and was slower than the dense path at 0.5B; FINDINGS, "Unmasked-flash
+ query-block LSE split ...").  This script counts what one Stage I layer
actually issues: a ``TorchDispatchMode`` records every aten op (kernel
and view alike) of ``engine.query_pass`` on a tiny Qwen2 model with the
0.5B attention geometry (hidden 896, 14 heads, 2 KV heads, head_dim 64) in
bfloat16 -- the dtype the GPU models run in -- with C = 16, Q = 5.  As a
check that the widths do not change the op graph, a tiny model with the
3B head geometry (hidden 2048, 16 heads, 2 KV heads, head_dim 128) is
counted too and must give the same per-layer totals (kernel and view
split) for both formulations.

Two formulations are counted for each ``stage1_attention`` path:

* ``legacy`` -- a local mirror of the engine before the op-count cut:
  ``torch.matmul`` for the score and ``probs @ V`` products,
  ``~allow.unsqueeze(0)`` built inside every layer, ``cos[None]`` /
  ``sin[None]`` on every RoPE call.
* ``current`` -- the engine's ``query_pass`` as it is now: ``torch.bmm``
  on the 3D operands (``torch.matmul`` reaches the same bmm call after an
  expand/view pair per operand and an ``_unsafe_view``), the disallowed
  mask and the ``[1, Q, d]`` RoPE broadcasts built once per call.

Ops are classified as *view* (metadata only, no kernel launch) or
*kernel* (``VIEW_OPS`` below; every other op is counted as a kernel).
Per-layer counts come from differencing a 1-layer and a 3-layer model,
``(count(3 layers) - count(1 layer)) / 2``; the rest is the fixed work of
a call (embedding, RoPE tables, final norm, ``lm_head``; plus the mask
and the RoPE broadcasts in the current formulation).  The script asserts
that the legacy mirror and the engine are bit-identical (``torch.equal``
on alpha, logits, ``k_q`` and ``v_q``) for both paths, and that every
per-op difference is even.

``--out`` writes the JSON (torch and transformers versions, geometry,
view-op list, per path the per-layer histogram and totals for legacy and
current, the saved counts, the 3B-head check and the bit-exact flags);
without it the summary is printed.
"""

from __future__ import annotations

import argparse
import collections
import json
import pathlib
import sys

import torch
import transformers
from torch.utils._python_dispatch import TorchDispatchMode
from transformers import Qwen2Config, Qwen2ForCausalLM

ROOT = pathlib.Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from prophetkv.hf_engine import BlendEngine  # noqa: E402
from prophetkv.rope import apply_rope  # noqa: E402
from prophetkv.scoring import alpha_from_attention, context_attention  # noqa: E402

# aten ops that only return a view of an existing tensor (no kernel launch).
VIEW_OPS = frozenset({
    "aten.view.default",
    "aten._unsafe_view.default",
    "aten.transpose.int",
    "aten.t.default",
    "aten.unsqueeze.default",
    "aten.expand.default",
    "aten.slice.Tensor",
    "aten.select.int",
    "aten.permute.default",
    "aten.squeeze.dim",
    "aten.alias.default",
})

# tiny Qwen2 model with the 0.5B attention geometry (vocab and MLP width are
# shrunk for speed; the 3B head geometry is the build() check).
GEOMETRY = {
    "name": "0.5b_head",
    "vocab_size": 256,
    "hidden_size": 896,
    "intermediate_size": 128,
    "num_attention_heads": 14,
    "num_key_value_heads": 2,
    "head_dim": 64,
}
GEOMETRY_3B = {
    "name": "3b_head",
    "vocab_size": 256,
    "hidden_size": 2048,
    "intermediate_size": 128,
    "num_attention_heads": 16,
    "num_key_value_heads": 2,
    "head_dim": 128,
}
LAYERS = (1, 3)
CHUNK_LENS = (8, 8)
QUERY_IDS = (20, 21, 22, 23, 24)
DTYPE = torch.bfloat16
PATHS = ("dense", "bf16")


class _Recorder(TorchDispatchMode):
    """Record the name of every aten op dispatched inside the block."""

    def __init__(self):
        super().__init__()
        self.names: list[str] = []

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        kwargs = kwargs or {}
        self.names.append(str(func))
        return func(*args, **kwargs)


def make_tiny(layers: int, geometry: dict | None = None,
              dtype: torch.dtype = DTYPE) -> Qwen2ForCausalLM:
    g = GEOMETRY if geometry is None else geometry
    torch.manual_seed(0)
    cfg = Qwen2Config(
        vocab_size=g["vocab_size"],
        hidden_size=g["hidden_size"],
        intermediate_size=g["intermediate_size"],
        num_hidden_layers=layers,
        num_attention_heads=g["num_attention_heads"],
        num_key_value_heads=g["num_key_value_heads"],
        max_position_embeddings=512,
        rope_theta=10000.0,
    )
    model = Qwen2ForCausalLM(cfg).to(dtype)
    model.eval()
    return model


def _stage1_attention_legacy(engine: BlendEngine, q, k_full, v_full, allow, c):
    """Mirror of ``BlendEngine._stage1_attention`` before the op-count cut."""
    kr = engine._repeat_kv(k_full)
    vr = engine._repeat_kv(v_full)
    if engine.stage1_attention == "dense":
        acc = torch.float64 if q.dtype == torch.float64 else torch.float32
        score = torch.matmul(q.to(acc), kr.to(acc).transpose(-1, -2)) * engine.scaling
        score.masked_fill_(~allow.unsqueeze(0), float("-inf"))
        probs = torch.softmax(score, dim=-1)
        out = torch.matmul(probs.to(q.dtype), vr)
        out = out.transpose(0, 1).contiguous().view(
            q.shape[1], engine.num_heads * engine.head_dim)
        if engine.softmax_domain == "context":
            w_ctx = context_attention(probs, c)
        else:
            w_ctx = probs[:, :, :c]
        return out, alpha_from_attention(w_ctx)
    score = torch.matmul(q, kr.transpose(-1, -2)) * engine.scaling
    score.masked_fill_(~allow.unsqueeze(0), float("-inf"))
    probs = torch.softmax(score, dim=-1)
    out = torch.matmul(probs, vr)
    out = out.transpose(0, 1).contiguous().view(
        q.shape[1], engine.num_heads * engine.head_dim)
    acc = torch.float64 if q.dtype == torch.float64 else torch.float32
    pf = probs.to(acc)
    if engine.softmax_domain == "context":
        w_ctx = context_attention(pf, c)
    else:
        w_ctx = pf[:, :, :c]
    return out, alpha_from_attention(w_ctx)


@torch.no_grad()
def query_pass_legacy(engine: BlendEngine, ctx_k, ctx_v, query_ids,
                      query_positions=None) -> dict:
    """Mirror of ``BlendEngine.query_pass`` before the op-count cut.

    ``query_positions`` as in ``query_pass`` (``None`` = C..C+Q-1).
    """
    c = engine._validate_context(ctx_k, ctx_v)
    device = ctx_k[0].device
    engine._validate_query(query_ids, query_positions, device)
    q_len = query_ids.numel()
    if query_positions is None:
        query_positions = torch.arange(c, c + q_len, device=device)
    h = engine.embed(query_ids)
    cos, sin = engine.rope_tables(query_positions)
    col_pos = torch.cat([torch.arange(c, device=device), query_positions])
    allow = col_pos.unsqueeze(0) <= query_positions.unsqueeze(1)  # [Q, C+Q]
    alphas, k_q, v_q = [], [], []
    for l, layer in enumerate(engine.layers):
        x = layer.input_layernorm(h)
        q, k, v = engine._qkv(layer, x)
        q = apply_rope(q, cos[None], sin[None])
        k = apply_rope(k, cos[None], sin[None])
        k_q.append(k)
        v_q.append(v)
        k_full = torch.cat([ctx_k[l], k], dim=1)
        v_full = torch.cat([ctx_v[l], v], dim=1)
        out, alpha = _stage1_attention_legacy(engine, q, k_full, v_full, allow, c)
        alphas.append(alpha)
        h = h + layer.self_attn.o_proj(out)
        h = h + layer.mlp(layer.post_attention_layernorm(h))
    h = engine.model.model.norm(h)
    logits = engine.model.lm_head(h)
    return {
        "alpha": torch.stack(alphas, dim=0),
        "logits": logits,
        "k_q": k_q,
        "v_q": v_q,
    }


def _run(engine: BlendEngine, legacy: bool, query_positions=None):
    """Run one ``query_pass`` under the recorder; return (Counter, result)."""
    chunks = [torch.arange(1, 1 + n) for n in CHUNK_LENS]
    states = [engine.chunk_kv(c) for c in chunks]
    ctx_k, ctx_v = engine.assemble_context(states)
    query_ids = torch.tensor(QUERY_IDS)
    with torch.no_grad():
        rec = _Recorder()
        with rec:
            if legacy:
                result = query_pass_legacy(engine, ctx_k, ctx_v, query_ids,
                                           query_positions=query_positions)
            else:
                result = engine.query_pass(ctx_k, ctx_v, query_ids,
                                           query_positions=query_positions)
    return collections.Counter(rec.names), result


def _per_layer(lo: collections.Counter, hi: collections.Counter,
               layers_lo: int, layers_hi: int) -> tuple[dict, dict]:
    """Split a 1-layer and a 3-layer histogram into per-layer and fixed ops."""
    step = layers_hi - layers_lo
    per, fixed = {}, {}
    for name in sorted(set(lo) | set(hi)):
        diff = hi[name] - lo[name]
        if diff < 0 or diff % step != 0:
            raise ValueError(f"op {name}: count(3 layers) - count(1 layer) = "
                             f"{diff} is not a multiple of {step}")
        p = diff // step
        if p:
            per[name] = p
        f = lo[name] - p * layers_lo
        if f < 0:
            raise ValueError(f"op {name}: negative fixed count {f}")
        if f:
            fixed[name] = f
    return per, fixed


def _summary(per: dict, fixed: dict) -> dict:
    kernel = {k: v for k, v in per.items() if k not in VIEW_OPS}
    view = {k: v for k, v in per.items() if k in VIEW_OPS}
    return {
        "per_layer_total": sum(per.values()),
        "per_layer_kernel": sum(kernel.values()),
        "per_layer_view": sum(view.values()),
        "per_layer_ops": dict(sorted(per.items(), key=lambda kv: (-kv[1], kv[0]))),
        "per_layer_kernel_ops": dict(sorted(kernel.items(), key=lambda kv: (-kv[1], kv[0]))),
        "per_layer_view_ops": dict(sorted(view.items(), key=lambda kv: (-kv[1], kv[0]))),
        "fixed_total": sum(fixed.values()),
        "fixed_ops": dict(sorted(fixed.items(), key=lambda kv: (-kv[1], kv[0]))),
    }


def _bit_exact(ref: dict, cur: dict) -> dict:
    return {
        "alpha": bool(torch.equal(ref["alpha"], cur["alpha"])),
        "logits": bool(torch.equal(ref["logits"], cur["logits"])),
        "k_q": bool(all(torch.equal(a, b) for a, b in zip(ref["k_q"], cur["k_q"]))),
        "v_q": bool(all(torch.equal(a, b) for a, b in zip(ref["v_q"], cur["v_q"]))),
    }


def build() -> dict:
    paths = {}
    exact = {}
    for mode in PATHS:
        counts = {}
        for legacy in (True, False):
            res = {}
            for n_layers in LAYERS:
                engine = BlendEngine(make_tiny(n_layers), stage1_attention=mode)
                hist, result = _run(engine, legacy)
                res[n_layers] = (hist, result)
            per, fixed = _per_layer(res[LAYERS[0]][0], res[LAYERS[1]][0],
                                    LAYERS[0], LAYERS[1])
            counts["legacy" if legacy else "current"] = _summary(per, fixed)
            if legacy:
                ref_result = res[LAYERS[1]][1]
            else:
                cur_result = res[LAYERS[1]][1]
        leg, cur = counts["legacy"], counts["current"]
        paths[mode] = {
            "legacy": leg,
            "current": cur,
            "saved": {
                "total": leg["per_layer_total"] - cur["per_layer_total"],
                "kernel": leg["per_layer_kernel"] - cur["per_layer_kernel"],
                "view": leg["per_layer_view"] - cur["per_layer_view"],
            },
        }
        exact[mode] = _bit_exact(ref_result, cur_result)
        if not all(exact[mode].values()):
            raise AssertionError(f"{mode}: engine is not bit-exact with the "
                                 f"legacy mirror: {exact[mode]}")

    # check that the attention geometry does not change the op graph: count
    # the 3B head shape (hidden 2048, 16 heads, 2 KV heads, head_dim 128)
    # for both formulations and require the same per-layer totals and
    # kernel/view splits as the 0.5B head shape.
    geom_equal = {}
    for mode in PATHS:
        per_mode = {}
        for legacy in (True, False):
            variant = "legacy" if legacy else "current"
            res = {}
            for n_layers in LAYERS:
                engine = BlendEngine(make_tiny(n_layers, GEOMETRY_3B),
                                     stage1_attention=mode)
                hist, _ = _run(engine, legacy)
                res[n_layers] = hist
            per, _ = _per_layer(res[LAYERS[0]], res[LAYERS[1]], LAYERS[0], LAYERS[1])
            summ = _summary(per, {})
            ref = paths[mode][variant]
            same = all(summ[k] == ref[k] for k in
                       ("per_layer_total", "per_layer_kernel", "per_layer_view"))
            per_mode[variant] = {
                "per_layer_total": summ["per_layer_total"],
                "per_layer_kernel": summ["per_layer_kernel"],
                "per_layer_view": summ["per_layer_view"],
                "equal_to_0.5b_head": same,
            }
            if not same:
                raise AssertionError(f"{mode} {variant}: 3B geometry per-layer counts "
                                     f"{summ['per_layer_total']}/"
                                     f"{summ['per_layer_kernel']}/"
                                     f"{summ['per_layer_view']} differ from the 0.5B head counts")
        geom_equal[mode] = per_mode

    return {
        "tool": "stage1_opcount",
        "torch": torch.__version__,
        "transformers": transformers.__version__,
        "dtype": "bfloat16",
        "geometry": dict(GEOMETRY, num_hidden_layers_counted=list(LAYERS)),
        "geometry_3b": dict(GEOMETRY_3B),
        "context": {"chunks": list(CHUNK_LENS), "C": sum(CHUNK_LENS),
                    "query_ids": list(QUERY_IDS), "Q": len(QUERY_IDS)},
        "counting": "TorchDispatchMode over BlendEngine.query_pass (current) and "
                    "query_pass_legacy (legacy mirror) on CPU, bfloat16 tiny Qwen2; "
                    "per-layer = (count with 3 layers - count with 1 layer) / 2; "
                    "an op in view_ops is metadata only, every other op is a kernel",
        "view_ops": sorted(VIEW_OPS),
        "paths": paths,
        "bit_exact_vs_legacy": exact,
        "geometry_3b_check": geom_equal,
    }


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--out", default=None, help="write the result JSON here")
    return p.parse_args(argv)


def main(argv=None) -> int:
    args = parse_args(argv)
    result = build()
    for mode in PATHS:
        leg = result["paths"][mode]["legacy"]
        cur = result["paths"][mode]["current"]
        saved = result["paths"][mode]["saved"]
        print(f"{mode}: legacy {leg['per_layer_total']} ops/layer "
              f"({leg['per_layer_kernel']} kernel + {leg['per_layer_view']} view) -> "
              f"current {cur['per_layer_total']} "
              f"({cur['per_layer_kernel']} kernel + {cur['per_layer_view']} view), "
              f"saved {saved['total']} ({saved['kernel']} kernel, {saved['view']} view); "
              f"bit-exact {all(result['bit_exact_vs_legacy'][mode].values())}")
    if args.out:
        with open(args.out, "w") as f:
            json.dump(result, f, indent=2)
            f.write("\n")
        print(f"wrote {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
