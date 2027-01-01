#!/usr/bin/env python3
"""GQA-fold variant of the Stage I attention: aten op count and bit-exactness
(CPU only).

Usage (from the repo root, CPU):

    python bench/stage1_gqa_fold.py --out bench/results/stage1_gqa_fold_0.5b_head.json

Stage I (``BlendEngine.query_pass``) repeats the grouped-query KV tensors to
the full head count before every attention product --
``_repeat_kv`` calls ``repeat_interleave(n_rep, dim=0)`` on ``k_full`` and
``v_full``, which emits four aten ops per tensor (unsqueeze, expand, clone,
view; the clone is a copy kernel) -- and the dense path casts the repeated
``k_full`` to float32 at all H heads instead of the Hkv KV heads.
``bench/stage1_opcount.py`` counted 8 of those ops per layer as the next
candidate cut.

The fold keeps the batch dimension at the KV groups: the query heads are
viewed as ``[Hkv, n_rep * Q, d]`` (the head order of ``repeat_interleave``,
head ``g * n_rep + r`` belongs to KV head ``g``), the scores are
``bmm(qg, k_full^T)`` ``[Hkv, n_rep * Q, S]`` against the unrepeated KV, the
disallowed-key mask is folded once per call to ``[1, n_rep * Q, S]``
(``expand`` + ``reshape`` of the ``[1, Q, S]`` mask; the ``[Hkv, ...]``
score broadcasts over it), and the output is viewed back to ``[H, Q, d]``.
The dense path then casts ``k_full`` at Hkv heads (n_rep times fewer
elements: 7x / 6x / 8x for the 0.5B / 1.5B / 3B head geometry).

This script is a probe: it counts the aten ops of one Stage I layer for the
engine's ``query_pass`` ("current") and for a local mirror with the fold
("fold"), exactly as ``bench/stage1_opcount.py`` does (a ``TorchDispatchMode``
over bfloat16 tiny Qwen2 models with the 0.5B head geometry, C = 16, Q = 5,
per-layer = (3 layers - 1 layer) / 2), checks that the fold is bit-identical
to the engine (``torch.equal`` on alpha, logits, ``k_q``, ``v_q``) on tiny
models -- three GQA geometries (0.5B / 1.5B / 3B head shapes), an ungrouped
MHA model, float32 / bfloat16 / float64, both softmax domains, both Stage I
attention paths and custom query positions.  It does not time anything (the
GPU is unavailable on this machine) and does not change the engine: GPU
bit-exactness and timing of the fold are left to a later round.

``--out`` writes the JSON: torch / transformers versions, the geometries,
the per-layer histograms and totals for both formulations, the op
difference, the bit-exact matrix, the geometry checks (1.5B / 3B head
shapes give the same per-layer counts as the 0.5B head shape; an MHA model
has nothing to fold) and the dense KV-cast element counts at the real
context length (C = 6,005, Q = 45).
"""

from __future__ import annotations

import argparse
import collections
import json
import pathlib
import sys

import torch
import transformers
from transformers import Qwen2ForCausalLM

ROOT = pathlib.Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from bench.stage1_opcount import (  # noqa: E402
    CHUNK_LENS,
    GEOMETRY,
    GEOMETRY_3B,
    LAYERS,
    QUERY_IDS,
    VIEW_OPS,
    _per_layer,
    _Recorder,
    _summary,
    make_tiny,
)
from prophetkv.hf_engine import BlendEngine  # noqa: E402
from prophetkv.rope import apply_rope  # noqa: E402
from prophetkv.scoring import alpha_from_attention, context_attention  # noqa: E402

# Qwen2.5-1.5B-Instruct attention geometry (12 heads, 2 KV heads, head_dim
# 128; the 0.5B head shape has head_dim 64).
GEOMETRY_1P5B = {
    "name": "1.5b_head",
    "vocab_size": 256,
    "hidden_size": 1536,
    "intermediate_size": 128,
    "num_attention_heads": 12,
    "num_key_value_heads": 2,
    "head_dim": 128,
}
# Ungrouped MHA (n_rep == 1): nothing to fold, the engine skips _repeat_kv.
GEOMETRY_MHA = {
    "name": "mha_head",
    "vocab_size": 256,
    "hidden_size": 896,
    "intermediate_size": 128,
    "num_attention_heads": 14,
    "num_key_value_heads": 14,
    "head_dim": 64,
}
GQA_GEOMETRIES = (GEOMETRY, GEOMETRY_1P5B, GEOMETRY_3B)
PATHS = ("dense", "bf16")


def _stage1_attention_fold(engine: BlendEngine, q, k_full, v_full, c,
                           neg_mask_fold):
    """Mirror of ``BlendEngine._stage1_attention`` with the GQA fold.

    ``q`` ``[H, Q, d]``; ``k_full`` / ``v_full`` ``[Hkv, S, d]`` (not
    repeated); ``neg_mask_fold`` ``[1, n_rep * Q, S]`` boolean, the
    ``~allow`` mask folded once per call in ``query_pass_fold``.

    ``q.reshape`` (not ``view``): after ``_qkv``'s transpose and
    ``apply_rope`` the query keeps the ``[Q, H, d]`` memory layout
    (strides ``(d, H*d, 1)``), so grouping the heads per KV group
    (``head g * n_rep + r`` belongs to KV head ``g``) needs one copy.
    """
    h, q_len, d = q.shape
    hkv, s, _ = k_full.shape
    n_rep = engine.n_rep
    if hkv * n_rep != h:
        raise ValueError(f"q has {h} heads but {hkv} KV heads x {n_rep} replications")
    qg = q.reshape(hkv, n_rep * q_len, d)
    if engine.stage1_attention == "dense":
        acc = torch.float64 if q.dtype == torch.float64 else torch.float32
        score = torch.bmm(qg.to(acc), k_full.to(acc).transpose(-1, -2)) * engine.scaling
        score.masked_fill_(neg_mask_fold, float("-inf"))
        probs_g = torch.softmax(score, dim=-1)          # [Hkv, n_rep*Q, S]
        out = torch.bmm(probs_g.to(q.dtype), v_full)     # [Hkv, n_rep*Q, d]
        probs = probs_g.view(h, q_len, s)
    else:
        score = torch.bmm(qg, k_full.transpose(-1, -2)) * engine.scaling
        score.masked_fill_(neg_mask_fold, float("-inf"))
        probs_g = torch.softmax(score, dim=-1)
        out = torch.bmm(probs_g, v_full)
        acc = torch.float64 if q.dtype == torch.float64 else torch.float32
        probs = probs_g.view(h, q_len, s).to(acc)
    out = out.view(h, q_len, d).transpose(0, 1).contiguous().view(
        q_len, h * d)
    if engine.softmax_domain == "context":
        w_ctx = context_attention(probs, c)
    else:
        w_ctx = probs[:, :, :c]
    return out, alpha_from_attention(w_ctx)


@torch.no_grad()
def query_pass_fold(engine: BlendEngine, ctx_k, ctx_v, query_ids,
                    query_positions=None) -> dict:
    """Mirror of ``BlendEngine.query_pass`` with the folded attention."""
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
    neg_mask = ~allow.unsqueeze(0)  # [1, Q, C+Q] boolean
    n_rep = engine.n_rep
    if n_rep == 1:
        neg_mask_fold = neg_mask
    else:
        # [1, Q, S] -> [1, n_rep, Q, S] -> [1, n_rep * Q, S]: row r*Q + q
        # carries the mask of query row q (the head order of the fold).
        neg_mask_fold = neg_mask.expand(1, n_rep, q_len, -1).reshape(
            1, n_rep * q_len, -1)
    cos1, sin1 = cos[None], sin[None]
    alphas, k_q, v_q = [], [], []
    for l, layer in enumerate(engine.layers):
        x = layer.input_layernorm(h)
        q, k, v = engine._qkv(layer, x)
        q = apply_rope(q, cos1, sin1)
        k = apply_rope(k, cos1, sin1)
        k_q.append(k)
        v_q.append(v)
        k_full = torch.cat([ctx_k[l], k], dim=1)  # [Hkv, C+Q, d]
        v_full = torch.cat([ctx_v[l], v], dim=1)
        out, alpha = _stage1_attention_fold(engine, q, k_full, v_full, c,
                                            neg_mask_fold)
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


def _results_equal(a: dict, b: dict) -> dict:
    """``torch.equal`` on the four query_pass outputs (alpha, logits, k_q, v_q)."""
    return {
        "alpha": bool(torch.equal(a["alpha"], b["alpha"])),
        "logits": bool(torch.equal(a["logits"], b["logits"])),
        "k_q": bool(all(torch.equal(x, y) for x, y in zip(a["k_q"], b["k_q"]))),
        "v_q": bool(all(torch.equal(x, y) for x, y in zip(a["v_q"], b["v_q"]))),
    }


def _run(engine: BlendEngine, fold: bool, query_positions=None):
    """Run one ``query_pass`` under the recorder; return (Counter, result)."""
    chunks = [torch.arange(1, 1 + n) for n in CHUNK_LENS]
    states = [engine.chunk_kv(c) for c in chunks]
    ctx_k, ctx_v = engine.assemble_context(states)
    query_ids = torch.tensor(QUERY_IDS)
    with torch.no_grad():
        rec = _Recorder()
        with rec:
            if fold:
                result = query_pass_fold(engine, ctx_k, ctx_v, query_ids,
                                         query_positions=query_positions)
            else:
                result = engine.query_pass(ctx_k, ctx_v, query_ids,
                                           query_positions=query_positions)
    return collections.Counter(rec.names), result


def _counts(geometry: dict, mode: str, fold: bool) -> tuple[dict, dict]:
    """(summary, result) for one geometry / path / formulation."""
    res = {}
    for n_layers in LAYERS:
        engine = BlendEngine(make_tiny(n_layers, geometry), stage1_attention=mode)
        hist, result = _run(engine, fold)
        res[n_layers] = (hist, result)
    per, fixed = _per_layer(res[LAYERS[0]][0], res[LAYERS[1]][0],
                            LAYERS[0], LAYERS[1])
    return _summary(per, fixed), res[LAYERS[1]][1]


def _saved_ops(cur: dict, fold: dict) -> dict:
    """Per-layer op difference current - fold (positive = removed by the fold)."""
    keys = set(cur) | set(fold)
    return {k: cur.get(k, 0) - fold.get(k, 0) for k in sorted(keys)
            if cur.get(k, 0) != fold.get(k, 0)}


def _context_of(model) -> tuple[list, list]:
    """(ctx_k, ctx_v) for the tiny chunk set, independent of the engine options."""
    engine = BlendEngine(model)
    chunks = [torch.arange(1, 1 + n) for n in CHUNK_LENS]
    states = [engine.chunk_kv(c) for c in chunks]
    return engine.assemble_context(states)


def _bit_exact_matrix() -> tuple[list[dict], bool]:
    """Fold vs engine across dtypes, softmax domains, paths and geometries.

    One model per (geometry, dtype) is shared by the four engine options
    (BlendEngine does not modify the model); the per-call context KV is
    built once per model.
    """
    rows, ok = [], True
    geoms = (GEOMETRY, GEOMETRY_1P5B, GEOMETRY_3B, GEOMETRY_MHA)
    query_ids = torch.tensor(QUERY_IDS)
    for geom in geoms:
        for dtype in (torch.float32, torch.bfloat16, torch.float64):
            model = make_tiny(2, geom, dtype)
            ctx_k, ctx_v = _context_of(model)
            for sdomain in ("context", "full"):
                for mode in PATHS:
                    engine = BlendEngine(model, softmax_domain=sdomain,
                                         stage1_attention=mode)
                    with torch.no_grad():
                        cur = engine.query_pass(ctx_k, ctx_v, query_ids)
                        fold = query_pass_fold(engine, ctx_k, ctx_v, query_ids)
                    eq = _results_equal(cur, fold)
                    all_eq = all(eq.values())
                    ok = ok and all_eq
                    rows.append({
                        "geometry": geom["name"],
                        "dtype": str(dtype).replace("torch.", ""),
                        "softmax_domain": sdomain,
                        "stage1_attention": mode,
                        "equal": all_eq,
                    })
    return rows, ok


def _custom_positions_exact() -> dict:
    """Fold vs engine with duplicated, overlapping, shifted and decreasing
    query positions (exercises the folded mask)."""
    out = {}
    model = make_tiny(2, GEOMETRY)
    ctx_k, ctx_v = _context_of(model)
    query_ids = torch.tensor(QUERY_IDS)
    for pos in ([3, 9, 20, 20, 30], [15, 16, 17, 18, 19], [5, 4, 3, 2, 1]):
        pos_t = torch.tensor(pos)
        for mode in PATHS:
            engine = BlendEngine(model, stage1_attention=mode)
            with torch.no_grad():
                cur = engine.query_pass(ctx_k, ctx_v, query_ids, query_positions=pos_t)
                fold = query_pass_fold(engine, ctx_k, ctx_v, query_ids,
                                       query_positions=pos_t)
            eq = _results_equal(cur, fold)
            out[f"{mode}:{','.join(str(p) for p in pos)}"] = all(eq.values())
            if not all(eq.values()):
                raise AssertionError(f"fold not bit-exact for positions {pos} ({mode}): {eq}")
    return out


def _dense_kv_cast_elements() -> dict:
    """Elements of the dense-path ``k_full`` float32 cast per layer, current
    (H heads, repeated) against fold (Hkv heads), at C = 6,005, Q = 45."""
    s = 6005 + 45
    out = {"S_real": s}
    for geom in GQA_GEOMETRIES:
        h = geom["num_attention_heads"]
        hkv = geom["num_key_value_heads"]
        d = geom["head_dim"]
        out[geom["name"]] = {
            "current_elements": h * s * d,
            "fold_elements": hkv * s * d,
            "ratio": h // hkv,
        }
    return out


def build() -> dict:
    # The tiny bmm calls spin the default thread pool (2m46s wall, 19 CPU
    # minutes at 6-7 threads); single-threaded the same build takes seconds.
    # The thread count does not change the aten op graph or the values.
    prev_threads = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        return _build()
    finally:
        torch.set_num_threads(prev_threads)


def _build() -> dict:
    paths, saved_ops, exact = {}, {}, {}
    for mode in PATHS:
        cur, cur_res = _counts(GEOMETRY, mode, fold=False)
        fold, fold_res = _counts(GEOMETRY, mode, fold=True)
        eq = _results_equal(cur_res, fold_res)
        if not all(eq.values()):
            raise AssertionError(f"{mode}: fold is not bit-exact with the engine: {eq}")
        exact[mode] = eq
        paths[mode] = {
            "current": cur,
            "fold": fold,
            "saved": {
                "total": cur["per_layer_total"] - fold["per_layer_total"],
                "kernel": cur["per_layer_kernel"] - fold["per_layer_kernel"],
                "view": cur["per_layer_view"] - fold["per_layer_view"],
                "fixed": cur["fixed_total"] - fold["fixed_total"],
            },
        }
        saved_ops[mode] = _saved_ops(cur["per_layer_ops"], fold["per_layer_ops"])

    # the other GQA head shapes must give the same per-layer op counts as
    # the 0.5B head shape, for both formulations.
    geom_checks = {}
    for geom in (GEOMETRY_1P5B, GEOMETRY_3B):
        per_mode = {}
        for mode in PATHS:
            entry = {}
            for variant, fold in (("current", False), ("fold", True)):
                summ, _ = _counts(geom, mode, fold=fold)
                ref = paths[mode][variant]
                same = all(summ[k] == ref[k] for k in
                           ("per_layer_total", "per_layer_kernel", "per_layer_view"))
                entry[variant] = {
                    "per_layer_total": summ["per_layer_total"],
                    "per_layer_kernel": summ["per_layer_kernel"],
                    "per_layer_view": summ["per_layer_view"],
                    "equal_to_0.5b_head": same,
                }
                if not same:
                    raise AssertionError(
                        f"{geom['name']} {mode} {variant}: per-layer counts differ "
                        f"from the 0.5B head shape")
            per_mode[mode] = entry
        geom_checks[geom["name"]] = per_mode

    # ungrouped MHA (n_rep == 1): the engine does not call _repeat_kv, so the
    # fold has nothing to remove; it is still bit-exact.
    mha = {}
    for mode in PATHS:
        cur, cur_res = _counts(GEOMETRY_MHA, mode, fold=False)
        fold, fold_res = _counts(GEOMETRY_MHA, mode, fold=True)
        eq = _results_equal(cur_res, fold_res)
        if not all(eq.values()):
            raise AssertionError(f"MHA {mode}: fold is not bit-exact: {eq}")
        mha[mode] = {
            "current": {"per_layer_total": cur["per_layer_total"],
                        "per_layer_kernel": cur["per_layer_kernel"],
                        "per_layer_view": cur["per_layer_view"]},
            "fold": {"per_layer_total": fold["per_layer_total"],
                     "per_layer_kernel": fold["per_layer_kernel"],
                     "per_layer_view": fold["per_layer_view"]},
        }

    matrix, matrix_ok = _bit_exact_matrix()
    if not matrix_ok:
        bad = [r for r in matrix if not r["equal"]]
        raise AssertionError(f"fold not bit-exact in {len(bad)} matrix rows: {bad[:5]}")
    custom = _custom_positions_exact()

    return {
        "tool": "stage1_gqa_fold",
        "torch": torch.__version__,
        "transformers": transformers.__version__,
        "dtype": "bfloat16",
        "geometry": dict(GEOMETRY, num_hidden_layers_counted=list(LAYERS)),
        "geometry_1p5b": dict(GEOMETRY_1P5B),
        "geometry_3b": dict(GEOMETRY_3B),
        "geometry_mha": dict(GEOMETRY_MHA),
        "context": {"chunks": list(CHUNK_LENS), "C": sum(CHUNK_LENS),
                    "query_ids": list(QUERY_IDS), "Q": len(QUERY_IDS)},
        "counting": "TorchDispatchMode over BlendEngine.query_pass (current) and "
                    "query_pass_fold (GQA-fold mirror) on CPU, bfloat16 tiny Qwen2; "
                    "per-layer = (count with 3 layers - count with 1 layer) / 2; "
                    "an op in view_ops is metadata only, every other op is a kernel",
        "view_ops": sorted(VIEW_OPS),
        "paths": paths,
        "saved_ops_per_layer": saved_ops,
        "bit_exact": exact,
        "bit_exact_matrix": {
            "rows": matrix,
            "all_equal": matrix_ok,
            "n_rows": len(matrix),
        },
        "bit_exact_custom_positions": custom,
        "geometry_checks": geom_checks,
        "mha_check": mha,
        "dense_kv_cast_elements": _dense_kv_cast_elements(),
    }


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--out", default=None, help="write the result JSON here")
    return p.parse_args(argv)


def main(argv=None) -> int:
    args = parse_args(argv)
    result = build()
    for mode in PATHS:
        cur = result["paths"][mode]["current"]
        fold = result["paths"][mode]["fold"]
        saved = result["paths"][mode]["saved"]
        print(f"{mode}: current {cur['per_layer_total']} ops/layer "
              f"({cur['per_layer_kernel']} kernel + {cur['per_layer_view']} view), "
              f"fold {fold['per_layer_total']} "
              f"({fold['per_layer_kernel']} kernel + {fold['per_layer_view']} view), "
              f"saved {saved['total']} ({saved['kernel']} kernel, {saved['view']} view, "
              f"fixed {saved['fixed']:+d}); bit-exact "
              f"{all(result['bit_exact'][mode].values())}, "
              f"{result['bit_exact_matrix']['n_rows']} dtype/domain/path/geometry rows")
    if args.out:
        with open(args.out, "w") as f:
            json.dump(result, f, indent=2)
            f.write("\n")
        print(f"wrote {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
