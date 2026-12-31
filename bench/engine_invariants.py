#!/usr/bin/env python3
"""Check the engine's algebraic invariants on a real bfloat16 model (GPU).

Usage (from the repo root):

    python bench/engine_invariants.py \
        --models Qwen/Qwen2.5-0.5B-Instruct,Qwen/Qwen2.5-1.5B-Instruct,Qwen/Qwen2.5-3B-Instruct \
        --dataset ../ref/cacheblend-ref/inputs/musique_s.json --index 0 \
        --out bench/results/engine_invariants_example0.json

For one example the script runs, on the same loaded model, the reuse
procedures at the ratios where they must collapse onto a reference:

* ``prophetkv(p=1.0)`` vs ``full``   (every context token recomputed)
* ``prophetkv(p=0.0)`` vs ``naive``  (no context token recomputed)
* ``cacheblend(recomp_ratio=1.0)`` vs ``full``
* ``full`` vs a plain HF forward (``model(input_ids=...)``), as in
  ``bench/full_vs_hf.py``

(``cacheblend(recomp_ratio=0.0)`` is not paired with ``naive``: CacheBlend
recomputes layers ``0..check_layer`` of the whole prompt from fresh hidden
states, so at ratio 0 it is a hybrid, not the cached-KV query pass.)

For each pair the record holds whether the next-token logits and the
per-layer K/V tensors are bit-identical (same dtype and shape, then
``torch.equal``), their maximum absolute difference, and whether the greedy
first token (``argmax``) agrees.  The p=1 and cacheblend(1.0) pairs also
record ``selected_a_is_all_context`` (the selection is exactly 0..C-1).
The JSON also records the wall-clock start (``timestamp``), the load
average at the start (``loadavg``), the GPU name, and per run the engine's
``stage1_attention``, so the quoted session facts trace to the file.

With ``--kernel-check`` each model is run a second and third time with the
masked-attention kernel forced (``masked_attention="default"`` and
``"cudnn"``) and the two pairs that do not share one attention op with their
reference (``prophetkv(p=0)`` vs ``naive``: dense float32-score Stage I
attention vs the masked SDPA path; ``cacheblend(1.0)`` vs ``full``: the
check layer's masked attention vs the model's ``is_causal`` SDPA) are
recorded under ``kernel_check``, showing how far the bf16 difference follows
the kernel choice.

The tiny-model float32 versions of these invariants are in
``tests/test_engine_qwen3.py``; this is the bfloat16/GPU counterpart on the
models every stored evaluation used.  These are equality checks, not timing:
the machine's speed profile does not enter.
"""

from __future__ import annotations

import argparse
import datetime
import json
import os
import pathlib
import sys

import torch
import transformers
from transformers import AutoModelForCausalLM, AutoTokenizer

ROOT = pathlib.Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from bench.common import build_example_tokens  # noqa: E402
from prophetkv.hf_engine import BlendEngine  # noqa: E402


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--models", default="Qwen/Qwen2.5-0.5B-Instruct,Qwen/Qwen2.5-1.5B-Instruct")
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--index", type=int, default=0)
    ap.add_argument("--kernel-check", action="store_true",
                    help="also run the pairs that differ in bf16 with masked_attention "
                         "default and cudnn forced (recorded under kernel_check)")
    ap.add_argument("--out", default="")
    return ap.parse_args(argv)


def select_example(data: list, index: int) -> dict:
    """Row ``index`` of a dataset list; refuses negative or past-the-end values
    (a negative index would silently wrap around, like a tail slice)."""
    if not (0 <= index < len(data)):
        raise SystemExit(
            f"--index {index} is out of range for a dataset of {len(data)} examples"
        )
    return data[index]


def compare_pair(a: dict, b: dict) -> dict:
    """Compare two procedure outputs: next-token logits and per-layer KV.

    Logits shapes and KV layer counts/shapes must match (ValueError
    otherwise: the K and V lists of one side must have equal length too, so
    nothing is dropped by ``zip``); a dtype mismatch is reported as not
    bitwise-equal (``torch.equal`` alone compares values, not dtypes)."""
    if a["logits"].shape != b["logits"].shape:
        raise ValueError(f"logits shapes differ: {tuple(a['logits'].shape)} vs "
                         f"{tuple(b['logits'].shape)}")
    if (len(a["k"]) != len(b["k"]) or len(a["v"]) != len(b["v"])
            or len(a["k"]) != len(a["v"]) or len(b["k"]) != len(b["v"])):
        raise ValueError(f"KV layer counts differ: {len(a['k'])}/{len(a['v'])} vs "
                         f"{len(b['k'])}/{len(b['v'])}")
    la, lb = a["logits"].float(), b["logits"].float()
    top_a, top_b = int(a["logits"].argmax()), int(b["logits"].argmax())
    kmax = vmax = 0.0
    kv_equal = True
    for l, (ka, kb, va, vb) in enumerate(zip(a["k"], b["k"], a["v"], b["v"])):
        if ka.shape != kb.shape or va.shape != vb.shape:
            raise ValueError(f"layer {l}: KV shapes differ: {tuple(ka.shape)}/{tuple(va.shape)} "
                             f"vs {tuple(kb.shape)}/{tuple(vb.shape)}")
        if not (ka.dtype == kb.dtype and va.dtype == vb.dtype
                and torch.equal(ka, kb) and torch.equal(va, vb)):
            kv_equal = False
        kmax = max(kmax, float((ka.float() - kb.float()).abs().max()))
        vmax = max(vmax, float((va.float() - vb.float()).abs().max()))
    sel_a, sel_b = a.get("selected"), b.get("selected")
    return {
        "logits_equal_bitwise": bool(a["logits"].dtype == b["logits"].dtype
                                     and torch.equal(a["logits"], b["logits"])),
        "logits_max_abs_diff": float((la - lb).abs().max()),
        "top1_a": top_a,
        "top1_b": top_b,
        "top1_equal": bool(top_a == top_b),
        "kv_equal_bitwise": bool(kv_equal),
        "k_max_abs_diff": kmax,
        "v_max_abs_diff": vmax,
        "selected_a": None if sel_a is None else int(sel_a.numel()),
        "selected_b": None if sel_b is None else int(sel_b.numel()),
    }


def compare_procedures(engine, tokenizer, example: dict, index: int) -> dict:
    """Run the invariant pairs on one example; return the record."""
    device = next(engine.model.parameters()).device
    prefix_ids, chunk_ids, query_ids = build_example_tokens(example, tokenizer)
    prefix_ids = prefix_ids.to(device)
    chunk_ids = [c.to(device) for c in chunk_ids]
    query_ids = query_ids.to(device)
    ctx_ids = torch.cat([prefix_ids] + chunk_ids)
    c = int(ctx_ids.numel())

    with torch.inference_mode():
        states = [engine.chunk_kv(prefix_ids)] + [engine.chunk_kv(ch) for ch in chunk_ids]
        ctx_k, ctx_v = engine.assemble_context(states)
        del states

        full = engine.full(ctx_ids, query_ids)
        plain = engine.model(
            input_ids=torch.cat([ctx_ids, query_ids]).unsqueeze(0),
            use_cache=True, logits_to_keep=1,
        )
        legacy = plain.past_key_values.to_legacy_cache()
        plain_out = {
            "logits": plain.logits[0, -1],
            "k": [kk[0] for kk, _ in legacy],
            "v": [vv[0] for _, vv in legacy],
        }
        del plain, legacy

        naive = engine.naive(ctx_k, ctx_v, query_ids)
        p1 = engine.prophetkv(ctx_k, ctx_v, ctx_ids, query_ids, p=1.0)
        p0 = engine.prophetkv(ctx_k, ctx_v, ctx_ids, query_ids, p=0.0)
        cb1 = engine.cacheblend(ctx_k, ctx_v, ctx_ids, query_ids, check_layer=1,
                                recomp_ratio=1.0)

        all_ctx = torch.arange(c, device=device)
        p1_pair = compare_pair(p1, full)
        p1_pair["selected_a_is_all_context"] = bool(torch.equal(p1["selected"], all_ctx))
        cb1_pair = compare_pair(cb1, full)
        cb1_pair["selected_a_is_all_context"] = bool(torch.equal(cb1["selected"], all_ctx))
        pairs = {
            "prophetkv_p1_vs_full": p1_pair,
            "prophetkv_p0_vs_naive": compare_pair(p0, naive),
            "cacheblend_r1_vs_full": cb1_pair,
            "full_vs_plain": compare_pair(full, plain_out),
        }
        del p1, p0, cb1, naive, full

    return {
        "model": engine.config._name_or_path,
        "index": index,
        "C": c,
        "Q": int(query_ids.numel()),
        "n_layers": int(engine.num_layers),
        "dtype": str(next(engine.model.parameters()).dtype),
        "attn_implementation": getattr(engine.config, "_attn_implementation", None),
        "stage1_attention": engine.stage1_attention,
        "pairs": pairs,
    }


def main(args) -> dict:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    started = datetime.datetime.now().astimezone().isoformat(timespec="seconds")
    loadavg = os.getloadavg()
    with open(args.dataset) as f:
        data = json.load(f)
    example = select_example(data, args.index)
    runs = []
    for name in [m.strip() for m in args.models.split(",") if m.strip()]:
        tok = AutoTokenizer.from_pretrained(name)
        model = AutoModelForCausalLM.from_pretrained(name, dtype=torch.bfloat16).to(device)
        model.eval()
        engine = BlendEngine(model)
        rec = compare_procedures(engine, tok, example, args.index)
        rec["masked_attention"] = engine.masked_attention
        rec["cudnn_masked_after"] = engine._cudnn_masked
        if args.kernel_check:
            checks = {}
            for opt in ("default", "cudnn"):
                eng2 = BlendEngine(model, masked_attention=opt)
                r2 = compare_procedures(eng2, tok, example, args.index)
                checks[opt] = {
                    "cudnn_masked": eng2._cudnn_masked,
                    "prophetkv_p0_vs_naive": r2["pairs"]["prophetkv_p0_vs_naive"],
                    "cacheblend_r1_vs_full": r2["pairs"]["cacheblend_r1_vs_full"],
                }
                del eng2
            rec["kernel_check"] = checks
        runs.append(rec)
        for pair, cc in rec["pairs"].items():
            print(f"{name} {pair}: logits_equal={cc['logits_equal_bitwise']} "
                  f"max_abs={cc['logits_max_abs_diff']:.3g} top1_equal={cc['top1_equal']} "
                  f"kv_equal={cc['kv_equal_bitwise']} "
                  f"kv_max_abs={max(cc['k_max_abs_diff'], cc['v_max_abs_diff']):.3g}", flush=True)
        del engine, model, tok
        if device.type == "cuda":
            torch.cuda.empty_cache()
    result = {
        "dataset": str(args.dataset),
        "index": args.index,
        "device": str(device),
        "gpu": torch.cuda.get_device_name(device) if device.type == "cuda" else None,
        "torch": torch.__version__,
        "transformers": transformers.__version__,
        "timestamp": started,
        "loadavg": [round(float(x), 2) for x in loadavg],
        "comparison": "prophetkv(p=1) vs full, prophetkv(p=0) vs naive, cacheblend("
                      "check_layer=1, recomp_ratio=1) vs full, full vs a plain HF forward",
        "masked_attention": "auto (the engine default; kernel_check forces default / cudnn)",
        "runs": runs,
    }
    if args.out:
        outp = pathlib.Path(args.out)
        outp.parent.mkdir(parents=True, exist_ok=True)
        outp.write_text(json.dumps(result, indent=1))
        print("wrote", outp)
    return result


if __name__ == "__main__":
    main(parse_args())
