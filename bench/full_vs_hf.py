#!/usr/bin/env python3
"""Check that the engine's ``full`` procedure equals a plain HF forward (GPU).

Usage (from the repo root):

    python bench/full_vs_hf.py \
        --models Qwen/Qwen2.5-0.5B-Instruct,Qwen/Qwen2.5-1.5B-Instruct \
        --dataset ../ref/cacheblend-ref/inputs/musique_s.json --index 0 \
        --out bench/results/full_vs_hf_example0.json

For one example the script runs ``BlendEngine.full`` — the reference prefill
path every evaluation uses — and a plain ``model(input_ids=...)`` forward of
the same token ids, on the same GPU, in the same process.  ``full`` passes an
all-None ``attention_mask`` mapping so transformers' SDPA takes the causal
fast path (``is_causal=True``); the plain forward passes no attention mask at
all, so it is the ordinary HuggingFace call.  The script records whether the
two next-token logit vectors and the per-layer KV tensors are bit-identical
(``torch.equal``), their maximum absolute difference, and the greedy first
token id (``argmax``) of each.  It is the GPU/bfloat16 counterpart of the
tiny-model float32 check in ``tests/test_engine_small.py``.
"""

from __future__ import annotations

import argparse
import json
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
    ap.add_argument("--out", default="")
    return ap.parse_args(argv)


def compare_full_to_plain(model, tokenizer, example: dict, index: int) -> dict:
    """Run engine.full and a plain HF forward on one example; compare."""
    device = next(model.parameters()).device
    engine = BlendEngine(model)
    prefix_ids, chunk_ids, query_ids = build_example_tokens(example, tokenizer)
    prefix_ids = prefix_ids.to(device)
    chunk_ids = [c.to(device) for c in chunk_ids]
    query_ids = query_ids.to(device)
    ctx_ids = torch.cat([prefix_ids] + chunk_ids)

    with torch.inference_mode():
        full = engine.full(ctx_ids, query_ids)
        ids = torch.cat([ctx_ids, query_ids])
        plain = model(input_ids=ids.unsqueeze(0), use_cache=True, logits_to_keep=1)
    ref_logits = plain.logits[0, -1]
    legacy = plain.past_key_values.to_legacy_cache()

    lg = full["logits"].float()
    rl = ref_logits.float()
    logits_max_abs = float((lg - rl).abs().max())
    kv_max_abs = 0.0
    kv_equal = True
    for l, (kk, vv) in enumerate(legacy):
        pk = kk[0]
        pv = vv[0]
        kv_max_abs = max(kv_max_abs, float((full["k"][l].float() - pk.float()).abs().max()),
                         float((full["v"][l].float() - pv.float()).abs().max()))
        if not (torch.equal(full["k"][l], pk) and torch.equal(full["v"][l], pv)):
            kv_equal = False
    return {
        "model": model.config._name_or_path,
        "index": index,
        "C": int(ctx_ids.numel()),
        "Q": int(query_ids.numel()),
        "n_layers": int(len(full["k"])),
        "dtype": str(model.dtype),
        "attn_implementation": getattr(model.config, "_attn_implementation", None),
        "logits_equal_bitwise": bool(torch.equal(full["logits"], ref_logits)),
        "logits_max_abs_diff": logits_max_abs,
        "top1_engine": int(full["logits"].argmax()),
        "top1_plain": int(ref_logits.argmax()),
        "top1_equal": bool(int(full["logits"].argmax()) == int(ref_logits.argmax())),
        "kv_equal_bitwise": bool(kv_equal),
        "kv_max_abs_diff": kv_max_abs,
    }


def main(args) -> dict:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    with open(args.dataset) as f:
        data = json.load(f)
    example = data[args.index]
    runs = []
    for name in [m.strip() for m in args.models.split(",") if m.strip()]:
        tok = AutoTokenizer.from_pretrained(name)
        model = AutoModelForCausalLM.from_pretrained(name, dtype=torch.bfloat16).to(device)
        model.eval()
        rec = compare_full_to_plain(model, tok, example, args.index)
        runs.append(rec)
        print(f"{name}: logits_equal={rec['logits_equal_bitwise']} "
              f"max_abs={rec['logits_max_abs_diff']:.3g} top1_equal={rec['top1_equal']} "
              f"kv_equal={rec['kv_equal_bitwise']} kv_max_abs={rec['kv_max_abs_diff']:.3g}",
              flush=True)
        del model
        if device.type == "cuda":
            torch.cuda.empty_cache()
        del tok
    result = {
        "dataset": str(args.dataset),
        "index": args.index,
        "device": str(device),
        "torch": torch.__version__,
        "transformers": transformers.__version__,
        "comparison": "engine.full(ctx_ids, query_ids) vs model(input_ids=ids, use_cache=True, logits_to_keep=1)",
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
