#!/usr/bin/env python3
"""Does the engine's non-contiguous q layout change the Stage II masked attention op?

Usage (from the repo root, GPU):

    python bench/masked_attn_q_layout.py --out bench/results/masked_attn_q_layout.json

The engine's ``_qkv`` returns ``q.transpose(0, 1)`` (a ``[H, R, d]`` view of
``[R, H, d]``) and ``apply_rope`` keeps those strides, so ``_attend`` hands
SDPA a non-contiguous q (strides ``(d, H*d, 1)``); the scaling probe
(``bench/masked_attn_scaling.py``) uses a contiguous ``[H, R, d]`` q.  This
script times the same masked SDPA op with both layouts for the p = 0.02 and
p = 0.2 shapes (C = 6,005, R = 165 / 1,246) of 0.5B, 1.5B and 3B, on the
cuDNN and default kernels, and checks the outputs are identical.
"""

from __future__ import annotations

import argparse
import json
import pathlib
import sys

import torch
from transformers import AutoConfig

try:
    from torch.nn.attention import SDPBackend, sdpa_kernel
except Exception:  # pragma: no cover - very old torch
    SDPBackend = None
    sdpa_kernel = None

ROOT = pathlib.Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from bench.masked_attn_scaling import (  # noqa: E402
    KERNELS,
    _int_list,
    head_config,
    make_inputs,
    masked_attention,
    model_tag,
    time_kernel,
)


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--models",
                    default="Qwen/Qwen2.5-0.5B-Instruct,"
                            "Qwen/Qwen2.5-1.5B-Instruct,"
                            "Qwen/Qwen2.5-3B-Instruct")
    ap.add_argument("--context", type=int, default=6005)
    ap.add_argument("--rows", default="165,1246")
    ap.add_argument("--query", type=int, default=45)
    ap.add_argument("--warmups", type=int, default=3)
    ap.add_argument("--repeats", type=int, default=10)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="")
    args = ap.parse_args(argv)
    if args.repeats < 1:
        ap.error("--repeats must be >= 1")
    if args.warmups < 0:
        ap.error("--warmups must be >= 0")
    try:
        rows = _int_list(args.rows, "--rows")
    except ValueError as e:
        ap.error(str(e))
    if any(r < args.query for r in rows):
        ap.error("every row count must be >= --query")
    return args


def engine_layout_q(q: torch.Tensor) -> torch.Tensor:
    """A ``[H, R, d]`` q with the engine's strides ``(d, H*d, 1)`` and the
    same values: the transpose view that ``_qkv`` returns and ``apply_rope``
    keeps (``[R, H, d] -> transpose(0, 1)``)."""
    return q.transpose(0, 1).contiguous().transpose(0, 1)


@torch.no_grad()
def probe_shape(H, Hkv, D, C, R, Q, seed, warmups, repeats, device):
    q, k, v, allow, _ = make_inputs(H, Hkv, R, C, Q, D, seed=seed, device=device)
    q_eng = engine_layout_q(q)
    scale = D ** -0.5
    row = {"rows": R, "S": C + Q}
    for kern in KERNELS:
        out = {}
        for name, qq in (("contiguous", q), ("engine_layout", q_eng)):
            fn = lambda qq=qq, kern=kern: masked_attention(qq, k, v, allow, scale, kern)
            out[name] = time_kernel(fn, device, warmups, repeats)
        a = masked_attention(q, k, v, allow, scale, kern)
        b = masked_attention(q_eng, k, v, allow, scale, kern)
        out["equal"] = bool(torch.equal(a, b))
        out["max_abs_diff"] = float((a.float() - b.float()).abs().max())
        out["diff_ms"] = round(out["engine_layout"]["mean_ms"] - out["contiguous"]["mean_ms"], 2)
        row[kern] = out
    torch.cuda.synchronize(device)
    return row


@torch.no_grad()
def run(args) -> dict:
    if not torch.cuda.is_available():
        raise SystemExit("masked_attn_q_layout.py needs CUDA")
    if sdpa_kernel is None or SDPBackend is None:
        raise SystemExit("torch without torch.nn.attention.sdpa_kernel")
    device = torch.device("cuda")
    models = [m.strip() for m in args.models.split(",") if m.strip()]
    rows = _int_list(args.rows, "--rows")
    result = {
        "tool": "bench/masked_attn_q_layout.py",
        "torch": torch.__version__, "gpu": torch.cuda.get_device_name(device),
        "dtype": "bfloat16", "query": args.query, "seed": args.seed,
        "C": args.context, "rows": rows,
        "warmups": args.warmups, "repeats": args.repeats, "kernels": list(KERNELS),
        "q_layout": "contiguous [H, R, d] against the engine layout: a [H, R, d] view with "
                    "strides (d, H*d, 1) from [R, H, d].transpose(0, 1) (as after _qkv + apply_rope)",
        "timing": "one torch.cuda.Event pair per call; summary from the stored per-call samples; "
                  "diff_ms = engine_layout mean - contiguous mean",
        "models": {},
    }
    for model in models:
        cfg = AutoConfig.from_pretrained(model)
        H, Hkv, D = head_config(cfg)
        tag = model_tag(model)
        shapes = []
        for r in rows:
            row = probe_shape(H, Hkv, D, args.context, r, args.query, args.seed,
                              args.warmups, args.repeats, device)
            shapes.append(row)
            for kern in KERNELS:
                o = row[kern]
                print(f"{tag} R={r} {kern}: contiguous {o['contiguous']['mean_ms']:.2f} ms, "
                      f"engine layout {o['engine_layout']['mean_ms']:.2f} ms "
                      f"(diff {o['diff_ms']:+.2f}), equal {o['equal']}", flush=True)
        result["models"][tag] = {
            "model": model, "num_heads": H, "num_kv_heads": Hkv, "head_dim": D,
            "num_layers": int(getattr(cfg, "num_hidden_layers", 0) or 0),
            "shapes": shapes,
        }
    return result


def main(argv=None) -> int:
    args = parse_args(argv)
    result = run(args)
    if args.out:
        outp = pathlib.Path(args.out)
        outp.parent.mkdir(parents=True, exist_ok=True)
        outp.write_text(json.dumps(result, indent=1) + "\n")
        print("wrote", outp)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
