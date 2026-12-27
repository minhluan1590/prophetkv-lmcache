#!/usr/bin/env python3
"""Micro-benchmark of the masked Stage II attention call: SDPA backends.

Usage (from the repo root, GPU):

    python bench/attn_microbench.py \
        --out bench/results/attn_microbench_0.5b.json

Stage II calls ``scaled_dot_product_attention`` with a ``[R, S]`` boolean
mask (``allow[i, j] = j <= row_pos[i]``).  This script times that single op
with the default SDPA choice, the memory-efficient backend, the cuDNN
backend and MATH on a synthetic shape similar to the Qwen2.5-0.5B Stage II
call (H=14, R=1246, S=6050, D=64, bf16), checks that cuDNN agrees with the
default kernel and is deterministic, tries a few row-bucketed variants, and
sweeps nearby sequence lengths to record the one-time cuDNN plan build per
(R, S) shape.

It is a kernel-level micro-benchmark, not an end-to-end timing (see
``bench/timing.py`` for that).
"""

from __future__ import annotations

import argparse
import json
import pathlib
import statistics
import sys

import torch
import torch.nn.functional as F

try:
    from torch.nn.attention import SDPBackend, sdpa_kernel
except Exception:  # pragma: no cover - very old torch
    SDPBackend = None
    sdpa_kernel = None


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--h", type=int, default=14)
    ap.add_argument("--r", type=int, default=1246)
    ap.add_argument("--s", type=int, default=6050)
    ap.add_argument("--d", type=int, default=64)
    ap.add_argument("--repeats", type=int, default=5)
    ap.add_argument("--sweep-s", default="5000,5001,5002,5003,5004,5008,5024,5100,6000")
    ap.add_argument("--out", default="")
    return ap.parse_args(argv)


def make_inputs(H, R, S, D, seed=0, device="cuda", dtype=torch.bfloat16):
    """Random q/k/v plus a realistic allow mask: sorted row positions spread
    over the S columns (last rows at the end, like the query rows)."""
    g = torch.Generator(device=device).manual_seed(seed)
    q = torch.randn(1, H, R, D, device=device, dtype=dtype, generator=g)
    k = torch.randn(1, H, S, D, device=device, dtype=dtype, generator=g)
    v = torch.randn(1, H, S, D, device=device, dtype=dtype, generator=g)
    row_pos = torch.sort(torch.randint(0, S, (R,), device=device, generator=g))[0]
    allow = torch.arange(S, device=device).unsqueeze(0) <= row_pos.unsqueeze(1)
    return q, k, v, allow.unsqueeze(0).unsqueeze(0), row_pos


def bucketed_attention(q, k, v, allow, row_pos, buckets):
    """Split the rows into ``buckets`` groups by row index; each group attends
    to keys 0..max(row_pos in group) (rows are sorted by position)."""
    R = q.shape[2]
    outs = []
    for b in range(buckets):
        lo = b * R // buckets
        hi = (b + 1) * R // buckets
        if hi <= lo:
            continue
        cut = int(row_pos[lo:hi].max().item()) + 1
        outs.append(F.scaled_dot_product_attention(
            q[:, :, lo:hi, :], k[:, :, :cut, :], v[:, :, :cut, :],
            attn_mask=allow[..., lo:hi, :cut],
        ))
    return torch.cat(outs, dim=2)


def _single_ms(fn):
    """Time ONE call with no warm-up (for first-call plan-build measurement)."""
    torch.cuda.synchronize()
    st = torch.cuda.Event(enable_timing=True)
    en = torch.cuda.Event(enable_timing=True)
    st.record()
    fn()
    en.record()
    torch.cuda.synchronize()
    return st.elapsed_time(en)


def _time_ms(fn, repeats):
    fn()
    torch.cuda.synchronize()
    st = torch.cuda.Event(enable_timing=True)
    en = torch.cuda.Event(enable_timing=True)
    st.record()
    for _ in range(repeats):
        fn()
    en.record()
    torch.cuda.synchronize()
    return st.elapsed_time(en) / repeats


def _with_backend(backend, fn):
    if backend is None:
        return fn()
    with sdpa_kernel([backend]):
        return fn()


def summarize_sweep(rows):
    """First-call / second-call plan-build stats from the sweep rows."""
    first = [r["first_ms"] for r in rows]
    second = [r["second_ms"] for r in rows]
    return {
        "n": len(rows),
        "first_ms_min": min(first),
        "first_ms_median": statistics.median(first),
        "first_ms_max": max(first),
        "second_ms_median": statistics.median(second),
    }


def run(args) -> dict:
    if not torch.cuda.is_available():
        raise SystemExit("attn_microbench.py needs CUDA")
    if sdpa_kernel is None or SDPBackend is None:
        raise SystemExit("torch without torch.nn.attention.sdpa_kernel")
    # 1) first-call sweep while the cuDNN state is fresh: one call per new
    #    (R, S) shape, timed with no warm-up, then a warmed call for comparison.
    sweep_rows = []
    for s_len in [int(x) for x in args.sweep_s.split(",") if x.strip()]:
        r_len = max(1, s_len - 2000)
        qq, kk, vv, aa, _ = make_inputs(args.h, r_len, s_len, args.d)
        f = lambda: F.scaled_dot_product_attention(qq, kk, vv, attn_mask=aa)
        first_ms = _single_ms(lambda: _with_backend(SDPBackend.CUDNN_ATTENTION, f))
        second_ms = _time_ms(lambda: _with_backend(SDPBackend.CUDNN_ATTENTION, f), 1)
        sweep_rows.append({"s": s_len, "r": r_len,
                           "first_ms": round(first_ms, 2), "second_ms": round(second_ms, 2)})
        print(f"S={s_len} R={r_len}: first {first_ms:.1f} ms, second {second_ms:.2f} ms",
              flush=True)

    # 2) the benchmark shape: backends, agreement, bucketing
    q, k, v, allow, row_pos = make_inputs(args.h, args.r, args.s, args.d)
    fn = lambda: F.scaled_dot_product_attention(q, k, v, attn_mask=allow)

    backends = {"default": _time_ms(fn, args.repeats)}
    for name, be in (("efficient", SDPBackend.EFFICIENT_ATTENTION),
                     ("cudnn", SDPBackend.CUDNN_ATTENTION),
                     ("math", SDPBackend.MATH)):
        backends[name] = round(_time_ms(lambda b=be: _with_backend(b, fn), args.repeats), 2)
    try:
        _with_backend(SDPBackend.FLASH_ATTENTION, fn)
        flash = "ran"
    except RuntimeError as e:
        flash = f"no kernel: {str(e).splitlines()[0][:80]}"

    with sdpa_kernel([SDPBackend.CUDNN_ATTENTION]):
        a = fn()
        b = fn()
    c = fn()  # default kernel, outside the cuDNN context
    ref = a
    diff = (b.float() - ref.float()).abs()
    agree = {
        "cudnn_max_abs_diff_two_calls": float(diff.max().item()),
        "cudnn_deterministic": bool(torch.equal(a, b)),
        "cudnn_vs_default_max_abs_diff": float((c.float() - ref.float()).abs().max().item()),
        "cudnn_vs_default_max_rel_diff": float(
            ((c.float() - ref.float()).abs().max() / ref.float().abs().max()).item()
        ),
    }
    bucketed = {}
    for nb in (4, 8):
        bucketed[str(nb)] = round(
            _time_ms(lambda n=nb: bucketed_attention(q, k, v, allow, row_pos, n),
                     args.repeats), 2)

    return {
        "shape": {"h": args.h, "r": args.r, "s": args.s, "d": args.d},
        "dtype": "bfloat16",
        "timing": "torch.cuda.Event, mean over repeats; one op per call",
        "backends_ms": backends,
        "flash": flash,
        "agreement": agree,
        "bucketed_ms": bucketed,
        "first_call_sweep": sweep_rows,
        "first_call_summary": summarize_sweep(sweep_rows),
    }


def main(argv=None) -> int:
    args = parse_args(argv)
    result = run(args)
    if args.out:
        outp = pathlib.Path(args.out)
        outp.parent.mkdir(parents=True, exist_ok=True)
        outp.write_text(json.dumps(result, indent=1) + "\n")
        print("wrote", outp)
    print("summary:", json.dumps({k: result[k] for k in
                                  ("backends_ms", "agreement", "bucketed_ms",
                                   "first_call_summary")}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
