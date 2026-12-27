#!/usr/bin/env python3
"""Latency accounting from the timing fields already stored in a result JSON.

Usage (from the repo root):

    python bench/latency.py bench/results/musique_1.5b_n150_p02.json
    python bench/latency.py bench/results/musique_1.5b_n150_p02.json --json out.json

Every ``bench/run_eval.py`` result records three wall-clock fields per example
(seconds):

* ``chunks_sec`` — chunk prefill (``chunk_kv`` per chunk + ``assemble_context``),
  paid once per document set and shared by the reuse modes;
* ``modes[m].sec_mode`` — the prompt-side call of mode ``m`` (full prefill,
  naive, CacheBlend, ProphetKV);
* ``modes[m].sec_gen`` — the greedy decode after it (depends on how many tokens
  the mode produced, so it is not comparable across modes).

This script only reads those stored fields; it runs no model.  The numbers
are wall-clock times of the dense HuggingFace reference engine at batch 1
(``time.perf_counter``; CUDA work is asynchronous, so a wall clock around a
call can under-count GPU time).  They are relative numbers inside this engine,
not a serving latency — ``bench/timing.py`` holds the synchronised
``torch.cuda.Event`` timings, and ``docs/FINDINGS.md`` §4 the discussion.

The first example of a ``run_eval.py`` run is a cold start: its ``chunks_sec``
and the early modes' ``sec_mode`` carry the one-time CUDA kernel / allocator
warm-up (0.5B: ``chunks_sec`` 1.09 s on example 0 vs a 0.13 s median).  It is
skipped by default (``--warmup 1``); pass ``--warmup 0`` to include it.
"""

from __future__ import annotations

import argparse
import json
import math
import pathlib
import sys

MODES = ("full", "naive", "cacheblend", "prophetkv")


def percentile(values, q: float) -> float:
    """Linear-interpolated percentile for ``q`` in [0, 1] (numpy's default)."""
    xs = sorted(float(v) for v in values)
    if not xs:
        raise ValueError("percentile of an empty list")
    if not (0.0 <= q <= 1.0):
        raise ValueError("q must be in [0, 1]")
    pos = (len(xs) - 1) * q
    lo = int(math.floor(pos))
    hi = int(math.ceil(pos))
    if lo == hi:
        return xs[lo]
    return xs[lo] + (xs[hi] - xs[lo]) * (pos - lo)


def _mean(xs) -> float:
    return sum(xs) / len(xs)


def account(data: dict, warmup: int = 1) -> dict:
    """Compute the latency accounting dict from one stored result JSON.

    ``warmup`` leading examples are dropped as cold-start (default 1; pass 0
    to include them).
    """
    examples = data.get("examples") or []
    if not examples:
        raise ValueError("result has no examples")
    if warmup < 0:
        raise ValueError("warmup must be >= 0")
    if warmup >= len(examples):
        raise ValueError(
            f"warmup={warmup} leaves no examples of {len(examples)}"
        )
    examples = examples[warmup:]

    modes_out = []
    for m in MODES:
        vals, gens = [], []
        for r in examples:
            rec = r.get("modes", {}).get(m)
            if rec is None or "sec_mode" not in rec:
                continue
            vals.append(float(rec["sec_mode"]))
            if "sec_gen" in rec:
                gens.append(float(rec["sec_gen"]))
        if not vals:
            continue
        gen_mean = _mean(gens) if gens else None
        modes_out.append({
            "mode": m,
            "n": len(vals),
            "sec_mode_mean": _mean(vals),
            "sec_mode_median": percentile(vals, 0.5),
            "sec_mode_p90": percentile(vals, 0.9),
            "sec_gen_mean": gen_mean,
            "sec_total_mean": _mean(vals) + (gen_mean if gen_mean is not None else 0.0),
        })
    if not modes_out:
        raise ValueError("no sec_mode fields found in the result")

    full = next((r for r in modes_out if r["mode"] == "full"), None)
    full_mean = full["sec_mode_mean"] if full else None
    for r in modes_out:
        r["ratio_to_full"] = (r["sec_mode_mean"] / full_mean) if full_mean else None
        total = r["sec_total_mean"]
        r["mode_share_of_total"] = (r["sec_mode_mean"] / total) if total > 0 else None

    chunks = [float(r["chunks_sec"]) for r in examples if "chunks_sec" in r]
    chunks_out = None
    if chunks:
        chunks_out = {
            "n": len(chunks),
            "mean": _mean(chunks),
            "median": percentile(chunks, 0.5),
            "p90": percentile(chunks, 0.9),
            "ratio_to_full_sec_mode": (_mean(chunks) / full_mean) if full_mean else None,
        }

    # Break-even number of queries per document set: the chunk cache is built
    # once (chunks mean) and each query pays the mode's sec_mode instead of
    # the full prefill; R* = chunks / (full - mode), only when mode < full.
    breakeven = {}
    if chunks_out is not None and full_mean is not None:
        for r in modes_out:
            if r["mode"] == "full":
                continue
            saving = full_mean - r["sec_mode_mean"]
            breakeven[r["mode"]] = (chunks_out["mean"] / saving) if saving > 0 else None

    return {
        "model": data.get("model"),
        "n": len(examples),
        "warmup_skipped": warmup,
        "modes": modes_out,
        "chunks": chunks_out,
        "breakeven_queries": breakeven,
    }


def fmt(x, nd=4) -> str:
    if x is None:
        return "-"
    return f"{x:.{nd}f}"


def print_markdown(acc: dict) -> None:
    print(f"# Latency accounting — {acc['model']}, n={acc['n']}")
    if acc.get("warmup_skipped"):
        print(f"Warm-up: skipped first {acc['warmup_skipped']} example(s) (cold start).")
    print("Stored wall-clock fields (sec_mode, sec_gen, chunks_sec); no model run.")
    print("HF dense reference engine, batch 1 — relative numbers, not serving latency.")
    print()
    print("| mode | sec_mode mean s | median s | p90 s | vs full | sec_gen mean s | mode+gen mean s |")
    print("|---|---:|---:|---:|---:|---:|---:|")
    for r in acc["modes"]:
        ratio = "-" if r["ratio_to_full"] is None else f"{r['ratio_to_full']:.2f}x"
        print(f"| {r['mode']} | {fmt(r['sec_mode_mean'])} | {fmt(r['sec_mode_median'])} | "
              f"{fmt(r['sec_mode_p90'])} | {ratio} | {fmt(r['sec_gen_mean'])} | "
              f"{fmt(r['sec_total_mean'])} |")
    print()
    ch = acc["chunks"]
    if ch is not None:
        ratio = ch["ratio_to_full_sec_mode"]
        rs = "-" if ratio is None else f"{ratio:.2f}x the full sec_mode"
        print(f"Chunk prefill (one-time per document set, shared by reuse modes): "
              f"mean {fmt(ch['mean'])} s, median {fmt(ch['median'])} s, p90 {fmt(ch['p90'])} s ({rs}).")
    be = acc["breakeven_queries"]
    if be:
        parts = []
        for m, v in be.items():
            parts.append(f"{m} " + ("never (not faster than full here)" if v is None else f"{v:.1f}"))
        print("Break-even queries per document set, R* = chunks_mean / (full − mode): " + "; ".join(parts) + ".")
    print()
    print("sec_gen is the greedy decode after each mode and depends on how many tokens that mode "
          "produced; it is not a like-for-like comparison.")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("result", help="path to a bench/results/*.json file")
    ap.add_argument("--json", default="", help="optional path to write the accounting as JSON")
    ap.add_argument("--warmup", type=int, default=1,
                    help="leading examples to drop as cold-start (default 1; 0 = keep all)")
    args = ap.parse_args(argv)

    data = json.loads(pathlib.Path(args.result).read_text())
    acc = account(data, warmup=args.warmup)
    print_markdown(acc)
    if args.json:
        pathlib.Path(args.json).write_text(json.dumps(acc, indent=1) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
