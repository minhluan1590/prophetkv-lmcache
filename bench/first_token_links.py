#!/usr/bin/env python3
"""Link first-token probe statistics to per-example F1 differences.

Takes a first-token probe result (``bench/first_token_probe.py``) and a
greedy-eval result (``bench/run_eval.py``) over the same examples and asks
whether the probe's first-token statistics track the per-example F1
difference between two modes: the Pearson / rank correlation between
``dF1 = F1_a - F1_b`` and ``dgold = gold_prob_a - gold_prob_b``, and the
mean dF1 for examples where the two modes pick the same top-1 token id
(``agree``) versus different ones.

Usage (from the repo root):

    python bench/first_token_links.py \
        --probe bench/results/first_token_1.5b_n150_p02.json \
        --eval bench/results/musique_1.5b_n150_p02_cudnn.json \
        --out bench/results/first_token_links_1.5b_raw.json
"""

from __future__ import annotations

import argparse
import json
import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from bench.first_token_probe import PAIRS  # noqa: E402


def pearson(xs: list[float], ys: list[float]) -> float | None:
    """Pearson correlation; None when either series has zero variance."""
    n = len(xs)
    if n < 2 or n != len(ys):
        return None
    mx = sum(xs) / n
    my = sum(ys) / n
    sxy = sum((x - mx) * (y - my) for x, y in zip(xs, ys))
    sxx = sum((x - mx) ** 2 for x in xs)
    syy = sum((y - my) ** 2 for y in ys)
    if sxx == 0 or syy == 0:
        return None
    return sxy / (sxx * syy) ** 0.5


def _ranks(xs: list[float]) -> list[float]:
    """Average ranks (ties share the mean of their positions)."""
    order = sorted(range(len(xs)), key=lambda i: xs[i])
    ranks = [0.0] * len(xs)
    i = 0
    while i < len(order):
        j = i
        while j + 1 < len(order) and xs[order[j + 1]] == xs[order[i]]:
            j += 1
        avg = (i + j) / 2.0 + 1.0
        for k in range(i, j + 1):
            ranks[order[k]] = avg
        i = j + 1
    return ranks


def spearman(xs: list[float], ys: list[float]) -> float | None:
    """Spearman rank correlation (Pearson on average ranks)."""
    if len(xs) < 2 or len(xs) != len(ys):
        return None
    return pearson(_ranks(xs), _ranks(ys))


def pair_rows(probe_examples: list[dict], eval_examples: list[dict], a: str, b: str) -> list[dict]:
    """Per-example rows for the pair (a, b) where both probe records exist."""
    rows = []
    for p, e in zip(probe_examples, eval_examples):
        if p.get("index", 0) != e.get("index", 0):
            continue
        if a not in p.get("modes", {}) or b not in p.get("modes", {}):
            continue
        if a not in e.get("modes", {}) or b not in e.get("modes", {}):
            continue
        ga = p["modes"][a].get("gold_prob")
        gb = p["modes"][b].get("gold_prob")
        if ga is None or gb is None:
            continue
        fa = float(e["modes"][a]["f1"])
        fb = float(e["modes"][b]["f1"])
        rows.append({
            "index": p.get("index"),
            "dF1": fa - fb,
            "dgold": float(ga) - float(gb),
            "agree": p["modes"][a]["top1"] == p["modes"][b]["top1"],
        })
    return rows


def _mean(xs):
    return sum(xs) / len(xs) if xs else None


def summarize_pair(rows: list[dict]) -> dict:
    df1 = [r["dF1"] for r in rows]
    dg = [r["dgold"] for r in rows]
    agree = [r["dF1"] for r in rows if r["agree"]]
    differ = [r["dF1"] for r in rows if not r["agree"]]
    return {
        "n": len(rows),
        "pearson_dF1_dgold": pearson(df1, dg),
        "spearman_dF1_dgold": spearman(df1, dg),
        "mean_dF1": _mean(df1),
        "n_agree": len(agree),
        "mean_dF1_top1_agree": _mean(agree),
        "n_differ": len(differ),
        "mean_dF1_top1_differ": _mean(differ),
    }


def _r(x, nd=3):
    return None if x is None else round(x, nd)


def table(probe_examples: list[dict], eval_examples: list[dict]) -> dict:
    """Summary for every pair in PAIRS where both modes exist."""
    out = {}
    for a, b in PAIRS:
        rows = pair_rows(probe_examples, eval_examples, a, b)
        if rows:
            s = summarize_pair(rows)
            out[f"{a} vs {b}"] = {
                "n": s["n"],
                "pearson_dF1_dgold": _r(s["pearson_dF1_dgold"]),
                "spearman_dF1_dgold": _r(s["spearman_dF1_dgold"]),
                "mean_dF1": _r(s["mean_dF1"], 4),
                "n_agree": s["n_agree"],
                "mean_dF1_top1_agree": _r(s["mean_dF1_top1_agree"], 4),
                "n_differ": s["n_differ"],
                "mean_dF1_top1_differ": _r(s["mean_dF1_top1_differ"], 4),
            }
    return out


def print_report(t: dict) -> None:
    print("| pair | n | pearson(dF1, dgold) | spearman | dF1 (top-1 agree) | dF1 (top-1 differ) |")
    print("|---|---:|---:|---:|---:|---:|")
    for k, v in t.items():
        ag = (f"{v['mean_dF1_top1_agree']:+.4f} (n={v['n_agree']})"
              if v["mean_dF1_top1_agree"] is not None else "-")
        df = (f"{v['mean_dF1_top1_differ']:+.4f} (n={v['n_differ']})"
              if v["mean_dF1_top1_differ"] is not None else "-")
        print(f"| {k} | {v['n']} | {v['pearson_dF1_dgold']} | {v['spearman_dF1_dgold']} | {ag} | {df} |")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--probe", required=True)
    ap.add_argument("--eval", required=True)
    ap.add_argument("--out", default="")
    args = ap.parse_args(argv)
    probe = json.loads(pathlib.Path(args.probe).read_text())
    ev = json.loads(pathlib.Path(args.eval).read_text())
    t = table(probe["examples"], ev["examples"])
    print_report(t)
    if args.out:
        result = {"probe": args.probe, "eval": args.eval, "n": len(probe["examples"]),
                  "pairs": t}
        pathlib.Path(args.out).write_text(json.dumps(result, indent=1) + "\n")
        print("wrote", args.out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
