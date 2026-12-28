#!/usr/bin/env python3
"""Paired analysis of a first-token probe result (bench/first_token_probe.py).

Usage (from the repo root):

    python bench/first_token_analyze.py bench/results/first_token_1.5b_n150_p02.json

Prints per-mode distribution statistics (mean top-1 probability, mean
entropy, top-1 == gold rate, mean gold probability, median gold rank) and,
for each pair of modes, the paired difference over examples of the gold
probability, the top-1 probability and the entropy: mean, SE, t,
normal-approx p, 95 % percentile bootstrap CI, W/L/T and the exact sign-test
p (bench/stats.py), plus the top-1 agreement rate.
"""

from __future__ import annotations

import argparse
import json
import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from bench.first_token_probe import PAIRS, summarize  # noqa: E402
from bench.stats import compare  # noqa: E402

METRICS = ("gold_prob", "top1_prob", "entropy")


def paired_metric(records: list[dict], a: str, b: str, field: str,
                  n_boot: int = 2000) -> dict | None:
    """compare() on ``field`` for examples where both modes have a value."""
    va, vb = [], []
    for r in records:
        x = r.get("modes", {}).get(a, {}).get(field)
        y = r.get("modes", {}).get(b, {}).get(field)
        if x is None or y is None:
            continue
        va.append(float(x))
        vb.append(float(y))
    if not va:
        return None
    res = compare(va, vb, n_boot=n_boot)
    res["n"] = len(va)
    return res


def table(records: list[dict], n_boot: int = 2000) -> dict:
    """Mode summary + per-pair metric comparisons + top-1 agreement."""
    s = summarize(records)
    metrics = {}
    for field in METRICS:
        rows = []
        for a, b in PAIRS:
            res = paired_metric(records, a, b, field, n_boot=n_boot)
            if res is not None:
                rows.append({"a": a, "b": b, **res})
        metrics[field] = rows
    return {"summary": s, "metrics": metrics}


def _fmt(x, nd=4) -> str:
    if x is None:
        return "-"
    return f"{x:.{nd}f}"


MINUS = "\u2212"
_LABEL = {"full": "full", "naive": "naive",
          "prophetkv": "ProphetKV", "cacheblend": "CacheBlend"}
_METRIC_LABEL = {"gold_prob": "gold prob", "top1_prob": "top-1 prob",
                 "entropy": "entropy"}


def _signed(x, nd) -> str:
    """Number with an explicit sign (+ or U+2212), rounded once from the float."""
    s = f"{abs(x):.{nd}f}"
    return (MINUS + s) if x < 0 else ("+" + s)


def _p(x) -> str:
    return "<0.001" if x < 0.0005 else f"{x:.3f}"


def findings_row(a: str, b: str, field: str, res: dict) -> list[str]:
    """Cells of one paired row as written in docs/FINDINGS.md.

    Four decimals (SE and Δ/CI), rounded once from the float; Δ and the CI
    bounds carry an explicit sign, a positive t has none (the house style of
    the FINDINGS tables, which were first written from print_report's 5-dp
    output).  ``print_report`` keeps its 5-dp, signed renderer for the CLI.
    ``field`` is the metric key, ``res`` one row of ``table()['metrics'][field]``.
    """
    return [
        f"{_LABEL[a]} {MINUS} {_LABEL[b]}", _METRIC_LABEL[field],
        _signed(res["mean"], 4), f"{res['se']:.4f}",
        f"{res['t']:.2f}".replace("-", MINUS), _p(res["p"]),
        f"[{_signed(res['ci_low'], 4)}, {_signed(res['ci_high'], 4)}]",
        f"{res['wins']}/{res['losses']}/{res['ties']}", _p(res["sign_p"]),
    ]


def findings_rows(records: list[dict], n_boot: int = 2000) -> list[str]:
    """The nine paired markdown table rows ('| a | b | ... |') of one probe."""
    t = table(records, n_boot=n_boot)
    out = []
    for field in METRICS:
        for row in t["metrics"][field]:
            out.append("| " + " | ".join(findings_row(row["a"], row["b"], field, row)) + " |")
    return out


def print_report(records: list[dict], n_boot: int = 2000) -> dict:
    t = table(records, n_boot=n_boot)
    s = t["summary"]
    print(f"# first-token probe — n={s['n']}")
    print()
    print("| mode | mean top1 prob | mean entropy | top1 = gold | mean gold prob | median gold rank |")
    print("|---|---:|---:|---:|---:|---:|")
    for m, row in s["modes"].items():
        print(f"| {m} | {_fmt(row['mean_top1_prob'], 3)} | {_fmt(row['mean_entropy'], 3)} | "
              f"{_fmt(row['top1_gold_hit_rate'], 3)} | {_fmt(row['mean_gold_prob'], 4)} | "
              f"{row['median_gold_rank'] if row['median_gold_rank'] is not None else '-'} |")
    print()
    print("| pair | top-1 agreement |")
    print("|---|---:|")
    for k, v in s["pairs"].items():
        print(f"| {k} | {_fmt(v['top1_agreement'], 3)} |")
    for field in METRICS:
        rows = t["metrics"][field]
        if not rows:
            continue
        print()
        print(f"Paired {field} differences (a − b), mean ± SE, t, p, 95% CI, W/L/T, sign p:")
        print()
        print("| comparison | n | Δ | SE | t | p | 95% CI | W/L/T | sign p |")
        print("|---|---:|---:|---:|---:|---:|---|---:|---:|")
        for r in rows:
            print(f"| {r['a']} − {r['b']} | {r['n']} | {r['mean']:+.5f} | {_fmt(r['se'], 5)} | "
                  f"{_fmt(r['t'], 2)} | {_fmt(r['p'], 3)} | "
                  f"[{r['ci_low']:+.5f}, {r['ci_high']:+.5f}] | "
                  f"{r['wins']}/{r['losses']}/{r['ties']} | {_fmt(r['sign_p'], 3)} |")
    return t


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("result", help="path to a first_token_probe.py JSON file")
    ap.add_argument("--n-boot", type=int, default=2000)
    ap.add_argument("--json", default="", help="optional path to write the tables as JSON")
    args = ap.parse_args(argv)
    data = json.loads(pathlib.Path(args.result).read_text())
    records = data["examples"]
    if not records:
        raise SystemExit("no examples in result file")
    t = print_report(records, n_boot=args.n_boot)
    if args.json:
        pathlib.Path(args.json).write_text(json.dumps(t, indent=1) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
