#!/usr/bin/env python3
"""Statistical power of the paired F1 comparisons: MDE and required n.

A paired comparison on n examples has standard error SE = sd(d) / sqrt(n).
A two-sided test at alpha with power 1 - beta detects a true effect d when
|d| >= (z_{1-alpha/2} + z_{power}) * SE  (the minimum detectable effect, MDE).
When the observed difference is far below its MDE, "not significant" says
nothing about the size of the true effect: the comparison could not have
seen an effect that size with the n it had.

This tool reads a stored sweep table (``bench/sweep_table.py`` output, which
carries the paired SE against the full-prefill reference in every row) plus
the sweep result files it lists (to pair ProphetKV against CacheBlend at the
same p), and writes one row per comparison: n, mean, SE, the 80 %-power MDE
at this n, and the n that would be needed to detect the observed |mean| at
80 % power if the per-example SD stayed the same.

Pure stdlib (``statistics.NormalDist`` gives the normal quantiles).

Usage (from the repo root):

    python bench/power.py bench/results/sweep_1.5b_table.json \
        --out bench/results/power_1.5b.json
"""

from __future__ import annotations

import argparse
import json
import math
import pathlib
import sys
from statistics import NormalDist

ROOT = pathlib.Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from bench.stats import paired_diffs, summarize  # noqa: E402

DEFAULT_ALPHA = 0.05
DEFAULT_POWER = 0.8
PAIR_ORDER = {"cacheblend-full": 0, "prophetkv-full": 1, "prophetkv-cacheblend": 2}


def mde_factor(alpha: float = DEFAULT_ALPHA, power: float = DEFAULT_POWER) -> float:
    """(z_{1-alpha/2} + z_{power}) for a two-sided test (~2.80 at 0.05 / 0.8)."""
    if not (0 < alpha < 1) or not (0 < power < 1):
        raise ValueError("alpha and power must lie in (0, 1)")
    z = NormalDist()
    return z.inv_cdf(1 - alpha / 2) + z.inv_cdf(power)


def min_detectable_effect(se, alpha: float = DEFAULT_ALPHA,
                          power: float = DEFAULT_POWER):
    """Smallest true |effect| detected with the given power at this SE.

    The formula gives 0.0 for SE = 0; a zero-SE sample is degenerate and
    ``_row`` stores no MDE for it.  A negative SE raises ValueError.
    """
    if se is None:
        return None
    if se < 0:
        raise ValueError(f"standard error cannot be negative: {se}")
    return mde_factor(alpha, power) * se


def required_n(se, n, target, alpha: float = DEFAULT_ALPHA,
               power: float = DEFAULT_POWER):
    """Paired examples needed for the MDE to fall to ``target``.

    SE scales as 1/sqrt(N): SE_N = se * sqrt(n / N), so the condition
    ``factor * SE_N <= target`` gives N >= n * (factor * se / target)^2.
    Returns None when it cannot be computed (no SE, no positive target, n < 2).
    """
    if se is None or se <= 0 or target is None or target <= 0 or n < 2:
        return None
    return int(math.ceil(n * (mde_factor(alpha, power) * se / target) ** 2))


def _row(pair: str, p, n: int, mean, se, alpha: float, power: float) -> dict:
    # Round mean and SE first and derive from the rounded values, so the stored
    # row is reproducible from its own fields (required_n(se, n, |mean|) and
    # min_detectable_effect(se) equal the stored mde / n_req_obs).
    # SE 0 is a degenerate sample (every paired difference identical, e.g. the
    # p = 1.0 identity): it has no MDE and needs no sample size.
    mean_r = None if mean is None else round(mean, 4)
    se_r = None if se is None else round(se, 4)
    degenerate = se_r is None or se_r <= 0
    row = {
        "pair": pair,
        "p": p,
        "n": n,
        "mean": mean_r,
        "se": se_r,
        "mde": None if degenerate else round(min_detectable_effect(se_r, alpha, power), 4),
        "n_req_obs": None,
    }
    if mean_r is not None and not degenerate and abs(mean_r) > 1e-12:
        row["n_req_obs"] = required_n(se_r, n, abs(mean_r), alpha, power)
    return row


def power_rows(table: dict, sweep_files: list[dict],
               alpha: float = DEFAULT_ALPHA, power: float = DEFAULT_POWER) -> list[dict]:
    """One row per (p, pair).

    The vs-full rows come from the sweep table rows' own ``vs_full_se``;
    ProphetKV - CacheBlend is paired example by example inside each sweep
    file that carries both modes (a p = 1.0 file has ProphetKV only and
    contributes no such pair).  ``n`` in a row is the number of paired
    examples the SE was computed on (for vs-full rows: the table's n minus
    its ``vs_full_unpaired``).
    """
    rows = []
    for r in table["rows"]:
        # the SE was computed on the paired examples only: use that count
        n_paired = r["n"] - r.get("vs_full_unpaired", 0)
        rows.append(_row(f"{r['mode']}-full", r["p"], n_paired,
                         r.get("vs_full_df1"), r.get("vs_full_se"), alpha, power))
    for f in sweep_files:
        ex = f.get("examples") or []
        if not ex or not all("cacheblend" in e["modes"] and "prophetkv" in e["modes"]
                             for e in ex):
            continue
        a = [e["modes"]["prophetkv"]["f1"] for e in ex]
        b = [e["modes"]["cacheblend"]["f1"] for e in ex]
        s = summarize(paired_diffs(a, b))
        rows.append(_row("prophetkv-cacheblend", f["p"], s["n"], s["mean"], s["se"],
                         alpha, power))
    rows.sort(key=lambda x: (x["p"], PAIR_ORDER.get(x["pair"], 9)))
    return rows


def print_markdown(rows: list[dict]) -> None:
    print("| p | pair | n | mean | SE | MDE (80 % power) | n for observed effect |")
    print("|---:|---|---:|---:|---:|---:|---:|")
    for r in rows:
        mean = "-" if r["mean"] is None else f"{r['mean']:+.4f}"
        se = "-" if r["se"] is None else f"{r['se']:.4f}"
        mde = "-" if r["mde"] is None else f"{r['mde']:.4f}"
        nreq = "-" if r["n_req_obs"] is None else str(r["n_req_obs"])
        print(f"| {r['p']} | {r['pair']} | {r['n']} | {mean} | {se} | {mde} | {nreq} |")


def _resolve(path_str: str) -> pathlib.Path:
    p = pathlib.Path(path_str)
    return p if p.exists() or p.is_absolute() else ROOT / p


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("table", help="sweep table JSON written by bench/sweep_table.py")
    ap.add_argument("--out", default="", help="optional JSON path for the power rows")
    ap.add_argument("--alpha", type=float, default=DEFAULT_ALPHA)
    ap.add_argument("--power", type=float, default=DEFAULT_POWER)
    args = ap.parse_args(argv)
    table = json.loads(_resolve(args.table).read_text())
    files = [json.loads(_resolve(p).read_text()) for p in table.get("files", [])]
    rows = power_rows(table, files, alpha=args.alpha, power=args.power)
    print_markdown(rows)
    if args.out:
        pathlib.Path(args.out).write_text(json.dumps({
            "table": args.table, "alpha": args.alpha, "power": args.power,
            "rows": rows,
        }, indent=1) + "\n")
        print("wrote", args.out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
