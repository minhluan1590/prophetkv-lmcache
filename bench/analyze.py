#!/usr/bin/env python3
"""Summarise a stored evaluation result: per-mode table + paired comparisons.

Usage (from the repo root):

    python bench/analyze.py bench/results/musique_3b_n150_p02_cudnn.json
    python bench/analyze.py bench/results/musique_3b_n150_p02_cudnn.json --metric em

Prints a markdown table of mean F1 / EM per mode and the paired differences
(mean, standard error, t, normal-approx p, 95% percentile bootstrap CI) that
``bench/stats.py`` computes.  Numbers printed here are the ones the README and
docs quote; nothing is recomputed from memory.
"""

from __future__ import annotations

import argparse
import json
import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from bench.stats import compare  # noqa: E402

MODES = ("full", "naive", "cacheblend", "prophetkv")
PAIRS = (
    ("prophetkv", "naive"),
    ("cacheblend", "naive"),
    ("prophetkv", "cacheblend"),
    ("prophetkv", "full"),
    ("cacheblend", "full"),
)


def mode_values(examples: list[dict], mode: str, metric: str) -> list[float]:
    return [float(r["modes"][mode][metric]) for r in examples]


def summarize_modes(examples: list[dict]) -> list[dict]:
    rows = []
    for m in MODES:
        present = [r for r in examples if m in r.get("modes", {})]
        if not present:
            continue
        rows.append(
            {
                "mode": m,
                "n": len(present),
                "f1": sum(r["modes"][m]["f1"] for r in present) / len(present),
                "em": sum(r["modes"][m]["em"] for r in present) / len(present),
                "selected": (
                    sum(r["modes"][m].get("selected") or 0 for r in present) / len(present)
                    if m in ("cacheblend", "prophetkv")
                    else None
                ),
            }
        )
    return rows


def paired_table(examples: list[dict], metric: str, n_boot: int) -> list[dict]:
    rows = []
    for a, b in PAIRS:
        both = [r for r in examples if a in r.get("modes", {}) and b in r.get("modes", {})]
        if not both:
            continue
        res = compare(
            mode_values(both, a, metric),
            mode_values(both, b, metric),
            n_boot=n_boot,
        )
        rows.append({"a": a, "b": b, **res})
    return rows


def fmt(x, nd=3) -> str:
    if x is None:
        return "-"
    return f"{x:.{nd}f}"


def print_markdown(summary: list[dict], pairs: list[dict], metric: str, meta: dict) -> None:
    print(f"# {meta.get('model')} — {meta.get('dataset')} — n={meta.get('n')} "
          f"p={meta.get('p')} check_layer={meta.get('check_layer')}")
    print()
    print("| mode | F1 | EM | mean selected |")
    print("|---|---:|---:|---:|")
    for r in summary:
        print(f"| {r['mode']} | {fmt(r['f1'])} | {fmt(r['em'])} | "
              f"{'-' if r['selected'] is None else int(round(r['selected']))} |")
    print()
    print(f"Paired differences ({metric}), mean ± SE, t, p (normal approx), "
          f"95% bootstrap CI, win/loss/tie and exact sign-test p:")
    print()
    print("| comparison | Δ | SE | t | p | 95% CI | W/L/T | sign p |")
    print("|---|---:|---:|---:|---:|---|---:|---:|")
    for r in pairs:
        print(f"| {r['a']} − {r['b']} | {r['mean']:+.4f} | {fmt(r['se'], 4)} | "
              f"{fmt(r['t'], 2)} | {fmt(r['p'], 3)} | "
              f"[{r['ci_low']:+.4f}, {r['ci_high']:+.4f}] | "
              f"{r['wins']}/{r['losses']}/{r['ties']} | {fmt(r['sign_p'], 3)} |")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("result", help="path to a bench/results/*.json file")
    ap.add_argument("--metric", default="f1", choices=["f1", "em"])
    ap.add_argument("--n-boot", type=int, default=2000)
    ap.add_argument("--json", default="", help="optional path to write the tables as JSON")
    args = ap.parse_args(argv)

    data = json.loads(pathlib.Path(args.result).read_text())
    examples = data["examples"]
    if not examples:
        raise SystemExit("no examples in result file")
    summary = summarize_modes(examples)
    pairs = paired_table(examples, args.metric, args.n_boot)
    meta = {k: data.get(k) for k in ("model", "dataset", "n", "p", "check_layer")}
    print_markdown(summary, pairs, args.metric, meta)
    if args.json:
        pathlib.Path(args.json).write_text(
            json.dumps({"meta": meta, "modes": summary, "paired": pairs}, indent=1)
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
