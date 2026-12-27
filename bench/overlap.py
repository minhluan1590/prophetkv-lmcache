#!/usr/bin/env python3
"""Selection-set overlap between two modes of a stored result.

Reads a result JSON written by ``bench/run_eval.py --store-indices`` (each
example carries ``selected_indices`` for ``cacheblend`` / ``prophetkv``) and
reports, per example, how much the two selected token sets agree:

* Jaccard  ``|A ∩ B| / |A ∪ B|`` (the fraction of tokens both methods agree on);
* containment ``|A ∩ B| / min(|A|, |B|)``;
* the mean relative position (mean index / C) of each method's selected set.

Usage:

    python bench/overlap.py bench/results/musique_0.5b_n30_p02_indices.json
"""

from __future__ import annotations

import argparse
import json
import pathlib

__all__ = ["jaccard", "containment", "summarize", "main"]


def jaccard(a, b) -> float:
    """``|A ∩ B| / |A ∪ B|`` over two index collections (0.0 if both empty)."""
    sa, sb = set(int(x) for x in a), set(int(x) for x in b)
    if not sa and not sb:
        return 0.0
    return len(sa & sb) / len(sa | sb)


def containment(a, b) -> float:
    """``|A ∩ B| / min(|A|, |B|)`` (0.0 if either is empty)."""
    sa, sb = set(int(x) for x in a), set(int(x) for x in b)
    if not sa or not sb:
        return 0.0
    return len(sa & sb) / min(len(sa), len(sb))


def _mean_rel_pos(indices, c) -> float:
    if not indices or not c:
        return 0.0
    return sum(int(i) for i in indices) / (len(indices) * c)


def summarize(examples, a: str = "prophetkv", b: str = "cacheblend") -> dict:
    pairs = [
        r for r in examples
        if "selected_indices" in r.get("modes", {}).get(a, {})
        and "selected_indices" in r.get("modes", {}).get(b, {})
    ]
    if not pairs:
        raise ValueError(f"no examples with selected_indices for both {a} and {b}")
    n = len(pairs)
    out = {
        "n": n, "a": a, "b": b,
        "mean_jaccard": 0.0, "mean_containment": 0.0,
        "mean_rel_pos": {a: 0.0, b: 0.0},
        "mean_size": {a: 0.0, b: 0.0},
    }
    for r in pairs:
        ia = r["modes"][a]["selected_indices"]
        ib = r["modes"][b]["selected_indices"]
        out["mean_jaccard"] += jaccard(ia, ib)
        out["mean_containment"] += containment(ia, ib)
        for m, idx in ((a, ia), (b, ib)):
            out["mean_rel_pos"][m] += _mean_rel_pos(idx, r["C"])
            out["mean_size"][m] += len(idx)
    for k in ("mean_jaccard", "mean_containment"):
        out[k] /= n
    for m in (a, b):
        out["mean_rel_pos"][m] /= n
        out["mean_size"][m] /= n
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("result", help="result JSON with stored selected_indices")
    ap.add_argument("--a", default="prophetkv")
    ap.add_argument("--b", default="cacheblend")
    args = ap.parse_args(argv)
    data = json.loads(pathlib.Path(args.result).read_text())
    if isinstance(data, dict):
        ex, model = data.get("examples", []), data.get("model", "")
    else:
        ex, model = data, ""            # a plain list of example dicts
    s = summarize(ex, args.a, args.b)
    print(f"# {model} n={s['n']} "
          f"{s['a']} vs {s['b']}")
    print(f"mean Jaccard     {s['mean_jaccard']:.3f}")
    print(f"mean containment {s['mean_containment']:.3f}")
    for m in (s["a"], s["b"]):
        print(f"{m:12s} mean |T| {s['mean_size'][m]:.1f}  mean rel pos {s['mean_rel_pos'][m]:.3f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
