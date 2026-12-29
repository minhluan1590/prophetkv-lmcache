#!/usr/bin/env python3
"""Analytic compute accounting for the four procedures (pure Python).

For a prompt of ``C`` context tokens and ``Q`` query tokens over ``L`` layers
this counts two arithmetic quantities:

* ``rows``  — token-rows that go through a whole layer (attention + MLP);
* ``pairs`` — query-key attention pairs actually evaluated under the causal
  mask (a row at absolute position ``r`` sees ``r + 1`` columns).

These are the two costs that dominate prefill arithmetic.  The numbers are
deterministic arithmetic on ``(L, C, Q, p, check_layer)``: no timing, no GPU,
no claim about wall-clock (kernels and memory bandwidth decide that; the
timed run belongs to the engine and is recorded separately).

When the selected set ``T_p`` is not given, its positions are assumed
uniformly spread (mean position ``(C - 1) / 2``); pass ``selected`` (the
indices from an engine run) to compute the exact pair count, or ``mean_pos``
(the mean selected index, e.g. from ``bench/mask_position.py``) for
``n * (mean_pos + 1)`` pairs per layer.

Usage:

    python bench/cost_model.py --L 36 --C 5954 --Q 45 --p 0.2 --check-layer 1
"""

from __future__ import annotations

import argparse
import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from prophetkv.scoring import top_p_count  # noqa: E402

__all__ = [
    "full_cost",
    "naive_cost",
    "prophetkv_cost",
    "cacheblend_cost",
    "relative",
]


def _query_pairs(C: int, Q: int) -> int:
    """Pairs of the query rows over ``[context | query]``: query row ``j`` at
    position ``C + j`` sees ``C + j + 1`` columns."""
    return Q * C + Q * (Q + 1) // 2


def _selected_pairs(C: int, n: int, selected=None, mean_pos=None) -> float:
    """Sum over selected context rows of ``position + 1``.

    ``selected`` = explicit indices -> exact; ``mean_pos`` = the mean
    selected index (rounded or exact) -> ``n * (mean_pos + 1)``; neither ->
    uniform-spread assumption: the mean position of a uniformly chosen
    subset of size ``n`` is ``(C - 1) / 2``, so each row sees ``(C + 1) / 2``
    columns on average."""
    if selected is not None and mean_pos is not None:
        raise ValueError("pass selected or mean_pos, not both")
    if mean_pos is not None:
        mp = float(mean_pos)
        if not (0.0 <= mp <= C - 1):
            raise ValueError(f"mean_pos must be in [0, {C - 1}], got {mean_pos}")
        return n * (mp + 1.0)
    if selected is None:
        return n * (C + 1) / 2.0
    sel = [int(i) for i in selected]
    if len(sel) != n:
        raise ValueError(f"selected has {len(sel)} indices, expected {n}")
    if any(i < 0 or i >= C for i in sel):
        raise ValueError("selected index outside [0, C)")
    return float(sum(i + 1 for i in sel))


def full_cost(L: int, C: int, Q: int) -> dict:
    return {
        "rows": L * (C + Q),
        "pairs": L * ((C + Q) * (C + Q + 1) // 2),
    }


def naive_cost(L: int, C: int, Q: int) -> dict:
    """Query-only pass over the cached context (no recomputation)."""
    return {"rows": L * Q, "pairs": L * _query_pairs(C, Q)}


def prophetkv_cost(L: int, C: int, Q: int, p: float, selected=None, mean_pos=None) -> dict:
    """Stage I (query rows through all layers) + Stage II (``T_p`` + query
    rows through all layers)."""
    n = top_p_count(C, p)
    sel_pairs = _selected_pairs(C, n, selected, mean_pos)
    stage1_rows, stage1_pairs = L * Q, L * _query_pairs(C, Q)
    stage2_rows = L * (n + Q)
    stage2_pairs = L * (sel_pairs + _query_pairs(C, Q))
    return {
        "rows": stage1_rows + stage2_rows,
        "pairs": stage1_pairs + stage2_pairs,
        "stage1_rows": stage1_rows,
        "stage2_rows": stage2_rows,
    }


def cacheblend_cost(
    L: int, C: int, Q: int, recomp_ratio: float, check_layer: int = 1,
    selected=None, mean_pos=None,
) -> dict:
    """Layers ``0..check_layer-1`` run the full prompt; the check layer and
    every layer above it (``check_layer..L-1``, ``L - check_layer`` layers)
    run the selected rows ``T ∪ query`` only (as ``BlendEngine.cacheblend``
    does: the check layer computes its score over all tokens but attends on
    the selected rows)."""
    if not (0 <= check_layer < L):
        raise ValueError(f"check_layer must be in [0, {L - 1}], got {check_layer}")
    n = top_p_count(C, recomp_ratio)
    sel_pairs = _selected_pairs(C, n, selected, mean_pos)
    full_layers = check_layer
    partial_layers = L - check_layer
    rows = full_layers * (C + Q) + partial_layers * (n + Q)
    pairs = full_layers * ((C + Q) * (C + Q + 1) // 2) + partial_layers * (
        sel_pairs + _query_pairs(C, Q)
    )
    return {"rows": rows, "pairs": pairs}


def relative(cost: dict, full: dict) -> dict:
    return {
        "rows_frac": cost["rows"] / full["rows"],
        "pairs_frac": cost["pairs"] / full["pairs"],
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--L", type=int, default=36, help="layers (Qwen2.5-3B: 36)")
    ap.add_argument("--C", type=int, default=5954, help="context tokens (Musique median)")
    ap.add_argument("--Q", type=int, default=45, help="query tokens")
    ap.add_argument("--p", type=float, default=0.2, help="recompute ratio")
    ap.add_argument("--check-layer", type=int, default=1)
    args = ap.parse_args(argv)

    full = full_cost(args.L, args.C, args.Q)
    rows = [
        ("full prefill", full),
        ("naive reuse", naive_cost(args.L, args.C, args.Q)),
        ("ProphetKV", prophetkv_cost(args.L, args.C, args.Q, args.p)),
        ("CacheBlend", cacheblend_cost(args.L, args.C, args.Q, args.p, args.check_layer)),
    ]
    print(f"L={args.L} C={args.C} Q={args.Q} p={args.p} check_layer={args.check_layer}")
    print()
    print("| method | token-rows | rows / full | attn pairs | pairs / full |")
    print("|---|---:|---:|---:|---:|")
    for name, c in rows:
        r = relative(c, full)
        print(f"| {name} | {c['rows']:,} | {r['rows_frac']:.1%} | "
              f"{c['pairs']:,.0f} | {r['pairs_frac']:.1%} |")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
