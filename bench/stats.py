"""Paired statistics for the evaluation results (pure stdlib).

Every comparison here is paired: the difference between two modes is taken
within the same example, so example difficulty cancels out.  A mean paired
difference without its standard error is not a result; this module gives the
mean, its standard error, a t statistic and a percentile bootstrap interval.

The normal-approximation p-value is a convenience for reading a table; with
n = 150 the t distribution and the normal are close, and the bootstrap
interval is the one to quote.
"""

from __future__ import annotations

import math
import random
from typing import Sequence

__all__ = [
    "paired_diffs",
    "mean",
    "summarize",
    "bootstrap_ci",
    "normal_two_sided_p",
    "outcomes",
    "sign_test",
    "holm",
    "compare",
]


def paired_diffs(a: Sequence[float], b: Sequence[float]) -> list[float]:
    """Elementwise ``a - b``.  Raises if the paired sequences differ in length."""
    if len(a) != len(b):
        raise ValueError(f"paired samples differ in length: {len(a)} vs {len(b)}")
    if not a:
        raise ValueError("empty paired sample")
    return [float(x) - float(y) for x, y in zip(a, b)]


def mean(xs: Sequence[float]) -> float:
    if not xs:
        raise ValueError("empty sample")
    return sum(xs) / len(xs)


def summarize(diffs: Sequence[float]) -> dict:
    """Mean, standard error, t, and normal-approximation two-sided p of a
    paired difference sample.  ``se`` / ``t`` / ``p`` are ``None`` when
    n < 2; for a constant sample (SE = 0) ``se`` is 0.0 while ``t`` and
    ``p`` stay ``None``."""
    n = len(diffs)
    if n == 0:
        raise ValueError("empty sample")
    m = mean(diffs)
    out = {"n": n, "mean": m, "se": None, "t": None, "p": None}
    if n < 2:
        return out
    var = sum((d - m) ** 2 for d in diffs) / (n - 1)
    if var <= 1e-24:
        # A constant sample has variance 0 up to float rounding (mean(0.1,0.1,0.1)
        # is not exactly 0.1).  Treat it as exactly zero, not as a huge t.
        var = 0.0
    se = math.sqrt(var / n)
    out["se"] = se
    if se > 0:
        t = m / se
        out["t"] = t
        out["p"] = normal_two_sided_p(t)
    return out


def normal_two_sided_p(t: float) -> float:
    """Two-sided p under a normal approximation: erfc(|t| / sqrt(2))."""
    return math.erfc(abs(float(t)) / math.sqrt(2.0))


def bootstrap_ci(
    diffs: Sequence[float],
    n_boot: int = 2000,
    alpha: float = 0.05,
    seed: int = 0,
) -> tuple[float, float]:
    """Percentile bootstrap interval for the mean of ``diffs``.

    Deterministic for a given seed (``random.Random``).  Resamples with
    replacement ``n_boot`` times; returns the ``alpha/2`` and ``1-alpha/2``
    quantiles of the resampled means."""
    n = len(diffs)
    if n == 0:
        raise ValueError("empty sample")
    if n_boot < 1:
        raise ValueError("n_boot must be >= 1")
    if not (0.0 < alpha < 1.0):
        raise ValueError("alpha must be in (0, 1)")
    rng = random.Random(seed)
    vals = [float(d) for d in diffs]
    means = sorted(sum(rng.choices(vals, k=n)) / n for _ in range(n_boot))
    lo_idx = int(math.floor(alpha / 2 * (n_boot - 1)))
    hi_idx = int(math.floor((1 - alpha / 2) * (n_boot - 1)))
    return means[lo_idx], means[hi_idx]


def outcomes(diffs: Sequence[float]) -> dict:
    """Per-pair wins / losses / ties of a paired difference sample.

    A difference of exactly 0 is a tie (two modes produced the same score
    on that example)."""
    if not diffs:
        raise ValueError("empty sample")
    wins = sum(1 for d in diffs if d > 0)
    losses = sum(1 for d in diffs if d < 0)
    return {"wins": wins, "losses": losses, "ties": len(diffs) - wins - losses}


def sign_test(wins: int, losses: int) -> float:
    """Exact two-sided sign test over the non-tied pairs (binomial, p = 0.5).

    The mean paired difference can be driven by a few large values; the sign
    test asks instead whether wins and losses are balanced.  Returns 1.0 when
    there are no non-tied pairs."""
    if wins < 0 or losses < 0:
        raise ValueError("wins and losses must be >= 0")
    n = wins + losses
    if n == 0:
        return 1.0
    k = min(wins, losses)
    tail = sum(math.comb(n, i) for i in range(k + 1)) / (2 ** n)
    return min(1.0, 2.0 * tail)


def holm(pvals: Sequence[float | None]) -> list[float | None]:
    """Holm-Bonferroni adjusted p-values (family-wise error control).

    Same order as the input.  The m non-None p-values are sorted ascending;
    the i-th smallest (0-based) gets min(1, max_{j<=i} (m - j) * p_(j)) --
    the step-down monotone adjustment.  A None entry is passed through as
    None and does not count towards m.
    """
    idx = [(float(p), i) for i, p in enumerate(pvals) if p is not None]
    m = len(idx)
    out: list[float | None] = [None if p is None else 0.0 for p in pvals]
    order = sorted(range(m), key=lambda k: idx[k][0])
    running = 0.0
    for rank, k in enumerate(order):
        p, i = idx[k]
        adj = min(1.0, (m - rank) * p)
        running = max(running, adj)
        out[i] = running
    return out


def compare(
    a: Sequence[float],
    b: Sequence[float],
    n_boot: int = 2000,
    seed: int = 0,
) -> dict:
    """One paired comparison: summarizes ``a - b``, adds a bootstrap CI,
    the win / loss / tie counts and the exact sign-test p."""
    d = paired_diffs(a, b)
    out = summarize(d)
    lo, hi = bootstrap_ci(d, n_boot=n_boot, seed=seed)
    out["ci_low"] = lo
    out["ci_high"] = hi
    oc = outcomes(d)
    out.update(oc)
    out["sign_p"] = sign_test(oc["wins"], oc["losses"])
    return out
