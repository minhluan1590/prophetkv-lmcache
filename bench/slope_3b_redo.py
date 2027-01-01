#!/usr/bin/env python3
"""3B Stage II breakdown redo at p = 0.02 / 0.2 / 0.5: does the round-52 3B
disagreement replicate? (pure Python, CPU).

Usage (from the repo root, CPU):

    python bench/slope_3b_redo.py --out bench/results/slope_3b_redo.json

Reads, per series, the three 3B Stage II breakdown runs (Musique example 0,
``--masked-attention cudnn``, 36 layers):

* ``sweep``  ``stage2_breakdown_3b_example0_p{p}_cudnn_sweep.json`` -- round
  52 (2 warm-ups, 10 repeats, p = 0.02 / 0.2 / 0.5 in that order);
* ``redo``   ``stage2_breakdown_3b_example0_p{p}_cudnn_redo.json`` -- round
  53, same settings, reverse p order (0.5 / 0.2 / 0.02);
* ``r20``    ``stage2_breakdown_3b_example0_p{p}_cudnn_r20.json`` -- round
  53, longer (4 warm-ups, 20 repeats, forward p order).

For each series it reports the same quantities as ``bench/slope_decomp.py``
in ms per 1,000 selected tokens: range slopes of every stage, of the replica
total and of the engine's own ``_partial_forward``, their within-run standard
errors (sd / sqrt(n) of the per-repeat samples, two endpoint runs combined in
quadrature, over dn), the high-minus-low jumps and the jump standard errors
(the p = 0.2 run is shared by both ranges, so its variance enters the jump
once with the combined weight 1 / dn_low + 1 / dn_high).

It also stores the same slopes and jumps from the per-repeat medians
(``median_slopes``, ``median_jumps_high_minus_low``; the robustness view
against single-repeat load spikes) and a drift diagnostic per (series, p):
the mean of the first and of the second half of the per-repeat samples of
``replica_total`` and ``engine_partial`` and the largest sample, which
shows how much a run moved inside itself and how big its spikes were.

No GPU and no timing here; every number is arithmetic on the stored JSONs.
"""
from __future__ import annotations

import argparse
import json
import math
import pathlib
import statistics
import sys

ROOT = pathlib.Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from bench import cost_model as cm  # noqa: E402

MODEL = "Qwen/Qwen2.5-3B-Instruct"
TAG = "3b"
LAYERS = 36
PBREAK = (0.02, 0.2, 0.5)
SEGMENTS = ("setup", "qkv_rope", "kv_scatter", "attention", "o_proj", "mlp", "lm_head")
SERIES = {
    "sweep": {"suffix": "cudnn_sweep", "warmups": 2, "repeats": 10},
    "redo": {"suffix": "cudnn_redo", "warmups": 2, "repeats": 10},
    "r20": {"suffix": "cudnn_r20", "warmups": 4, "repeats": 20},
}
JUMP_KEYS = ("replica_total", "engine_partial", "attention", "mlp", "qkv_rope", "o_proj")
RANGES = {"low": (0.02, 0.2), "high": (0.2, 0.5)}


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--res-dir", default=str(ROOT / "bench" / "results"))
    ap.add_argument("--out", default="")
    return ap.parse_args(argv)


def _rel(path: pathlib.Path) -> str:
    try:
        return str(path.resolve().relative_to(ROOT))
    except ValueError:
        return str(path)


def _load(path: pathlib.Path) -> dict:
    try:
        with open(path) as f:
            return json.load(f)
    except FileNotFoundError as e:
        raise FileNotFoundError(f"missing input file: {_rel(path)}") from e


def _same_p(value, p) -> bool:
    """True when a stored p equals p; a missing or non-numeric value is not equal."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return False
    return abs(float(value) - p) <= 1e-12


def _se(xs):
    return statistics.stdev(xs) / math.sqrt(len(xs))


def _r2(x):
    return round(x, 2)


def series_points(res_dir: pathlib.Path, suffix: str, warmups: int, repeats: int,
                  model: str = MODEL, tag: str = TAG, layers: int = LAYERS):
    pts = []
    for p in PBREAK:
        fn = res_dir / f"stage2_breakdown_{tag}_example0_p{p:g}_{suffix}.json"
        d = _load(fn)
        meta = (d.get("model"), d.get("masked_attention"), d.get("warmups"), d.get("repeats"),
                d.get("index"))
        if meta != (model, "cudnn", warmups, repeats, 0):
            raise ValueError(f"{fn.name}: unexpected metadata {meta}")
        if not _same_p(d.get("p"), p):
            raise ValueError(f"{fn.name}: p {d.get('p')!r} != {p}")
        if not d.get("replica_logits_equal") or d.get("replica_max_abs_diff") != 0.0:
            raise ValueError(f"{fn.name}: replica logits not equal to the engine")
        if d.get("n_layers") != layers:
            raise ValueError(f"{fn.name}: n_layers {d.get('n_layers')!r} != {layers}")
        pts.append((p, fn, d))
    Cs = {d["C"] for _, _, d in pts}
    Qs = {d["Q"] for _, _, d in pts}
    if len(Cs) != 1 or len(Qs) != 1:
        raise ValueError("breakdown runs differ in C/Q")
    datasets = {d.get("dataset") for _, _, d in pts}
    if len(datasets) != 1:
        raise ValueError(f"breakdown runs name different datasets: {sorted(datasets)}")
    return pts


def analyze_series(res_dir: pathlib.Path, suffix: str, warmups: int, repeats: int,
                   model: str = MODEL, tag: str = TAG, layers: int = LAYERS) -> dict:
    pts = series_points(res_dir, suffix, warmups, repeats, model=model, tag=tag, layers=layers)
    bpt = {p: d for p, _, d in pts}
    n = {p: cm.top_p_count(pts[0][2]["C"], p) for p in PBREAK}
    for p, _, d in pts:
        if d["n_selected"] != n[p]:
            raise ValueError(f"p={p}: n_selected {d['n_selected']} != {n[p]}")
    dn = {k: (n[b] - n[a]) / 1000.0 for k, (a, b) in RANGES.items()}

    def mean(p, s):
        d = bpt[p]
        if s == "replica_total":
            return d["replica_total"]["mean_ms"]
        if s == "engine_partial":
            return d["engine_partial"]["mean_ms"]
        return d["summary"][s]["mean_ms"]

    def median(p, s):
        d = bpt[p]
        if s == "replica_total":
            return d["replica_total"]["median_ms"]
        if s == "engine_partial":
            return d["engine_partial"]["median_ms"]
        return d["summary"][s]["median_ms"]

    def samples(p, s):
        d = bpt[p]
        if s == "replica_total":
            return d["replica_total_samples_ms"]
        if s == "engine_partial":
            return d["engine_partial_samples_ms"]
        return d["samples_ms"][s]

    keys = ("replica_total", "engine_partial") + SEGMENTS
    slopes = {}
    for k, (a, b) in RANGES.items():
        slopes[k] = {s: (mean(b, s) - mean(a, s)) / dn[k] for s in keys}
    # Median-based slopes and jumps: robustness view against per-repeat spikes
    # (the machine's load spikes hit single repeats, e.g. one 88 ms qkv_rope
    # repeat in r20 p = 0.2 against an 18.29 ms segment median).
    median_slopes = {k: {s: (median(b, s) - median(a, s)) / dn[k] for s in keys}
                     for k, (a, b) in RANGES.items()}
    # Slope SE for every key that has per-repeat samples (replica_total, the
    # segments, and engine_partial from its own samples).
    slope_se = {}
    for k, (a, b) in RANGES.items():
        slope_se[k] = {s: math.sqrt(_se(samples(a, s)) ** 2 + _se(samples(b, s)) ** 2) / dn[k]
                       for s in ("replica_total",) + SEGMENTS}
        slope_se[k]["engine_partial"] = math.sqrt(
            _se(samples(a, "engine_partial")) ** 2 + _se(samples(b, "engine_partial")) ** 2) / dn[k]
    jumps = {s: slopes["high"][s] - slopes["low"][s] for s in keys}
    jump_se = {}
    for s in JUMP_KEYS:
        jump_se[s] = math.sqrt(
            (_se(samples(0.02, s)) / dn["low"]) ** 2
            + (_se(samples(0.2, s)) * (1.0 / dn["low"] + 1.0 / dn["high"])) ** 2
            + (_se(samples(0.5, s)) / dn["high"]) ** 2)

    drift = {}
    for p, _, d in pts:
        for s, xs in (("replica_total", d["replica_total_samples_ms"]),
                      ("engine_partial", d["engine_partial_samples_ms"])):
            h = len(xs) // 2
            drift.setdefault(f"{p:g}", {})[s] = {
                "first_half_mean_ms": _r2(statistics.fmean(xs[:h])),
                "second_half_mean_ms": _r2(statistics.fmean(xs[h:])),
                "max_ms": max(xs),
            }

    return {
        "files": [_rel(fn) for _, fn, _ in pts],
        "C": pts[0][2]["C"], "Q": pts[0][2]["Q"],
        "warmups": warmups, "repeats": repeats,
        "points": [{"p": p, "selected": d["n_selected"],
                    "replica_total_ms": d["replica_total"]["mean_ms"],
                    "engine_partial_ms": d["engine_partial"]["mean_ms"],
                    "segments": {s: d["summary"][s]["mean_ms"] for s in SEGMENTS}}
                   for p, _, d in pts],
        "slopes": {k: {s: _r2(v) for s, v in slopes[k].items()} for k in RANGES},
        "slope_se": {k: {s: _r2(v) for s, v in slope_se[k].items()} for k in RANGES},
        "jumps_high_minus_low": {s: _r2(v) for s, v in jumps.items()},
        "jump_se": {s: _r2(v) for s, v in jump_se.items()},
        "median_slopes": {k: {s: _r2(v) for s, v in median_slopes[k].items()} for k in RANGES},
        "median_jumps_high_minus_low": {
            s: _r2(median_slopes["high"][s] - median_slopes["low"][s]) for s in keys},
        "drift": drift,
    }


def replica_jump_se(res_dir: pathlib.Path, suffix: str, warmups: int, repeats: int,
                    model: str = MODEL, tag: str = TAG, layers: int = LAYERS) -> float:
    """Unrounded replica-total jump SE of a series (the ``analyze_series`` formula).

    ``analyze_series`` stores its jump SEs rounded to 2 dp.  A caller that
    combines this SE in quadrature with another one (the whole-call timing
    jump SE) needs the unrounded value: squaring the rounded 1.43 instead of
    1.4255 moves one stored difference SE from 3.07 to 3.08.
    """
    pts = series_points(res_dir, suffix, warmups, repeats, model=model, tag=tag, layers=layers)
    bpt = {p: d for p, _, d in pts}
    n = {p: cm.top_p_count(pts[0][2]["C"], p) for p in PBREAK}
    for p, _, d in pts:
        if d["n_selected"] != n[p]:
            raise ValueError(f"p={p}: n_selected {d['n_selected']} != {n[p]}")
    dn = {k: (n[b] - n[a]) / 1000.0 for k, (a, b) in RANGES.items()}
    return math.sqrt(
        (_se(bpt[0.02]["replica_total_samples_ms"]) / dn["low"]) ** 2
        + (_se(bpt[0.2]["replica_total_samples_ms"]) * (1.0 / dn["low"] + 1.0 / dn["high"])) ** 2
        + (_se(bpt[0.5]["replica_total_samples_ms"]) / dn["high"]) ** 2)


def build(res_dir: pathlib.Path) -> dict:
    out = {}
    for name, cfg in SERIES.items():
        out[name] = analyze_series(res_dir, cfg["suffix"], cfg["warmups"], cfg["repeats"])
    first = out["sweep"]
    return {
        "tool": "bench/slope_3b_redo.py",
        "model": MODEL, "index": 0, "layers": LAYERS,
        "C": first["C"], "Q": first["Q"],
        "ranges": {"low": [0.02, 0.2], "high": [0.2, 0.5]},
        "series": out,
    }


def main(argv=None) -> int:
    args = parse_args(argv)
    res = build(pathlib.Path(args.res_dir))
    for name, s in res["series"].items():
        print(f"== {name} w={s['warmups']} r={s['repeats']} jumps: "
              f"{ {k: s['jumps_high_minus_low'][k] for k in ('replica_total', 'engine_partial', 'attention', 'mlp')} }")
    if args.out:
        outp = pathlib.Path(args.out)
        outp.parent.mkdir(parents=True, exist_ok=True)
        outp.write_text(json.dumps(res, indent=1))
        print("wrote", outp)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
