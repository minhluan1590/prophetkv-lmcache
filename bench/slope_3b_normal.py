#!/usr/bin/env python3
"""3B Stage II breakdown p-sweep in a normal-speed session: does the
same-session slope rise resolve at 3B on a quiet machine? (pure Python, CPU).

Usage (from the repo root, CPU):

    python bench/slope_3b_normal.py --out bench/results/slope_3b_normal.json

Reads:

* the three normal-speed 3B breakdown runs
  ``stage2_breakdown_3b_example0_p{0.02,0.2,0.5}_cudnn_normal.json``
  (Musique example 0, ``--masked-attention cudnn``, 2 warm-ups, 20 repeats,
  forward p order), analysed by ``analyze_series`` from
  ``bench/slope_3b_redo.py`` (same quantities as the loaded 3B series there:
  slopes, within-run SEs, high-minus-low jumps with the shared-run SE,
  median-based jumps, drift);
* the three same-session whole-call timing runs
  ``timing_3b_n1_p{0.02,0.2,0.5}_cudnn_normal.json`` (same settings), the
  whole-call slopes and jumps of CacheBlend and ProphetKV from their summary
  ``mean_ms``, and the difference to the breakdown replica total;
* the six stored normal-speed 3B timing files ``timing_3b_n1_p{p}.json``
  (auto kernel) for the normal-speed sweep's own slopes and rise, and the
  normal-speed mean full prefill that the session's full prefill is compared
  with;
* the three loaded 3B series stored in ``bench/results/slope_3b_redo.json``
  (copied as the comparison, not recomputed here).

The breakdown files carry their own ``timestamp`` and ``loadavg`` (recorded
by stage2_breakdown.py since this session); the timing files carry theirs as
before.  No GPU and no timing here; every number is arithmetic on the stored
JSONs.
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

from bench.cost_model import top_p_count  # noqa: E402
from bench.slope_3b_redo import (  # noqa: E402
    LAYERS, MODEL, PBREAK, RANGES, TAG, _load, _rel, _same_p, analyze_series, replica_jump_se)

PS6 = (0.02, 0.05, 0.1, 0.2, 0.3, 0.5)
RULES = ("cacheblend", "prophetkv")
CHECK_LAYER = 1
NORMAL_SUFFIX = "cudnn_normal"
NORMAL_WARMUPS = 2
NORMAL_REPEATS = 20
LOADED_SOURCE = "slope_3b_redo.json"
LOADED_SERIES = ("sweep", "redo", "r20")


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--res-dir", default=str(ROOT / "bench" / "results"))
    ap.add_argument("--out", default="")
    return ap.parse_args(argv)


def _r2(x):
    return round(x, 2)


def _sem(xs):
    return statistics.stdev(xs) / math.sqrt(len(xs))


def _breakdown_file(res_dir: pathlib.Path, p: float) -> pathlib.Path:
    return res_dir / f"stage2_breakdown_{TAG}_example0_p{p:g}_{NORMAL_SUFFIX}.json"


def timing_normal(res_dir: pathlib.Path, C: int, Q: int, dataset: str):
    """The three same-session whole-call timing runs (cuDNN forced)."""
    pts = []
    for p in PBREAK:
        fn = res_dir / f"timing_{TAG}_n1_p{p:g}_{NORMAL_SUFFIX}.json"
        d = _load(fn)
        meta = (d.get("model"), d.get("n"), d.get("start"), d.get("layout"),
                d.get("softmax_domain"), d.get("masked_attention"),
                d.get("check_layer"), d.get("warmups"), d.get("repeats"))
        want = (MODEL, 1, 0, "raw", "context", "cudnn", CHECK_LAYER,
                NORMAL_WARMUPS, NORMAL_REPEATS)
        if meta != want:
            raise ValueError(f"{fn.name}: unexpected metadata {meta}")
        if not _same_p(d.get("p"), p):
            raise ValueError(f"{fn.name}: p {d.get('p')!r} != {p}")
        if d.get("cudnn_masked") is not True:
            raise ValueError(f"{fn.name}: cudnn_masked {d.get('cudnn_masked')!r}")
        if d.get("dataset") != dataset:
            raise ValueError(f"{fn.name}: dataset {d.get('dataset')!r} != {dataset!r}")
        if len(d["examples"]) != 1:
            raise ValueError(f"{fn.name}: expected 1 example")
        ex = d["examples"][0]
        if ex.get("index") != 0:
            raise ValueError(f"{fn.name}: expected example 0 only")
        if ex.get("C") != C or ex.get("Q") != Q:
            raise ValueError(f"{fn.name}: C/Q {ex.get('C')}/{ex.get('Q')} != {C}/{Q}")
        if d.get("timestamp") is None or d.get("loadavg") is None:
            raise ValueError(f"{fn.name}: missing timestamp/loadavg")
        pts.append((p, fn, d))
    stamps = [d["timestamp"] for _, _, d in pts]
    if not (stamps[0] < stamps[1] < stamps[2]):
        raise ValueError(f"timing runs not in forward p order: {stamps}")
    return pts


def sweep_normal(res_dir: pathlib.Path, dataset: str, C: int, Q: int):
    """The six stored normal-speed 3B timing files (auto kernel, 20 repeats)."""
    pts = []
    for p in PS6:
        fn = res_dir / f"timing_{TAG}_n1_p{p:g}.json"
        d = _load(fn)
        meta = (d.get("model"), d.get("n"), d.get("start"), d.get("layout"),
                d.get("softmax_domain"), d.get("masked_attention"),
                d.get("check_layer"), d.get("warmups"), d.get("repeats"))
        if meta != (MODEL, 1, 0, "raw", "context", "auto", CHECK_LAYER, 2, 20):
            raise ValueError(f"{fn.name}: unexpected metadata {meta}")
        if not _same_p(d.get("p"), p):
            raise ValueError(f"{fn.name}: p {d.get('p')!r} != {p}")
        if d.get("dataset") != dataset:
            raise ValueError(f"{fn.name}: dataset {d.get('dataset')!r} != {dataset!r}")
        if len(d["examples"]) != 1:
            raise ValueError(f"{fn.name}: expected 1 example")
        ex = d["examples"][0]
        if ex.get("index") != 0:
            raise ValueError(f"{fn.name}: expected example 0 only")
        if ex.get("C") != C or ex.get("Q") != Q:
            raise ValueError(f"{fn.name}: C/Q {ex.get('C')}/{ex.get('Q')} != {C}/{Q}")
        pts.append((p, fn, d))
    return pts


def loaded_series(res_dir: pathlib.Path) -> dict:
    src = _load(res_dir / LOADED_SOURCE)
    out = {}
    for name in LOADED_SERIES:
        s = src["series"][name]
        out[name] = {
            "jumps_high_minus_low": s["jumps_high_minus_low"],
            "jump_se": s["jump_se"],
            "median_jumps_high_minus_low": s["median_jumps_high_minus_low"],
        }
    return {"source": f"bench/results/{LOADED_SOURCE}", "series": out}


def build(res_dir: pathlib.Path) -> dict:
    normal = analyze_series(res_dir, NORMAL_SUFFIX, NORMAL_WARMUPS, NORMAL_REPEATS)
    # Unrounded: normal["jump_se"] is rounded to 2 dp and squaring the rounded
    # value moved one stored difference SE by 0.01 (3B CacheBlend 5.34 -> 5.35).
    rep_jump_se = replica_jump_se(res_dir, NORMAL_SUFFIX, NORMAL_WARMUPS, NORMAL_REPEATS)
    C, Q = normal["C"], normal["Q"]
    bpt = {p: _load(_breakdown_file(res_dir, p)) for p in PBREAK}
    datasets = {d.get("dataset") for d in bpt.values()}
    if len(datasets) != 1 or None in datasets:
        raise ValueError(f"breakdown runs differ in dataset: {sorted(datasets, key=str)}")
    dataset = datasets.pop()
    prov = []
    for p in PBREAK:
        d = bpt[p]
        if d.get("timestamp") is None or d.get("loadavg") is None:
            raise ValueError(f"p={p:g}: breakdown file carries no timestamp/loadavg")
        prov.append({"p": p, "timestamp": d["timestamp"], "loadavg": d["loadavg"]})
    bst = [x["timestamp"] for x in prov]
    if not (bst[0] < bst[1] < bst[2]):
        raise ValueError(f"breakdown runs not in forward p order: {bst}")
    n = {p: top_p_count(C, p) for p in PBREAK}
    dn = {k: (n[b] - n[a]) / 1000.0 for k, (a, b) in RANGES.items()}
    rep_slopes = {k: (bpt[b]["replica_total"]["mean_ms"] - bpt[a]["replica_total"]["mean_ms"]) / dn[k]
                  for k, (a, b) in RANGES.items()}
    rep_jump = rep_slopes["high"] - rep_slopes["low"]

    tm = timing_normal(res_dir, C, Q, dataset)
    if not (bst[-1] < tm[0][2]["timestamp"]):
        raise ValueError("breakdown timestamps do not precede the timing timestamps")
    tby = {p: d["summary"] for p, _, d in tm}
    tslopes = {k: {r: (tby[b][r]["mean_ms"] - tby[a][r]["mean_ms"]) / dn[k] for r in RULES}
               for k, (a, b) in RANGES.items()}
    tjumps = {r: tslopes["high"][r] - tslopes["low"][r] for r in RULES}
    tsamples = {p: {r: d["examples"][0]["modes"][r]["samples_ms"] for r in RULES}
                for p, _, d in tm}
    tjump_se = {r: math.sqrt(
        (_sem(tsamples[0.02][r]) / dn["low"]) ** 2
        + (_sem(tsamples[0.2][r]) * (1.0 / dn["low"] + 1.0 / dn["high"])) ** 2
        + (_sem(tsamples[0.5][r]) / dn["high"]) ** 2) for r in RULES}
    fulls = [d["summary"]["full"]["mean_ms"] for _, _, d in tm]

    sw = sweep_normal(res_dir, dataset, C, Q)
    swby = {p: d["summary"] for p, _, d in sw}
    sw_slopes = {k: {r: (swby[b][r]["mean_ms"] - swby[a][r]["mean_ms"]) / dn[k] for r in RULES}
                 for k, (a, b) in RANGES.items()}
    sw_rise = {r: sw_slopes["high"][r] - sw_slopes["low"][r] for r in RULES}
    mean_full = sum(swby[p]["full"]["mean_ms"] for p in PS6) / len(PS6)

    return {
        "tool": "bench/slope_3b_normal.py",
        "model": MODEL, "index": 0, "layers": LAYERS, "C": C, "Q": Q,
        "ranges": {"low": [0.02, 0.2], "high": [0.2, 0.5]},
        "normal": normal,
        "breakdown_provenance": prov,
        "timing": {
            "files": [_rel(fn) for _, fn, _ in tm],
            "points": [{"p": p, "selected": n[p],
                        "full_ms": d["summary"]["full"]["mean_ms"],
                        "cacheblend_ms": d["summary"]["cacheblend"]["mean_ms"],
                        "prophetkv_ms": d["summary"]["prophetkv"]["mean_ms"],
                        "timestamp": d.get("timestamp"), "loadavg": d.get("loadavg")}
                       for p, _, d in tm],
            "slopes": {k: {r: _r2(tslopes[k][r]) for r in RULES} for k in RANGES},
            "jumps_high_minus_low": {r: _r2(tjumps[r]) for r in RULES},
            "jump_se": {r: _r2(tjump_se[r]) for r in RULES},
            "full_ms_range": [min(fulls), max(fulls)],
            "full_over_normal_sweep_mean": [round(min(fulls) / mean_full, 4),
                                            round(max(fulls) / mean_full, 4)],
        },
        "session_minus_breakdown": {
            k: {r: _r2(tslopes[k][r] - rep_slopes[k]) for r in RULES} for k in RANGES},
        "timing_jump_minus_breakdown_jump": {r: _r2(tjumps[r] - rep_jump) for r in RULES},
        "timing_jump_minus_breakdown_jump_se": {
            r: _r2(math.sqrt(tjump_se[r] ** 2 + rep_jump_se ** 2))
            for r in RULES},
        "normal_sweep_timing": {
            "files": [_rel(fn) for _, fn, _ in sw],
            "mean_full_ms": _r2(mean_full),
            "slopes": {k: {r: _r2(sw_slopes[k][r]) for r in RULES} for k in RANGES},
            "rise_high_minus_low": {r: _r2(sw_rise[r]) for r in RULES},
        },
        "loaded": loaded_series(res_dir),
    }


def main(argv=None) -> int:
    args = parse_args(argv)
    res = build(pathlib.Path(args.res_dir))
    n = res["normal"]
    print("normal breakdown jumps:", {k: n["jumps_high_minus_low"][k]
                                      for k in ("replica_total", "engine_partial", "attention", "mlp")})
    print("normal timing jumps:", res["timing"]["jumps_high_minus_low"],
          "full range", res["timing"]["full_ms_range"])
    if args.out:
        outp = pathlib.Path(args.out)
        outp.parent.mkdir(parents=True, exist_ok=True)
        outp.write_text(json.dumps(res, indent=1))
        print("wrote", outp)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
