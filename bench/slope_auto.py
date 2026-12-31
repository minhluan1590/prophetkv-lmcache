#!/usr/bin/env python3
"""0.5B row-adaptive (auto) same-session breakdown sweep in a normal-speed
quiet session: how the kernel switch shapes the auto slopes (pure Python, CPU).

Usage (from the repo root, CPU):

    python bench/slope_auto.py --out bench/results/slope_auto_0.5b.json

Reads the five normal-speed 0.5B runs of each tool at p = 0.02 / 0.05 / 0.1 /
0.2 / 0.5 (Musique example 0, ``--masked-attention auto``, 2 warm-ups,
20 repeats, forward p order):

* ``stage2_breakdown_0.5b_example0_p{p}_auto_normal.json`` -- the Stage II
  breakdown; ``masked_attention="auto"`` makes the engine's own row-adaptive
  rule choose the kernel: the default SDPA kernel on the 0.5B head shape at
  rows <= 400 (p = 0.02: 120 + 45 = 165 rows; p = 0.05: 345), cuDNN above it
  (p = 0.1: 645; p = 0.2: 1,246; p = 0.5: 3,047);
* ``timing_0.5b_n1_p{p}_auto_normal.json`` -- the same-session whole-call
  timing runs; their ``cudnn_masked`` field says whether cuDNN was used
  (None = default kernel only, True = cuDNN used), which is the kernel read
  back per point here.

It reports, over the standard ranges (low 0.02 -> 0.2, high 0.2 -> 0.5) and
between each pair of adjacent points:

* the breakdown replica total, engine ``_partial_forward`` and per-stage
  slopes (ms per 1,000 selected tokens), with within-run SEs and the
  high-minus-low jump with its shared-run SE, and the median-based jumps;
* the same-session whole-call slopes and jumps of CacheBlend and ProphetKV
  (with jump SEs from the per-repeat mode samples) and their difference to
  the breakdown;
* the forced-cuDNN normal-speed 0.5B series of ``bench/results/slope_normal.json``
  (copied as the comparison) and the same-p differences of this auto session
  against it, plus the stored six-point normal-speed timing sweep (which
  predates the row-adaptive switch).

The breakdown files carry their own ``timestamp`` and ``loadavg``; the timing
files carry theirs.  No GPU and no timing here; every number is arithmetic on
the stored JSONs.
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
from bench.slope_3b_redo import _load, _rel, _same_p  # noqa: E402

MODEL = "Qwen/Qwen2.5-0.5B-Instruct"
TAG = "0.5b"
LAYERS = 24
PS = (0.02, 0.05, 0.1, 0.2, 0.5)
RANGES = {"low": (0.02, 0.2), "high": (0.2, 0.5)}
LOCAL = ((0.02, 0.05), (0.05, 0.1), (0.1, 0.2), (0.2, 0.5))
SEGMENTS = ("setup", "qkv_rope", "kv_scatter", "attention", "o_proj", "mlp", "lm_head")
KEYS = ("replica_total", "engine_partial") + SEGMENTS
JUMP_KEYS = ("replica_total", "engine_partial", "attention", "mlp", "qkv_rope", "o_proj")
RULES = ("cacheblend", "prophetkv")
SUFFIX = "auto_normal"
# The row-adaptive rule on the 0.5B head shape (14, 2, 64): default SDPA kernel at
# rows <= 400 (p = 0.02: 165 rows; p = 0.05: 345), cuDNN above it (p = 0.1: 645,
# 0.2: 1,246, 0.5: 3,047).  ``cudnn_masked`` reads back which one ran.
EXPECTED_CUDNN_MASKED = {0.02: None, 0.05: None, 0.1: True, 0.2: True, 0.5: True}
WARMUPS = 2
REPEATS = 20
CHECK_LAYER = 1
REF_SOURCE = "slope_normal.json"


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--res-dir", default=str(ROOT / "bench" / "results"))
    ap.add_argument("--out", default="")
    return ap.parse_args(argv)


def _r2(x):
    return round(x, 2)


def _sem(xs):
    return statistics.stdev(xs) / math.sqrt(len(xs))


def _bd_file(res_dir: pathlib.Path, p: float) -> pathlib.Path:
    return res_dir / f"stage2_breakdown_{TAG}_example0_p{p:g}_{SUFFIX}.json"


def load_breakdowns(res_dir: pathlib.Path) -> dict:
    bpt = {}
    for p in PS:
        fn = _bd_file(res_dir, p)
        d = _load(fn)
        meta = (d.get("model"), d.get("masked_attention"), d.get("warmups"), d.get("repeats"),
                d.get("index"))
        if meta != (MODEL, "auto", WARMUPS, REPEATS, 0):
            raise ValueError(f"{fn.name}: unexpected metadata {meta}")
        if not _same_p(d.get("p"), p):
            raise ValueError(f"{fn.name}: p {d.get('p')!r} != {p}")
        if not d.get("replica_logits_equal") or d.get("replica_max_abs_diff") != 0.0:
            raise ValueError(f"{fn.name}: replica logits not equal to the engine")
        if d.get("n_layers") != LAYERS:
            raise ValueError(f"{fn.name}: n_layers {d.get('n_layers')!r} != {LAYERS}")
        if d.get("n_selected") != top_p_count(6005, p):
            raise ValueError(f"{fn.name}: n_selected {d.get('n_selected')!r} != {top_p_count(6005, p)}")
        if d.get("timestamp") is None or d.get("loadavg") is None:
            raise ValueError(f"{fn.name}: carries no timestamp/loadavg")
        bpt[p] = d
    Cs = {d["C"] for d in bpt.values()}
    Qs = {d["Q"] for d in bpt.values()}
    if len(Cs) != 1 or len(Qs) != 1:
        raise ValueError("breakdown runs differ in C/Q")
    datasets = {d.get("dataset") for d in bpt.values()}
    if len(datasets) != 1 or None in datasets:
        raise ValueError(f"breakdown runs name different datasets: {sorted(datasets, key=str)}")
    bst = [bpt[p]["timestamp"] for p in PS]
    if not all(bst[i] < bst[i + 1] for i in range(len(bst) - 1)):
        raise ValueError(f"breakdown runs not in forward p order: {bst}")
    return bpt


def load_timings(res_dir: pathlib.Path, C: int, Q: int, dataset: str) -> dict:
    tm = {}
    for p in PS:
        fn = res_dir / f"timing_{TAG}_n1_p{p:g}_{SUFFIX}.json"
        d = _load(fn)
        meta = (d.get("model"), d.get("n"), d.get("start"), d.get("layout"),
                d.get("softmax_domain"), d.get("masked_attention"),
                d.get("check_layer"), d.get("warmups"), d.get("repeats"))
        want = (MODEL, 1, 0, "raw", "context", "auto", CHECK_LAYER, WARMUPS, REPEATS)
        if meta != want:
            raise ValueError(f"{fn.name}: unexpected metadata {meta}")
        if not _same_p(d.get("p"), p):
            raise ValueError(f"{fn.name}: p {d.get('p')!r} != {p}")
        if d.get("cudnn_masked") is not EXPECTED_CUDNN_MASKED[p]:
            raise ValueError(f"{fn.name}: cudnn_masked {d.get('cudnn_masked')!r}, "
                             f"expected {EXPECTED_CUDNN_MASKED[p]!r}")
        if d.get("dataset") != dataset:
            raise ValueError(f"{fn.name}: dataset {d.get('dataset')!r} != {dataset!r}")
        if len(d["examples"]) != 1 or d["examples"][0].get("index") != 0:
            raise ValueError(f"{fn.name}: expected example 0 only")
        ex = d["examples"][0]
        if ex.get("C") != C or ex.get("Q") != Q:
            raise ValueError(f"{fn.name}: C/Q {ex.get('C')}/{ex.get('Q')} != {C}/{Q}")
        if d.get("timestamp") is None or d.get("loadavg") is None:
            raise ValueError(f"{fn.name}: missing timestamp/loadavg")
        tm[p] = d
    tst = [tm[p]["timestamp"] for p in PS]
    if not all(tst[i] < tst[i + 1] for i in range(len(tst) - 1)):
        raise ValueError(f"timing runs not in forward p order: {tst}")
    return tm


def cudnn_ref(res_dir: pathlib.Path) -> dict:
    """The forced-cuDNN normal-speed 0.5B series stored in slope_normal.json."""
    m = _load(res_dir / REF_SOURCE)["models"]["0.5B"]
    n = m["normal"]
    return {
        "source": f"bench/results/{REF_SOURCE}",
        "points": [{"p": pt["p"], "selected": pt["selected"],
                    "replica_total_ms": pt["replica_total_ms"],
                    "attention_ms": pt["segments"]["attention"]} for pt in n["points"]],
        "slopes": {"low": {"replica_total": n["slopes"]["low"]["replica_total"],
                           "attention": n["slopes"]["low"]["attention"]},
                   "high": {"replica_total": n["slopes"]["high"]["replica_total"],
                            "attention": n["slopes"]["high"]["attention"]}},
        "jumps_high_minus_low": {"replica_total": n["jumps_high_minus_low"]["replica_total"],
                                 "attention": n["jumps_high_minus_low"]["attention"]},
        "jump_se": {"replica_total": n["jump_se"]["replica_total"],
                    "attention": n["jump_se"]["attention"]},
        "timing_points": {f"{pt['p']:g}": pt for pt in m["timing"]["points"]},
        "timing_slopes": m["timing"]["slopes"],
        "timing_jumps_high_minus_low": m["timing"]["jumps_high_minus_low"],
        "timing_jump_se": m["timing"]["jump_se"],
        "stored_sweep_timing": m["normal_sweep_timing"],
        "normal_full_ms": m["timing"]["full_ms_range"],
    }


def build(res_dir: pathlib.Path) -> dict:
    bpt = load_breakdowns(res_dir)
    C, Q = bpt[PS[0]]["C"], bpt[PS[0]]["Q"]
    dataset = bpt[PS[0]]["dataset"]
    tm = load_timings(res_dir, C, Q, dataset)
    if not (bpt[PS[-1]]["timestamp"] < tm[PS[0]]["timestamp"]):
        raise ValueError("breakdown timestamps do not precede the timing timestamps")
    n = {p: top_p_count(C, p) for p in PS}

    def mean(p, k):
        d = bpt[p]
        if k == "replica_total":
            return d["replica_total"]["mean_ms"]
        if k == "engine_partial":
            return d["engine_partial"]["mean_ms"]
        return d["summary"][k]["mean_ms"]

    def median(p, k):
        d = bpt[p]
        if k == "replica_total":
            return d["replica_total"]["median_ms"]
        if k == "engine_partial":
            return d["engine_partial"]["median_ms"]
        return d["summary"][k]["median_ms"]

    def samples(p, k):
        d = bpt[p]
        if k == "replica_total":
            return d["replica_total_samples_ms"]
        if k == "engine_partial":
            return d["engine_partial_samples_ms"]
        return d["samples_ms"][k]

    # Standard two-range slopes and jumps (as in slope_3b_normal / slope_normal).
    dn = {k: (n[b] - n[a]) / 1000.0 for k, (a, b) in RANGES.items()}
    slopes = {k: {key: (mean(b, key) - mean(a, key)) / dn[k] for key in KEYS}
              for k, (a, b) in RANGES.items()}
    slope_se = {k: {key: math.sqrt(_sem(samples(a, key)) ** 2 + _sem(samples(b, key)) ** 2) / dn[k]
                    for key in KEYS} for k, (a, b) in RANGES.items()}
    jumps = {key: slopes["high"][key] - slopes["low"][key] for key in KEYS}
    jump_se = {}
    for key in JUMP_KEYS:
        jump_se[key] = math.sqrt(
            (_sem(samples(0.02, key)) / dn["low"]) ** 2
            + (_sem(samples(0.2, key)) * (1.0 / dn["low"] + 1.0 / dn["high"])) ** 2
            + (_sem(samples(0.5, key)) / dn["high"]) ** 2)
    median_slopes = {k: {key: (median(b, key) - median(a, key)) / dn[k] for key in KEYS}
                     for k, (a, b) in RANGES.items()}
    median_jumps = {key: median_slopes["high"][key] - median_slopes["low"][key] for key in KEYS}

    # Adjacent-point slopes: where inside the low range the slope sits.
    local = {}
    for a, b in LOCAL:
        dloc = (n[b] - n[a]) / 1000.0
        local[f"{a:g}->{b:g}"] = {
            "dn": round(dloc, 3),
            "slopes": {key: _r2((mean(b, key) - mean(a, key)) / dloc) for key in KEYS},
            "slope_se": {key: _r2(math.sqrt(_sem(samples(a, key)) ** 2 + _sem(samples(b, key)) ** 2) / dloc)
                         for key in KEYS},
        }

    # Whole-call timing slopes and jumps.
    tby = {p: tm[p]["summary"] for p in PS}
    tslopes = {k: {r: (tby[b][r]["mean_ms"] - tby[a][r]["mean_ms"]) / dn[k] for r in RULES}
               for k, (a, b) in RANGES.items()}
    tjumps = {r: tslopes["high"][r] - tslopes["low"][r] for r in RULES}
    tsamp = {p: {r: tm[p]["examples"][0]["modes"][r]["samples_ms"] for r in RULES} for p in PS}
    tjump_se = {r: math.sqrt(
        (_sem(tsamp[0.02][r]) / dn["low"]) ** 2
        + (_sem(tsamp[0.2][r]) * (1.0 / dn["low"] + 1.0 / dn["high"])) ** 2
        + (_sem(tsamp[0.5][r]) / dn["high"]) ** 2) for r in RULES}
    tlocal = {}
    for a, b in LOCAL:
        dloc = (n[b] - n[a]) / 1000.0
        tlocal[f"{a:g}->{b:g}"] = {r: _r2((tby[b][r]["mean_ms"] - tby[a][r]["mean_ms"]) / dloc)
                                   for r in RULES}
    rep_slopes = {k: (bpt[b]["replica_total"]["mean_ms"] - bpt[a]["replica_total"]["mean_ms"]) / dn[k]
                  for k, (a, b) in RANGES.items()}
    rep_jump = rep_slopes["high"] - rep_slopes["low"]

    fulls = [tby[p]["full"]["mean_ms"] for p in PS]
    ref = cudnn_ref(res_dir)
    mean_full = ref["stored_sweep_timing"]["mean_full_ms"]

    points = []
    for p in PS:
        b, t = bpt[p], tm[p]
        points.append({
            "p": p, "selected": n[p], "rows": n[p] + Q,
            "kernel": "cudnn" if t.get("cudnn_masked") is True else "default",
            "selected_cudnn_masked": t.get("cudnn_masked"),
            "replica_total_ms": b["replica_total"]["mean_ms"],
            "engine_partial_ms": b["engine_partial"]["mean_ms"],
            "segments_ms": {s: b["summary"][s]["mean_ms"] for s in SEGMENTS},
            "full_ms": t["summary"]["full"]["mean_ms"],
            "cacheblend_ms": t["summary"]["cacheblend"]["mean_ms"],
            "prophetkv_ms": t["summary"]["prophetkv"]["mean_ms"],
            "breakdown_timestamp": b.get("timestamp"), "breakdown_loadavg": b.get("loadavg"),
            "timing_timestamp": t.get("timestamp"), "timing_loadavg": t.get("loadavg"),
        })

    # Same-p differences against the forced-cuDNN normal series (p = 0.02 / 0.2 / 0.5).
    ref_pts = {pt["p"]: pt for pt in ref["points"]}
    same_p_diff = {}
    for p in (0.02, 0.2, 0.5):
        rp = ref_pts[p]
        rt = ref["timing_points"][f"{p:g}"]
        same_p_diff[f"{p:g}"] = {
            "attention_ms": _r2(bpt[p]["summary"]["attention"]["mean_ms"] - rp["attention_ms"]),
            "replica_total_ms": _r2(bpt[p]["replica_total"]["mean_ms"] - rp["replica_total_ms"]),
            "cacheblend_ms": _r2(tby[p]["cacheblend"]["mean_ms"] - rt["cacheblend_ms"]),
            "prophetkv_ms": _r2(tby[p]["prophetkv"]["mean_ms"] - rt["prophetkv_ms"]),
            "full_ms": _r2(tby[p]["full"]["mean_ms"] - rt["full_ms"]),
        }

    loadlist = [la[0] for x in points for la in (x["breakdown_loadavg"], x["timing_loadavg"])]

    return {
        "tool": "bench/slope_auto.py",
        "model": MODEL, "layers": LAYERS, "C": C, "Q": Q,
        "masked_attention": "auto",
        "ranges": {"low": [0.02, 0.2], "high": [0.2, 0.5]},
        "points": points,
        "breakdown": {
            "files": [_rel(_bd_file(res_dir, p)) for p in PS],
            "slopes": {k: {key: _r2(slopes[k][key]) for key in KEYS} for k in RANGES},
            "slope_se": {k: {key: _r2(slope_se[k][key]) for key in KEYS} for k in RANGES},
            "jumps_high_minus_low": {key: _r2(jumps[key]) for key in KEYS},
            "jump_se": {key: _r2(jump_se[key]) for key in JUMP_KEYS},
            "median_jumps_high_minus_low": {key: _r2(median_jumps[key]) for key in KEYS},
            "local_slopes": local,
        },
        "timing": {
            "files": [_rel(res_dir / f"timing_{TAG}_n1_p{p:g}_{SUFFIX}.json") for p in PS],
            "slopes": {k: {r: _r2(tslopes[k][r]) for r in RULES} for k in RANGES},
            "jumps_high_minus_low": {r: _r2(tjumps[r]) for r in RULES},
            "jump_se": {r: _r2(tjump_se[r]) for r in RULES},
            "local_slopes": tlocal,
            "full_ms_range": [min(fulls), max(fulls)],
            "full_over_normal_mean": [round(min(fulls) / mean_full, 4), round(max(fulls) / mean_full, 4)],
        },
        "session_minus_breakdown": {
            k: {r: _r2(tslopes[k][r] - rep_slopes[k]) for r in RULES} for k in RANGES},
        "timing_jump_minus_breakdown_jump": {r: _r2(tjumps[r] - rep_jump) for r in RULES},
        "timing_jump_minus_breakdown_jump_se": {
            r: _r2(math.sqrt(tjump_se[r] ** 2 + jump_se["replica_total"] ** 2)) for r in RULES},
        "same_p_auto_minus_cudnn": same_p_diff,
        "cudnn_ref": ref,
        "session": {
            "breakdown_timestamps": [bpt[p]["timestamp"] for p in PS],
            "timing_timestamps": [tm[p]["timestamp"] for p in PS],
            "loadavg_min": min(loadlist), "loadavg_max": max(loadlist),
        },
    }


def main(argv=None) -> int:
    args = parse_args(argv)
    res = build(pathlib.Path(args.res_dir))
    b = res["breakdown"]
    print("auto breakdown jumps:", {k: b["jumps_high_minus_low"][k]
                                    for k in ("replica_total", "engine_partial", "attention", "mlp")})
    print("auto timing jumps:", res["timing"]["jumps_high_minus_low"], "full range", res["timing"]["full_ms_range"])
    if args.out:
        outp = pathlib.Path(args.out)
        outp.parent.mkdir(parents=True, exist_ok=True)
        outp.write_text(json.dumps(res, indent=1))
        print("wrote", outp)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
