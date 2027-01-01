#!/usr/bin/env python3
"""Break-even query count R* of the 0.5B row-adaptive `auto` path at normal
speed (pure Python, CPU).

Usage (from the repo root, CPU):

    python bench/rstar_auto.py --out bench/results/rstar_auto_0.5b.json

R* is the break-even query count per document set against one chunk prefill,
``R* = chunks / (full - mode)``, computed from the stored summary ``mean_ms``
fields exactly as the round-43 R* tables (the number of queries that pay back
the one-time chunk prefill).

Reads:

* the five normal-speed 0.5B whole-call timing runs
  ``timing_0.5b_n1_p{0.02,0.05,0.1,0.2,0.5}_auto_normal.json`` -- the same
  session as the auto sweep read by ``bench/slope_auto.py`` (1 Jan 2027,
  05:02-05:03): current engine, ``--masked-attention auto``, so the
  row-adaptive rule takes the default SDPA kernel at p = 0.02 and 0.05
  (R = 165 and 345 rows <= 400) and cuDNN above (``cudnn_masked`` is None =
  cuDNN not tried at the two low p, True = cuDNN tried and used above);
* the three same-night forced-cuDNN runs
  ``timing_0.5b_n1_p{0.02,0.2,0.5}_cudnn_normal.json`` (03:57-03:58) for the
  same-p differences: p = 0.02 compares the default kernel (auto) with cuDNN,
  p = 0.2 and 0.5 run cuDNN in both sessions;
* two stored earlier sets as cross-references (lighter metadata checks; they
  predate the ``timestamp`` / ``cudnn_masked`` fields): the pre-switch cuDNN
  0.5B p-sweep files ``timing_0.5b_n1_p{0.1,0.2,0.5}.json`` (``auto`` took
  cuDNN at every shape before the row-adaptive switch) and the round-43
  same-session pairs ``timing_0.5b_n1_p{0.02,0.05,0.1}_auto.json`` with
  ``timing_0.5b_n1_p{0.02,0.05,0.1}_default_attn.json`` (``auto`` before the
  switch = cuDNN, against ``--masked-attention default``).

Uncertainty: each timing run has 20 per-repeat samples of the chunk prefill
and of each mode (``chunks_samples_ms``, ``modes[m].samples_ms``).  The three
groups are separate loops of consecutive calls, so they are treated as
independent and the R* SE is the delta-method SE of the ratio,

    se(R*) = R* * sqrt( (se_c / c)^2 + (se_f^2 + se_m^2) / (full - mode)^2 )

with se_x = sd(samples) / sqrt(20).  The median-based R* replaces the three
means by the stored summary medians (no SE).  These are within-run SEs only:
they leave out run-to-run drift.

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

from bench.cost_model import top_p_count  # noqa: E402
from bench.latency import percentile  # noqa: E402
from bench.slope_3b_redo import _load, _rel, _same_p  # noqa: E402

MODEL = "Qwen/Qwen2.5-0.5B-Instruct"
TAG = "0.5b"
LAYERS = 24
C = 6005
Q = 45
CHECK_LAYER = 1
WARMUPS = 2
REPEATS = 20
RULES = ("cacheblend", "prophetkv")
MODES = ("full",) + RULES
SUFFIX = "auto_normal"
PS = (0.02, 0.05, 0.1, 0.2, 0.5)
EXPECTED_CUDNN_MASKED = {0.02: None, 0.05: None, 0.1: True, 0.2: True, 0.5: True}
REF_SUFFIX = "cudnn_normal"
REF_PS = (0.02, 0.2, 0.5)
PRIOR_SWEEP_PS = (0.1, 0.2, 0.5)
PRIOR_PAIR_PS = (0.02, 0.05, 0.1)


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--res-dir", default=str(ROOT / "bench" / "results"))
    ap.add_argument("--out", default="")
    return ap.parse_args(argv)


def _r1(x):
    return round(x, 1)


def _r2(x):
    return round(x, 2)


def _r4(x):
    return round(x, 4)


def _sem(xs):
    return statistics.stdev(xs) / math.sqrt(len(xs))


def _loadavg_ok(x):
    return isinstance(x, list) and len(x) >= 1 and all(type(v) in (int, float) for v in x)


def _check_timing(fn: pathlib.Path, d: dict, p: float, masked_attention: str,
                  dataset: str | None, new_meta: bool) -> tuple:
    """Metadata, shape, samples and summary checks shared by every timing file."""
    meta = (d.get("model"), d.get("n"), d.get("start"), d.get("layout"),
            d.get("softmax_domain"), d.get("masked_attention"),
            d.get("check_layer"), d.get("warmups"), d.get("repeats"))
    want = (MODEL, 1, 0, "raw", "context", masked_attention, CHECK_LAYER, WARMUPS, REPEATS)
    if meta != want:
        raise ValueError(f"{fn.name}: unexpected metadata {meta}")
    if not _same_p(d.get("p"), p):
        raise ValueError(f"{fn.name}: p {d.get('p')!r} != {p}")
    ds = d.get("dataset")
    if not isinstance(ds, str) or not ds:
        raise ValueError(f"{fn.name}: dataset {ds!r} is not a non-empty string")
    if dataset is not None and ds != dataset:
        raise ValueError(f"{fn.name}: dataset {ds!r} != {dataset!r}")
    if new_meta:
        expected = EXPECTED_CUDNN_MASKED[p] if masked_attention == "auto" else True
        if d.get("cudnn_masked") is not expected:
            raise ValueError(f"{fn.name}: cudnn_masked {d.get('cudnn_masked')!r}, expected {expected!r}")
        if d.get("stage1_attention") != "dense":
            raise ValueError(f"{fn.name}: stage1_attention {d.get('stage1_attention')!r} != 'dense'")
        if not isinstance(d.get("timestamp"), str) or not d["timestamp"] \
                or not _loadavg_ok(d.get("loadavg")):
            raise ValueError(f"{fn.name}: missing timestamp/loadavg")
    exs = d.get("examples")
    if not isinstance(exs, list) or len(exs) != 1 or not isinstance(exs[0], dict) \
            or type(exs[0].get("index")) is not int or exs[0].get("index") != 0:
        raise ValueError(f"{fn.name}: expected example 0 only")
    ex = exs[0]
    if ex.get("C") != C or ex.get("Q") != Q:
        raise ValueError(f"{fn.name}: C/Q {ex.get('C')}/{ex.get('Q')} != {C}/{Q}")
    chunks = ex.get("chunks_samples_ms")
    if not isinstance(chunks, list) or len(chunks) != REPEATS:
        raise ValueError(f"{fn.name}: chunks samples length != {REPEATS}")
    modes = ex.get("modes")
    sm = d.get("summary")
    if not isinstance(modes, dict) or not isinstance(sm, dict):
        raise ValueError(f"{fn.name}: no modes/summary")
    for m in MODES:
        row = modes.get(m)
        xs = row.get("samples_ms") if isinstance(row, dict) else None
        if not isinstance(xs, list) or len(xs) != REPEATS:
            raise ValueError(f"{fn.name}: {m} samples length != {REPEATS}")
    for m, xs in (("chunks", chunks),) + tuple((m, modes[m]["samples_ms"]) for m in MODES):
        row = sm.get(m)
        if not isinstance(row, dict) or row.get("n_samples") != REPEATS:
            raise ValueError(f"{fn.name}: summary {m} n_samples != {REPEATS}")
        if row.get("mean_ms") != round(statistics.fmean(xs), 2):
            raise ValueError(f"{fn.name}: summary {m} mean_ms {row.get('mean_ms')!r} "
                             "!= rounded mean of the samples")
        if row.get("median_ms") != round(percentile(xs, 0.5), 2):
            raise ValueError(f"{fn.name}: summary {m} median_ms {row.get('median_ms')!r} "
                             "!= rounded median of the samples")
    return ex, sm


def _point(d: dict, p: float, kernel: str | None = None) -> tuple:
    """(stored point, unrounded values): R*, delta-method SE, median-based R*.

    The diff and t fields are computed from the unrounded values of the two
    runs (the stored rstar / rstar_se fields are rounded to 4 dp).
    """
    ex, s = d["examples"][0], d["summary"]
    c = s["chunks"]["mean_ms"]
    se_c = _sem(ex["chunks_samples_ms"])
    se_f = _sem(ex["modes"]["full"]["samples_ms"])
    f = s["full"]["mean_ms"]
    rstar, rstar_se, rstar_median, gap = {}, {}, {}, {}
    for m in RULES:
        mm = s[m]["mean_ms"]
        se_m = _sem(ex["modes"][m]["samples_ms"])
        g = f - mm
        r = c / g
        rstar[m] = r
        rstar_se[m] = r * math.sqrt((se_c / c) ** 2 + (se_f ** 2 + se_m ** 2) / g ** 2)
        rstar_median[m] = s["chunks"]["median_ms"] / (s["full"]["median_ms"] - s[m]["median_ms"])
        gap[m] = g
    if kernel is None:
        kernel = "default" if d.get("cudnn_masked") is None else "cuDNN"
    pt = {
        "p": p,
        "selected": top_p_count(C, p),
        "rows": top_p_count(C, p) + Q,
        "kernel": kernel,
        "full_ms": f,
        "cacheblend_ms": s["cacheblend"]["mean_ms"],
        "prophetkv_ms": s["prophetkv"]["mean_ms"],
        "chunks_ms": c,
        "chunks_sem_ms": _r4(se_c),
        "full_sem_ms": _r4(se_f),
        "mode_sem_ms": {m: _r4(_sem(ex["modes"][m]["samples_ms"])) for m in RULES},
        "gap_ms": {m: _r4(gap[m]) for m in RULES},
        "rstar": {m: _r4(rstar[m]) for m in RULES},
        "rstar_se": {m: _r4(rstar_se[m]) for m in RULES},
        "rstar_median": {m: _r4(rstar_median[m]) for m in RULES},
    }
    if "timestamp" in d:
        pt["timestamp"] = d["timestamp"]
        pt["loadavg"] = d["loadavg"]
    return pt, {"rstar": rstar, "rstar_se": rstar_se}


def _diff(a: dict, b: dict) -> dict:
    """a minus b from the unrounded values: difference, quadrature SE, t, percent."""
    out = {}
    for m in RULES:
        d_ = a["rstar"][m] - b["rstar"][m]
        se = math.sqrt(a["rstar_se"][m] ** 2 + b["rstar_se"][m] ** 2)
        out[m] = {"diff": _r4(d_), "se": _r4(se), "t": _r2(d_ / se),
                  "pct": _r1((a["rstar"][m] / b["rstar"][m] - 1.0) * 100.0)}
    return out


def _timing_file(res_dir: pathlib.Path, p: float, suffix: str) -> pathlib.Path:
    stem = f"timing_{TAG}_n1_p{p:g}" + (f"_{suffix}" if suffix else "")
    return res_dir / f"{stem}.json"


def load_series(res_dir: pathlib.Path, suffix: str, ps, masked_attention: str,
                dataset: str | None, new_meta: bool, kernel: str | None = None) -> tuple:
    pts, dmap, raw = [], {}, {}
    for p in ps:
        fn = _timing_file(res_dir, p, suffix)
        d = _load(fn)
        _check_timing(fn, d, p, masked_attention, dataset, new_meta)
        if dataset is None:
            dataset = d["dataset"]
        dmap[p] = d
        pt, rw = _point(d, p, kernel)
        pts.append(pt)
        raw[p] = rw
    if new_meta:
        stamps = [dmap[p]["timestamp"] for p in ps]
        if not all(stamps[i] < stamps[i + 1] for i in range(len(stamps) - 1)):
            raise ValueError(f"{suffix} timing runs not in forward p order: {stamps}")
    return pts, dmap, raw, dataset


def prior_default_pair(res_dir: pathlib.Path, dataset: str) -> dict:
    """Round-43 same-session pairs: default kernel minus cuDNN (auto before the switch)."""
    out = {}
    for p in PRIOR_PAIR_PS:
        fa = _timing_file(res_dir, p, "auto")
        fd = _timing_file(res_dir, p, "default_attn")
        da, dd = _load(fa), _load(fd)
        _check_timing(fa, da, p, "auto", dataset, new_meta=False)
        _check_timing(fd, dd, p, "default", dataset, new_meta=False)
        pa, ra = _point(da, p, "cuDNN (auto before the switch)")
        pd, rd = _point(dd, p, "default")
        out[f"{p:g}"] = {"cudnn_rstar": pa["rstar"], "cudnn_rstar_se": pa["rstar_se"],
                         "default_rstar": pd["rstar"], "default_rstar_se": pd["rstar_se"],
                         "default_minus_cudnn": _diff(rd, ra)}
    return out


def build(res_dir: pathlib.Path) -> dict:
    auto_pts, auto_d, auto_raw, dataset = load_series(res_dir, SUFFIX, PS, "auto", None, True)
    ref_pts, ref_d, ref_raw, _ = load_series(res_dir, REF_SUFFIX, REF_PS, "cudnn", dataset, True)
    auto_minus_cudnn = {f"{p:g}": _diff(auto_raw[p], ref_raw[p]) for p in REF_PS}

    prior_pts, _, prior_raw, _ = load_series(res_dir, "", PRIOR_SWEEP_PS, "auto", dataset, False,
                                             kernel="cuDNN (auto before the switch)")
    auto_minus_prior = {f"{p:g}": _diff(auto_raw[p], prior_raw[p]) for p in PRIOR_SWEEP_PS}

    loads0 = [auto_d[p]["loadavg"][0] for p in PS]
    all_loads = [v for p in PS for v in auto_d[p]["loadavg"]]
    session = {
        "suffix": SUFFIX,
        "timestamps": [auto_d[p]["timestamp"] for p in PS],
        "loadavg_first": loads0,
        "loadavg_first_range": [min(loads0), max(loads0)],
        "loadavg_all_range": [min(all_loads), max(all_loads)],
        "full_ms_range": [min(pt["full_ms"] for pt in auto_pts), max(pt["full_ms"] for pt in auto_pts)],
        "chunks_ms_range": [min(pt["chunks_ms"] for pt in auto_pts), max(pt["chunks_ms"] for pt in auto_pts)],
    }
    ref_loads0 = [ref_d[p]["loadavg"][0] for p in REF_PS]
    return {
        "tool": "bench/rstar_auto.py",
        "model": MODEL, "tag": TAG, "layers": LAYERS, "index": 0, "C": C, "Q": Q,
        "definition": "R* = chunks / (full - mode) from the stored summary mean_ms; SE by the "
                      "delta method from the per-sample standard errors of the three means "
                      "(20 samples each); median-based R* from the stored summary medians",
        "auto": {"points": auto_pts, "session": session},
        "cudnn_normal": {
            "points": ref_pts,
            "timestamps": [ref_d[p]["timestamp"] for p in REF_PS],
            "loadavg_first_range": [min(ref_loads0), max(ref_loads0)],
            "full_ms_range": [min(pt["full_ms"] for pt in ref_pts), max(pt["full_ms"] for pt in ref_pts)],
            "chunks_ms_range": [min(pt["chunks_ms"] for pt in ref_pts), max(pt["chunks_ms"] for pt in ref_pts)],
        },
        "auto_minus_cudnn": auto_minus_cudnn,
        "prior_psweep": {"points": {f"{pt['p']:g}": {"rstar": pt["rstar"], "rstar_se": pt["rstar_se"],
                                                      "full_ms": pt["full_ms"], "chunks_ms": pt["chunks_ms"],
                                                      "cacheblend_ms": pt["cacheblend_ms"],
                                                      "prophetkv_ms": pt["prophetkv_ms"]}
                                    for pt in prior_pts},
                         "auto_minus_prior": auto_minus_prior},
        "prior_default_pair": prior_default_pair(res_dir, dataset),
    }


def main(argv=None) -> int:
    args = parse_args(argv)
    res = build(pathlib.Path(args.res_dir))
    for pt in res["auto"]["points"]:
        print(f"auto p={pt['p']:g} ({pt['kernel']}, R={pt['rows']}): full {pt['full_ms']:.2f} "
              f"cb {pt['cacheblend_ms']:.2f} pk {pt['prophetkv_ms']:.2f} chunks {pt['chunks_ms']:.2f} "
              f"R* cb {pt['rstar']['cacheblend']:.4f} +/- {pt['rstar_se']['cacheblend']:.4f} "
              f"pk {pt['rstar']['prophetkv']:.4f} +/- {pt['rstar_se']['prophetkv']:.4f}")
    for k, v in res["auto_minus_cudnn"].items():
        print(f"auto - cuDNN p={k}: cb {v['cacheblend']['diff']:+.4f} +/- {v['cacheblend']['se']:.4f} "
              f"(t {v['cacheblend']['t']:+.2f}); pk {v['prophetkv']['diff']:+.4f} +/- "
              f"{v['prophetkv']['se']:.4f} (t {v['prophetkv']['t']:+.2f})")
    if args.out:
        outp = pathlib.Path(args.out)
        outp.parent.mkdir(parents=True, exist_ok=True)
        outp.write_text(json.dumps(res, indent=1) + "\n")
        print("wrote", _rel(outp))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
