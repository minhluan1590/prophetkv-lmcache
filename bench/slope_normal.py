#!/usr/bin/env python3
"""0.5B and 1.5B Stage II breakdown p-sweep in a normal-speed quiet session:
does the attention-segment slope rise of the loaded round-52 session
replicate at normal speed? (pure Python, CPU).

Usage (from the repo root, CPU):

    python bench/slope_normal.py --out bench/results/slope_normal.json

For each model (0.5B, 1.5B) reads:

* the three normal-speed breakdown runs
  ``stage2_breakdown_<tag>_example0_p{0.02,0.2,0.5}_cudnn_normal.json``
  (Musique example 0, ``--masked-attention cudnn``, 2 warm-ups, 20 repeats,
  forward p order), analysed by ``analyze_series`` from
  ``bench/slope_3b_redo.py`` (slopes, within-run SEs, high-minus-low jumps
  with the shared-run SE, median-based jumps, drift);
* the three same-session whole-call timing runs
  ``timing_<tag>_n1_p{0.02,0.2,0.5}_cudnn_normal.json``: whole-call slopes
  and jumps of CacheBlend and ProphetKV from their summary ``mean_ms``, and
  the difference to the breakdown replica total;
* the six stored normal-speed timing files ``timing_<tag>_n1_p{p}.json``
  (auto kernel) for the normal-speed sweep's own slopes and rise, and the
  normal-speed mean full prefill that the session's full prefill is
  compared with;
* the round-52 loaded same-session series of ``bench/results/slope_decomp.json``
  for the comparison (copied, not recomputed here).

The breakdown files carry their own ``timestamp`` and ``loadavg`` (recorded
by stage2_breakdown.py); the timing files carry theirs as before.  No GPU
and no timing here; every number is arithmetic on the stored JSONs.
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
    PBREAK, RANGES, _load, _rel, _same_p, analyze_series, replica_jump_se)

PS6 = (0.02, 0.05, 0.1, 0.2, 0.3, 0.5)
RULES = ("cacheblend", "prophetkv")
CHECK_LAYER = 1
NORMAL_SUFFIX = "cudnn_normal"
NORMAL_WARMUPS = 2
NORMAL_REPEATS = 20
LOADED_SOURCE = "slope_decomp.json"
MODELS = {
    "0.5B": {"tag": "0.5b", "model": "Qwen/Qwen2.5-0.5B-Instruct", "layers": 24},
    "1.5B": {"tag": "1.5b", "model": "Qwen/Qwen2.5-1.5B-Instruct", "layers": 28},
}


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--res-dir", default=str(ROOT / "bench" / "results"))
    ap.add_argument("--out", default="")
    return ap.parse_args(argv)


def _r2(x):
    return round(x, 2)


def _sem(xs):
    return statistics.stdev(xs) / math.sqrt(len(xs))


def _breakdown_file(res_dir: pathlib.Path, tag: str, p: float) -> pathlib.Path:
    return res_dir / f"stage2_breakdown_{tag}_example0_p{p:g}_{NORMAL_SUFFIX}.json"


def timing_normal(res_dir: pathlib.Path, cfg: dict, C: int, Q: int, dataset: str):
    """The three same-session whole-call timing runs (cuDNN forced)."""
    pts = []
    for p in PBREAK:
        fn = res_dir / f"timing_{cfg['tag']}_n1_p{p:g}_{NORMAL_SUFFIX}.json"
        d = _load(fn)
        meta = (d.get("model"), d.get("n"), d.get("start"), d.get("layout"),
                d.get("softmax_domain"), d.get("masked_attention"),
                d.get("check_layer"), d.get("warmups"), d.get("repeats"))
        want = (cfg["model"], 1, 0, "raw", "context", "cudnn", CHECK_LAYER,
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
        raise ValueError(f"{cfg['tag']}: timing runs not in forward p order: {stamps}")
    return pts


def sweep_normal(res_dir: pathlib.Path, cfg: dict, dataset: str, C: int, Q: int):
    """The six stored normal-speed timing files (auto kernel, 20 repeats)."""
    pts = []
    for p in PS6:
        fn = res_dir / f"timing_{cfg['tag']}_n1_p{p:g}.json"
        d = _load(fn)
        meta = (d.get("model"), d.get("n"), d.get("start"), d.get("layout"),
                d.get("softmax_domain"), d.get("masked_attention"),
                d.get("check_layer"), d.get("warmups"), d.get("repeats"))
        if meta != (cfg["model"], 1, 0, "raw", "context", "auto", CHECK_LAYER, 2, 20):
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


def loaded_ref(res_dir: pathlib.Path, label: str) -> dict:
    """The round-52 loaded same-session series of slope_decomp.json."""
    src = _load(res_dir / LOADED_SOURCE)
    m = src["models"][label]
    return {
        "source": f"bench/results/{LOADED_SOURCE}",
        "breakdown_slopes": m["breakdown"]["slopes"],
        "jumps_high_minus_low": m["jumps_high_minus_low"],
        "jump_se": m["jump_se"],
        "session_timing_slopes": m["session_timing"]["slopes"],
        "mean_full_ms": m["timing"]["mean_full_ms"],
        "session_full_ms": [pt["full_ms"] for pt in m["session_timing"]["points"]],
    }


def build_model(res_dir: pathlib.Path, cfg: dict, label: str) -> dict:
    normal = analyze_series(res_dir, NORMAL_SUFFIX, NORMAL_WARMUPS, NORMAL_REPEATS,
                            model=cfg["model"], tag=cfg["tag"], layers=cfg["layers"])
    # Unrounded: normal["jump_se"] is rounded to 2 dp and squaring the rounded
    # value moved one stored difference SE by 0.01 (1.5B ProphetKV 3.07 -> 3.08).
    rep_jump_se = replica_jump_se(res_dir, NORMAL_SUFFIX, NORMAL_WARMUPS, NORMAL_REPEATS,
                                  model=cfg["model"], tag=cfg["tag"], layers=cfg["layers"])
    C, Q = normal["C"], normal["Q"]
    bpt = {p: _load(_breakdown_file(res_dir, cfg["tag"], p)) for p in PBREAK}
    datasets = {d.get("dataset") for d in bpt.values()}
    if len(datasets) != 1 or None in datasets:
        raise ValueError(f"{cfg['tag']}: breakdown runs differ in dataset: "
                         f"{sorted(datasets, key=str)}")
    dataset = datasets.pop()
    prov = []
    for p in PBREAK:
        d = bpt[p]
        if d.get("timestamp") is None or d.get("loadavg") is None:
            raise ValueError(f"{cfg['tag']} p={p:g}: breakdown file carries no timestamp/loadavg")
        prov.append({"p": p, "timestamp": d["timestamp"], "loadavg": d["loadavg"]})
    bst = [x["timestamp"] for x in prov]
    if not (bst[0] < bst[1] < bst[2]):
        raise ValueError(f"{cfg['tag']}: breakdown runs not in forward p order: {bst}")
    n = {p: top_p_count(C, p) for p in PBREAK}
    dn = {k: (n[b] - n[a]) / 1000.0 for k, (a, b) in RANGES.items()}
    rep_slopes = {k: (bpt[b]["replica_total"]["mean_ms"] - bpt[a]["replica_total"]["mean_ms"]) / dn[k]
                  for k, (a, b) in RANGES.items()}
    rep_jump = rep_slopes["high"] - rep_slopes["low"]

    tm = timing_normal(res_dir, cfg, C, Q, dataset)
    if not (bst[-1] < tm[0][2]["timestamp"]):
        raise ValueError(f"{cfg['tag']}: breakdown timestamps do not precede the timing timestamps")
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

    sw = sweep_normal(res_dir, cfg, dataset, C, Q)
    swby = {p: d["summary"] for p, _, d in sw}
    sw_slopes = {k: {r: (swby[b][r]["mean_ms"] - swby[a][r]["mean_ms"]) / dn[k] for r in RULES}
                 for k, (a, b) in RANGES.items()}
    sw_rise = {r: sw_slopes["high"][r] - sw_slopes["low"][r] for r in RULES}
    mean_full = sum(swby[p]["full"]["mean_ms"] for p in PS6) / len(PS6)

    return {
        "tag": cfg["tag"], "model": cfg["model"], "layers": cfg["layers"],
        "index": 0, "C": C, "Q": Q,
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
        "loaded": loaded_ref(res_dir, label),
    }


def build(res_dir: pathlib.Path) -> dict:
    return {
        "tool": "bench/slope_normal.py",
        "ranges": {"low": [0.02, 0.2], "high": [0.2, 0.5]},
        "models": {label: build_model(res_dir, cfg, label) for label, cfg in MODELS.items()},
    }


def main(argv=None) -> int:
    args = parse_args(argv)
    res = build(pathlib.Path(args.res_dir))
    for label, m in res["models"].items():
        n = m["normal"]
        print(f"== {label} breakdown jumps:", {k: n["jumps_high_minus_low"][k]
                                               for k in ("replica_total", "engine_partial", "attention", "mlp")})
        print(f"   timing jumps:", m["timing"]["jumps_high_minus_low"],
              "full range", m["timing"]["full_ms_range"])
    if args.out:
        outp = pathlib.Path(args.out)
        outp.parent.mkdir(parents=True, exist_ok=True)
        outp.write_text(json.dumps(res, indent=1))
        print("wrote", outp)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
