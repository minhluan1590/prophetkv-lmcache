#!/usr/bin/env python3
"""The non-attention base of the Stage II slope at normal speed, measured
directly from the same-session breakdowns (pure Python, CPU).

Usage (from the repo root, CPU):

    python bench/base_slope.py --out bench/results/base_slope.json

The earlier base accounting (``bench/slope_decomp.py``) inferred the base
as the normal-speed whole-call slope minus the *bare-op* attention marginal
of the masked-attention probe, and found it 0.72-0.90 of the rows price
(the analytic rows of a selected token priced at the normal-sweep mean
full prefill).  The normal-speed same-session breakdowns now exist, so the
base can be measured directly: per repeat, ``replica_total - attention``.

Reads, per series, the stored ``stage2_breakdown`` files (2 warm-ups, 20
repeats, Musique example 0, forward p order):

* ``0.5B cuDNN``  ``stage2_breakdown_0.5b_example0_p{0.02,0.2,0.5}_cudnn_normal.json``
* ``0.5B auto``   ``stage2_breakdown_0.5b_example0_p{0.02,0.05,0.1,0.2,0.5}_auto_normal.json``
* ``1.5B cuDNN``  ``stage2_breakdown_1.5b_example0_p{0.02,0.2,0.5}_cudnn_normal.json``
* ``3B cuDNN``    ``stage2_breakdown_3b_example0_p{0.02,0.2,0.5}_cudnn_normal.json``

and, for the speed provenance and the rows price, the timing files of the
same series (``timing_{tag}_n1_p{p}_{suffix}.json``) and the six stored
normal-speed sweep timing files (``timing_{tag}_n1_p{p}.json``, p = 0.02 /
0.05 / 0.1 / 0.2 / 0.3 / 0.5) whose mean full prefill is the rows-price
basis of ``slope_decomp.py``.

It reports, over the two standard ranges (low 0.02 -> 0.2, high 0.2 -> 0.5)
and between adjacent points:

* the base slope with its within-run SE, the jump and its shared-run SE,
  the median-based jump, and the base as a share of the replica total: the
  point values are differences of the stored summary means
  (``replica_total.mean_ms - attention.mean_ms``), the SEs come from the
  per-repeat differences of the two stored 2-dp sample lists
  (``replica_total_samples_ms - samples_ms.attention``);
* the base over the rows price for both rules (CacheBlend: layers minus the
  check layer; ProphetKV: all layers), the rows price over the base, and
  each base stage's share of the base (MLP, q/k/v, o_proj, the rest);
* the inferred base of ``slope_decomp.json`` beside the measured one, the
  measured-minus-inferred difference, and for the 0.5B auto series the
  same-p difference to the 0.5B cuDNN series (same p; different kernel at
  p = 0.02, same kernel at p = 0.2 / 0.5; different sessions):
  base, replica total and attention differences, the base difference with
  its quadrature SE from the per-repeat base samples, and the base-slope
  and base-jump differences with their SEs.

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

from bench.cost_model import full_cost, top_p_count  # noqa: E402
from bench.slope_3b_redo import _load, _rel, _same_p  # noqa: E402

C = 6005
Q = 45
CHECK_LAYER = 1
WARMUPS = 2
REPEATS = 20
PS6 = (0.02, 0.05, 0.1, 0.2, 0.3, 0.5)
RANGES = {"low": (0.02, 0.2), "high": (0.2, 0.5)}
RULES = ("cacheblend", "prophetkv")
STAGES = ("setup", "qkv_rope", "kv_scatter", "attention", "o_proj", "mlp", "lm_head")
BASE_STAGES = ("setup", "qkv_rope", "kv_scatter", "o_proj", "mlp", "lm_head")
KEYS = ("replica_total", "attention", "base", "mlp", "qkv_rope", "o_proj")
LOCAL_KEYS = ("base", "replica_total", "attention", "mlp")
DECOMP_SOURCE = "slope_decomp.json"

SERIES = {
    "0.5B cuDNN": {
        "model": "Qwen/Qwen2.5-0.5B-Instruct", "tag": "0.5b", "layers": 24,
        "suffix": "cudnn_normal", "masked_attention": "cudnn",
        "ps": (0.02, 0.2, 0.5), "decomp": "0.5B",
        "cudnn_masked": {0.02: True, 0.2: True, 0.5: True},
    },
    "0.5B auto": {
        "model": "Qwen/Qwen2.5-0.5B-Instruct", "tag": "0.5b", "layers": 24,
        "suffix": "auto_normal", "masked_attention": "auto",
        "ps": (0.02, 0.05, 0.1, 0.2, 0.5), "decomp": None,
        "cudnn_masked": {0.02: None, 0.05: None, 0.1: True, 0.2: True, 0.5: True},
    },
    "1.5B cuDNN": {
        "model": "Qwen/Qwen2.5-1.5B-Instruct", "tag": "1.5b", "layers": 28,
        "suffix": "cudnn_normal", "masked_attention": "cudnn",
        "ps": (0.02, 0.2, 0.5), "decomp": "1.5B",
        "cudnn_masked": {0.02: True, 0.2: True, 0.5: True},
    },
    "3B cuDNN": {
        "model": "Qwen/Qwen2.5-3B-Instruct", "tag": "3b", "layers": 36,
        "suffix": "cudnn_normal", "masked_attention": "cudnn",
        "ps": (0.02, 0.2, 0.5), "decomp": "3B",
        "cudnn_masked": {0.02: True, 0.2: True, 0.5: True},
    },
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


def _zero_float(x):
    return type(x) in (int, float) and x == 0.0


def _loadavg_ok(x):
    return isinstance(x, list) and len(x) >= 1 and all(type(v) in (int, float) for v in x)


def _bd_file(res_dir: pathlib.Path, cfg: dict, p: float) -> pathlib.Path:
    return res_dir / f"stage2_breakdown_{cfg['tag']}_example0_p{p:g}_{cfg['suffix']}.json"


def _tm_file(res_dir: pathlib.Path, cfg: dict, p: float) -> pathlib.Path:
    return res_dir / f"timing_{cfg['tag']}_n1_p{p:g}_{cfg['suffix']}.json"


def load_breakdowns(res_dir: pathlib.Path, cfg: dict) -> tuple:
    bpt = {}
    for p in cfg["ps"]:
        fn = _bd_file(res_dir, cfg, p)
        d = _load(fn)
        idx = d.get("index")
        meta = (d.get("model"), d.get("masked_attention"), d.get("warmups"), d.get("repeats"),
                d.get("softmax_domain"))
        if meta != (cfg["model"], cfg["masked_attention"], WARMUPS, REPEATS, "context") \
                or type(idx) is not int or idx != 0:
            raise ValueError(f"{fn.name}: unexpected metadata {meta} index={idx!r}")
        if not _same_p(d.get("p"), p):
            raise ValueError(f"{fn.name}: p {d.get('p')!r} != {p}")
        if d.get("replica_logits_equal") is not True or not _zero_float(d.get("replica_max_abs_diff")):
            raise ValueError(f"{fn.name}: replica logits not equal to the engine")
        if d.get("n_layers") != cfg["layers"]:
            raise ValueError(f"{fn.name}: n_layers {d.get('n_layers')!r} != {cfg['layers']}")
        if d.get("n_selected") != top_p_count(C, p):
            raise ValueError(f"{fn.name}: n_selected {d.get('n_selected')!r} != {top_p_count(C, p)}")
        if d.get("C") != C or d.get("Q") != Q:
            raise ValueError(f"{fn.name}: C/Q {d.get('C')}/{d.get('Q')} != {C}/{Q}")
        if not isinstance(d.get("timestamp"), str) or not d["timestamp"] \
                or not _loadavg_ok(d.get("loadavg")):
            raise ValueError(f"{fn.name}: carries no timestamp/loadavg")
        rt = d.get("replica_total_samples_ms")
        if not isinstance(rt, list) or len(rt) != REPEATS:
            raise ValueError(f"{fn.name}: {len(rt) if isinstance(rt, list) else rt!r} "
                             f"replica_total samples != {REPEATS}")
        sm = d.get("samples_ms")
        for s in STAGES:
            xs = sm.get(s) if isinstance(sm, dict) else None
            if not isinstance(xs, list) or len(xs) != REPEATS:
                raise ValueError(f"{fn.name}: stage {s} does not carry {REPEATS} samples")
        bpt[p] = d
    datasets = {d.get("dataset") for d in bpt.values()}
    if len(datasets) != 1 or None in datasets:
        raise ValueError(f"{cfg['tag']} ({cfg['suffix']}): breakdown runs name different datasets: "
                         f"{sorted(datasets, key=str)}")
    stamps = [bpt[p]["timestamp"] for p in cfg["ps"]]
    if not all(stamps[i] < stamps[i + 1] for i in range(len(stamps) - 1)):
        raise ValueError(f"{cfg['tag']} ({cfg['suffix']}): breakdown runs not in forward p order: {stamps}")
    return bpt, datasets.pop()


def load_timings(res_dir: pathlib.Path, cfg: dict, dataset: str) -> dict:
    tm = {}
    for p in cfg["ps"]:
        fn = _tm_file(res_dir, cfg, p)
        d = _load(fn)
        meta = (d.get("model"), d.get("n"), d.get("start"), d.get("layout"),
                d.get("softmax_domain"), d.get("masked_attention"),
                d.get("check_layer"), d.get("warmups"), d.get("repeats"))
        want = (cfg["model"], 1, 0, "raw", "context", cfg["masked_attention"],
                CHECK_LAYER, WARMUPS, REPEATS)
        if meta != want:
            raise ValueError(f"{fn.name}: unexpected metadata {meta}")
        if not _same_p(d.get("p"), p):
            raise ValueError(f"{fn.name}: p {d.get('p')!r} != {p}")
        if d.get("dataset") != dataset:
            raise ValueError(f"{fn.name}: dataset {d.get('dataset')!r} != {dataset!r}")
        if d.get("cudnn_masked") is not cfg["cudnn_masked"][p]:
            raise ValueError(f"{fn.name}: cudnn_masked {d.get('cudnn_masked')!r}, "
                             f"expected {cfg['cudnn_masked'][p]!r}")
        if not isinstance(d.get("examples"), list) or len(d["examples"]) != 1 \
                or not isinstance(d["examples"][0], dict) \
                or type(d["examples"][0].get("index")) is not int \
                or d["examples"][0].get("index") != 0:
            raise ValueError(f"{fn.name}: expected example 0 only")
        ex = d["examples"][0]
        if ex.get("C") != C or ex.get("Q") != Q:
            raise ValueError(f"{fn.name}: C/Q {ex.get('C')}/{ex.get('Q')} != {C}/{Q}")
        if not isinstance(d.get("timestamp"), str) or not d["timestamp"] \
                or not _loadavg_ok(d.get("loadavg")):
            raise ValueError(f"{fn.name}: missing timestamp/loadavg")
        tm[p] = d
    stamps = [tm[p]["timestamp"] for p in cfg["ps"]]
    if not all(stamps[i] < stamps[i + 1] for i in range(len(stamps) - 1)):
        raise ValueError(f"{cfg['tag']} ({cfg['suffix']}): timing runs not in forward p order: {stamps}")
    return tm


def sweep_mean_full(res_dir: pathlib.Path, cfg: dict, dataset: str) -> float:
    """Mean full prefill of the six stored normal-speed sweep timing files."""
    fulls = []
    for p in PS6:
        fn = res_dir / f"timing_{cfg['tag']}_n1_p{p:g}.json"
        d = _load(fn)
        meta = (d.get("model"), d.get("n"), d.get("start"), d.get("layout"),
                d.get("softmax_domain"), d.get("masked_attention"),
                d.get("check_layer"), d.get("warmups"), d.get("repeats"))
        want = (cfg["model"], 1, 0, "raw", "context", "auto", CHECK_LAYER, WARMUPS, REPEATS)
        if meta != want:
            raise ValueError(f"{fn.name}: unexpected metadata {meta}")
        if not _same_p(d.get("p"), p):
            raise ValueError(f"{fn.name}: p {d.get('p')!r} != {p}")
        if d.get("dataset") != dataset:
            raise ValueError(f"{fn.name}: dataset {d.get('dataset')!r} != {dataset!r}")
        if not isinstance(d.get("examples"), list) or len(d["examples"]) != 1 \
                or not isinstance(d["examples"][0], dict) \
                or type(d["examples"][0].get("index")) is not int \
                or d["examples"][0].get("index") != 0:
            raise ValueError(f"{fn.name}: expected example 0 only")
        ex = d["examples"][0]
        if ex.get("C") != C or ex.get("Q") != Q:
            raise ValueError(f"{fn.name}: C/Q {ex.get('C')}/{ex.get('Q')} != {C}/{Q}")
        fulls.append(d["summary"]["full"]["mean_ms"])
    return sum(fulls) / len(fulls)


def build_series(res_dir: pathlib.Path, name: str, cfg: dict) -> dict:
    bpt, dataset = load_breakdowns(res_dir, cfg)
    tm = load_timings(res_dir, cfg, dataset)
    if not (bpt[cfg["ps"][-1]]["timestamp"] < tm[cfg["ps"][0]]["timestamp"]):
        raise ValueError(f"{name}: breakdown timestamps do not precede the timing timestamps")
    mean_full = sweep_mean_full(res_dir, cfg, dataset)
    full_rows = full_cost(cfg["layers"], C, Q)["rows"]
    rows_price = {"cacheblend": (cfg["layers"] - CHECK_LAYER) * 1000.0 / full_rows * mean_full,
                  "prophetkv": cfg["layers"] * 1000.0 / full_rows * mean_full}
    n = {p: top_p_count(C, p) for p in cfg["ps"]}
    dn = {k: (n[b] - n[a]) / 1000.0 for k, (a, b) in RANGES.items()}

    def base_samples(d):
        return [r - a for r, a in zip(d["replica_total_samples_ms"], d["samples_ms"]["attention"])]

    def mean(p, k):
        d = bpt[p]
        if k == "replica_total":
            return d["replica_total"]["mean_ms"]
        if k == "base":
            return d["replica_total"]["mean_ms"] - d["summary"]["attention"]["mean_ms"]
        return d["summary"][k]["mean_ms"]

    def median(p, k):
        d = bpt[p]
        if k == "replica_total":
            return d["replica_total"]["median_ms"]
        if k == "base":
            return d["replica_total"]["median_ms"] - d["summary"]["attention"]["median_ms"]
        return d["summary"][k]["median_ms"]

    def samples(p, k):
        d = bpt[p]
        if k == "replica_total":
            return d["replica_total_samples_ms"]
        if k == "base":
            return base_samples(d)
        return d["samples_ms"][k]

    slopes = {k: {key: (mean(b, key) - mean(a, key)) / dn[k] for key in KEYS}
              for k, (a, b) in RANGES.items()}
    slope_se = {k: {key: math.sqrt(_sem(samples(a, key)) ** 2 + _sem(samples(b, key)) ** 2) / dn[k]
                    for key in KEYS} for k, (a, b) in RANGES.items()}
    jumps = {key: slopes["high"][key] - slopes["low"][key] for key in KEYS}
    jump_se = {}
    for key in KEYS:
        jump_se[key] = math.sqrt(
            (_sem(samples(0.02, key)) / dn["low"]) ** 2
            + (_sem(samples(0.2, key)) * (1.0 / dn["low"] + 1.0 / dn["high"])) ** 2
            + (_sem(samples(0.5, key)) / dn["high"]) ** 2)
    med_slopes = {k: {key: (median(b, key) - median(a, key)) / dn[k] for key in KEYS}
                  for k, (a, b) in RANGES.items()}
    med_jumps = {key: med_slopes["high"][key] - med_slopes["low"][key] for key in KEYS}

    local = {}
    for a, b in zip(cfg["ps"], cfg["ps"][1:]):
        dloc = (n[b] - n[a]) / 1000.0
        local[f"{a:g}->{b:g}"] = {
            "dn": round(dloc, 3),
            "slopes": {key: _r2((mean(b, key) - mean(a, key)) / dloc) for key in LOCAL_KEYS},
            "slope_se": {key: _r2(math.sqrt(_sem(samples(a, key)) ** 2 + _sem(samples(b, key)) ** 2) / dloc)
                         for key in LOCAL_KEYS},
        }

    base_stage_slope = {k: {s: (mean(b, s) - mean(a, s)) / dn[k] for s in BASE_STAGES}
                        for k, (a, b) in RANGES.items()}
    base_stage_share = {k: {s: round(base_stage_slope[k][s] / slopes[k]["base"], 4) for s in BASE_STAGES}
                        for k in RANGES}

    out = {
        "tag": cfg["tag"], "model": cfg["model"], "layers": cfg["layers"],
        "suffix": cfg["suffix"], "masked_attention": cfg["masked_attention"],
        "C": C, "Q": Q,
        "breakdown_files": [_rel(_bd_file(res_dir, cfg, p)) for p in cfg["ps"]],
        "timing_files": [_rel(_tm_file(res_dir, cfg, p)) for p in cfg["ps"]],
        "points": [{"p": p, "selected": n[p], "replica_total_ms": bpt[p]["replica_total"]["mean_ms"],
                    "attention_ms": bpt[p]["summary"]["attention"]["mean_ms"],
                    "base_ms": _r2(mean(p, "base"))} for p in cfg["ps"]],
        "mean_full_ms": _r2(mean_full),
        "full_rows": full_rows,
        "rows_price_ms_per_1000": {r: _r2(rows_price[r]) for r in RULES},
        "timing_full_ms_range": [min(tm[p]["summary"]["full"]["mean_ms"] for p in cfg["ps"]),
                                 max(tm[p]["summary"]["full"]["mean_ms"] for p in cfg["ps"])],
        "loadavg_range": [min([bpt[p]["loadavg"][0] for p in cfg["ps"]]
                              + [tm[p]["loadavg"][0] for p in cfg["ps"]]),
                          max([bpt[p]["loadavg"][0] for p in cfg["ps"]]
                              + [tm[p]["loadavg"][0] for p in cfg["ps"]])],
        "slopes": {k: {key: _r2(slopes[k][key]) for key in KEYS} for k in RANGES},
        "slope_se": {k: {key: _r2(slope_se[k][key]) for key in KEYS} for k in RANGES},
        "jumps_high_minus_low": {key: _r2(jumps[key]) for key in KEYS},
        "jump_se": {key: _r2(jump_se[key]) for key in KEYS},
        "median_jumps_high_minus_low": {key: _r2(med_jumps[key]) for key in KEYS},
        "local_slopes": local,
        "base_over_replica": {k: round(slopes[k]["base"] / slopes[k]["replica_total"], 4) for k in RANGES},
        "base_over_rows_price": {k: {r: round(slopes[k]["base"] / rows_price[r], 4) for r in RULES}
                                 for k in RANGES},
        "rows_price_over_base": {k: {r: round(rows_price[r] / slopes[k]["base"], 4) for r in RULES}
                                 for k in RANGES},
        "base_stage_slopes": {k: {s: _r2(base_stage_slope[k][s]) for s in BASE_STAGES} for k in RANGES},
        "base_stage_share": base_stage_share,
    }
    raw = {"base_mean": {p: mean(p, "base") for p in cfg["ps"]},
           "base_se": {p: _sem(base_samples(bpt[p])) for p in cfg["ps"]},
           "slopes": slopes, "slope_se": slope_se, "jumps": jumps, "jump_se": jump_se}
    if cfg["decomp"] is not None:
        src = _load(res_dir / DECOMP_SOURCE)["models"][cfg["decomp"]]
        if src["timing"]["mean_full_ms"] != out["mean_full_ms"]:
            raise ValueError(f"{name}: mean full {src['timing']['mean_full_ms']} != {out['mean_full_ms']}")
        if src["timing"]["rows_price_ms_per_1000"] != out["rows_price_ms_per_1000"]:
            raise ValueError(f"{name}: rows price {src['timing']['rows_price_ms_per_1000']} != "
                             f"{out['rows_price_ms_per_1000']}")
        inferred = src["base"]
        out["inferred"] = {
            "source": f"bench/results/{DECOMP_SOURCE}",
            "base": inferred,
            "base_over_rows_price": src["base_over_rows_price"],
        }
        out["measured_minus_inferred_base"] = {
            k: {r: _r2(slopes[k]["base"] - inferred[k][r]) for r in RULES} for k in RANGES}
    return out, raw


def build(res_dir: pathlib.Path) -> dict:
    built = {name: build_series(res_dir, name, cfg) for name, cfg in SERIES.items()}
    series = {name: pair[0] for name, pair in built.items()}
    raw = {name: pair[1] for name, pair in built.items()}
    auto, cud = series["0.5B auto"], series["0.5B cuDNN"]
    ra, rc = raw["0.5B auto"], raw["0.5B cuDNN"]
    same_p = {}
    for p in cud["points"]:
        pv = p["p"]
        a = {pt["p"]: pt for pt in auto["points"]}[pv]
        d_base = ra["base_mean"][pv] - rc["base_mean"][pv]
        se_base = math.sqrt(ra["base_se"][pv] ** 2 + rc["base_se"][pv] ** 2)
        same_p[f"{pv:g}"] = {"base_ms": _r2(d_base), "base_se_ms": _r2(se_base),
                             "base_t": _r2(d_base / se_base),
                             "replica_total_ms": _r2(a["replica_total_ms"] - p["replica_total_ms"]),
                             "attention_ms": _r2(a["attention_ms"] - p["attention_ms"])}
    slope_diff = {}
    for k in ("low", "high"):
        d_ = ra["slopes"][k]["base"] - rc["slopes"][k]["base"]
        se = math.sqrt(ra["slope_se"][k]["base"] ** 2 + rc["slope_se"][k]["base"] ** 2)
        slope_diff[k] = {"diff": _r2(d_), "se": _r2(se), "t": _r2(d_ / se)}
    d_ = ra["jumps"]["base"] - rc["jumps"]["base"]
    se = math.sqrt(ra["jump_se"]["base"] ** 2 + rc["jump_se"]["base"] ** 2)
    slope_diff["jump"] = {"diff": _r2(d_), "se": _r2(se), "t": _r2(d_ / se)}
    return {
        "tool": "bench/base_slope.py",
        "ranges": {"low": [0.02, 0.2], "high": [0.2, 0.5]},
        "series": series,
        "same_p_auto_minus_cudnn": same_p,
        "auto_minus_cudnn_base": slope_diff,
    }


def main(argv=None) -> int:
    args = parse_args(argv)
    res = build(pathlib.Path(args.res_dir))
    for name, s in res["series"].items():
        print(f"== {name}: base slopes {s['slopes']['low']['base']} -> {s['slopes']['high']['base']} "
              f"(jump {s['jumps_high_minus_low']['base']:+.2f} +/- {s['jump_se']['base']:.2f}), "
              f"base / rows price {s['base_over_rows_price']}")
    print("same-p auto - cuDNN:", res["same_p_auto_minus_cudnn"])
    if args.out:
        outp = pathlib.Path(args.out)
        outp.parent.mkdir(parents=True, exist_ok=True)
        outp.write_text(json.dumps(res, indent=1))
        print("wrote", outp)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
