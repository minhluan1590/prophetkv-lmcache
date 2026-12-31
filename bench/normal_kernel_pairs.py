#!/usr/bin/env python3
"""Normal-speed 0.5B low-p masked-attention kernel pairs (pure Python on stored JSONs).

Usage (from the repo root, CPU):

    python bench/normal_kernel_pairs.py --out bench/results/normal_kernel_pairs_0.5b.json
    python bench/normal_kernel_pairs.py --suffix normalspeed \
        --out bench/results/normal_kernel_pairs_0.5b_normalspeed.json

Reads the 18 stored timing files

    bench/results/timing_0.5b_n1_p{0.02,0.05,0.1}_<suffix>_{cudnn,default}_r{1,2,3}.json

where ``--suffix`` is the run-set tag (default ``normalpair``, the
near-normal-speed session; ``normalspeed`` is the 1 Jan 2027 normal-speed
session; letters, digits and underscore only).

(0.5B, Musique example 0, ``--masked-attention`` forced to cuDNN or the
default kernel; 2 warm-ups, 20 repeats).  Per p there are three back-to-back
pairs, interleaved to cancel drift: r1 cudnn then default, r2 default then
cudnn, r3 cudnn then default, so the sign of the paired difference must not
follow the order.  The pair at p = 0.02 (120 selected tokens, R = 165 rows)
and the one at p = 0.05 (300 selected, R = 345) are below the engine's
row-adaptive switch (default at R <= 400); p = 0.1 (600 selected, R = 645)
is above it.

The report gives, per p:

* the three paired default-minus-cuDNN differences (difference of the two
  runs' stored summary ``mean_ms``, and of their per-example mode medians),
  the cuDNN/default mean ratio, their mean / min / max and whether all three
  have the same sign;
* the session profile: the 18 runs' full prefill range against the
  normal-speed 114.35 ms and the load average range at the run starts;
* for comparison the stored round-54 loaded-session diffs
  (``lowp_kernel_pairs_0.5b.json``) and the round-35/36 pre-switch pairs
  (``timing_0.5b_n1_p{p}_auto.json`` minus ``..._default_attn.json``; there
  ``auto`` still chose cuDNN at every shape).

No GPU and no timing: every number is arithmetic on the stored JSONs.
"""

from __future__ import annotations

import argparse
import json
import pathlib
import re
import sys

ROOT = pathlib.Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from bench import cost_model as cm  # noqa: E402

MODEL = "Qwen/Qwen2.5-0.5B-Instruct"
TAG = "0.5b"
PS = (0.02, 0.05, 0.1)
ROUNDS = (1, 2, 3)
KERNELS = ("cudnn", "default")
RULES = ("cacheblend", "prophetkv")
EXPECTED_CUDNN_MASKED = {"cudnn": True, "default": None}
NORMAL_FULL_MS = 114.35
# r1 and r3 run cudnn first, r2 runs default first.
ORDER = {1: ("cudnn", "default"), 2: ("default", "cudnn"), 3: ("cudnn", "default")}


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--res-dir", default=str(ROOT / "bench" / "results"))
    ap.add_argument("--probe", default=str(
        ROOT / "bench" / "results" / "masked_attn_scaling.json"))
    ap.add_argument("--check-layer", type=int, default=1)
    ap.add_argument("--suffix", default="normalpair", type=_check_suffix,
                    help="file-name tag of the run set, as in "
                         "timing_<tag>_n1_p<p>_<suffix>_<kernel>_r<i>.json "
                         "(letters, digits and underscore only)")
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


def _same_p(value, p: float) -> bool:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return False
    return abs(float(value) - p) <= 1e-12


def _check_suffix(suffix: str) -> str:
    """The suffix is interpolated into file names: keep it to a plain word."""
    if not isinstance(suffix, str) or not re.fullmatch(r"[A-Za-z0-9_]+", suffix):
        raise ValueError(f"invalid suffix {suffix!r}: letters, digits and underscore only")
    return suffix


def _fname(p: float, kernel: str, rnd: int, suffix: str) -> str:
    return f"timing_{TAG}_n1_p{p:g}_{suffix}_{kernel}_r{rnd}.json"


def _read(res_dir: pathlib.Path, p: float, kernel: str, rnd: int, suffix: str,
          check_layer: int) -> dict:
    fn = res_dir / _fname(p, kernel, rnd, suffix)
    d = _load(fn)
    meta = (d.get("model"), d.get("n"), d.get("start"), d.get("layout"),
            d.get("softmax_domain"), d.get("masked_attention"),
            d.get("check_layer"), d.get("warmups"), d.get("repeats"))
    want = (MODEL, 1, 0, "raw", "context", kernel, check_layer, 2, 20)
    if meta != want:
        raise ValueError(f"{fn.name}: expected {want}, got {meta}")
    if not _same_p(d.get("p"), p):
        raise ValueError(f"{fn.name}: p {d.get('p')!r} != {p}")
    if d.get("cudnn_masked") != EXPECTED_CUDNN_MASKED[kernel]:
        raise ValueError(f"{fn.name}: cudnn_masked {d.get('cudnn_masked')!r} "
                         f"!= {EXPECTED_CUDNN_MASKED[kernel]!r}")
    if len(d["examples"]) != 1 or d["examples"][0].get("index") != 0:
        raise ValueError(f"{fn.name}: expected example 0 only")
    return d


def _pair_stats(diffs: list[float], ratios: list[float]) -> dict:
    """Mean / min / max of the paired differences and whether all share a sign.

    ``diffs`` are the unrounded values: the sign flags and the min / max are
    read from them (a raw -0.004 rounds to -0.0 in the listed 2-dp copies)."""
    return {
        "diffs_ms": [round(x, 2) for x in diffs],
        "mean_ms": round(sum(diffs) / len(diffs), 2),
        "min_ms": round(min(diffs), 2),
        "max_ms": round(max(diffs), 2),
        "all_negative": bool(all(x < 0 for x in diffs)),
        "all_positive": bool(all(x > 0 for x in diffs)),
        "ratios_cudnn_default": [round(x, 4) for x in ratios],
    }


def _earlier(res_dir: pathlib.Path) -> dict:
    """The stored comparison points: round-54 loaded-session diffs and the
    round-35/36 pre-switch pairs (auto minus default_attn; auto was cuDNN)."""
    lowp = _load(res_dir / "lowp_kernel_pairs_0.5b.json")
    loaded = {f"{p:g}": {r: lowp["paired_differences"][f"{p:g}"][r]["default_minus_cudnn_ms"]
                         for r in RULES} for p in PS}
    old = {}
    for p in PS:
        a = _load(res_dir / f"timing_{TAG}_n1_p{p:g}_auto.json")
        b = _load(res_dir / f"timing_{TAG}_n1_p{p:g}_default_attn.json")
        if a.get("masked_attention") != "auto" or b.get("masked_attention") != "default":
            raise ValueError(f"pre-switch pair at p={p:g}: unexpected masked_attention")
        rec = {r: round(b["summary"][r]["mean_ms"] - a["summary"][r]["mean_ms"], 2)
               for r in RULES}
        rec["full_auto_ms"] = a["summary"]["full"]["mean_ms"]
        rec["full_default_ms"] = b["summary"]["full"]["mean_ms"]
        old[f"{p:g}"] = rec
    return {
        "round54_loaded_default_minus_cudnn_ms": loaded,
        "round35_36_pre_switch_default_minus_auto_ms": old,
    }


def build(res_dir: pathlib.Path, probe_path: pathlib.Path, check_layer: int,
          suffix: str = "normalpair") -> dict:
    _check_suffix(suffix)
    runs = {(p, k, i): _read(res_dir, p, k, i, suffix, check_layer)
            for p in PS for k in KERNELS for i in ROUNDS}
    all_runs = list(runs.values())
    platforms = {(d.get("torch"), d.get("gpu")) for d in all_runs}
    if len(platforms) != 1:
        raise ValueError(f"runs disagree on torch / gpu: {sorted(platforms, key=str)}")
    if None in platforms.pop():
        raise ValueError("runs missing torch / gpu")
    stamps_all = [d.get("timestamp") for d in all_runs]
    if any(t is None for t in stamps_all) or len(set(stamps_all)) != len(stamps_all):
        raise ValueError("stored timestamps are missing or not distinct across the 18 runs")
    # The stored timestamps must show the runs in the planned order
    # (p = 0.02, 0.05, 0.1; per p r1 cudnn->default, r2 default->cudnn,
    # r3 cudnn->default), so the r1/r2/r3 order labels cannot drift.
    planned = [(p, i, k) for p in PS for i in ROUNDS for k in ORDER[i]]
    actual = sorted((d["timestamp"], p, i, k) for p in PS for i in ROUNDS
                    for k in KERNELS for d in [runs[(p, k, i)]])
    if [(p, i, k) for _, p, i, k in actual] != planned:
        raise ValueError("stored timestamps do not follow the planned run order "
                         f"{ORDER}; got " + ", ".join(f"p={p:g} r={i} {k}"
                                                       for _, p, i, k in actual))
    Cs = {d["examples"][0]["C"] for d in all_runs}
    Qs = {d["examples"][0]["Q"] for d in all_runs}
    if len(Cs) != 1 or len(Qs) != 1:
        raise ValueError(f"timing examples differ in C / Q: {sorted(Cs)} / {sorted(Qs)}")
    C, Q = Cs.pop(), Qs.pop()
    Ds = {d.get("dataset") for d in all_runs}
    if len(Ds) != 1 or None in Ds:
        raise ValueError(f"timing files differ in dataset: {sorted(Ds, key=str)}")
    dataset = Ds.pop()

    probe = _load(probe_path)
    if probe.get("dataset") != dataset:
        raise ValueError(f"probe dataset {probe.get('dataset')!r} != timing dataset {dataset!r}")
    entry = next((m for m in probe.get("models", {}).values()
                  if m.get("model") == MODEL), None)
    if entry is None or entry.get("num_layers") is None:
        raise ValueError(f"model {MODEL} (num_layers) not found in probe {probe_path}")
    L = int(entry["num_layers"])
    if probe.get("query") != Q:
        raise ValueError(f"probe query {probe.get('query')!r} != timing Q {Q}")

    fulls, loads, stamps = [], [], []
    points = []
    for p in PS:
        for i in ROUNDS:
            for k in ORDER[i]:
                d = runs[(p, k, i)]
                s = d["summary"]
                ex = d["examples"][0]["modes"]
                fulls.append(s["full"]["mean_ms"])
                loads.append(d["loadavg"][0])
                stamps.append(d["timestamp"])
                points.append({
                    "p": p, "round": i, "kernel": k,
                    "order": "first" if k == ORDER[i][0] else "second",
                    "full_ms": s["full"]["mean_ms"],
                    "cacheblend_ms": s["cacheblend"]["mean_ms"],
                    "cacheblend_median_ms": ex["cacheblend"]["median_ms"],
                    "prophetkv_ms": s["prophetkv"]["mean_ms"],
                    "prophetkv_median_ms": ex["prophetkv"]["median_ms"],
                    "timestamp": d.get("timestamp"), "loadavg": d.get("loadavg"),
                })

    pairs, paired = {}, {}
    for p in PS:
        rows = []
        diffs = {r: [] for r in RULES}
        mdiffs = {r: [] for r in RULES}
        ratios = {r: [] for r in RULES}
        for i in ROUNDS:
            dc, dd = runs[(p, "cudnn", i)], runs[(p, "default", i)]
            rec = {"round": i, "order": ",".join(ORDER[i])}
            for r in RULES:
                dmean = dd["summary"][r]["mean_ms"] - dc["summary"][r]["mean_ms"]
                dmed = (dd["examples"][0]["modes"][r]["median_ms"]
                        - dc["examples"][0]["modes"][r]["median_ms"])
                ratio = dc["summary"][r]["mean_ms"] / dd["summary"][r]["mean_ms"]
                rec[r] = {"default_minus_cudnn_ms": round(dmean, 2),
                          "median_difference_ms": round(dmed, 2),
                          "cudnn_default_ratio": round(ratio, 4)}
                diffs[r].append(dmean)
                mdiffs[r].append(dmed)
                ratios[r].append(ratio)
            rows.append(rec)
        pairs[f"{p:g}"] = rows
        paired[f"{p:g}"] = {"selected": cm.top_p_count(C, p), "rounds": len(ROUNDS)}
        for r in RULES:
            st = _pair_stats(diffs[r], ratios[r])
            st["median_diffs_ms"] = [round(x, 2) for x in mdiffs[r]]
            st["median_mean_ms"] = round(sum(mdiffs[r]) / len(mdiffs[r]), 2)
            paired[f"{p:g}"][r] = st

    return {
        "tool": "bench/normal_kernel_pairs.py",
        "model": MODEL, "dataset": dataset,
        "num_layers": L, "check_layer": check_layer,
        "C": C, "Q": Q, "warmups": 2, "repeats": 20,
        "torch": runs[(PS[0], "default", 1)].get("torch"),
        "gpu": runs[(PS[0], "default", 1)].get("gpu"),
        "suffix": suffix,
        "design": "per p three back-to-back pairs: r1 cudnn->default, r2 default->cudnn, "
                  "r3 cudnn->default; one timing.py run per (kernel, round); example 0",
        "files": [_rel(res_dir / _fname(p, k, i, suffix)) for p in PS for i in ROUNDS
                  for k in ORDER[i]],
        "session": {
            "first_timestamp": min(stamps), "last_timestamp": max(stamps),
            "loadavg_min": min(loads), "loadavg_max": max(loads),
            "full_ms_min": min(fulls), "full_ms_max": max(fulls),
            "normal_full_ms": NORMAL_FULL_MS,
            "full_over_normal": [round(min(fulls) / NORMAL_FULL_MS, 3),
                                 round(max(fulls) / NORMAL_FULL_MS, 3)],
        },
        "points": points,
        "pairs": pairs,
        "paired": paired,
        "earlier": _earlier(res_dir),
    }


def main(argv=None) -> int:
    args = parse_args(argv)
    res = build(pathlib.Path(args.res_dir), pathlib.Path(args.probe), args.check_layer,
                args.suffix)
    for p in PS:
        q = res["paired"][f"{p:g}"]
        print(f"p={p:g} n={q['selected']} "
              f"CB {q['cacheblend']['diffs_ms']} mean {q['cacheblend']['mean_ms']} | "
              f"PKV {q['prophetkv']['diffs_ms']} mean {q['prophetkv']['mean_ms']}")
    print("session:", res["session"])
    if args.out:
        outp = pathlib.Path(args.out)
        outp.parent.mkdir(parents=True, exist_ok=True)
        outp.write_text(json.dumps(res, indent=1))
        print("wrote", outp)
    return 0


if __name__ == "__main__":
    sys.exit(main())
