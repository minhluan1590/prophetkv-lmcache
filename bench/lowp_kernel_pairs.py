#!/usr/bin/env python3
"""Low-p masked-attention kernel pairs at 0.5B (pure Python on stored JSONs).

Usage (from the repo root, CPU):

    python bench/lowp_kernel_pairs.py --out bench/results/lowp_kernel_pairs_0.5b.json

Reads the six stored timing files

    bench/results/timing_0.5b_n1_p{0.02,0.05,0.1}_lowp_{cudnn,default}.json

(0.5B, Musique example 0, ``--masked-attention`` forced to cuDNN or the
default kernel; 2 warm-ups, 20 repeats; each pair run back to back) and
reports, per p:

* the paired default-minus-cuDNN difference in CacheBlend and ProphetKV ms,
  the difference of the two runs' stored medians (the default run's median
  minus the cuDNN run's), the cuDNN/default mean ratio, and the two runs' own
  full prefill;
* the two-point slope over the p = 0.02 -> 0.1 endpoints only (selected
  120 -> 600 tokens, so 0.48 per 1000; the p = 0.05 point is not in it) of
  that difference per rule and of each kernel's own mean_ms, against the same
  quantities of the stored normal-speed p-sweep
  (``timing_0.5b_n1_p{0.02,0.05,0.1}.json``, ``--masked-attention auto``)
  for reference;
* the kernel probe prediction for the difference at the low rows (per-layer
  lines through probe rows 165 and 600 at C = 6005, i.e. 120 and 555
  selected tokens, times the layer count), as an order check against the
  measured differences.

The pair at p = 0.02 (120 selected tokens, R = 165 rows) is below the
engine's row-adaptive switch (R <= 400), the pair at p = 0.05 (300 selected,
R = 345 rows) is below it too, and p = 0.1 (600 selected, R = 645 rows) is
above it: the interesting question is whether the default kernel's win below
the switch reproduces outside a loaded session.
No GPU and no timing: every number is arithmetic on the stored JSONs.
"""

from __future__ import annotations

import argparse
import json
import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from bench import cost_model as cm  # noqa: E402
from bench.cost_vs_timing import fit_line  # noqa: E402

MODEL = "Qwen/Qwen2.5-0.5B-Instruct"
TAG = "0.5b"
PS = (0.02, 0.05, 0.1)
KERNELS = ("cudnn", "default")
RULES = ("cacheblend", "prophetkv")
PROBE_ROWS = (165, 600)
EXPECTED_CUDNN_MASKED = {"cudnn": True, "default": None}


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--res-dir", default=str(ROOT / "bench" / "results"))
    ap.add_argument("--probe", default=str(
        ROOT / "bench" / "results" / "masked_attn_scaling.json"))
    ap.add_argument("--check-layer", type=int, default=1)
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
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return False
    return abs(float(value) - p) <= 1e-12


def _read(res_dir: pathlib.Path, suffix: str, p: float, kernel: str) -> dict:
    fn = res_dir / f"timing_{TAG}_n1_p{p:g}_{suffix}_{kernel}.json"
    d = _load(fn)
    meta = (d.get("model"), d.get("n"), d.get("start"), d.get("layout"),
            d.get("softmax_domain"), d.get("masked_attention"),
            d.get("check_layer"), d.get("warmups"), d.get("repeats"))
    want = (MODEL, 1, 0, "raw", "context", kernel, 1, 2, 20)
    if meta != want:
        raise ValueError(f"{fn.name}: expected {want}, got {meta}")
    if not _same_p(d.get("p"), p):
        raise ValueError(f"{fn.name}: p {d.get('p')!r} != {p}")
    if d.get("cudnn_masked") != EXPECTED_CUDNN_MASKED[kernel]:
        raise ValueError(f"{fn.name}: cudnn_masked {d.get('cudnn_masked')!r} "
                         f"!= {EXPECTED_CUDNN_MASKED[kernel]!r}")
    if len(d["examples"]) != 1:
        raise ValueError(f"{fn.name}: expected 1 example, got {len(d['examples'])}")
    if d["examples"][0].get("index") != 0:
        raise ValueError(f"{fn.name}: example index {d['examples'][0].get('index')!r} != 0")
    return d


def build(res_dir: pathlib.Path, probe_path: pathlib.Path, check_layer: int) -> dict:
    runs = {}
    for p in PS:
        runs[p] = {k: _read(res_dir, "lowp", p, k) for k in KERNELS}
    # Normal-speed auto reference runs (same example, same repeats).
    auto = {p: _read_auto(res_dir, p) for p in PS}
    all_runs = [r for v in runs.values() for r in v.values()] + list(auto.values())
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
    if entry is None:
        raise ValueError(f"model {MODEL} not found in probe {probe_path}")
    if probe.get("query") != Q or entry.get("num_layers") is None:
        raise ValueError(f"probe query {probe.get('query')!r} != timing Q {Q}")
    L = int(entry["num_layers"])
    shapes = {sh["rows"]: sh for sh in entry["shapes"]
              if sh.get("C") == C and sh.get("rows") in PROBE_ROWS}
    if sorted(shapes) != list(PROBE_ROWS):
        raise ValueError(f"probe shapes at C={C}: rows {sorted(shapes)} != {list(PROBE_ROWS)}")
    if shapes[PROBE_ROWS[0]].get("n_selected") != cm.top_p_count(C, PS[0]):
        raise ValueError(f"probe rows {PROBE_ROWS[0]} n_selected "
                         f"{shapes[PROBE_ROWS[0]].get('n_selected')!r} != {cm.top_p_count(C, PS[0])}")
    if shapes[PROBE_ROWS[1]].get("n_selected") != 555:
        raise ValueError(f"probe rows {PROBE_ROWS[1]} n_selected "
                         f"{shapes[PROBE_ROWS[1]].get('n_selected')!r} != 555")
    probe_fit = {}
    for k in KERNELS:
        probe_fit[k] = fit_line([r / 1000.0 for r in PROBE_ROWS],
                                [shapes[r][k]["mean_ms"] for r in PROBE_ROWS])["slope"] * L
    predicted = probe_fit["default"] - probe_fit["cudnn"]

    def point(d, kernel, p):
        s = d["summary"]
        return {"p": p, "kernel": kernel, "selected": cm.top_p_count(C, p),
                "full_ms": s["full"]["mean_ms"],
                "cacheblend_ms": s["cacheblend"]["mean_ms"],
                "prophetkv_ms": s["prophetkv"]["mean_ms"],
                "timestamp": d.get("timestamp"), "loadavg": d.get("loadavg")}

    points = []
    diffs = {}
    for p in PS:
        for k in KERNELS:
            points.append(point(runs[p][k], k, p))
        dc, dd = runs[p]["cudnn"], runs[p]["default"]
        d = {}
        for r in RULES:
            d[r] = {
                "default_minus_cudnn_ms": round(dd["summary"][r]["mean_ms"]
                                                - dc["summary"][r]["mean_ms"], 2),
                "median_difference_ms": round(dd["examples"][0]["modes"][r]["median_ms"]
                                             - dc["examples"][0]["modes"][r]["median_ms"], 2),
                "cudnn_default_ratio": round(dc["summary"][r]["mean_ms"]
                                             / dd["summary"][r]["mean_ms"], 4),
            }
        diffs[p] = d

    dn = (cm.top_p_count(C, PS[-1]) - cm.top_p_count(C, PS[0])) / 1000.0

    def two_point_slope(ys):
        # The slope between the p = 0.02 and p = 0.1 endpoints only (a line
        # through those two points); the p = 0.05 point is not in it.
        return (ys[-1] - ys[0]) / dn

    slopes = {}
    raw = {}
    for k in KERNELS:
        for r in RULES:
            v = two_point_slope([runs[p][k]["summary"][r]["mean_ms"] for p in PS])
            raw[f"{k}_{r}"] = v
            slopes[f"{k}_{r}"] = round(v, 3)
    for r in RULES:
        # Difference of the two kernel endpoint slopes.
        slopes[f"difference_{r}"] = round(raw[f"default_{r}"] - raw[f"cudnn_{r}"], 3)
    auto_slopes = {}
    for r in RULES:
        auto_slopes[r] = round(two_point_slope(
            [auto[p]["summary"][r]["mean_ms"] for p in PS]), 3)

    return {
        "tool": "bench/lowp_kernel_pairs.py",
        "model": MODEL, "dataset": dataset,
        "num_layers": L, "check_layer": check_layer,
        "C": C, "Q": Q, "warmups": 2, "repeats": 20,
        "torch": runs[PS[0]]["cudnn"].get("torch"), "gpu": runs[PS[0]]["cudnn"].get("gpu"),
        "files": [_rel(res_dir / f"timing_{TAG}_n1_p{p:g}_lowp_{k}.json")
                  for p in PS for k in KERNELS],
        "auto_files": [_rel(res_dir / f"timing_{TAG}_n1_p{p:g}.json") for p in PS],
        "probe": _rel(probe_path), "probe_rows": list(PROBE_ROWS),
        "points": points,
        "paired_differences": {f"{p:g}": diffs[p] for p in PS},
        "two_point_slopes_ms_per_1000": slopes,
        "auto_reference_slopes_ms_per_1000": auto_slopes,
        "probe_prediction": {
            "per_layer_slope_ms_per_1000": {k: round(probe_fit[k] / L, 4) for k in KERNELS},
            "attention_slope_ms_per_1000": {k: round(probe_fit[k], 2) for k in KERNELS},
            "predicted_difference_ms_per_1000": round(predicted, 2),
        },
    }


def _read_auto(res_dir: pathlib.Path, p: float) -> dict:
    fn = res_dir / f"timing_{TAG}_n1_p{p:g}.json"
    d = _load(fn)
    meta = (d.get("model"), d.get("n"), d.get("start"), d.get("layout"),
            d.get("softmax_domain"), d.get("masked_attention"),
            d.get("check_layer"), d.get("warmups"), d.get("repeats"))
    want = (MODEL, 1, 0, "raw", "context", "auto", 1, 2, 20)
    if meta != want:
        raise ValueError(f"{fn.name}: expected {want}, got {meta}")
    if not _same_p(d.get("p"), p):
        raise ValueError(f"{fn.name}: p {d.get('p')!r} != {p}")
    if len(d["examples"]) != 1:
        raise ValueError(f"{fn.name}: expected 1 example, got {len(d['examples'])}")
    if d["examples"][0].get("index") != 0:
        raise ValueError(f"{fn.name}: example index {d['examples'][0].get('index')!r} != 0")
    return d


def main(argv=None) -> int:
    args = parse_args(argv)
    res = build(pathlib.Path(args.res_dir), pathlib.Path(args.probe), args.check_layer)
    for p in PS:
        print(f"p={p:g} n={cm.top_p_count(res['C'], p)} "
              f"diff CB {res['paired_differences'][f'{p:g}']['cacheblend']['default_minus_cudnn_ms']} "
              f"PKV {res['paired_differences'][f'{p:g}']['prophetkv']['default_minus_cudnn_ms']} ms")
    print("slopes:", res["two_point_slopes_ms_per_1000"])
    print("probe prediction:", res["probe_prediction"]["predicted_difference_ms_per_1000"])
    if args.out:
        outp = pathlib.Path(args.out)
        outp.parent.mkdir(parents=True, exist_ok=True)
        outp.write_text(json.dumps(res, indent=1))
        print("wrote", outp)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
