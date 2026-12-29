#!/usr/bin/env python3
"""Same-session default-kernel vs cuDNN p-sweep (pure Python on stored JSONs).

Usage (from the repo root, CPU):

    python bench/kernel_slope.py --out bench/results/kernel_slope_0.5b.json

The cost-vs-timing section finds the 0.5B and 1.5B four-point sweep
slopes 13-17 % above the rows price of a selected token (3B: 12 %).
One candidate is the masked-attention kernel: at 0.5B ``auto`` takes the
default kernel at small row counts (R <= 400, i.e. p = 0.02 and 0.05)
and cuDNN above it, and the
stored kernel probe ``bench/results/masked_attn_scaling.json`` puts the
default kernel's per-layer masked-attention time above cuDNN's as R
grows.  This script reads the eight stored timing files

    bench/results/timing_0.5b_n1_p{0.1,0.2,0.3,0.5}_kernelsweep_{cudnn,default}.json

(0.5B, Musique example 0, ``--masked-attention`` forced to cuDNN or the
default kernel; p >= 0.1 keeps R = 645-3,047 rows so both kernels can
run) and reports, per kernel:

* the four-point least-squares line of measured ms against selected
  tokens in thousands for CacheBlend and ProphetKV (stored 2-dp summary
  ``mean_ms``, the basis of the cost-vs-timing fits), and the mean full
  prefill of the kernel's runs;
* the slope as a multiple of the rows price (the analytic rows of a
  selected token priced at that mean full prefill);

then the default minus cuDNN difference in slope, the paired difference
at each p with its own line (slope and intercept), next to the difference
the kernel probe predicts: a line through its per-layer mean ms at
C = 6005, R = 600 / 1,246 / 3,047 for each kernel, times the model's
layer count.  No GPU and no timing: every number is arithmetic on the
stored JSONs.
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

MODEL_TAGS = {
    "Qwen/Qwen2.5-0.5B-Instruct": "0.5b",
    "Qwen/Qwen2.5-1.5B-Instruct": "1.5b",
    "Qwen/Qwen2.5-3B-Instruct": "3b",
}
PS = (0.1, 0.2, 0.3, 0.5)
KERNELS = ("cudnn", "default")
RULES = ("cacheblend", "prophetkv")
PROBE_ROWS = (600, 1246, 3047)
EXPECTED_CUDNN_MASKED = {"cudnn": True, "default": None}


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model", default="Qwen/Qwen2.5-0.5B-Instruct")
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


def build(model: str, res_dir: pathlib.Path, probe_path: pathlib.Path,
          check_layer: int) -> dict:
    """Assemble the per-kernel fits and the kernel-probe prediction."""
    if model not in MODEL_TAGS:
        raise ValueError(f"unknown model {model!r}; expected one of {sorted(MODEL_TAGS)}")
    tag = MODEL_TAGS[model]
    raw = []
    for p in PS:
        for k in KERNELS:
            fn = res_dir / f"timing_{tag}_n1_p{p:g}_kernelsweep_{k}.json"
            with open(fn) as f:
                d = json.load(f)
            meta = (d.get("model"), d.get("n"), d.get("start"), d.get("layout"),
                    d.get("softmax_domain"), d.get("masked_attention"),
                    d.get("check_layer"))
            want = (model, 1, 0, "raw", "context", k, check_layer)
            if meta != want:
                raise ValueError(f"{fn.name}: expected {want}, got {meta}")
            if abs(float(d.get("p", -1)) - p) > 1e-12:
                raise ValueError(f"{fn.name}: p {d.get('p')!r} != {p}")
            if d.get("cudnn_masked") != EXPECTED_CUDNN_MASKED[k]:
                raise ValueError(f"{fn.name}: cudnn_masked {d.get('cudnn_masked')!r} "
                                 f"!= {EXPECTED_CUDNN_MASKED[k]!r}")
            if len(d["examples"]) != 1:
                raise ValueError(f"{fn.name}: expected 1 example, got {len(d['examples'])}")
            raw.append((k, p, fn, d, d["examples"][0]))

    Cs = {ex["C"] for _, _, _, _, ex in raw}
    Qs = {ex["Q"] for _, _, _, _, ex in raw}
    if len(Cs) != 1 or len(Qs) != 1:
        raise ValueError(f"timing examples differ in C / Q: {sorted(Cs)} / {sorted(Qs)}")
    C, Q = Cs.pop(), Qs.pop()
    datasets = {d.get("dataset") for _, _, _, d, _ in raw}
    if len(datasets) != 1:
        raise ValueError(f"timing files name different datasets: {sorted(datasets)}")
    dataset = datasets.pop()
    wr = {(d.get("warmups"), d.get("repeats")) for _, _, _, d, _ in raw}
    if len(wr) != 1:
        raise ValueError(f"timing files differ in warmups / repeats: {sorted(wr)}")
    warmups, repeats = wr.pop()
    env = {(d.get("torch"), d.get("gpu")) for _, _, _, d, _ in raw}
    if len(env) != 1:
        raise ValueError(f"timing files differ in torch / gpu: {sorted(env)}")
    torch_v, gpu = env.pop()

    with open(probe_path) as f:
        probe = json.load(f)
    entry = None
    for m in probe.get("models", {}).values():
        if m.get("model") == model:
            entry = m
            break
    if entry is None:
        raise ValueError(f"model {model} not found in probe {probe_path}")
    if probe.get("query") != Q:
        raise ValueError(f"probe query {probe.get('query')!r} != timing Q {Q}")
    if probe.get("dataset") not in (None, dataset):
        raise ValueError(f"probe dataset {probe.get('dataset')!r} != timing dataset {dataset!r}")
    L = int(entry["num_layers"])
    shapes = {}
    for sh in entry["shapes"]:
        if sh.get("C") == C and sh.get("rows") in PROBE_ROWS:
            shapes[sh["rows"]] = sh
    if sorted(shapes) != list(PROBE_ROWS):
        raise ValueError(f"probe shapes at C={C}: rows {sorted(shapes)} != {list(PROBE_ROWS)}")
    probe_fit = {}
    for k in KERNELS:
        ys = [float(shapes[r][k]["mean_ms"]) for r in PROBE_ROWS]
        f = fit_line([r / 1000.0 for r in PROBE_ROWS], ys)
        probe_fit[k] = f["slope"] * L
    predicted = probe_fit["default"] - probe_fit["cudnn"]

    full = cm.full_cost(L, C, Q)
    by_kernel = {}
    kernels = {}
    raw_fits = {}
    raw_ratios = {}
    for k in KERNELS:
        kp = [(p, fn, d) for kk, p, fn, d, _ in raw if kk == k]
        pts = []
        for p, fn, d in kp:
            s = d["summary"]
            pts.append({
                "p": p, "selected": cm.top_p_count(C, p),
                "full_ms": s["full"]["mean_ms"],
                "cacheblend_ms": s["cacheblend"]["mean_ms"],
                "prophetkv_ms": s["prophetkv"]["mean_ms"],
                "timestamp": d.get("timestamp"),
                "loadavg": d.get("loadavg"),
            })
        xs = [pt["selected"] / 1000.0 for pt in pts]
        fits = {}
        for rule, key in (("cacheblend", "cacheblend_ms"), ("prophetkv", "prophetkv_ms")):
            f = fit_line(xs, [pt[key] for pt in pts])
            fits[rule] = {"slope": f["slope"], "intercept": f["intercept"], "r2": f["r2"]}
        mean_full = sum(pt["full_ms"] for pt in pts) / len(pts)
        rows_ms = {"cacheblend": (L - check_layer) * 1000 / full["rows"] * mean_full,
                   "prophetkv": L * 1000 / full["rows"] * mean_full}
        raw_ratio = {r: fits[r]["slope"] / rows_ms[r] for r in RULES}
        raw_fits[k] = fits
        raw_ratios[k] = raw_ratio
        kernels[k] = {
            "mean_full_ms": round(mean_full, 2),
            "fit": {r: {"slope_ms_per_1000": round(fits[r]["slope"], 3),
                        "intercept_ms": round(fits[r]["intercept"], 3),
                        "r2": round(fits[r]["r2"], 5)} for r in RULES},
            "rows_ms_per_1000": {r: round(rows_ms[r], 2) for r in RULES},
            "slope_ratio_to_rows": {r: round(raw_ratio[r], 4) for r in RULES},
        }
        by_kernel[k] = pts

    # Pairwise default - cuDNN difference at each p, and its own line.
    xs = [pt["selected"] / 1000.0 for pt in by_kernel["default"]]
    dsel = {}
    for rule in RULES:
        key = f"{rule}_ms"
        dsel[rule] = [b[key] - a[key] for a, b in zip(by_kernel["cudnn"],
                                                      by_kernel["default"])]
    diff_fit = {r: fit_line(xs, dsel[r]) for r in RULES}
    points = []
    for k in KERNELS:
        for i, pt in enumerate(by_kernel[k]):
            row = dict(pt, kernel=k)
            if k == "default":
                row["difference_ms"] = {r: round(dsel[r][i], 2) for r in RULES}
            points.append(row)
    diff = {r: round(raw_fits["default"][r]["slope"] - raw_fits["cudnn"][r]["slope"], 3)
            for r in RULES}
    return {
        "tool": "bench/kernel_slope.py",
        "model": model,
        "dataset": dataset,
        "num_layers": L,
        "check_layer": check_layer,
        "C": C, "Q": Q,
        "warmups": warmups, "repeats": repeats,
        "torch": torch_v, "gpu": gpu,
        "full": full,
        "files": [_rel(fn) for _, _, fn, _, _ in raw],
        "probe": _rel(probe_path),
        "probe_rows": list(PROBE_ROWS),
        "points": points,
        "kernels": kernels,
        "difference": {
            "slope_ms_per_1000": diff,
            "fit": {r: {"slope_ms_per_1000": round(diff_fit[r]["slope"], 3),
                        "intercept_ms": round(diff_fit[r]["intercept"], 3),
                        "r2": round(diff_fit[r]["r2"], 5)} for r in RULES},
            "slope_ratio_to_rows": {r: round(raw_ratios["default"][r]
                                             - raw_ratios["cudnn"][r], 4) for r in RULES},
        },
        "probe_fit": {
            "per_layer_slope_ms_per_1000": {k: round(probe_fit[k] / L, 4) for k in KERNELS},
            "attention_slope_ms_per_1000": {k: round(probe_fit[k], 2) for k in KERNELS},
            "layers": L,
            "predicted_difference_ms_per_1000": round(predicted, 2),
        },
    }


def main(argv=None) -> int:
    args = parse_args(argv)
    res = build(args.model, pathlib.Path(args.res_dir), pathlib.Path(args.probe),
                args.check_layer)
    print(f"{res['model']} L={res['num_layers']} C={res['C']} Q={res['Q']} "
          f"check_layer={res['check_layer']}")
    print("| kernel | p | selected | full ms | cacheblend ms | prophetkv ms | loadavg 1m |")
    print("|---|---:|---:|---:|---:|---:|---:|")
    for pt in res["points"]:
        la = pt["loadavg"][0] if pt.get("loadavg") else None
        print(f"| {pt['kernel']} | {pt['p']:g} | {pt['selected']:,} | {pt['full_ms']:.2f} | "
              f"{pt['cacheblend_ms']:.2f} | {pt['prophetkv_ms']:.2f} | "
              f"{'' if la is None else la} |")
    for k in KERNELS:
        kk = res["kernels"][k]
        for r in RULES:
            f = kk["fit"][r]
            print(f"{k} {r}: slope {f['slope_ms_per_1000']} ms/1k, intercept "
                  f"{f['intercept_ms']} ms, R2 {f['r2']} | rows price "
                  f"{kk['rows_ms_per_1000'][r]} ms/1k, slope/rows "
                  f"{kk['slope_ratio_to_rows'][r]} | mean full {kk['mean_full_ms']} ms")
    d = res["difference"]["slope_ms_per_1000"]
    df = res["difference"]["fit"]
    pf = res["probe_fit"]
    print(f"difference default - cudnn: cacheblend {d['cacheblend']:+.3f} ms/1k, "
          f"prophetkv {d['prophetkv']:+.3f} ms/1k; difference line "
          f"cacheblend {df['cacheblend']['slope_ms_per_1000']} ms/1k / "
          f"{df['cacheblend']['intercept_ms']} ms, prophetkv "
          f"{df['prophetkv']['slope_ms_per_1000']} ms/1k / "
          f"{df['prophetkv']['intercept_ms']} ms")
    print(f"probe prediction: cudnn {pf['attention_slope_ms_per_1000']['cudnn']} ms/1k, "
          f"default {pf['attention_slope_ms_per_1000']['default']} ms/1k, "
          f"difference {pf['predicted_difference_ms_per_1000']:+.2f} ms/1k "
          f"(x{pf['layers']} layers)")
    if args.out:
        outp = pathlib.Path(args.out)
        outp.parent.mkdir(parents=True, exist_ok=True)
        outp.write_text(json.dumps(res, indent=1))
        print("wrote", outp)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
