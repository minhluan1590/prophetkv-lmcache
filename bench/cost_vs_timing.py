#!/usr/bin/env python3
"""Join the analytic cost model with a stored GPU-time p sweep (pure Python).

Usage (from the repo root, CPU):

    python bench/cost_vs_timing.py --model Qwen/Qwen2.5-3B-Instruct \
        --out bench/results/cost_vs_timing_3b.json

For one model the script reads the six stored p-sweep timing files
``bench/results/timing_<tag>_n1_p{0.02,0.05,0.1,0.2,0.3,0.5}.json``
(Musique example 0) and the stored mask-position probe
``bench/results/mask_position_musique_n30_p4.json`` (the same example's
selection positions), and puts the analytic ``bench/cost_model.py`` counts
next to the measured times:

* ``rows_frac`` / ``pairs_frac`` -- analytic token-rows and attention pairs
  of the mode as fractions of full prefill (uniform selection assumption);
* ``pairs_frac_pos`` -- the same pair fraction with the probe's mean selected
  index ``mean_pos`` (``n * (mean_pos + 1)`` pairs per selected row per
  layer) for the p values the probe covers;
* ``time_frac`` -- measured mean ms of the mode / mean ms of full prefill;
* ``fit`` -- least-squares line of measured ms against selected tokens in
  thousands, over the six points and over p >= 0.1 only (the four points
  the p-sweep section fits);
* ``marginal`` -- the analytic increment per 1,000 selected tokens (rows,
  pairs, and their fractions of full) and that increment priced at the
  mean full prefill time;
* ``intercept_analytic`` -- the analytic token-rows and attention pairs
  that remain at zero selected tokens (the query rows, and for CacheBlend
  the full prompt on the layers below the check layer), priced at the mean
  full prefill time.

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

MODEL_TAGS = {
    "Qwen/Qwen2.5-0.5B-Instruct": "0.5b",
    "Qwen/Qwen2.5-1.5B-Instruct": "1.5b",
    "Qwen/Qwen2.5-3B-Instruct": "3b",
}
PS = (0.02, 0.05, 0.1, 0.2, 0.3, 0.5)
RULES = ("cacheblend", "prophetkv")


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model", default="Qwen/Qwen2.5-3B-Instruct")
    ap.add_argument("--res-dir", default=str(ROOT / "bench" / "results"))
    ap.add_argument("--probe", default=str(
        ROOT / "bench" / "results" / "mask_position_musique_n30_p4.json"))
    ap.add_argument("--check-layer", type=int, default=1)
    ap.add_argument("--out", default="")
    return ap.parse_args(argv)


def fit_line(xs, ys) -> dict:
    """Least-squares line ``y = intercept + slope * x`` and its R^2."""
    if len(xs) != len(ys) or len(xs) < 2:
        raise ValueError("fit_line needs two or more (x, y) pairs")
    mx = sum(xs) / len(xs)
    my = sum(ys) / len(ys)
    sxx = sum((x - mx) ** 2 for x in xs)
    if sxx == 0:
        raise ValueError("fit_line needs two distinct x values")
    slope = sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / sxx
    intercept = my - slope * mx
    ss_res = sum((y - (intercept + slope * x)) ** 2 for x, y in zip(xs, ys))
    ss_tot = sum((y - my) ** 2 for y in ys)
    return {"slope": slope, "intercept": intercept, "r2": 1.0 - ss_res / ss_tot}


def _rel(path: pathlib.Path) -> str:
    try:
        return str(path.resolve().relative_to(ROOT))
    except ValueError:
        return str(path)


def build(model: str, res_dir: pathlib.Path, probe_path: pathlib.Path,
          check_layer: int) -> dict:
    """Assemble the analytic-vs-measured comparison from stored files."""
    if model not in MODEL_TAGS:
        raise ValueError(f"unknown model {model!r}; expected one of {sorted(MODEL_TAGS)}")
    tag = MODEL_TAGS[model]
    with open(probe_path) as f:
        probe = json.load(f)
    if probe.get("check_layer") != check_layer:
        raise ValueError(f"probe check_layer {probe.get('check_layer')!r} != {check_layer}")
    entry = None
    for m in probe.get("models", {}).values():
        if m.get("model") == model:
            entry = m
            break
    if entry is None:
        raise ValueError(f"model {model} not found in probe {probe_path}")
    L = int(entry["num_layers"])
    ex0 = None
    for ex in entry["examples"]:
        if ex.get("index") == 0 and ex.get("layout") == "raw":
            ex0 = ex
            break

    raw = []
    for p in PS:
        fn = res_dir / f"timing_{tag}_n1_p{p:g}.json"
        with open(fn) as f:
            d = json.load(f)
        meta = (d.get("model"), d.get("n"), d.get("start"), d.get("layout"),
                d.get("softmax_domain"), d.get("masked_attention"),
                d.get("check_layer"))
        want = (model, 1, 0, "raw", "context", "auto", check_layer)
        if meta != want:
            raise ValueError(f"{fn.name}: expected {want}, got {meta}")
        if abs(float(d.get("p", -1)) - p) > 1e-12:
            raise ValueError(f"{fn.name}: p {d.get('p')!r} != {p}")
        if len(d["examples"]) != 1:
            raise ValueError(f"{fn.name}: expected 1 example, got {len(d['examples'])}")
        raw.append((p, fn, d, d["examples"][0]))

    Cs = {ex["C"] for _, _, _, ex in raw}
    Qs = {ex["Q"] for _, _, _, ex in raw}
    if len(Cs) != 1 or len(Qs) != 1:
        raise ValueError(f"timing examples differ in C / Q: {sorted(Cs)} / {sorted(Qs)}")
    C, Q = Cs.pop(), Qs.pop()
    datasets = {d.get("dataset") for _, _, d, _ in raw}
    if len(datasets) != 1:
        raise ValueError(f"timing files name different datasets: {sorted(datasets)}")
    dataset = datasets.pop()
    if probe.get("dataset") not in (None, dataset):
        raise ValueError(f"probe dataset {probe.get('dataset')!r} != timing dataset {dataset!r}")
    wr = {(d.get("warmups"), d.get("repeats")) for _, _, d, _ in raw}
    if len(wr) != 1:
        raise ValueError(f"timing files differ in warmups / repeats: {sorted(wr)}")
    warmups, repeats = wr.pop()
    env = {(d.get("torch"), d.get("gpu")) for _, _, d, _ in raw}
    if len(env) != 1:
        raise ValueError(f"timing files differ in torch / gpu: {sorted(env)}")
    if ex0 is not None and (ex0.get("C"), ex0.get("Q")) != (C, Q):
        raise ValueError(f"probe example 0 has C/Q {ex0.get('C')}/{ex0.get('Q')}, "
                         f"timing examples {C}/{Q}")

    full = cm.full_cost(L, C, Q)
    points = []
    for p, fn, d, ex in raw:
        n = cm.top_p_count(C, p)
        cb = cm.cacheblend_cost(L, C, Q, p, check_layer=check_layer)
        pk = cm.prophetkv_cost(L, C, Q, p)
        s = d["summary"]
        fms, cms, pms = (s["full"]["mean_ms"], s["cacheblend"]["mean_ms"],
                         s["prophetkv"]["mean_ms"])
        pt = {
            "p": p, "selected": n,
            "full_ms": fms, "cacheblend_ms": cms, "prophetkv_ms": pms,
            "rows_frac": {"cacheblend": round(cb["rows"] / full["rows"], 4),
                          "prophetkv": round(pk["rows"] / full["rows"], 4)},
            "pairs_frac": {"cacheblend": round(cb["pairs"] / full["pairs"], 4),
                           "prophetkv": round(pk["pairs"] / full["pairs"], 4)},
            "time_frac": {"cacheblend": round(cms / fms, 4),
                          "prophetkv": round(pms / fms, 4)},
        }
        if ex0 is not None:
            picks = {rule: ex0.get("picks", {}).get(rule, {}).get(f"{p:g}")
                     for rule in RULES}
            if all(rec is not None for rec in picks.values()):
                for rule, rec in picks.items():
                    if rec["selected"] != n:
                        raise ValueError(f"probe {rule} selected {rec['selected']} != "
                                         f"top_p_count {n} at p={p}")
                mp = {rule: picks[rule]["mean_pos"] for rule in RULES}
                cb_pos = cm.cacheblend_cost(L, C, Q, p, check_layer=check_layer,
                                            mean_pos=mp["cacheblend"])
                pk_pos = cm.prophetkv_cost(L, C, Q, p, mean_pos=mp["prophetkv"])
                pt["mean_pos"] = mp
                pt["pairs_frac_pos"] = {
                    "cacheblend": round(cb_pos["pairs"] / full["pairs"], 4),
                    "prophetkv": round(pk_pos["pairs"] / full["pairs"], 4)}
        points.append(pt)

    xs = [pt["selected"] / 1000.0 for pt in points]
    fit = {}
    for rule, ms_key in (("cacheblend", "cacheblend_ms"), ("prophetkv", "prophetkv_ms")):
        ys = [pt[ms_key] for pt in points]
        f6 = fit_line(xs, ys)
        f4 = fit_line(xs[2:], ys[2:])  # p >= 0.1
        fit[rule] = {
            "slope_ms_per_1000": round(f6["slope"], 3),
            "intercept_ms": round(f6["intercept"], 3),
            "r2": round(f6["r2"], 5),
            "slope_ms_per_1000_p10_plus": round(f4["slope"], 3),
            "intercept_ms_p10_plus": round(f4["intercept"], 3),
            "r2_p10_plus": round(f4["r2"], 5),
        }
    mean_full = sum(pt["full_ms"] for pt in points) / len(points)

    rows_1k = {"cacheblend": (L - check_layer) * 1000 / full["rows"],
               "prophetkv": L * 1000 / full["rows"]}
    pairs_1k = {"cacheblend": (L - check_layer) * 1000 * (C + 1) / 2.0 / full["pairs"],
                "prophetkv": L * 1000 * (C + 1) / 2.0 / full["pairs"]}
    qp = cm._query_pairs(C, Q)
    rows_n0 = {"cacheblend": check_layer * (C + Q) + (L - check_layer) * Q,
               "prophetkv": 2 * L * Q}
    pairs_n0 = {"cacheblend": check_layer * ((C + Q) * (C + Q + 1) // 2)
                + (L - check_layer) * qp,
                "prophetkv": 2 * L * qp}

    return {
        "tool": "bench/cost_vs_timing.py",
        "model": model,
        "dataset": dataset,
        "num_layers": L,
        "check_layer": check_layer,
        "C": C, "Q": Q,
        "warmups": warmups, "repeats": repeats,
        "torch": next(iter(env))[0], "gpu": next(iter(env))[1],
        "full": full,
        "files": [_rel(fn) for _, fn, _, _ in raw],
        "probe": _rel(probe_path),
        "probe_example": 0,
        "points": points,
        "fit": fit,
        "mean_full_ms": round(mean_full, 2),
        "marginal": {
            "rows_per_1000": {"cacheblend": (L - check_layer) * 1000,
                              "prophetkv": L * 1000},
            "rows_frac_per_1000": {r: round(rows_1k[r], 5) for r in RULES},
            "rows_ms_per_1000": {r: round(rows_1k[r] * mean_full, 2) for r in RULES},
            "pairs_per_1000_uniform": {
                "cacheblend": round((L - check_layer) * 1000 * (C + 1) / 2.0, 1),
                "prophetkv": round(L * 1000 * (C + 1) / 2.0, 1)},
            "pairs_frac_per_1000_uniform": {r: round(pairs_1k[r], 5) for r in RULES},
            "pairs_ms_per_1000_uniform": {r: round(pairs_1k[r] * mean_full, 2)
                                          for r in RULES},
        },
        "intercept_analytic": {
            "rows": rows_n0,
            "pairs": pairs_n0,
            "rows_ms": {r: round(rows_n0[r] / full["rows"] * mean_full, 2) for r in RULES},
            "pairs_ms": {r: round(pairs_n0[r] / full["pairs"] * mean_full, 2)
                         for r in RULES},
        },
    }


def main(argv=None) -> int:
    args = parse_args(argv)
    res = build(args.model, pathlib.Path(args.res_dir), pathlib.Path(args.probe),
                args.check_layer)
    print(f"{res['model']} L={res['num_layers']} C={res['C']} Q={res['Q']} "
          f"check_layer={res['check_layer']}")
    print("| p | selected | rows CB | rows PKV | pairs CB | pairs PKV | pairs_pos CB | "
          "pairs_pos PKV | time CB | time PKV |")
    print("|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    for pt in res["points"]:
        pos = pt.get("pairs_frac_pos")
        pc = f"{pos['cacheblend']:.4f}" if pos else "–"
        pp = f"{pos['prophetkv']:.4f}" if pos else "–"
        print(f"| {pt['p']:g} | {pt['selected']:,} | {pt['rows_frac']['cacheblend']:.4f} | "
              f"{pt['rows_frac']['prophetkv']:.4f} | {pt['pairs_frac']['cacheblend']:.4f} | "
              f"{pt['pairs_frac']['prophetkv']:.4f} | {pc} | {pp} | "
              f"{pt['time_frac']['cacheblend']:.4f} | {pt['time_frac']['prophetkv']:.4f} |")
    for r in RULES:
        f = res["fit"][r]
        print(f"fit {r}: slope {f['slope_ms_per_1000']} ms/1k, intercept "
              f"{f['intercept_ms']} ms, R2 {f['r2']} (p >= 0.1: {f['slope_ms_per_1000_p10_plus']}, "
              f"{f['intercept_ms_p10_plus']}, {f['r2_p10_plus']})")
    if args.out:
        outp = pathlib.Path(args.out)
        outp.parent.mkdir(parents=True, exist_ok=True)
        outp.write_text(json.dumps(res, indent=1))
        print("wrote", outp)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
