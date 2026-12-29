#!/usr/bin/env python3
"""Where the p-sweep slope goes: Stage II breakdown at p = 0.02 / 0.2 / 0.5
against the whole-call sweep and the masked-attention probe (pure Python).

Usage (from the repo root, CPU):

    python bench/slope_decomp.py --out bench/results/slope_decomp.json

Reads, per model size (0.5B / 1.5B / 3B):

* the three same-session Stage II breakdown runs
  ``bench/results/stage2_breakdown_<tag>_example0_p{0.02,0.2,0.5}_cudnn_sweep.json``
  (Musique example 0, ``--masked-attention cudnn``, 2 warm-ups, 10 repeats);
* the six normal-speed whole-call p-sweep timing files
  ``bench/results/timing_<tag>_n1_p{0.02,0.05,0.1,0.2,0.3,0.5}.json``
  (stored 2-dp summary ``mean_ms``, the basis of the cost-vs-timing fits);
* the three same-session whole-call timing runs
  ``bench/results/timing_<tag>_n1_p{0.02,0.2,0.5}_cudnn_sweep.json``
  (``--masked-attention cudnn``, 2 warm-ups, 20 repeats);
* the masked-attention kernel probe ``bench/results/masked_attn_scaling.json``
  (cuDNN per-layer mean ms at C = 6005, rows 165 / 1246 / 3047).

The three breakdown points span two ranges of selected tokens: low
(120 -> 1,201, dn = 1.081 thousand) and high (1,201 -> 3,002, dn = 1.801
thousand).  For each range the script reports, in ms per 1,000 selected
tokens:

* ``breakdown_slopes`` -- the slope of the replica total and of each
  stage (attention, MLP, q/k/v + RoPE, o_proj, KV scatter, setup) from
  the same-session breakdown means; ``breakdown.slope_se`` are their
  standard errors from the 10 per-repeat samples of the two endpoint
  runs (sd / sqrt(10) combined in quadrature, divided by dn), and
  ``jump_se`` is the standard error of the high-minus-low jump from the
  three runs it uses: sqrt((s_0.02 / dn_low)^2 + (s_0.2 (1 / dn_low +
  1 / dn_high))^2 + (s_0.5 / dn_high)^2), the p = 0.2 run shared by the
  two ranges counted once with the combined weight -- within-run noise
  only;
* ``timing_slopes`` -- the whole-call slope of CacheBlend and ProphetKV
  from the normal-speed timing files over the same two ranges;
* ``session_timing.slopes`` -- the whole-call slope of CacheBlend and
  ProphetKV from the same-session timing runs over the same two ranges,
  and ``session_minus_breakdown`` -- that slope minus the replica total
  slope of the breakdown runs;
* ``probe_marginal`` -- the cuDNN masked-attention marginal over the
  range from the probe's per-layer line, x layers for ProphetKV and
  x (layers - 1) for CacheBlend (check_layer 1);
* ``base`` -- the normal-speed whole-call slope minus the probe
  marginal, and that base over the rows price (the analytic rows of a
  selected token priced at the mean full prefill of the six timing
  runs).

No GPU and no timing: every number is arithmetic on the stored JSONs.
The breakdown / session-timing session and the normal-speed timing
sweep are different sessions (the first ran in a loaded session); the
within-session breakdown and session-timing slopes are the ones compared
with each other.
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

MODEL_TAGS = {
    "0.5B": ("0.5b", "Qwen/Qwen2.5-0.5B-Instruct"),
    "1.5B": ("1.5b", "Qwen/Qwen2.5-1.5B-Instruct"),
    "3B": ("3b", "Qwen/Qwen2.5-3B-Instruct"),
}
PROBE_KEY = {"0.5B": "0.5B", "1.5B": "1.5B", "3B": "3B"}
PBREAK = (0.02, 0.2, 0.5)
PS6 = (0.02, 0.05, 0.1, 0.2, 0.3, 0.5)
PROBE_ROWS = (165, 1246, 3047)
RULES = ("cacheblend", "prophetkv")
SEGMENTS = ("setup", "qkv_rope", "kv_scatter", "attention", "o_proj", "mlp", "lm_head")
CHECK_LAYER = 1


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--res-dir", default=str(ROOT / "bench" / "results"))
    ap.add_argument("--probe", default=str(
        ROOT / "bench" / "results" / "masked_attn_scaling.json"))
    ap.add_argument("--out", default="")
    return ap.parse_args(argv)


def _rel(path: pathlib.Path) -> str:
    try:
        return str(path.resolve().relative_to(ROOT))
    except ValueError:
        return str(path)


def _same_p(value, p) -> bool:
    """True when a stored p equals p; a missing or non-numeric value is not equal."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return False
    return abs(float(value) - p) <= 1e-12


def _load(path: pathlib.Path) -> dict:
    try:
        with open(path) as f:
            return json.load(f)
    except FileNotFoundError as e:
        raise FileNotFoundError(f"missing input file: {_rel(path)}") from e


def build(res_dir: pathlib.Path, probe_path: pathlib.Path) -> dict:
    probe = _load(probe_path)
    out_models = {}
    for label, (tag, model) in MODEL_TAGS.items():
        bd = []
        for p in PBREAK:
            fn = res_dir / f"stage2_breakdown_{tag}_example0_p{p:g}_cudnn_sweep.json"
            d = _load(fn)
            meta = (d.get("model"), d.get("index"), d.get("masked_attention"),
                    d.get("warmups"), d.get("repeats"))
            if meta != (model, 0, "cudnn", 2, 10):
                raise ValueError(f"{fn.name}: unexpected metadata {meta}")
            if not _same_p(d.get("p"), p):
                raise ValueError(f"{fn.name}: p {d.get('p')!r} != {p}")
            if not d.get("replica_logits_equal"):
                raise ValueError(f"{fn.name}: replica logits not equal to the engine")
            bd.append((p, fn, d))
        Cs = {d["C"] for _, _, d in bd}
        Qs = {d["Q"] for _, _, d in bd}
        Ls = {d["n_layers"] for _, _, d in bd}
        if len(Cs) != 1 or len(Qs) != 1 or len(Ls) != 1:
            raise ValueError(f"{tag}: breakdown runs differ in C/Q/layers")
        C, Q, L = Cs.pop(), Qs.pop(), Ls.pop()
        for d in (d for _, _, d in bd):
            for seg in SEGMENTS:
                if seg not in d["summary"]:
                    raise ValueError(f"{tag}: segment {seg} missing")

        tm = []
        for p in PS6:
            fn = res_dir / f"timing_{tag}_n1_p{p:g}.json"
            d = _load(fn)
            meta = (d.get("model"), d.get("n"), d.get("start"), d.get("layout"),
                    d.get("softmax_domain"), d.get("masked_attention"),
                    d.get("check_layer"), d.get("warmups"), d.get("repeats"))
            want = (model, 1, 0, "raw", "context", "auto", CHECK_LAYER, 2, 20)
            if meta != want:
                raise ValueError(f"{fn.name}: unexpected metadata {meta}")
            if not _same_p(d.get("p"), p):
                raise ValueError(f"{fn.name}: p {d.get('p')!r} != {p}")
            if len(d["examples"]) != 1:
                raise ValueError(f"{fn.name}: expected 1 example")
            tm.append((p, fn, d))
        if {d["examples"][0]["C"] for _, _, d in tm} != {C} or \
                {d["examples"][0]["Q"] for _, _, d in tm} != {Q}:
            raise ValueError(f"{tag}: timing C/Q differs from the breakdown")
        tby = {p: d["summary"] for p, _, d in tm}
        mean_full = sum(tby[p]["full"]["mean_ms"] for p in PS6) / len(PS6)
        full = cm.full_cost(L, C, Q)
        rows_price = {"cacheblend": (L - CHECK_LAYER) * 1000 / full["rows"] * mean_full,
                      "prophetkv": L * 1000 / full["rows"] * mean_full}

        # Probe: cuDNN per-layer mean ms at the three rows (C = 6005); its
        # query length, layer count and selected counts must be this model's.
        n = {p: cm.top_p_count(C, p) for p in PBREAK}
        m = probe["models"][PROBE_KEY[label]]
        if m.get("model") != model:
            raise ValueError(f"probe model mismatch for {label}")
        if probe.get("query") != Q or m.get("num_layers") != L:
            raise ValueError(f"{label}: probe query/layers {probe.get('query')!r}/"
                             f"{m.get('num_layers')!r} != {Q}/{L}")
        shapes = {sh["rows"]: sh for sh in m["shapes"]
                  if sh.get("C") == C and sh.get("rows") in PROBE_ROWS}
        if sorted(shapes) != list(PROBE_ROWS):
            raise ValueError(f"{label}: probe rows {sorted(shapes)} != {list(PROBE_ROWS)}")
        for r, p in zip(PROBE_ROWS, PBREAK):
            if shapes[r].get("n_selected") != n[p]:
                raise ValueError(f"{label}: probe rows {r} n_selected "
                                 f"{shapes[r].get('n_selected')!r} != {n[p]}")
        pr = {r: shapes[r]["cudnn"]["mean_ms"] for r in PROBE_ROWS}
        probe_total = {"prophetkv": [pr[r] * L for r in PROBE_ROWS],
                       "cacheblend": [pr[r] * (L - CHECK_LAYER) for r in PROBE_ROWS]}

        # Ranges: low = p 0.02 -> 0.2, high = p 0.2 -> 0.5.
        bpt = {p: d for p, _, d in bd}
        ranges = {"low": (0.02, 0.2), "high": (0.2, 0.5)}
        dn = {k: (n[b] - n[a]) / 1000.0 for k, (a, b) in ranges.items()}

        breakdown_slopes = {}
        for k, (a, b) in ranges.items():
            da, db = bpt[a], bpt[b]
            total = (db["replica_total"]["mean_ms"] - da["replica_total"]["mean_ms"]) / dn[k]
            eng = (db["engine_partial"]["mean_ms"] - da["engine_partial"]["mean_ms"]) / dn[k]
            segs = {s: (db["summary"][s]["mean_ms"] - da["summary"][s]["mean_ms"]) / dn[k]
                    for s in SEGMENTS}
            breakdown_slopes[k] = {"replica_total": total, "engine_partial": eng, **segs}

        def _se(xs):
            return statistics.stdev(xs) / math.sqrt(len(xs))

        breakdown_se = {}
        for k, (a, b) in ranges.items():
            da, db = bpt[a], bpt[b]
            se = {"replica_total": math.sqrt(_se(da["replica_total_samples_ms"]) ** 2
                                             + _se(db["replica_total_samples_ms"]) ** 2) / dn[k]}
            for s in SEGMENTS:
                se[s] = math.sqrt(_se(da["samples_ms"][s]) ** 2
                                  + _se(db["samples_ms"][s]) ** 2) / dn[k]
            breakdown_se[k] = se

        def run_se(p, s):
            d = bpt[p]
            xs = d["replica_total_samples_ms"] if s == "replica_total" else d["samples_ms"][s]
            return _se(xs)

        # A jump (slope_high - slope_low) uses the p = 0.2 run in both ranges:
        #   jump = m_0.5 / dn_high + m_0.02 / dn_low - m_0.2 (1 / dn_low + 1 / dn_high)
        # so the shared run's variance enters with the combined weight, not twice
        # separately (the two range slopes are negatively correlated through it).
        def jump_se(s):
            return math.sqrt(
                (run_se(0.02, s) / dn["low"]) ** 2
                + (run_se(0.2, s) * (1.0 / dn["low"] + 1.0 / dn["high"])) ** 2
                + (run_se(0.5, s) / dn["high"]) ** 2)

        timing_slopes = {k: {r: (tby[b][r]["mean_ms"] - tby[a][r]["mean_ms"]) / dn[k]
                             for r in RULES} for k, (a, b) in ranges.items()}

        # Same-session whole-call timing (--masked-attention cudnn, 20 repeats).
        st = []
        for p in PBREAK:
            fn = res_dir / f"timing_{tag}_n1_p{p:g}_cudnn_sweep.json"
            d = _load(fn)
            meta = (d.get("model"), d.get("n"), d.get("start"), d.get("layout"),
                    d.get("softmax_domain"), d.get("masked_attention"),
                    d.get("check_layer"), d.get("warmups"), d.get("repeats"))
            if meta != (model, 1, 0, "raw", "context", "cudnn", CHECK_LAYER, 2, 20):
                raise ValueError(f"{fn.name}: unexpected metadata {meta}")
            if not _same_p(d.get("p"), p):
                raise ValueError(f"{fn.name}: p {d.get('p')!r} != {p}")
            if len(d["examples"]) != 1:
                raise ValueError(f"{fn.name}: expected 1 example")
            if d.get("cudnn_masked") is not True:
                raise ValueError(f"{fn.name}: cudnn_masked {d.get('cudnn_masked')!r}")
            st.append((p, fn, d))
        sby = {p: d["summary"] for p, _, d in st}
        session_slopes = {k: {r: (sby[b][r]["mean_ms"] - sby[a][r]["mean_ms"]) / dn[k]
                              for r in RULES} for k, (a, b) in ranges.items()}
        probe_marginal = {k: {r: (probe_total[r][2 if k == "high" else 1]
                                  - probe_total[r][1 if k == "high" else 0]) / dn[k]
                              for r in RULES} for k in ranges}
        base = {k: {r: timing_slopes[k][r] - probe_marginal[k][r] for r in RULES}
                for k in ranges}

        def r2(x):
            return round(x, 2)

        models = {
            "tag": tag, "layers": L, "check_layer": CHECK_LAYER,
            "C": C, "Q": Q,
            "breakdown_files": [_rel(fn) for _, fn, _ in bd],
            "timing_files": [_rel(fn) for _, fn, _ in tm],
            "breakdown": {
                "points": [{"p": p, "selected": n[p],
                            "replica_total_ms": d["replica_total"]["mean_ms"],
                            "engine_partial_ms": d["engine_partial"]["mean_ms"],
                            "segments": {s: d["summary"][s]["mean_ms"] for s in SEGMENTS}}
                           for p, _, d in bd],
                "slopes": {k: {s: r2(v) for s, v in breakdown_slopes[k].items()}
                           for k in ranges},
                "slope_se": {k: {s: r2(v) for s, v in breakdown_se[k].items()}
                             for k in ranges},
            },
            "timing": {
                "mean_full_ms": r2(mean_full),
                "full_rows": full["rows"],
                "rows_price_ms_per_1000": {r: r2(rows_price[r]) for r in RULES},
                "slopes": {k: {r: r2(timing_slopes[k][r]) for r in RULES} for k in ranges},
            },
            "session_timing": {
                "files": [_rel(fn) for _, fn, _ in st],
                "points": [{"p": p, "selected": n[p],
                            "full_ms": d["summary"]["full"]["mean_ms"],
                            "cacheblend_ms": d["summary"]["cacheblend"]["mean_ms"],
                            "prophetkv_ms": d["summary"]["prophetkv"]["mean_ms"],
                            "timestamp": d.get("timestamp"),
                            "loadavg": d.get("loadavg")} for p, _, d in st],
                "slopes": {k: {r: r2(session_slopes[k][r]) for r in RULES} for k in ranges},
            },
            "session_minus_breakdown": {
                k: {r: r2(session_slopes[k][r] - breakdown_slopes[k]["replica_total"])
                    for r in RULES} for k in ranges},
            "probe_attention": {
                "rows": list(PROBE_ROWS),
                "per_layer_ms": [pr[r] for r in PROBE_ROWS],
                "total_ms": {r: [round(v, 2) for v in probe_total[r]] for r in RULES},
                "marginal_ms_per_1000": {k: {r: r2(probe_marginal[k][r]) for r in RULES}
                                         for k in ranges},
            },
            "base": {k: {r: r2(base[k][r]) for r in RULES} for k in ranges},
            "base_over_rows_price": {k: {r: round(base[k][r] / rows_price[r], 4) for r in RULES}
                                     for k in ranges},
            "jumps_high_minus_low": {
                "replica_total": r2(breakdown_slopes["high"]["replica_total"]
                                    - breakdown_slopes["low"]["replica_total"]),
                "attention": r2(breakdown_slopes["high"]["attention"]
                                - breakdown_slopes["low"]["attention"]),
                "mlp": r2(breakdown_slopes["high"]["mlp"] - breakdown_slopes["low"]["mlp"]),
                "qkv_rope": r2(breakdown_slopes["high"]["qkv_rope"]
                               - breakdown_slopes["low"]["qkv_rope"]),
                "o_proj": r2(breakdown_slopes["high"]["o_proj"]
                             - breakdown_slopes["low"]["o_proj"]),
                "engine_partial": r2(breakdown_slopes["high"]["engine_partial"]
                                     - breakdown_slopes["low"]["engine_partial"]),
                "timing_cacheblend": r2(timing_slopes["high"]["cacheblend"]
                                        - timing_slopes["low"]["cacheblend"]),
                "timing_prophetkv": r2(timing_slopes["high"]["prophetkv"]
                                       - timing_slopes["low"]["prophetkv"]),
                "session_cacheblend": r2(session_slopes["high"]["cacheblend"]
                                         - session_slopes["low"]["cacheblend"]),
                "session_prophetkv": r2(session_slopes["high"]["prophetkv"]
                                        - session_slopes["low"]["prophetkv"]),
                "probe_cacheblend": r2(probe_marginal["high"]["cacheblend"]
                                       - probe_marginal["low"]["cacheblend"]),
                "probe_prophetkv": r2(probe_marginal["high"]["prophetkv"]
                                      - probe_marginal["low"]["prophetkv"]),
            },
            "jump_se": {
                s: r2(jump_se(s))
                for s in ("replica_total", "attention", "mlp", "qkv_rope", "o_proj")
            },
        }
        out_models[label] = models

    return {
        "tool": "bench/slope_decomp.py",
        "dataset": probe.get("dataset"),
        "index": probe.get("index", 0),
        "C": next(m["C"] for m in out_models.values()),
        "Q": next(m["Q"] for m in out_models.values()),
        "probe": _rel(probe_path),
        "ranges": {"low": [0.02, 0.2], "high": [0.2, 0.5]},
        "models": out_models,
    }


def main(argv=None) -> int:
    args = parse_args(argv)
    res = build(pathlib.Path(args.res_dir), pathlib.Path(args.probe))
    for label, m in res["models"].items():
        print(f"== {label} layers {m['layers']} rows price {m['timing']['rows_price_ms_per_1000']}")
        for k in ("low", "high"):
            s = m["breakdown"]["slopes"][k]
            print(f" {k}: breakdown total {s['replica_total']} attention {s['attention']} "
                  f"mlp {s['mlp']} qkv {s['qkv_rope']} | timing {m['timing']['slopes'][k]} | "
                  f"probe {m['probe_attention']['marginal_ms_per_1000'][k]} | base {m['base'][k]}")
        print(" jumps:", m["jumps_high_minus_low"])
    if args.out:
        outp = pathlib.Path(args.out)
        outp.parent.mkdir(parents=True, exist_ok=True)
        outp.write_text(json.dumps(res, indent=1))
        print("wrote", outp)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
