#!/usr/bin/env python3
"""Build and summarise one recompute-ratio sweep from the registry.

``bench/sweep_settings.py`` lists every sweep setting and the files it is
stored in.  For one setting this tool can (a) build its derived artifacts
with the same code paths as the command-line tools — the sweep table, the
power rows, the Holm adjustment and the agreement counts — and (b) print a
markdown summary with every number a FINDINGS section quotes: the table,
the paired ProphetKV − CacheBlend line, the identity and reproduction
counts, each rule's F1 sequence across the ratio, the power and Holm
readings and the agreement rows.

Usage (from the repo root):

    python bench/sweep_report.py wikimqa_1.5b_chat --build   # write the four JSONs
    python bench/sweep_report.py wikimqa_1.5b_chat           # print the summary

The summary is derived from the stored files only; nothing is measured here.
"""

from __future__ import annotations

import argparse
import contextlib
import io
import json
import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from bench import agreement as agreement_mod  # noqa: E402
from bench import multiplicity as multiplicity_mod  # noqa: E402
from bench import power as power_mod  # noqa: E402
from bench import sweep_settings as reg  # noqa: E402
from bench import sweep_table as sweep_table_mod  # noqa: E402
from bench.stats import compare  # noqa: E402

MINUS, DASH = "\u2212", "\u2013"
MODE_NAME = {"cacheblend": "CacheBlend", "prophetkv": "ProphetKV"}
DATASET_NAME = {"musique": "Musique", "wikimqa": "WikiMQA"}
RES = "bench/results/"


def build(s: reg.Setting) -> list[str]:
    """Write the sweep table, power rows, Holm adjustment and agreement file.

    Each artifact is produced by its own tool's ``main`` (output suppressed),
    so the bytes equal what the command line writes.
    """
    files = [RES + f for f in s.sweep_files()]
    table, power, holm, agree = (RES + s.table, RES + s.power, RES + s.holm,
                                 RES + s.agreement)
    with contextlib.redirect_stdout(io.StringIO()):
        sweep_table_mod.main([*files, "--reference", RES + s.reference, "--out", table])
        power_mod.main([table, "--out", power])
        multiplicity_mod.main([table, "--out", holm])
        agreement_mod.main([*files, "--reference", RES + s.reference, "--out", agree])
    return [table, power, holm, agree]


def _load(name: str):
    return json.loads((reg.RESULTS / name).read_text())


def _sgn(x: float) -> str:
    return f"{x:+.4f}".replace("-", MINUS)


def _num(x: float, d: int) -> str:
    return f"{x:.{d}f}".replace("-", MINUS)


def _pval(p: float) -> str:
    return "<0.001" if p < 0.001 else f"{p:.3f}"


def mean_f1(examples: list[dict], mode: str) -> float:
    return sum(e["modes"][mode]["f1"] for e in examples) / len(examples)


def summarise(s: reg.Setting) -> dict:
    """Every number the summary prints, recomputed from the stored files."""
    runs = [_load(f) for f in s.sweep_files()]
    ref = _load(s.reference)
    rows = _load(s.table)["rows"]
    n = len(ref["examples"])
    out = {"n": n, "ref_full": mean_f1(ref["examples"], "full"), "rows": rows}

    # p = 1.0 identity: ProphetKV's answer equals the reference's full-prefill answer
    out["identity"] = sum(
        1 for x, y in zip(ref["examples"], runs[-1]["examples"])
        if x["modes"]["full"]["text"] == y["modes"]["prophetkv"]["text"])
    out["reproduced"] = {
        m: sum(1 for x, y in zip(ref["examples"], runs[1]["examples"])
               if x["modes"][m]["text"] == y["modes"][m]["text"]
               and x["modes"][m]["f1"] == y["modes"][m]["f1"])
        for m in ("cacheblend", "prophetkv")}

    out["pkv_cb"] = [compare([e["modes"]["prophetkv"]["f1"] for e in r["examples"]],
                             [e["modes"]["cacheblend"]["f1"] for e in r["examples"]])
                     for r in runs[:4]]
    out["f1_seq"], out["gain"] = {}, {}
    for m in ("cacheblend", "prophetkv"):
        out["f1_seq"][m] = [mean_f1(r["examples"], m) for r in runs[:4]]
        f = lambda r, m=m: [e["modes"][m]["f1"] for e in r["examples"]]  # noqa: E731
        out["gain"][m] = compare(f(runs[3]), f(runs[0]))

    pw = _load(s.power)["rows"]
    live = [r for r in pw if r["mde"] is not None]
    out["power"] = {
        "rows": len(pw), "live": len(live),
        "se": (min(r["se"] for r in live), max(r["se"] for r in live)),
        "mde": (min(r["mde"] for r in live), max(r["mde"] for r in live)),
        "all_below_mde": all(abs(r["mean"]) < r["mde"] for r in live),
    }
    vs = [r for r in live if r["pair"].endswith("-full")]
    out["power"]["vs_se"] = (min(r["se"] for r in vs), max(r["se"] for r in vs))
    out["power"]["vs_mde"] = (min(r["mde"] for r in vs), max(r["mde"] for r in vs))
    holm = next(x for x in _load(s.holm)["settings"]
                if pathlib.Path(x["table"]).name == s.table)["rows"]
    real = [r for r in holm if r["holm_p"] is not None]
    smallest = min(real, key=lambda r: r["vs_full_p"])
    out["holm"] = {"rows": real, "smallest": smallest,
                   "nominal": [r for r in real if r["vs_full_p"] < 0.05],
                   "any_below_005": any(r["holm_p"] < 0.05 for r in real),
                   "all_one": all(r["holm_p"] == 1.0 for r in real)}
    out["agreement"] = _load(s.agreement)["settings"]
    return out


def table_markdown(s: reg.Setting, rows: list[dict], ref_full: float) -> str:
    chat = ", chat layout" if s.layout == "chat" else ""
    lines = [
        f"**Recompute-ratio sweep, Qwen2.5-{s.model.upper()}-Instruct, "
        f"{DATASET_NAME[s.dataset]} n=150{chat}**",
        f"(`{RES}{s.sweep}`,",
        f"`{RES}{s.table}` built with `bench/sweep_table.py`; CacheBlend and "
        "ProphetKV at p = 0.1–0.5, ProphetKV alone at p = 1.0; reference full "
        f"prefill {ref_full:.4f} from `{s.reference}`):",
        "",
        "| p | mode | mean selected | F1 | EM | ΔF1 vs full (t, p) | 95% CI |",
        "|---:|---|---:|---:|---:|---:|---|",
    ]
    for r in rows:
        if r.get("vs_full_t") is not None:
            vs = f"{_sgn(r['vs_full_df1'])} ({_num(r['vs_full_t'], 2)}, {_pval(r['vs_full_p'])})"
        elif r["p"] == 1.0:
            vs = "0.0000 (identical)"
        else:
            vs = f"{_sgn(r['vs_full_df1'])} (-, -)"
        ci = f"[{_sgn(r['vs_full_ci_low'])}, {_sgn(r['vs_full_ci_high'])}]"
        sel = "-" if r["selected"] is None else f"{sweep_table_mod._int_half_up(r['selected']):,}"
        lines.append(f"| {r['p']} | {MODE_NAME[r['mode']]} | {sel} | {r['f1']:.4f} | "
                     f"{r['em']:.4f} | {vs} | {ci} |")
    return "\n".join(lines)


def print_summary(s: reg.Setting, d: dict) -> None:
    print(table_markdown(s, d["rows"], d["ref_full"]))
    print()
    print(f"setting {s.key} ({s.label}): n = {d['n']}")
    print(f"identity at p = 1.0: {d['identity']}/{d['n']}")
    print("p = 0.2 reproduces the reference (text and F1 equal): "
          + ", ".join(f"{MODE_NAME[m]} {v}/{d['n']}" for m, v in d["reproduced"].items()))
    parts = []
    for p, c in zip(reg.PS[:4], d["pkv_cb"]):
        parts.append(f"{p}: {_sgn(c['mean'])} (t {_num(c['t'], 2)}, p {c['p']:.2f}; "
                     f"{c['wins']}/{c['losses']}/{c['ties']})")
    print("ProphetKV − CacheBlend paired at each p (mean, t, p, W/L/T): " + "; ".join(parts))
    for m in ("cacheblend", "prophetkv"):
        seq = d["f1_seq"][m]
        mono = [round(x, 4) for x in seq] == sorted(round(x, 4) for x in seq)
        g = d["gain"][m]
        print(f"F1 {MODE_NAME[m]:<11} {' '.join(f'{x:.4f}' for x in seq)} p 0.1-0.5 "
              f"monotone={mono} gain {_sgn(g['mean'])} t {g['t']:.2f} p {g['p']:.3f} "
              f"= {abs(g['mean']) / g['se']:.2f} SE")
    pw = d["power"]
    print(f"power: {pw['live']} of {pw['rows']} rows non-degenerate; SE "
          f"{pw['se'][0]:.3f}-{pw['se'][1]:.3f}; MDE {pw['mde'][0]:.3f}-{pw['mde'][1]:.3f}; "
          f"vs-full SE {pw['vs_se'][0]:.3f}-{pw['vs_se'][1]:.3f}, MDE "
          f"{pw['vs_mde'][0]:.3f}-{pw['vs_mde'][1]:.3f}; all |mean| < MDE: {pw['all_below_mde']}")
    h = d["holm"]
    sm = h["smallest"]
    nominal = "; ".join(f"{MODE_NAME[r['mode']]} p={r['p']} raw {r['vs_full_p']:.3f} "
                        f"→ Holm {r['holm_p']:.3f}" for r in h["nominal"])
    print(f"Holm: {len(h['rows'])} vs-full p-values; smallest raw {sm['vs_full_p']:.3f} "
          f"({MODE_NAME[sm['mode']]} p={sm['p']}) → Holm {sm['holm_p']:.3f}; "
          f"any Holm p < 0.05: {h['any_below_005']}; all Holm p = 1.000: {h['all_one']}; "
          f"nominal (<0.05): {nominal or 'none'}")
    print("agreement (counts whose text equals the full answer):")
    for st in d["agreement"]:
        pr = st["pairs"]
        cb = pr.get("full-cacheblend", {}).get("same", DASH)
        cp = pr.get("cacheblend-prophetkv", {}).get("same", DASH)
        print(f"  | {s.label} | {st['p']} | {cb} | {pr['full-prophetkv']['same']} | {cp} |")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("key", help="setting key from bench/sweep_settings.py")
    ap.add_argument("--build", action="store_true",
                    help="write the sweep table, power, Holm and agreement JSONs first")
    args = ap.parse_args(argv)
    if args.key not in reg.BY_KEY:
        raise SystemExit(f"unknown setting {args.key!r}; known: {', '.join(reg.BY_KEY)}")
    s = reg.BY_KEY[args.key]
    if args.build:
        gaps = [f for f in s.sweep_files() + [s.reference]
                if not (reg.RESULTS / f).is_file()]
        if gaps:
            raise SystemExit(f"missing inputs: {', '.join(gaps)}")
        for f in build(s):
            print("wrote", f)
    print_summary(s, summarise(s))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
