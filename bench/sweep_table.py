#!/usr/bin/env python3
"""Build a recompute-ratio sweep table from stored ``run_eval.py`` results.

Each sweep file is a result JSON produced with a different ``--p`` (recompute
ratio) and a subset of modes (e.g. ``--modes cacheblend,prophetkv``).  This
script prints, per file and mode: p, mean number of selected tokens, mean F1
and EM; with ``--reference`` (a full four-mode result over the same
examples) it adds the paired F1 difference of each mode against that
reference's ``full`` prefill (mean, SE, t, p).

Usage (from the repo root):

    python bench/sweep_table.py bench/results/musique_1.5b_n150_sweep_p*.json \
        --reference bench/results/musique_1.5b_n150_p02_cudnn.json \
        --out bench/results/sweep_1.5b_table.json
"""

from __future__ import annotations

import argparse
import glob as globmod
import json
import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from bench.stats import compare  # noqa: E402

SWEEP_MODES = ("cacheblend", "prophetkv")


def _mean(xs):
    return sum(xs) / len(xs) if xs else None


def summarize_file(data: dict, ref_examples: list[dict] | None = None,
                   n_boot: int = 2000) -> list[dict]:
    """Rows for one sweep file: one per mode present, with optional paired
    comparison against the reference's ``full`` prefill."""
    examples = data["examples"]
    rows = []
    for mode in SWEEP_MODES:
        present = [(i, r) for i, r in enumerate(examples) if mode in r["modes"]]
        if not present:
            continue
        sel = [r["modes"][mode].get("selected") or 0 for _, r in present]
        row = {
            "p": data["p"],
            "mode": mode,
            "n": len(present),
            "selected": round(_mean(sel), 1) if any(sel) else None,
            "f1": round(_mean([r["modes"][mode]["f1"] for _, r in present]), 4),
            "em": round(_mean([r["modes"][mode]["em"] for _, r in present]), 4),
        }
        if ref_examples is not None:
            a, b = [], []
            for i, r in present:
                if i < len(ref_examples) and "full" in ref_examples[i]["modes"]:
                    a.append(float(r["modes"][mode]["f1"]))
                    b.append(float(ref_examples[i]["modes"]["full"]["f1"]))
            if a:
                c = compare(a, b, n_boot=n_boot)
                row.update({
                    "vs_full_df1": round(c["mean"], 4),
                    "vs_full_se": None if c["se"] is None else round(c["se"], 4),
                    "vs_full_t": None if c["t"] is None else round(c["t"], 2),
                    "vs_full_p": None if c["p"] is None else round(c["p"], 3),
                })
        rows.append(row)
    return rows


def build_table(files: list[dict], ref_data: dict | None = None, n_boot: int = 2000) -> list[dict]:
    """All rows sorted by (p, mode order)."""
    ref = ref_data["examples"] if ref_data else None
    rows = []
    for d in files:
        rows.extend(summarize_file(d, ref_examples=ref, n_boot=n_boot))
    order = {m: i for i, m in enumerate(SWEEP_MODES)}
    rows.sort(key=lambda r: (r["p"], order.get(r["mode"], 9)))
    return rows


def print_markdown(rows: list[dict]) -> None:
    has_ref = any("vs_full_df1" in r for r in rows)
    hdr = "| p | mode | mean selected | F1 | EM |"
    sep = "|---:|---|---:|---:|---:|"
    if has_ref:
        hdr += " ΔF1 vs full (t, p) |"
        sep = "|---:|---|---:|---:|---:|---:|"
    print(hdr)
    print(sep)
    for r in rows:
        line = (f"| {r['p']} | {r['mode']} | "
                f"{'-' if r['selected'] is None else int(round(r['selected']))} | "
                f"{r['f1']:.4f} | {r['em']:.4f} |")
        if has_ref:
            if r.get("vs_full_t") is not None:
                line += f" {r['vs_full_df1']:+.4f} ({r['vs_full_t']:.2f}, {r['vs_full_p']:.3f}) |"
            elif r.get("vs_full_df1") is not None:
                line += f" {r['vs_full_df1']:+.4f} (-, -) |"
            else:
                line += " - |"
        print(line)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("files", nargs="+", help="sweep result JSON files (globs ok)")
    ap.add_argument("--reference", default="", help="four-mode result JSON over the same examples")
    ap.add_argument("--out", default="", help="optional JSON path for the table rows")
    ap.add_argument("--n-boot", type=int, default=2000)
    args = ap.parse_args(argv)
    paths = []
    for f in args.files:
        hits = sorted(globmod.glob(f))
        paths.extend(hits if hits else [f])
    files = [json.loads(pathlib.Path(p).read_text()) for p in paths]
    ref = json.loads(pathlib.Path(args.reference).read_text()) if args.reference else None
    rows = build_table(files, ref, n_boot=args.n_boot)
    print_markdown(rows)
    if args.out:
        pathlib.Path(args.out).write_text(json.dumps(
            {"files": paths, "reference": args.reference, "rows": rows}, indent=1) + "\n")
        print("wrote", args.out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
