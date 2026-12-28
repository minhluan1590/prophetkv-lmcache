#!/usr/bin/env python3
"""Build a recompute-ratio sweep table from stored ``run_eval.py`` results.

Each sweep file is a result JSON produced with a different ``--p`` (recompute
ratio) and a subset of modes (e.g. ``--modes cacheblend,prophetkv``).  This
script prints, per file and mode: p, mean number of selected tokens, mean F1
and EM; with ``--reference`` (a full four-mode result over the same
examples) it adds the paired F1 difference of each mode against that
reference's ``full`` prefill (mean, SE, t, p) and, when the rows carry them,
the stored 95 % bootstrap CI bounds ``[low, high]`` as a last column.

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
from decimal import Decimal, ROUND_HALF_UP

ROOT = pathlib.Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from bench.stats import compare  # noqa: E402

SWEEP_MODES = ("cacheblend", "prophetkv")


def _mean(xs):
    return sum(xs) / len(xs) if xs else None


def _int_half_up(x: float) -> int:
    return int(Decimal(str(x)).quantize(Decimal("1"), rounding=ROUND_HALF_UP))


def summarize_file(data: dict, ref_examples: list[dict] | None = None,
                   n_boot: int = 2000) -> list[dict]:
    """Rows for one sweep file: one per mode present, with optional paired
    comparison against the reference's ``full`` prefill.

    The sweep and the reference are paired by the example ``index`` field
    when every record on both sides carries it (a duplicate reference index
    raises), so a different ``start`` or ordering in the reference does not
    mispair; otherwise they are paired by position.  A partial key space is
    never mixed: indices and positions are not compared against each other.
    ``selected`` is the mean selected-token count when every row carries the
    field (even if it is 0); a file without the field gives ``None``."""
    examples = data["examples"]
    ref_by_index = None
    if ref_examples is not None:
        if all("index" in r for r in examples) and all("index" in r for r in ref_examples):
            ref_by_index = {}
            for r in ref_examples:
                if r["index"] in ref_by_index:
                    raise ValueError(f"duplicate reference index {r['index']}")
                ref_by_index[r["index"]] = r
    rows = []
    for mode in SWEEP_MODES:
        present = [(i, r) for i, r in enumerate(examples) if mode in r["modes"]]
        if not present:
            continue
        sel = [r["modes"][mode].get("selected") for _, r in present]
        selected = round(_mean(sel), 1) if sel and all(x is not None for x in sel) else None
        row = {
            "p": data["p"],
            "mode": mode,
            "n": len(present),
            "selected": selected,
            "f1": round(_mean([r["modes"][mode]["f1"] for _, r in present]), 4),
            "em": round(_mean([r["modes"][mode]["em"] for _, r in present]), 4),
        }
        if ref_examples is not None:
            a, b = [], []
            for i, r in present:
                if ref_by_index is not None:
                    ref_e = ref_by_index.get(r["index"])
                else:
                    ref_e = ref_examples[i] if i < len(ref_examples) else None
                if ref_e is not None and "full" in ref_e["modes"]:
                    a.append(float(r["modes"][mode]["f1"]))
                    b.append(float(ref_e["modes"]["full"]["f1"]))
            if a:
                c = compare(a, b, n_boot=n_boot)
                row.update({
                    "vs_full_df1": round(c["mean"], 4),
                    "vs_full_se": None if c["se"] is None else round(c["se"], 4),
                    "vs_full_t": None if c["t"] is None else round(c["t"], 2),
                    "vs_full_p": None if c["p"] is None else round(c["p"], 3),
                    "vs_full_ci_low": round(c["ci_low"], 4),
                    "vs_full_ci_high": round(c["ci_high"], 4),
                    "vs_full_unpaired": len(present) - len(a),
                })
        rows.append(row)
    return rows


def build_table(files: list[dict], ref_data: dict | None = None, n_boot: int = 2000) -> list[dict]:
    """All rows sorted by (p, mode order); duplicate (p, mode) files raise."""
    ref = ref_data["examples"] if ref_data else None
    rows = []
    seen = set()
    for d in files:
        for r in summarize_file(d, ref_examples=ref, n_boot=n_boot):
            key = (r["p"], r["mode"])
            if key in seen:
                raise ValueError(f"duplicate sweep file for p={r['p']} mode={r['mode']}")
            seen.add(key)
            rows.append(r)
    order = {m: i for i, m in enumerate(SWEEP_MODES)}
    rows.sort(key=lambda r: (r["p"], order.get(r["mode"], 9)))
    return rows


def print_markdown(rows: list[dict]) -> None:
    has_ref = any("vs_full_df1" in r for r in rows)
    # a 95% CI column appears only when the rows carry it (old tables do not)
    has_ci = has_ref and any(
        r.get("vs_full_ci_low") is not None or r.get("vs_full_ci_high") is not None
        for r in rows)
    hdr = "| p | mode | mean selected | F1 | EM |"
    sep = "|---:|---|---:|---:|---:|"
    if has_ref:
        hdr += " ΔF1 vs full (t, p) |"
        sep += "---:|"
    if has_ci:
        hdr += " ΔF1 95% CI |"
        sep += "---|"
    print(hdr)
    print(sep)
    for r in rows:
        sel = "-" if r["selected"] is None else str(_int_half_up(r["selected"]))
        line = f"| {r['p']} | {r['mode']} | {sel} | {r['f1']:.4f} | {r['em']:.4f} |"
        if has_ref:
            if r.get("vs_full_t") is not None:
                ps = f"{r['vs_full_p']:.3f}" if r["vs_full_p"] >= 0.001 else "<0.001"
                line += f" {r['vs_full_df1']:+.4f} ({r['vs_full_t']:.2f}, {ps}) |"
            elif r.get("vs_full_df1") is not None:
                line += f" {r['vs_full_df1']:+.4f} (-, -) |"
            else:
                line += " - |"
        if has_ci:
            lo, hi = r.get("vs_full_ci_low"), r.get("vs_full_ci_high")
            if lo is not None and hi is not None:
                line += f" [{lo:+.4f}, {hi:+.4f}] |"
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
        if hits:
            paths.extend(hits)
        elif pathlib.Path(f).exists():
            paths.append(f)
        else:
            raise SystemExit(f"no sweep file matches: {f}")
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
