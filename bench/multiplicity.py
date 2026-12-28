#!/usr/bin/env python3
"""Holm-Bonferroni adjustment of a sweep table's vs-full p-values.

Every sweep table (``bench/sweep_table.py`` output) carries one paired
vs-full p-value per (p, mode) row.  Those comparisons form one family per
table; this applies ``bench.stats.holm`` to them and prints the raw and the
adjusted p-value side by side.  Rows without a p-value (the p = 1.0 identity
row) are passed through with ``holm_p: null`` and do not count in the family.

Usage (from the repo root):

    python bench/multiplicity.py bench/results/sweep_1.5b_table.json \
        bench/results/sweep_wikimqa_1.5b_table.json \
        bench/results/sweep_wikimqa_1.5b_chat_table.json \
        --out bench/results/holm_sweeps_1.5b.json
"""

from __future__ import annotations

import argparse
import json
import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from bench.stats import holm  # noqa: E402


def adjust_rows(table_rows: list[dict]) -> list[dict]:
    """Rows (p, mode, vs_full_p raw, holm_p) in the table's order."""
    raw = [r.get("vs_full_p") for r in table_rows]
    adj = holm(raw)
    out = []
    for r, a in zip(table_rows, adj):
        # raw and adjusted p are rounded alike, so a rounded holm_p can never
        # fall below the stored raw p it was derived from
        out.append({
            "p": r["p"],
            "mode": r["mode"],
            "vs_full_p": None if r.get("vs_full_p") is None else round(r["vs_full_p"], 4),
            "holm_p": None if a is None else round(a, 4),
        })
    return out


def print_markdown(settings: list[dict]) -> None:
    print("| table | p | mode | p (raw) | Holm p |")
    print("|---|---:|---|---:|---:|")
    for s in settings:
        label = pathlib.Path(s["table"]).name
        for r in s["rows"]:
            raw = "-" if r["vs_full_p"] is None else f"{r['vs_full_p']:.4f}"
            adj = "-" if r["holm_p"] is None else f"{r['holm_p']:.4f}"
            print(f"| {label} | {r['p']} | {r['mode']} | {raw} | {adj} |")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("tables", nargs="+", help="sweep table JSON files")
    ap.add_argument("--out", default="", help="optional JSON path for the adjusted rows")
    args = ap.parse_args(argv)
    settings = []
    for path in args.tables:
        table = json.loads(pathlib.Path(path).read_text())
        settings.append({"table": path, "rows": adjust_rows(table["rows"])})
    print_markdown(settings)
    if args.out:
        pathlib.Path(args.out).write_text(json.dumps(
            {"tables": list(args.tables), "settings": settings}, indent=1) + "\n")
        print("wrote", args.out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
