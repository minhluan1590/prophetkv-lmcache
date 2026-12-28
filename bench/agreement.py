#!/usr/bin/env python3
"""Exact-text agreement between the modes of a stored evaluation result.

For every example the generated answer texts are compared after whitespace
normalisation (``" ".join(text.split())`` — the answers carry leading spaces
from tokenisation): same answer or not.  Reports, for every pair of modes
present in all examples, the count and rate of identical answers.

This says how often reuse changes the answer at all — a mean F1 difference
can come from a few changed answers or from many.

``--reference FILE`` adds the ``full`` answer of a four-mode result to files
that do not carry it (sweep files hold CacheBlend and ProphetKV only), so the
agreement with full prefill can be read across recompute ratios:

    python bench/agreement.py bench/results/musique_1.5b_n150_sweep_p*.json \
        --reference bench/results/musique_1.5b_n150_p02_cudnn.json \
        --out bench/results/agreement_sweep_1.5b.json

Usage without a reference (from the repo root):

    python bench/agreement.py bench/results/musique_1.5b_n150_p02_cudnn.json \
        bench/results/musique_1.5b_n150_p02_chat.json \
        bench/results/wikimqa_1.5b_n150_p02.json \
        bench/results/wikimqa_1.5b_n150_p02_chat.json \
        --out bench/results/agreement_1.5b.json
"""

from __future__ import annotations

import argparse
import itertools
import json
import pathlib

MODES = ("full", "naive", "cacheblend", "prophetkv")


def norm_text(text: str) -> str:
    """Whitespace-normalised answer text."""
    return " ".join(text.split())


def agreement(examples: list[dict]) -> dict:
    """Pairwise exact-text agreement over the modes present in every example.

    A mode of MODES that occurs in some examples but not in every one is
    dropped from the pairs and listed under ``dropped_modes``; a mode name
    outside MODES is not compared and is listed under ``ignored_modes``.
    Both keys appear only when they are non-empty.
    """
    if not examples:
        raise ValueError("empty examples")
    n = len(examples)
    modes = [m for m in MODES if all(m in e.get("modes", {}) for e in examples)]
    if len(modes) < 2:
        raise ValueError(f"need at least two modes present in every example, got {modes}")
    seen = {m for e in examples for m in e.get("modes", {})}
    texts = {m: [norm_text(e["modes"][m]["text"]) for e in examples] for m in modes}
    pairs = {}
    for a, b in itertools.combinations(modes, 2):
        same = sum(1 for x, y in zip(texts[a], texts[b]) if x == y)
        pairs[f"{a}-{b}"] = {"same": same, "n": n, "rate": round(same / n, 4)}
    out = {"n": n, "modes": modes, "pairs": pairs}
    dropped = sorted(m for m in MODES if m in seen and m not in modes)
    ignored = sorted(m for m in seen if m not in MODES)
    if dropped:
        out["dropped_modes"] = dropped
    if ignored:
        out["ignored_modes"] = ignored
    return out


def _reference_lookup(examples: list[dict], ref_examples: list[dict]):
    """dict index -> reference record when every record on both sides carries
    ``index`` (duplicate reference indices raise); None to pair by position
    (the rule bench/sweep_table.py uses)."""
    if all("index" in e for e in examples) and all("index" in e for e in ref_examples):
        out = {}
        for r in ref_examples:
            if r["index"] in out:
                raise ValueError(f"duplicate reference index {r['index']}")
            out[r["index"]] = r
        return out
    return None


def attach_reference(examples: list[dict], ref_examples: list[dict],
                     mode: str = "full") -> list[dict]:
    """Copies of ``examples`` whose ``modes`` also carry ``mode`` (default
    ``full``) taken from the reference record of the same example.

    An example that already carries the mode is left unchanged; one without
    a reference record (or whose record lacks the mode) simply does not get
    it, and ``agreement`` then drops the mode from the pairs if it is missing
    in any example.
    """
    by_index = _reference_lookup(examples, ref_examples)
    out = []
    for i, e in enumerate(examples):
        if by_index is not None:
            ref_e = by_index.get(e["index"])
        else:
            ref_e = ref_examples[i] if i < len(ref_examples) else None
        modes = dict(e.get("modes", {}))
        if (mode not in modes and ref_e is not None
                and mode in ref_e.get("modes", {})):
            modes[mode] = {"text": ref_e["modes"][mode]["text"]}
        out.append({**e, "modes": modes})
    return out


def print_markdown(results: list[dict]) -> None:
    print("| setting | pair | same | n | rate |")
    print("|---|---|---:|---:|---:|")
    for r in results:
        label = pathlib.Path(r["file"]).name
        for key, v in r["pairs"].items():
            print(f"| {label} | {key} | {v['same']} | {v['n']} | {v['rate']:.4f} |")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("files", nargs="+", help="result JSON files")
    ap.add_argument("--reference", default="",
                    help="result JSON whose 'full' answers are attached to files lacking them")
    ap.add_argument("--out", default="", help="optional JSON path for all results")
    args = ap.parse_args(argv)
    ref_examples = None
    if args.reference:
        ref_examples = json.loads(pathlib.Path(args.reference).read_text())["examples"]
    results = []
    for path in args.files:
        data = json.loads(pathlib.Path(path).read_text())
        examples = data["examples"]
        if ref_examples is not None:
            examples = attach_reference(examples, ref_examples)
        r = agreement(examples)
        if ref_examples is not None and "full" not in r["modes"]:
            raise SystemExit(
                f"{path}: the reference attached no 'full' answers "
                f"(its indices do not overlap this file's)")
        r = {"file": path, "p": data.get("p"), **r}
        results.append(r)
    print_markdown(results)
    if args.out:
        pathlib.Path(args.out).write_text(json.dumps(
            {"files": list(args.files), "reference": args.reference or None,
             "settings": results}, indent=1) + "\n")
        print("wrote", args.out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
