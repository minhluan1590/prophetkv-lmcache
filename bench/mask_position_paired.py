#!/usr/bin/env python3
"""Paired tests of the selection-position p-curve over pooled stored samples.

CPU only: reads result JSONs written by ``bench/mask_position.py`` (no GPU)
and tests, per example, the change in ``rel_pos`` between two recompute
ratios on the same layout and rule.

Usage (from the repo root):

    python bench/mask_position_paired.py --models Qwen/Qwen2.5-0.5B-Instruct,Qwen/Qwen2.5-1.5B-Instruct,Qwen/Qwen2.5-3B-Instruct \
        --samples Musique=bench/results/mask_position_musique_n30_p4.json,bench/results/mask_position_musique_ex30_n30_p4.json \
                  WikiMQA=bench/results/mask_position_wikimqa_n30_p4.json,bench/results/mask_position_wikimqa_ex30_n30_p4.json \
        --out bench/results/mask_position_rise_paired.json

Each ``--samples`` entry is ``Label=path[,path,...]``: the stored probe files
for one dataset (consecutive samples of examples, e.g. 0–29 and 30–59).
Files of a label are merged: their example sets must be disjoint and together
cover a contiguous index range (each file's indices begin at its stored
``start``), with identical settings (p list, layouts, rules, check layer,
dataset path, torch, GPU, model names).  The label must match the first
underscore-separated part of the dataset file name, case-insensitive
(``musique_s.json`` -> ``Musique``; ``wikimqa_s.json`` -> ``WikiMQA``).

For every (dataset, model, layout, rule, p step) cell the paired difference
is ``rel_pos(later p) - rel_pos(earlier p)`` on the same example;
``bench.stats.compare`` gives the mean, SE, t, normal-approximation p, a 95 %
percentile bootstrap CI (``n_boot`` resamples, ``seed``), wins / losses / ties
(the number of examples whose rel_pos rises / falls / is unchanged between the
two p) and the exact sign-test p.  ``pooled`` uses all merged examples;
``by_file`` holds the same comparison on each file alone.  ``holm_p`` is the
Holm-Bonferroni adjustment (``bench.stats.holm``) of the pooled p across all
cells of the same (rule, step) family (every dataset, model and layout).
"""

from __future__ import annotations

import argparse
import json
import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from bench.masked_attn_scaling import model_tag  # noqa: E402
from bench.stats import compare, holm  # noqa: E402

DEFAULT_MODELS = ("Qwen/Qwen2.5-0.5B-Instruct,"
                  "Qwen/Qwen2.5-1.5B-Instruct,"
                  "Qwen/Qwen2.5-3B-Instruct")
DEFAULT_PAIRS = "0.02>0.05,0.05>0.1,0.1>0.2"


def _pkey(x) -> str:
    return f"{float(x):g}"


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--models", default=DEFAULT_MODELS)
    ap.add_argument("--samples", nargs="+", required=True,
                    help="Label=path[,path,...] entries, one per dataset")
    ap.add_argument("--pairs", default=DEFAULT_PAIRS,
                    help="comma list of earlier>later p steps")
    ap.add_argument("--n-boot", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="")
    args = ap.parse_args(argv)
    models = [m.strip() for m in args.models.split(",") if m.strip()]
    if not models:
        ap.error("--models must name at least one model")
    tags = [model_tag(m) for m in models]
    if len(set(tags)) != len(tags):
        ap.error("--models entries must have distinct model tags")
    labels = []
    for item in args.samples:
        if "=" not in item:
            ap.error(f"--samples entry {item!r} is not Label=path[,path,...]")
        label, rest = item.split("=", 1)
        label = label.strip()
        paths = [p.strip() for p in rest.split(",") if p.strip()]
        if not label or not paths:
            ap.error(f"--samples entry {item!r} needs a label and at least one path")
        if label in labels:
            ap.error(f"--samples has duplicate label {label!r}")
        for p in paths:
            if not pathlib.Path(p).is_file():
                ap.error(f"--samples path not found: {p}")
        labels.append(label)
    try:
        pairs = []
        for part in args.pairs.split(","):
            part = part.strip()
            if not part:
                continue
            if part.count(">") != 1:
                ap.error(f"--pairs entry {part!r} is not earlier>later")
            a, b = (float(x) for x in part.split(">"))
            if not (0.0 < a < b <= 1.0):
                ap.error(f"--pairs entry {part!r} needs 0 < earlier < later <= 1")
            pairs.append((_pkey(a), _pkey(b)))
    except ValueError:
        ap.error("--pairs must be a comma list of earlier>later numbers")
    if not pairs or len(set(pairs)) != len(pairs):
        ap.error("--pairs must be a non-empty list without duplicates")
    if args.n_boot < 1:
        ap.error("--n-boot must be >= 1")
    return args


def merge_files(paths, models, pairs, label=None):
    """Load and check the stored probe files of one dataset label.

    Returns ``{"dataset", "n", "start", "layouts", "rules", "files",
    "examples"}`` where ``examples[tag]`` is a list of records ordered by
    (layout, index) with the source file number and the stored per-p
    ``picks``.  With ``label`` given, the first underscore-separated part of
    the stored dataset file name must equal it (case-insensitive)."""
    tags = [model_tag(m) for m in models]
    docs = [json.loads(pathlib.Path(p).read_text()) for p in paths]
    if not docs:
        raise ValueError("no sample files given")
    ref = docs[0]
    for path, d in zip(paths, docs):
        if not isinstance(d, dict) or d.get("tool") != "bench/mask_position.py":
            raise ValueError(f"{path}: not a bench/mask_position.py result")
        for k in ("p", "layouts", "check_layer", "rules", "torch", "gpu", "dataset"):
            if d.get(k) != ref.get(k):
                raise ValueError(f"{path}: files disagree on {k!r}")
        if not isinstance(ref.get("dataset"), str):
            raise ValueError(f"{paths[0]}: dataset is not a string: {ref.get('dataset')!r}")
        for k in ("p", "layouts", "rules"):
            if not isinstance(ref.get(k), list) or not ref[k]:
                raise ValueError(f"{paths[0]}: {k} is not a non-empty list")
        for k in ("check_layer", "torch", "gpu"):
            if ref.get(k) is None:
                raise ValueError(f"{paths[0]}: missing {k!r}")
        models_ok = d.get("models") if isinstance(d.get("models"), dict) else {}
        if sorted(models_ok) != sorted(tags):
            raise ValueError(f"{path}: models {sorted(models_ok)} != requested {sorted(tags)}")
        for tag, model in zip(tags, models):
            m = models_ok[tag]
            if not isinstance(m, dict) or not isinstance(m.get("examples"), list) or not m["examples"]:
                raise ValueError(f"{path}: {tag} has no examples")
            if m.get("model") != model:
                raise ValueError(f"{path}: model for {tag} is {m.get('model')!r}, not {model!r}")
    if label is not None:
        name = pathlib.Path(ref["dataset"]).stem.split("_")[0].lower()
        if name != label.lower():
            raise ValueError(f"label {label!r} does not match dataset {ref['dataset']!r}")
    layouts = list(ref["layouts"])
    rules = list(ref["rules"])
    pkeys = [_pkey(x) for x in ref["p"]]
    for p1, p2 in pairs:
        for pk in (p1, p2):
            if pk not in pkeys:
                raise ValueError(f"p key {pk!r} not in the files' p list {pkeys}")
    files = []
    for fi, (path, d) in enumerate(zip(paths, docs)):
        try:
            idxs = sorted({e["index"] for e in d["models"][tags[0]]["examples"]})
        except (KeyError, TypeError) as e:
            raise ValueError(f"{path}: malformed example ({type(e).__name__}: {e})")
        if d.get("n") != len(idxs):
            raise ValueError(f"{path}: n = {d.get('n')} but {len(idxs)} distinct example indices")
        if d.get("start") != idxs[0]:
            raise ValueError(f"{path}: start = {d.get('start')} but example indices begin at {idxs[0]}")
        for tag in tags:
            try:
                got = sorted((e["layout"], e["index"]) for e in d["models"][tag]["examples"])
            except (KeyError, TypeError) as e:
                raise ValueError(f"{path}: malformed example ({type(e).__name__}: {e})")
            want = sorted((l, i) for l in layouts for i in idxs)
            if got != want:
                raise ValueError(f"{path}: {tag} examples are not every (layout, index) of "
                                 f"indices {idxs[0]}..{idxs[-1]}")
        files.append({"path": str(path), "n": len(idxs), "start": idxs[0], "indices": idxs})
    all_idx = sorted(i for f in files for i in f["indices"])
    if len(set(all_idx)) != len(all_idx):
        raise ValueError("files share example indices")
    start = all_idx[0]
    if all_idx != list(range(start, start + len(all_idx))):
        raise ValueError(f"merged indices are not contiguous: {all_idx[0]}..{all_idx[-1]}")
    merged = {tag: {} for tag in tags}
    for fi, d in enumerate(docs):
        for tag in tags:
            for e in d["models"][tag]["examples"]:
                key = (e["layout"], e["index"])
                if key in merged[tag]:
                    raise ValueError(f"duplicate example {key} for {tag}")
                merged[tag][key] = (fi, e)
    examples = {}
    for tag in tags:
        recs = []
        for l in layouts:
            for i in all_idx:
                fi, e = merged[tag][(l, i)]
                recs.append({"index": i, "layout": l, "C": e["C"], "Q": e["Q"],
                             "picks": e["picks"], "file": fi})
        examples[tag] = recs
    # the three models tokenise an example to the same C and Q
    for tag in tags[1:]:
        for a, b in zip(examples[tags[0]], examples[tag]):
            if (a["layout"], a["index"], a["C"], a["Q"]) != (b["layout"], b["index"], b["C"], b["Q"]):
                raise ValueError(f"{tag} disagrees with {tags[0]} on C/Q for {a['layout']} {a['index']}")
    return {"dataset": ref["dataset"], "n": len(all_idx), "start": start, "layouts": layouts,
            "rules": rules, "files": files, "examples": examples}


def paired_step(records, rule, p1, p2, n_boot=2000, seed=0):
    """compare() on rel_pos(p2) - rel_pos(p1) over ``records`` (same example)."""
    a = [r["picks"][rule][p1]["rel_pos"] for r in records]
    b = [r["picks"][rule][p2]["rel_pos"] for r in records]
    return compare(b, a, n_boot=n_boot, seed=seed)


def analyze(samples, models, pairs, n_boot=2000, seed=0):
    """Full paired-step result for ``samples`` = [(label, [paths]), ...]."""
    tags = [model_tag(m) for m in models]
    out = {"tool": "bench/mask_position_paired.py",
           "models": dict(zip(tags, models)),
           "pairs": [f"{p1}>{p2}" for p1, p2 in pairs],
           "n_boot": int(n_boot), "seed": int(seed), "datasets": {}}
    rule_order = None
    for label, paths in samples:
        ds = merge_files(paths, models, pairs, label=label)
        if rule_order is None:
            rule_order = ds["rules"]
        elif ds["rules"] != rule_order:
            raise ValueError("datasets disagree on the rule list")
        cells = {}
        for tag in tags:
            cells[tag] = {}
            for layout in ds["layouts"]:
                cells[tag][layout] = {}
                recs = [r for r in ds["examples"][tag] if r["layout"] == layout]
                for rule in ds["rules"]:
                    cells[tag][layout][rule] = {}
                    for p1, p2 in pairs:
                        key = f"{p1}>{p2}"
                        pooled = paired_step(recs, rule, p1, p2, n_boot=n_boot, seed=seed)
                        by_file = []
                        for fi, f in enumerate(ds["files"]):
                            sub = [r for r in recs if r["file"] == fi]
                            c = paired_step(sub, rule, p1, p2, n_boot=n_boot, seed=seed)
                            c["path"] = f["path"]
                            c["indices"] = f["indices"]
                            by_file.append(c)
                        cells[tag][layout][rule][key] = {"pooled": pooled, "by_file": by_file}
        out["datasets"][label] = {"dataset": ds["dataset"], "n": ds["n"], "start": ds["start"],
                                  "layouts": ds["layouts"], "rules": ds["rules"],
                                  "files": ds["files"], "cells": cells}
    # Holm adjustment of the pooled p within each (rule, step) family: every
    # dataset, model and layout cell of the same rule and step.
    for rule in (rule_order or []):
        for p1, p2 in pairs:
            key = f"{p1}>{p2}"
            entries = [(label, tag, layout)
                       for label in out["datasets"]
                       for tag in tags
                       for layout in out["datasets"][label]["layouts"]]
            adj = holm([out["datasets"][l]["cells"][t][ly][rule][key]["pooled"]["p"]
                        for l, t, ly in entries])
            for (l, t, ly), a in zip(entries, adj):
                out["datasets"][l]["cells"][t][ly][rule][key]["pooled"]["holm_p"] = a
    return out


def main(argv=None) -> int:
    args = parse_args(argv)
    models = [m.strip() for m in args.models.split(",") if m.strip()]
    samples = []
    for item in args.samples:
        label, rest = item.split("=", 1)
        samples.append((label.strip(), [p.strip() for p in rest.split(",") if p.strip()]))
    pairs = []
    for part in args.pairs.split(","):
        part = part.strip()
        if part:
            a, b = (float(x) for x in part.split(">"))
            pairs.append((_pkey(a), _pkey(b)))
    try:
        result = analyze(samples, models, pairs, n_boot=args.n_boot, seed=args.seed)
    except (ValueError, OSError, json.JSONDecodeError) as e:
        raise SystemExit(f"mask_position_paired.py: {e}")
    except (KeyError, TypeError, IndexError, AttributeError) as e:
        raise SystemExit(f"mask_position_paired.py: malformed probe file ({type(e).__name__}: {e})")

    def num(v, spec):
        return "n/a" if v is None else format(v, spec)

    families = {}
    for label, ds in result["datasets"].items():
        print(f"== {label}: n = {ds['n']} (indices {ds['start']}..{ds['start'] + ds['n'] - 1}), "
              f"{len(ds['files'])} files")
        for tag in result["models"]:
            for layout in ds["layouts"]:
                for rule in ds["rules"]:
                    for pk in result["pairs"]:
                        c = ds["cells"][tag][layout][rule][pk]["pooled"]
                        families.setdefault((rule, pk), []).append(c)
                        print(f"  {tag:4s} {layout:4s} {rule:10s} {pk:>10s}: "
                              f"d {c['mean']:+.4f} se {c['se']:.4f} t {num(c['t'], '+.2f')} "
                              f"p {num(c['p'], '.3g')} holm {num(c['holm_p'], '.3g')} "
                              f"W/L/T {c['wins']}/{c['losses']}/{c['ties']}")
    for (rule, pk), pulls in families.items():
        holms = [c["holm_p"] for c in pulls if c["holm_p"] is not None]
        print(f"{rule:10s} {pk:>10s}: p < 0.05 in "
              f"{sum(1 for c in pulls if c['p'] is not None and c['p'] < 0.05)}/{len(pulls)} cells; "
              f"Holm < 0.05 in {sum(1 for h in holms if h < 0.05)}; "
              f"max Holm p {num(max(holms) if holms else None, '.3g')}")
    if args.out:
        outp = pathlib.Path(args.out)
        outp.parent.mkdir(parents=True, exist_ok=True)
        outp.write_text(json.dumps(result, indent=1) + "\n")
        print("wrote", outp)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
