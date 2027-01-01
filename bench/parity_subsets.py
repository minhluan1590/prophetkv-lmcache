#!/usr/bin/env python3
"""Secondary subset analyses registered in docs/PARITY.md, from the stored runs.

The dataset gives each question flags computed with the SQuAD normalisation
(``bench.common.normalize_answer``):

* ``yes_no``: the answer is yes or no;
* ``answer_in_question``: not yes/no, and the normalised answer appears in the
  normalised question (a substring);
* ``cross_chunk``: the supporting paragraphs fall in different chunks
  (``supporting_chunks >= 2``).

Three subsets are analysed with the registered decision rule of
``bench/parity.py`` (same margin, per-setting floor and test): ``all`` (the
same questions as the primary analysis, as a cross-check), ``exclude_yesno_in_question``
and ``cross_chunk``.

Usage (from the repo root):

    python bench/parity_subsets.py --dataset ../ref/hotpot-long/hotpot_long_1500.json \\
        --setting 1.5b-raw=RUN_a.json,RUN_b.json ... --out bench/results/parity_subsets.json
"""

from __future__ import annotations

import argparse
import json
import pathlib
import sys
from typing import Sequence

ROOT = pathlib.Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from bench import parity  # noqa: E402
from bench.common import normalize_answer  # noqa: E402

SUBSETS = ("all", "exclude_yesno_in_question", "cross_chunk")


def question_flags(data: Sequence[dict]) -> list[dict]:
    """Per-question flags in dataset (index) order."""
    out = []
    for i, d in enumerate(data):
        answers = d.get("answers") or []
        ans = normalize_answer(str(answers[0])) if answers else ""
        q = normalize_answer(str(d.get("question", "")))
        yn = ans in ("yes", "no")
        out.append({
            "index": i, "yes_no": yn,
            "answer_in_question": bool(ans) and not yn and ans in q,
            "cross_chunk": int(d.get("supporting_chunks", 0)) >= 2,
        })
    return out


def _keep(name: str, flag: dict) -> bool:
    if name == "all":
        return True
    if name == "exclude_yesno_in_question":
        return not (flag["yes_no"] or flag["answer_in_question"])
    if name == "cross_chunk":
        return flag["cross_chunk"]
    raise ValueError(name)


def analyze_subsets(settings: dict, flags: Sequence[dict], margin: float = 0.02, alpha: float = 0.05,
                    n_boot: int = 10000, seed: int = 0) -> dict:
    """``settings``: ``{name: (paired rows, run settings)}`` as parity.load_setting returns.
    ``flags``: ``question_flags(data)`` (index = the question's dataset index)."""
    if [f["index"] for f in flags] != list(range(len(flags))):
        raise ValueError("flags must be in dataset index order 0..n-1")
    by_index = {f["index"]: f for f in flags}
    for name, (rows, _) in settings.items():
        for key in rows:
            if key[1] not in by_index:
                raise ValueError(f"setting {name!r}: question index {key[1]} is not in the dataset")
    out = {}
    for sname in SUBSETS:
        kept = {name: ({k: v for k, v in rows.items() if _keep(sname, by_index[k[1]])}, meta)
                for name, (rows, meta) in settings.items()}
        r = parity.analyze(kept, margin, alpha, n_boot, seed)
        out[sname] = {
            "n_questions": r["n_questions"], "primary": r["primary"], "h1": r["h1"],
            "settings": {n: {"n": s["n"], "mean": s["mean"], "ci_t": s["ci_t"],
                             "same_first_line": s["same_first_line"]}
                         for n, s in r["settings"].items()},
        }
    return out


def parse_args(argv=None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--setting", action="append", default=[], required=True)
    ap.add_argument("--mode", default="prophetkv")
    ap.add_argument("--reference", default="full")
    ap.add_argument("--margin", type=float, default=0.02)
    ap.add_argument("--alpha", type=float, default=0.05)
    ap.add_argument("--bootstrap", type=int, default=10000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="")
    return ap.parse_args(argv)


def main(argv=None) -> None:
    args = parse_args(argv)
    files = parity._split(args.setting, "--setting")
    try:
        data = json.loads(pathlib.Path(args.dataset).read_text())
        flags = question_flags(data)
        settings = {n: parity.load_setting(f, args.mode, args.reference) for n, f in files.items()}
        subsets = analyze_subsets(settings, flags, args.margin, args.alpha, args.bootstrap, args.seed)
    except (OSError, ValueError) as e:
        raise SystemExit(str(e))
    for name, r in subsets.items():
        p = r["primary"]
        print(f"{name:28} n={r['n_questions']:4} mean {p['mean']:+.4f} "
              f"[{p['ci_t'][0]:+.4f}, {p['ci_t'][1]:+.4f}] non_inferior {p['non_inferior']} "
              f"h1 {'HOLDS' if r['h1']['holds'] else 'does not hold'}")
    if args.out:
        outp = pathlib.Path(args.out)
        outp.parent.mkdir(parents=True, exist_ok=True)
        result = {"mode": args.mode, "reference": args.reference, "margin": args.margin,
                  "alpha": args.alpha, "n_boot": args.bootstrap, "seed": args.seed,
                  "dataset": str(args.dataset),
                  "inputs": {n: f for n, f in files.items()}, "subsets": subsets}
        outp.write_text(json.dumps(result, indent=1) + "\n")
        print("wrote", outp)


if __name__ == "__main__":
    main()
