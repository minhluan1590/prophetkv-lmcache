#!/usr/bin/env python3
"""Cross-check a first-token probe against a stored greedy-eval result.

The probe takes the argmax token id of each mode's logits at the answer
position; the stored ``run_eval.py`` result holds the decoded greedy text of
the same examples.  This script re-tokenises the stored text and counts how
often its first token id equals the probe's top-1 id, per mode.  The two are
produced by the same computation, so any mismatch can only come from the
decode -> re-tokenise boundary (a decoded token string that re-tokenises into
different ids in context).

Usage (from the repo root):

    python bench/first_token_crosscheck.py \
        --probe bench/results/first_token_1.5b_n150_p02.json \
        --eval bench/results/musique_1.5b_n150_p02.json \
        --model Qwen/Qwen2.5-1.5B-Instruct \
        --out bench/results/first_token_1.5b_crosscheck.json
"""

from __future__ import annotations

import argparse
import json
import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from bench.first_token_probe import MODES  # noqa: E402


def match_counts(probe_examples: list[dict], eval_examples: list[dict], tokenizer) -> dict:
    """Per mode: how many examples have tokenizer(stored_text).ids[0] == top1."""
    out = {}
    for m in MODES:
        same = total = 0
        for p, e in zip(probe_examples, eval_examples):
            if m not in p.get("modes", {}) or m not in e.get("modes", {}):
                continue
            if p.get("index", 0) != e.get("index", 0):
                continue
            ids = tokenizer(e["modes"][m]["text"], add_special_tokens=False).input_ids
            if not ids:
                continue
            total += 1
            if int(ids[0]) == p["modes"][m]["top1"]:
                same += 1
        out[m] = {"matched": same, "total": total,
                  "rate": round(same / total, 4) if total else None}
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--probe", required=True)
    ap.add_argument("--eval", required=True)
    ap.add_argument("--model", default="Qwen/Qwen2.5-1.5B-Instruct")
    ap.add_argument("--out", default="")
    args = ap.parse_args(argv)
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(args.model)
    probe = json.loads(pathlib.Path(args.probe).read_text())
    ev = json.loads(pathlib.Path(args.eval).read_text())
    counts = match_counts(probe["examples"], ev["examples"], tok)
    result = {"probe": args.probe, "eval": args.eval, "model": args.model,
              "n_probe": len(probe["examples"]), "n_eval": len(ev["examples"]),
              "modes": counts}
    print(json.dumps(counts, indent=1))
    if args.out:
        pathlib.Path(args.out).write_text(json.dumps(result, indent=1) + "\n")
        print("wrote", args.out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
