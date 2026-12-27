#!/usr/bin/env python3
"""Cross-check a first-token probe against a stored greedy-eval result.

The probe takes the top-1 token id of each mode's logits at the answer
position (ties broken to the lower id, like ``torch.argmax``); a stored
``run_eval.py`` result holds the decoded greedy text of the same examples.
This script re-tokenises the stored text and counts how often its first token
id equals the probe's top-1 id, per mode, and classifies every mismatch:

* ``decode_boundary`` — the decoded top-1 token string is a prefix of the
  stored text but the stored text re-tokenises into a different (longer)
  first token (or the other way round at a token boundary);
* ``tie`` — the probe's top-2 probabilities round to the same value, i.e. a
  near-tie that different floating-point kernels can resolve differently;
* ``other`` — a different first token without either signature; the stored
  eval and the probe may have run on different engine versions (e.g. before
  the cuDNN masked-attention kernel or the last-row lm_head change), which
  shifts the logits by rounding.

So a mismatch is not automatically a bug: a match between the same engine
version is expected, and these classes say where a difference can come from.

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

KINDS = ("decode_boundary", "tie", "other")


def classify_mismatch(rec: dict, text: str, tokenizer) -> str:
    """Classify a mismatch between the probe top-1 id and the stored text's
    first token id (the caller has already checked they differ)."""
    dec = tokenizer.decode([rec["top1"]])
    if dec and text.startswith(dec):
        return "decode_boundary"
    probs = rec.get("topk_probs") or []
    if len(probs) > 1 and probs[0] == probs[1]:
        return "tie"
    return "other"


def match_counts(probe_examples: list[dict], eval_examples: list[dict], tokenizer) -> dict:
    """Per mode: match count, mismatch classification and the mismatch list."""
    out = {}
    for m in MODES:
        counts = {"matched": 0, "total": 0, "decode_boundary": 0, "tie": 0, "other": 0,
                  "mismatches": []}
        for p, e in zip(probe_examples, eval_examples):
            if m not in p.get("modes", {}) or m not in e.get("modes", {}):
                continue
            if p.get("index", 0) != e.get("index", 0):
                continue
            text = e["modes"][m]["text"]
            # newer run_eval results store the exact greedy first token id; older
            # ones only have the decoded text, whose first token id is recovered
            # by re-tokenising it
            stored_id = e["modes"][m].get("first_token_id")
            if stored_id is None:
                ids = tokenizer(text, add_special_tokens=False).input_ids
                stored_id = int(ids[0]) if ids else None
            if stored_id is None:
                continue
            counts["total"] += 1
            rec = p["modes"][m]
            if int(stored_id) == rec["top1"]:
                counts["matched"] += 1
            else:
                kind = classify_mismatch(rec, text, tokenizer)
                counts[kind] += 1
                counts["mismatches"].append({
                    "index": p.get("index"),
                    "kind": kind,
                    "top1": rec["top1"],
                    "top1_token": tokenizer.decode([rec["top1"]]),
                    "stored_first_token": tokenizer.decode([int(stored_id)]),
                    "stored_text": text[:40],
                })
        counts["rate"] = round(counts["matched"] / counts["total"], 4) if counts["total"] else None
        out[m] = counts
    return out


def brief(counts: dict) -> dict:
    """Counts without the per-example mismatch lists, for printing."""
    return {m: {k: v for k, v in c.items() if k != "mismatches"} for m, c in counts.items()}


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
    print(json.dumps(brief(counts), indent=1))
    if args.out:
        pathlib.Path(args.out).write_text(json.dumps(result, indent=1) + "\n")
        print("wrote", args.out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
