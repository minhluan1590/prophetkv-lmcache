#!/usr/bin/env python3
"""First-token logit probe (anomaly study): compare the four procedures'
next-token distributions at the answer position.

Usage (from the repo root, GPU):

    python bench/first_token_probe.py \
        --model Qwen/Qwen2.5-1.5B-Instruct \
        --dataset ../ref/cacheblend-ref/inputs/musique_s.json \
        --n 150 --p 0.2 --layout raw \
        --out bench/results/first_token_1.5b_n150_p02.json

For every example the engine's four procedures return next-token logits at
the last query position (no greedy decoding is run here).  The probe records
the top-k token ids / probabilities, the entropy, and the probability and
rank the mode gives to the first token of each gold answer; the summary adds
the top-1 agreement between modes and per-example gold-probability
comparisons.  It asks whether a reuse mode is systematically more or less
confident than the full-prefill reference at the first answer token.
"""

from __future__ import annotations

import argparse
import json
import pathlib
import statistics
import sys

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

ROOT = pathlib.Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from bench.common import build_chat_example_tokens, build_example_tokens  # noqa: E402
from prophetkv.hf_engine import BlendEngine  # noqa: E402

MODES = ("full", "naive", "cacheblend", "prophetkv")
PAIRS = (("prophetkv", "full"), ("cacheblend", "full"), ("prophetkv", "cacheblend"))


def parse_args(argv=None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model", default="Qwen/Qwen2.5-1.5B-Instruct")
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--n", type=int, default=150)
    ap.add_argument("--start", type=int, default=0)
    ap.add_argument("--p", type=float, default=0.2)
    ap.add_argument("--check-layer", type=int, default=1)
    ap.add_argument("--layout", default="raw", choices=["raw", "chat"])
    ap.add_argument("--stage1-attention", default="dense", choices=["dense", "bf16"],
                    help="Stage I attention path of BlendEngine.query_pass: dense "
                         "(default) or bf16 (opt-in; naive and prophetkv both go "
                         "through query_pass)")
    ap.add_argument("--topk", type=int, default=5)
    ap.add_argument("--out", default="")
    return ap.parse_args(argv)


def gold_first_token_ids(example: dict, tokenizer, raw_layout: bool = True) -> list[int]:
    """Plausible first-token ids of the gold answers.

    The first answer token depends on how the prompt ends: in the raw
    completion layout the stored greedy outputs start with a space token on
    most examples (``" Paris"``) and bare on the rest (``"exeter"``); the
    chat-template outputs always start bare.  Each answer is therefore tried
    bare and, in the raw layout, with a leading space, and with its first
    letter in both cases (F1 is case-insensitive, so either case is correct).
    ``gold_prob`` is the best probability over this set and ``gold_rank``
    counts tokens strictly more probable than it."""
    prefixes = ("", " ") if raw_layout else ("",)
    ids = set()
    for a in example["answers"]:
        items = a if isinstance(a, (list, tuple)) else [a]
        for g in items:
            s = str(g).strip()
            if not s:
                continue
            variants = {s}
            if s[0].isalpha():
                variants.add(s[0].swapcase() + s[1:])
            for v in variants:
                for prefix in prefixes:
                    toks = tokenizer(prefix + v, add_special_tokens=False).input_ids
                    if len(toks):
                        ids.add(int(toks[0]))
    return sorted(ids)


def probe_logits(logits: torch.Tensor, gold_ids, k: int = 5) -> dict:
    """Distribution statistics of one mode's next-token logits ([vocab]).

    Ties are broken towards the lower token id (a stable descending sort),
    which is what ``torch.argmax`` returns and hence what the greedy loop in
    the evaluation picks.  ``k`` must be in [1, vocab]."""
    if logits.dim() != 1:
        raise ValueError(f"logits must be 1-D, got shape {tuple(logits.shape)}")
    p = torch.softmax(logits.float(), dim=-1)
    vocab = p.numel()
    if k < 1 or k > vocab:
        raise ValueError(f"k must be in [1, {vocab}], got {k}")
    order = torch.argsort(p, descending=True, stable=True)[:k]
    top_probs = p[order]
    rec = {
        "top1": int(order[0].item()),
        "top1_prob": round(float(top_probs[0].item()), 6),
        "topk_ids": [int(i) for i in order.tolist()],
        "topk_probs": [round(float(x), 6) for x in top_probs.tolist()],
        "entropy": round(float(-(p * torch.log(p.clamp_min(1e-30))).sum().item()), 4),
        "gold_prob": None,
        "gold_rank": None,
    }
    if gold_ids:
        g = torch.tensor(sorted(set(int(i) for i in gold_ids)), dtype=torch.long, device=p.device)
        gp = p[g]
        best = gp.max()
        rec["gold_prob"] = round(float(best.item()), 6)
        rec["gold_rank"] = int((p > best).sum().item())
    return rec


def _mean(xs):
    return (sum(xs) / len(xs)) if xs else None


def summarize(records: list[dict]) -> dict:
    """Aggregate probe records: per-mode distribution stats and per-pair
    top-1 agreement / gold-probability win-loss counts."""
    modes = [m for m in MODES if any(m in r["modes"] for r in records)]
    out = {"n": len(records), "modes": {}, "pairs": {}}
    for m in modes:
        rows = [r["modes"][m] for r in records if m in r["modes"]]
        gp = [d["gold_prob"] for d in rows if d.get("gold_prob") is not None]
        gr = [d["gold_rank"] for d in rows if d.get("gold_rank") is not None]
        hits = [1.0 if (r.get("gold_ids") and d["top1"] in r["gold_ids"]) else 0.0
                for r, d in ((r, r["modes"][m]) for r in records if m in r["modes"])
                if r.get("gold_ids")]
        out["modes"][m] = {
            "n": len(rows),
            "mean_top1_prob": round(_mean([d["top1_prob"] for d in rows]), 4),
            "mean_entropy": round(_mean([d["entropy"] for d in rows]), 4),
            "top1_gold_hit_rate": round(_mean(hits), 4) if hits else None,
            "mean_gold_prob": round(_mean(gp), 4) if gp else None,
            "median_gold_rank": statistics.median(gr) if gr else None,
        }
    for a, b in PAIRS:
        both = [r for r in records if a in r["modes"] and b in r["modes"]]
        if not both:
            continue
        agree = sum(1 for r in both if r["modes"][a]["top1"] == r["modes"][b]["top1"])
        w = l = t = 0
        diffs = []
        for r in both:
            x = r["modes"][a].get("gold_prob")
            y = r["modes"][b].get("gold_prob")
            if x is None or y is None:
                continue
            diffs.append(x - y)
            if x > y:
                w += 1
            elif x < y:
                l += 1
            else:
                t += 1
        out["pairs"][f"{a} vs {b}"] = {
            "n": len(both),
            "top1_agreement": round(agree / len(both), 4),
            "gold_prob_mean_diff": round(_mean(diffs), 6) if diffs else None,
            "gold_prob_wins": w,
            "gold_prob_losses": l,
            "gold_prob_ties": t,
        }
    return out


def run(args) -> dict:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tok = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForCausalLM.from_pretrained(args.model, dtype=torch.bfloat16).to(device)
    model.eval()
    engine = BlendEngine(model, stage1_attention=args.stage1_attention)
    with open(args.dataset) as f:
        data = json.load(f)[args.start: args.start + args.n]

    records = []
    for i, ex in enumerate(data):
        if args.layout == "chat":
            prefix_ids, chunk_ids, query_ids = build_chat_example_tokens(ex, tok)
        else:
            prefix_ids, chunk_ids, query_ids = build_example_tokens(ex, tok)
        prefix_ids = prefix_ids.to(device)
        chunk_ids = [c.to(device) for c in chunk_ids]
        query_ids = query_ids.to(device)
        ctx_ids = torch.cat([prefix_ids] + chunk_ids)
        states = [engine.chunk_kv(prefix_ids)] + [engine.chunk_kv(c) for c in chunk_ids]
        ctx_k, ctx_v = engine.assemble_context(states)
        gold_ids = gold_first_token_ids(ex, tok, raw_layout=(args.layout == "raw"))
        modes_out = {}
        with torch.no_grad():
            for m in MODES:
                if m == "full":
                    r = engine.full(ctx_ids, query_ids)
                elif m == "naive":
                    r = engine.naive(ctx_k, ctx_v, query_ids)
                elif m == "cacheblend":
                    r = engine.cacheblend(ctx_k, ctx_v, ctx_ids, query_ids,
                                          check_layer=args.check_layer, recomp_ratio=args.p)
                else:
                    r = engine.prophetkv(ctx_k, ctx_v, ctx_ids, query_ids, p=args.p)
                modes_out[m] = probe_logits(r["logits"], gold_ids, k=args.topk)
                del r
        rec = {"index": args.start + i, "C": int(ctx_ids.numel()), "Q": int(query_ids.numel()),
               "gold_ids": gold_ids, "modes": modes_out}
        records.append(rec)
        print(f"[{rec['index']}] C={rec['C']} Q={rec['Q']} top1 full={modes_out['full']['top1']} "
              f"prophetkv={modes_out['prophetkv']['top1']} "
              f"gold_prob full={modes_out['full']['gold_prob']} pkv={modes_out['prophetkv']['gold_prob']}",
              flush=True)
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    summary = summarize(records)
    return {
        "model": args.model,
        "dataset": str(args.dataset),
        "n": len(records),
        "start": args.start,
        "p": args.p,
        "check_layer": args.check_layer,
        "layout": args.layout,
        "stage1_attention": args.stage1_attention,
        "topk": args.topk,
        "summary": summary,
        "examples": records,
    }


def main(argv=None) -> int:
    args = parse_args(argv)
    result = run(args)
    if args.out:
        outp = pathlib.Path(args.out)
        outp.parent.mkdir(parents=True, exist_ok=True)
        outp.write_text(json.dumps(result, indent=1) + "\n")
        print("wrote", outp)
    print("summary:", json.dumps(result["summary"]))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
