#!/usr/bin/env python3
"""Does the selection rule favour later context positions, across settings?

Usage (from the repo root, GPU):

    python bench/mask_position.py --dataset ../ref/cacheblend-ref/inputs/musique_s.json \
        --out bench/results/mask_position_musique.json
    python bench/mask_position.py --dataset ../ref/cacheblend-ref/inputs/wikimqa_s.json \
        --out bench/results/mask_position_wikimqa.json

Stage II recomputes only a subset T of the context: the top ``p`` share of
the context tokens by fused alpha (ProphetKV) or by HKVD (CacheBlend).  On
Musique example 0 (C = 6,005) the fused-alpha top-p set sits late in the
context: mean selected position 4,477.6 / 3,617.2 / 3,339.4 at p = 0.02 and
4,189.7 / 4,075.1 / 3,928.3 at p = 0.2 for 0.5B / 1.5B / 3B
(``masked_attn_scaling.json`` real masks; a mean relative position of
0.682 for ProphetKV against 0.555 for CacheBlend on the 30 stored 0.5B
Musique p = 0.2 sets, ``bench/overlap.py``).  This probe asks whether that
lean is general: for each model, dataset, prompt layout (raw, chat) and p it
runs the first ``--n`` examples from ``--start`` through the engine's own
selection paths — ``prophetkv`` (``query_pass`` -> fused alpha ->
``select_top_p``) and ``cacheblend`` (HKVD at the check layer) — and records
per selection:

* ``rel_pos`` = mean selected index / C (the metric of ``bench/overlap.py``),
  against the uniform expectation ``(C - 1) / (2 C)`` (``uniform_rel_pos``);
* ``upper_half`` = share of selected tokens with index >= C / 2; for a
  uniformly random subset of the same size its expectation is
  ``floor(C / 2) / C`` (0.5 for even C), stored as ``uniform_upper_half``;
* ``allow_frac`` = the Stage II mask density of ``stage2_mask(C, Q, T)``:
  the mean fraction of the ``R x (C + Q)`` mask that is allowed,
  ``(sum(T) + |T| + query columns) / (R * (C + Q))`` with ``R = |T| + Q``,
  against the expectation for a uniformly random subset of the same size
  (``uniform_allow_frac``).

The probe is about which tokens are selected, not about latency: only the
``selected`` output of each engine call is used and the per-call times are
not recorded.  Means over examples are taken over the stored per-example
values.
"""

from __future__ import annotations

import argparse
import json
import pathlib
import sys

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

ROOT = pathlib.Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from bench.common import build_chat_example_tokens, build_example_tokens  # noqa: E402
from bench.masked_attn_scaling import model_tag  # noqa: E402
from bench.stats import bootstrap_ci, sign_test  # noqa: E402
from prophetkv.hf_engine import BlendEngine  # noqa: E402

RULES = ("prophetkv", "cacheblend")
LAYOUTS = ("raw", "chat")


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--models",
                    default="Qwen/Qwen2.5-0.5B-Instruct,"
                            "Qwen/Qwen2.5-1.5B-Instruct,"
                            "Qwen/Qwen2.5-3B-Instruct")
    ap.add_argument("--dataset", default="",
                    help="dataset JSON (list of examples), e.g. "
                         "../ref/cacheblend-ref/inputs/musique_s.json")
    ap.add_argument("--n", type=int, default=10, help="number of examples from --start")
    ap.add_argument("--start", type=int, default=0)
    ap.add_argument("--p", default="0.02,0.2",
                    help="recompute ratios p (comma list, 0 < p <= 1)")
    ap.add_argument("--layouts", default="raw,chat")
    ap.add_argument("--check-layer", type=int, default=1)
    ap.add_argument("--out", default="")
    args = ap.parse_args(argv)
    if args.n < 1:
        ap.error("--n must be >= 1")
    if args.start < 0:
        ap.error("--start must be >= 0")
    if args.check_layer < 0:
        ap.error("--check-layer must be >= 0")
    try:
        ps = [float(x) for x in args.p.split(",") if x.strip()]
    except ValueError:
        ap.error("--p must be a comma-separated list of numbers")
    if not ps or any(not (0.0 < p <= 1.0) for p in ps):
        ap.error("every p must be in (0, 1]")
    layouts = [x.strip() for x in args.layouts.split(",") if x.strip()]
    if not layouts or any(l not in LAYOUTS for l in layouts):
        ap.error("--layouts must be a comma-separated list of raw / chat")
    if len(set(layouts)) != len(layouts):
        ap.error("--layouts has duplicate entries")
    if len(set(ps)) != len(ps):
        ap.error("--p has duplicate values")
    keys = [f"{p:g}" for p in ps]
    if len(set(keys)) != len(keys):
        ap.error("two --p values format to the same key; use fewer significant digits")
    models = [m.strip() for m in args.models.split(",") if m.strip()]
    if not models:
        ap.error("--models must name at least one model")
    tags = [model_tag(m) for m in models]
    if len(set(tags)) != len(tags):
        # result["models"] is keyed by the tag, so a repeat would silently
        # overwrite the first run
        ap.error("--models entries must have distinct model tags (e.g. no duplicate size)")
    return args


def query_rows_allowed(C: int, Q: int) -> int:
    """Allowed (row, column) pairs summed over the Q query rows: query row j
    sits at position C + j and sees C + j + 1 columns."""
    return Q * (C + 1) + Q * (Q - 1) // 2


def selection_stats(C: int, Q: int, T) -> dict:
    """Position stats of one selected set T (context indices 0..C-1).

    ``allow_frac`` is the density of the Stage II mask (``stage2_mask``:
    rows = T + the query positions, columns = 0..C+Q-1, allowed iff
    col_pos <= row_pos).  The uniform-* fields are the expectations for a
    uniformly random subset of the same size."""
    T = [int(t) for t in T]
    n = len(T)
    s = sum(T)
    R = n + Q
    S = C + Q
    qpairs = query_rows_allowed(C, Q)
    allow = (s + n + qpairs) / (R * S) if R else 0.0
    uallow = (n * (C + 1) / 2.0 + qpairs) / (R * S) if R else 0.0
    upper = sum(1 for t in T if 2 * t >= C)
    return {
        "selected": n,
        "mean_pos": round(s / n, 1) if n else None,
        "rel_pos": round(s / (n * C), 6) if n else None,
        "uniform_rel_pos": round((C - 1) / (2.0 * C), 6),
        "upper_half": round(upper / n, 6) if n else None,
        "uniform_upper_half": round((C // 2) / C, 6),
        "allow_frac": round(allow, 6),
        "uniform_allow_frac": round(uallow, 6),
    }


def summarize(per: list, layouts, ps) -> dict:
    """Mean over examples of each stored per-example statistic, per
    (layout, rule, p)."""
    out = {}
    for layout in layouts:
        rows = [r for r in per if r["layout"] == layout]
        out[layout] = {}
        for rule in RULES:
            out[layout][rule] = {}
            for p in ps:
                pk = f"{p:g}"
                vals = [r["picks"][rule][pk] for r in rows]
                agg = {"n": len(vals),
                       "mean_C": round(sum(r["C"] for r in rows) / len(rows), 1),
                       "mean_selected": round(sum(v["selected"] for v in vals) / len(vals), 1)}
                for k in ("rel_pos", "uniform_rel_pos", "upper_half", "uniform_upper_half",
                          "allow_frac", "uniform_allow_frac"):
                    agg[k] = round(sum(v[k] for v in vals) / len(vals), 4)
                out[layout][rule][pk] = agg
    return out


def cell_tests(per: list, layouts, ps, rules=RULES, n_boot: int = 2000, seed: int = 0) -> dict:
    """Per (layout, rule, p) cell over examples: sign test and bootstrap CI.

    Each example's ``rel_pos`` (``allow_frac``) is compared with its own
    uniform expectation ``uniform_rel_pos`` (``uniform_allow_frac``): "above"
    counts examples with a larger value, "below" a smaller one (an exact tie
    lands in the returned ``ties`` field and is excluded from the sign test;
    ``above`` + ``below`` + ``ties`` = ``n``).  ``sign_p`` is the exact two-sided sign test of
    ``bench.stats.sign_test`` on above vs below; ``ci_low`` / ``ci_high``
    are the percentile bootstrap interval of the mean over examples
    (``bench.stats.bootstrap_ci``, ``n_boot`` resamples, deterministic for
    ``seed``).  ``rel_pos`` / ``allow_frac`` hold the mean, CI, counts and
    p.  The mean and the interval are plain floats, not rounded, so a
    reader can round once from the value (``summarize`` rounds to 4
    decimals; ``round(mean, 4)`` equals its aggregate).
    """
    out = {}
    for layout in layouts:
        rows = [r for r in per if r["layout"] == layout]
        out[layout] = {}
        for rule in rules:
            out[layout][rule] = {}
            for p in ps:
                pk = f"{p:g}"
                cell = {"n": len(rows)}
                for stat, uni in (("rel_pos", "uniform_rel_pos"),
                                  ("allow_frac", "uniform_allow_frac")):
                    vals = [r["picks"][rule][pk][stat] for r in rows]
                    exp = [r["picks"][rule][pk][uni] for r in rows]
                    above = sum(1 for v, e in zip(vals, exp) if v > e)
                    below = sum(1 for v, e in zip(vals, exp) if v < e)
                    lo, hi = bootstrap_ci(vals, n_boot=n_boot, seed=seed)
                    cell[stat] = {
                        "mean": sum(vals) / len(vals),
                        "ci_low": lo,
                        "ci_high": hi,
                        "above": above,
                        "below": below,
                        "ties": len(vals) - above - below,
                        "sign_p": sign_test(above, below),
                    }
                out[layout][rule][pk] = cell
    return out


@torch.no_grad()
def run(args) -> dict:
    if not torch.cuda.is_available():
        raise SystemExit("mask_position.py needs CUDA")
    if not args.dataset:
        raise SystemExit("mask_position.py needs --dataset")
    ps = [float(x) for x in args.p.split(",") if x.strip()]
    layouts = [x.strip() for x in args.layouts.split(",") if x.strip()]
    models = [m.strip() for m in args.models.split(",") if m.strip()]
    with open(args.dataset) as f:
        data = json.load(f)
    examples = data[args.start:args.start + args.n]
    if len(examples) < args.n:
        raise SystemExit(f"dataset has {len(data)} examples; asked for {args.n} from {args.start}")
    device = torch.device("cuda")
    result = {
        "tool": "bench/mask_position.py",
        "torch": torch.__version__,
        "gpu": torch.cuda.get_device_name(0),
        "dataset": args.dataset,
        "n": args.n,
        "start": args.start,
        "p": ps,
        "layouts": layouts,
        "check_layer": args.check_layer,
        "rules": list(RULES),
        "models": {},
    }
    for model_name in models:
        tag = model_tag(model_name)
        tok = AutoTokenizer.from_pretrained(model_name)
        model = AutoModelForCausalLM.from_pretrained(model_name, dtype=torch.bfloat16).to(device)
        model.eval()
        engine = BlendEngine(model)
        if args.check_layer >= engine.num_layers:
            raise SystemExit(f"--check-layer {args.check_layer} >= {engine.num_layers} layers of {model_name}")
        per = []
        for layout in layouts:
            for offset, ex in enumerate(examples):
                idx = args.start + offset
                if layout == "chat":
                    prefix_ids, chunk_ids, query_ids = build_chat_example_tokens(ex, tok)
                else:
                    prefix_ids, chunk_ids, query_ids = build_example_tokens(ex, tok)
                prefix_ids = prefix_ids.to(device)
                chunk_ids = [c.to(device) for c in chunk_ids]
                query_ids = query_ids.to(device)
                ctx_ids = torch.cat([prefix_ids] + chunk_ids)
                C, Q = int(ctx_ids.numel()), int(query_ids.numel())
                states = [engine.chunk_kv(prefix_ids)] + [engine.chunk_kv(c) for c in chunk_ids]
                ctx_k, ctx_v = engine.assemble_context(states)
                del states
                picks = {rule: {} for rule in RULES}
                for p in ps:
                    pk = f"{p:g}"
                    r = engine.prophetkv(ctx_k, ctx_v, ctx_ids, query_ids, p=p)
                    picks["prophetkv"][pk] = selection_stats(C, Q, r["selected"].detach().cpu().tolist())
                    del r
                    r = engine.cacheblend(ctx_k, ctx_v, ctx_ids, query_ids,
                                          check_layer=args.check_layer, recomp_ratio=p)
                    picks["cacheblend"][pk] = selection_stats(C, Q, r["selected"].detach().cpu().tolist())
                    del r
                per.append({"index": idx, "layout": layout, "C": C, "Q": Q, "picks": picks})
                print(f"  {tag} {layout} ex {idx}: C={C} Q={Q} "
                      + " ".join(f"{rule}/{pk} rel={picks[rule][pk]['rel_pos']:.4f}"
                                 for rule in RULES for pk in picks[rule]), flush=True)
                torch.cuda.empty_cache()
        result["models"][tag] = {
            "model": model_name,
            "num_layers": int(engine.num_layers),
            "examples": per,
            "summary": summarize(per, layouts, ps),
        }
        del engine, model, tok
        torch.cuda.empty_cache()
    return result


def main(argv=None) -> int:
    args = parse_args(argv)
    result = run(args)
    if args.out:
        outp = pathlib.Path(args.out)
        outp.parent.mkdir(parents=True, exist_ok=True)
        outp.write_text(json.dumps(result, indent=1) + "\n")
        print("wrote", outp)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
