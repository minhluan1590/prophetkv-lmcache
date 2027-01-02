#!/usr/bin/env python3
"""Run the KV-reuse procedures on a CacheBlend dataset with a HuggingFace model.

Usage (from the repo root):

    python bench/run_eval.py --dataset /path/to/musique_s.json --n 20 \
        --p 0.2 --out bench/results/musique_n20_p02.json

Modes: ``full`` (ordinary prefill), ``naive`` (cached KV, no recompute),
``cacheblend`` (HKVD selection at the check layer), ``prophetkv`` (Stage I
query pass -> alpha -> fuse -> top-p -> Stage II).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import pathlib
import subprocess
import sys
import time
import warnings

import torch
import transformers
from transformers import AutoModelForCausalLM, AutoTokenizer

ROOT = pathlib.Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from prophetkv.hf_engine import BlendEngine  # noqa: E402
from bench.common import (  # noqa: E402
    best_f1, build_chat_example_tokens, build_example_tokens, exact_match, first_line,
    parse_modes, select_examples,
)

MODES = ("full", "naive", "cacheblend", "prophetkv")


def first_token_id(ids) -> int | None:
    """First token id of a greedy decode (greedy_generate returns list[int])."""
    return int(ids[0]) if len(ids) else None


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model", default="Qwen/Qwen2.5-0.5B-Instruct")
    ap.add_argument("--dataset", required=True, help="musique_s.json / wikimqa_s.json")
    ap.add_argument("--n", type=int, default=20)
    ap.add_argument("--start", type=int, default=0)
    ap.add_argument("--p", type=float, default=0.2, help="recompute ratio for both methods")
    ap.add_argument("--check-layer", type=int, default=1, help="CacheBlend check layer (0-based)")
    ap.add_argument("--max-new-tokens", type=int, default=16)
    ap.add_argument("--modes", default=",".join(MODES))
    ap.add_argument("--out", default="")
    ap.add_argument("--dtype", default="bfloat16", choices=["bfloat16", "float32"])
    ap.add_argument(
        "--softmax-domain", default="context", choices=["context", "full"],
        help="ProphetKV alpha softmax domain (Algorithm 1: context keys only)",
    )
    ap.add_argument(
        "--store-indices", action="store_true",
        help="also store the selected token indices for cacheblend/prophetkv",
    )
    ap.add_argument(
        "--layout", default="raw", choices=["raw", "chat"],
        help="prompt layout: CacheBlend raw completion prompt, or the model's chat template",
    )
    ap.add_argument(
        "--require-cuda", action="store_true",
        help="refuse to run unless CUDA is available (instead of silently using the CPU)",
    )
    ap.add_argument(
        "--stage1-attention", default="dense", choices=["dense", "bf16"],
        help="Stage I attention path of BlendEngine.query_pass: dense float32 "
             "probabilities (default) or bf16 (opt-in probe path)",
    )
    args = ap.parse_args()
    if args.n < 1:
        ap.error("--n must be >= 1")
    if args.start < 0:
        ap.error("--start must be >= 0")
    try:
        parse_modes(args.modes, MODES)
    except ValueError as e:
        ap.error(str(e))
    # Refuse out-of-range values up front, whatever subset of modes is chosen
    # (the engine raises only when the mode that uses the value runs).
    if not (0.0 <= args.p <= 1.0):
        ap.error("--p must be in [0, 1]")
    if args.check_layer < 0:
        ap.error("--check-layer must be >= 0")
    if args.max_new_tokens < 1:
        ap.error("--max-new-tokens must be >= 1")
    return args


def run_example(engine, tok, ex, modes, p, check_layer, max_new_tokens, eos_ids, device,
                store_indices=False, layout="raw"):
    if layout == "chat":
        prefix_ids, chunk_ids, query_ids = build_chat_example_tokens(ex, tok)
    else:
        prefix_ids, chunk_ids, query_ids = build_example_tokens(ex, tok)
    prefix_ids = prefix_ids.to(device)
    chunk_ids = [c.to(device) for c in chunk_ids]
    query_ids = query_ids.to(device)
    ctx_ids = torch.cat([prefix_ids] + chunk_ids)
    c = ctx_ids.numel()
    q = query_ids.numel()

    t0 = time.perf_counter()
    states = [engine.chunk_kv(prefix_ids)] + [engine.chunk_kv(c) for c in chunk_ids]
    ctx_k, ctx_v = engine.assemble_context(states)
    del states
    t_chunks = time.perf_counter() - t0

    out = {}
    for mode in modes:
        t0 = time.perf_counter()
        if mode == "full":
            r = engine.full(ctx_ids, query_ids)
        elif mode == "naive":
            r = engine.naive(ctx_k, ctx_v, query_ids)
        elif mode == "cacheblend":
            r = engine.cacheblend(
                ctx_k, ctx_v, ctx_ids, query_ids,
                check_layer=check_layer, recomp_ratio=p,
            )
        elif mode == "prophetkv":
            r = engine.prophetkv(ctx_k, ctx_v, ctx_ids, query_ids, p=p)
        else:
            raise ValueError(mode)
        t_mode = time.perf_counter() - t0

        t0 = time.perf_counter()
        ids = engine.greedy_generate(
            r["logits"], r["k"], r["v"], max_new_tokens=max_new_tokens, eos_token_ids=eos_ids
        )
        t_gen = time.perf_counter() - t0
        text = tok.decode(ids, skip_special_tokens=True)
        pred = first_line(text)
        rec = {
            "text": text,
            "first_token_id": first_token_id(ids),
            "f1": best_f1(pred, ex["answers"]),
            "em": exact_match(pred, ex["answers"]),
            "sec_mode": round(t_mode, 4),
            "sec_gen": round(t_gen, 4),
        }
        sel = r.get("selected")
        if sel is not None:
            rec["selected"] = int(sel.numel())
            if store_indices:
                rec["selected_indices"] = [int(i) for i in sel.tolist()]
        out[mode] = rec
        del r
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    return {"C": int(c), "Q": int(q), "chunks_sec": round(t_chunks, 4), "modes": out}


def _git_state() -> tuple[str | None, bool | None]:
    """(HEAD commit, whether tracked files differ from HEAD), asked when called.

    Read once at the start of a run so the result says which code ran, not
    which code happened to be checked out when the JSON was written.  None when
    git cannot be asked (no repository, no git binary); the dirty flag is also
    None if only the status call fails.
    """
    def git(*args: str):
        return subprocess.run(["git", *args], cwd=ROOT, capture_output=True, text=True, timeout=5)
    try:
        head = git("rev-parse", "HEAD")
        if head.returncode != 0 or not head.stdout.strip():
            return None, None
        status = git("status", "--porcelain", "--untracked-files=no")
    except (OSError, subprocess.SubprocessError):
        return None, None
    dirty = bool(status.stdout.strip()) if status.returncode == 0 else None
    return head.stdout.strip(), dirty


def _run_fields(engine, dtype) -> dict:
    """Run-level fields recorded with the result: the dtype the model was loaded
    in, the engine's masked-attention option, and whether the cuDNN masked kernel
    was actually used (``engine._cudnn_masked``: None = not tried, True = in use,
    False = rejected and the default kernel used)."""
    return {
        "dtype": str(dtype).replace("torch.", ""),
        "masked_attention": engine.masked_attention,
        "cudnn_masked": engine._cudnn_masked,
    }


def main() -> None:
    args = parse_args()
    modes = parse_modes(args.modes, MODES)
    git_commit, git_dirty = _git_state()  # at the start, before the model is loaded
    if args.require_cuda and not torch.cuda.is_available():
        raise SystemExit("--require-cuda: CUDA is not available; refusing to run on the CPU")
    # Read and slice the dataset before loading the model, so a bad window
    # (--start past the end) fails fast instead of running an empty eval.
    raw = pathlib.Path(args.dataset).read_bytes()
    dataset_sha256 = hashlib.sha256(raw).hexdigest()
    data = json.loads(raw)
    try:
        data = select_examples(data, args.start, args.n)
    except ValueError as e:
        raise SystemExit(str(e))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dtype = torch.bfloat16 if args.dtype == "bfloat16" else torch.float32

    tok = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForCausalLM.from_pretrained(args.model, dtype=dtype).to(device)
    model.eval()
    engine = BlendEngine(model, softmax_domain=args.softmax_domain,
                         stage1_attention=args.stage1_attention)

    eos_ids = set()
    for src in (tok.eos_token_id, getattr(model.generation_config, "eos_token_id", None)):
        if isinstance(src, (list, tuple)):
            eos_ids.update(int(x) for x in src if x is not None)
        elif src is not None:
            eos_ids.add(int(src))

    records = []
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        for i, ex in enumerate(data):
            rec = run_example(
                engine, tok, ex, modes, args.p, args.check_layer,
                args.max_new_tokens, eos_ids, device, store_indices=args.store_indices,
                layout=args.layout,
            )
            rec["index"] = args.start + i
            records.append(rec)
            f1s = " ".join(f"{m}={rec['modes'][m]['f1']:.2f}" for m in modes)
            print(f"[{args.start + i}] C={rec['C']} Q={rec['Q']} {f1s} | q={ex['question'][:70]!r}", flush=True)
    # A cuDNN error (including out-of-memory) makes PyTorch disable cuDNN for the
    # rest of the process, so later examples would run a different kernel silently.
    cudnn_warnings = sorted({str(w.message)[:300] for w in caught if "cudnn" in str(w.message).lower()})
    if cudnn_warnings:
        print("cuDNN warnings:", cudnn_warnings)

    summary = {}
    for m in modes:
        f1 = sum(r["modes"][m]["f1"] for r in records) / max(1, len(records))
        em = sum(1 for r in records if r["modes"][m]["em"]) / max(1, len(records))
        sec = sum(r["modes"][m]["sec_mode"] for r in records) / max(1, len(records))
        sel = [r["modes"][m].get("selected") for r in records if "selected" in r["modes"][m]]
        summary[m] = {
            "f1": round(f1, 4),
            "em": round(em, 4),
            "mean_mode_sec": round(sec, 4),
            "mean_selected": (round(sum(sel) / len(sel)) if sel else None),
        }
    print("\nsummary:", json.dumps(summary))

    result = {
        "model": args.model,
        "dataset": str(args.dataset),
        "dataset_sha256": dataset_sha256,
        "device": str(device),
        "cuda_device_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
        "torch": torch.__version__,
        "transformers": transformers.__version__,
        "git_commit": git_commit,
        "git_dirty": git_dirty,
        "cudnn_warnings": cudnn_warnings,
        **_run_fields(engine, model.dtype),
        "n": len(records),
        "start": args.start,
        "p": args.p,
        "check_layer": args.check_layer,
        "max_new_tokens": args.max_new_tokens,
        "softmax_domain": args.softmax_domain,
        "stage1_attention": args.stage1_attention,
        "layout": args.layout,
        "store_indices": bool(args.store_indices),
        "modes": modes,
        "summary": summary,
        "examples": records,
    }
    if args.out:
        outp = pathlib.Path(args.out)
        outp.parent.mkdir(parents=True, exist_ok=True)
        outp.write_text(json.dumps(result, indent=1))
        print("wrote", outp)


if __name__ == "__main__":
    main()
