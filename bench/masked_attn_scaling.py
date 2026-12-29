#!/usr/bin/env python3
"""How the Stage II masked attention scales with row count and context width.

Usage (from the repo root, GPU):

    python bench/masked_attn_scaling.py --out bench/results/masked_attn_scaling.json

Stage II's attention is one ``scaled_dot_product_attention`` call per layer
with a ``[R, C + Q]`` boolean mask over the cached context (C keys) plus the
query rows (Q = 45): the R rows are the selected context tokens plus every
query token, so the engine's shapes at p = 0.02 / 0.2 / 0.5 are R = 165 /
1,246 / 3,047 rows (120 / 1,201 / 3,002 selected + 45) at C = 6,005.  This
probe times that single op on synthetic q/k/v of each model's real head
shapes over a small grid of (context width C, row count R), on the engine's
default cuDNN kernel and on the default SDPA kernel, and records the mask
density (fraction of allowed (row, key) pairs) of every shape.

The mask copies ``_partial_forward``: context columns 0..C-1, query columns
at C..C+Q-1, row positions = the n_selected = R - Q selected context
positions (a sorted random sample of 0..C-1 with the fixed seed) followed by
the query positions, and ``allow[i, j] = col_pos[j] <= row_pos[i]``.  K/V are
repeated to the full head count first, as the engine's ``_attend`` does, so
the probe times only the attention op (not the repeat, the projections or
o_proj).  A pair (C, R) with n_selected > C is skipped.

With ``--dataset`` the script also runs example ``--index`` through the
real engine (``query_pass`` + ``select_top_p``) and times the same op with
the engine's real selection mask at each ``--real-p``, recording the mask
density (``allow_frac``) and the mean selected position; the grid's random
selection is a uniform sample of the context, the real top-p selection is
not.

It is a kernel-level probe, not an end-to-end timing; compare its numbers
with the attention segment of ``bench/stage2_breakdown.py``.
"""

from __future__ import annotations

import argparse
import json
import pathlib
import statistics
import sys

import torch
import torch.nn.functional as F
from transformers import AutoConfig

try:
    from torch.nn.attention import SDPBackend, sdpa_kernel
except Exception:  # pragma: no cover - very old torch
    SDPBackend = None
    sdpa_kernel = None

ROOT = pathlib.Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from bench.latency import percentile  # noqa: E402

KERNELS = ("cudnn", "default")


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--models",
                    default="Qwen/Qwen2.5-0.5B-Instruct,"
                            "Qwen/Qwen2.5-1.5B-Instruct,"
                            "Qwen/Qwen2.5-3B-Instruct")
    ap.add_argument("--contexts", default="1500,3000,6005",
                    help="context widths C (keys without the query rows)")
    ap.add_argument("--rows", default="45,165,600,1246,3047",
                    help="row counts R = selected tokens + query tokens")
    ap.add_argument("--query", type=int, default=45)
    ap.add_argument("--warmups", type=int, default=3)
    ap.add_argument("--repeats", type=int, default=10)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--dataset", default="",
                    help="if set, also measure the real selection masks of this dataset "
                         "(example --index) at each --real-p, for comparison with the grid")
    ap.add_argument("--index", type=int, default=0)
    ap.add_argument("--real-p", default="0.02,0.2")
    ap.add_argument("--out", default="")
    args = ap.parse_args(argv)
    if args.repeats < 1:
        ap.error("--repeats must be >= 1")
    if args.warmups < 0:
        ap.error("--warmups must be >= 0")
    if args.query < 1:
        ap.error("--query must be >= 1")
    try:
        contexts = _int_list(args.contexts, "--contexts")
        rows = _int_list(args.rows, "--rows")
        [float(x) for x in args.real_p.split(",") if x.strip()]
    except ValueError as e:
        ap.error(str(e))
    if any(c < 1 for c in contexts):
        ap.error("--contexts must be positive")
    if any(r < args.query for r in rows):
        ap.error("every row count must be >= --query")
    return args


def _int_list(text: str, name: str) -> list[int]:
    try:
        return [int(x) for x in text.split(",") if x.strip()]
    except ValueError:
        raise ValueError(f"{name} must be a comma-separated list of integers: {text!r}")


def model_tag(model: str) -> str:
    """``Qwen/Qwen2.5-3B-Instruct`` -> ``3B`` (the table label)."""
    part = model.rstrip("/").split("/")[-1]
    return part.split("-")[1] if part.startswith("Qwen") and "-" in part else part


def head_config(config) -> tuple[int, int, int]:
    """(num_heads, num_kv_heads, head_dim) from a HF model config."""
    h = int(config.num_attention_heads)
    hkv = int(getattr(config, "num_key_value_heads", h) or h)
    d = getattr(config, "head_dim", None)
    d = int(d) if d else int(config.hidden_size) // h
    return h, hkv, d


def make_qkv(H, Hkv, R, S, D, seed=0, device="cuda", dtype=torch.bfloat16):
    """Random q [H, R, D] and k/v [H, S, D] (KV repeated to the full H heads)."""
    gd = torch.Generator(device=device).manual_seed(seed)
    q = torch.randn(H, R, D, device=device, dtype=dtype, generator=gd)
    k = torch.randn(Hkv, S, D, device=device, dtype=dtype, generator=gd)
    v = torch.randn(Hkv, S, D, device=device, dtype=dtype, generator=gd)
    n_rep = H // Hkv
    if n_rep > 1:
        k = k.repeat_interleave(n_rep, dim=0)
        v = v.repeat_interleave(n_rep, dim=0)
    return q, k, v


def make_inputs(H, Hkv, R, C, Q, D, seed=0, device="cuda", dtype=torch.bfloat16):
    """q [H, R, D], k/v [H, C + Q, D] (KV repeated to H heads), allow [R, S]."""
    S = C + Q
    n_t = R - Q
    g = torch.Generator(device="cpu").manual_seed(seed)
    T = torch.sort(torch.randperm(C, generator=g)[:n_t])[0].to(device)
    query_positions = torch.arange(C, C + Q, device=device)
    row_pos = torch.cat([T, query_positions]) if n_t else query_positions
    col_pos = torch.cat([torch.arange(C, device=device), query_positions])
    allow = col_pos.unsqueeze(0) <= row_pos.unsqueeze(1)
    q, k, v = make_qkv(H, Hkv, R, S, D, seed=seed, device=device, dtype=dtype)
    return q, k, v, allow, T


def stage2_mask(C, Q, T, device=None):
    """The Stage II ``allow`` mask for selected context positions ``T``:
    rows = T (sorted) + the query positions C..C+Q-1, columns = context
    0..C-1 + the query positions, ``allow[i, j] = col_pos[j] <= row_pos[i]``."""
    T = T.to(device or T.device)
    query_positions = torch.arange(C, C + Q, device=T.device)
    row_pos = torch.cat([T, query_positions])
    col_pos = torch.cat([torch.arange(C, device=T.device), query_positions])
    return col_pos.unsqueeze(0) <= row_pos.unsqueeze(1)


def masked_attention(q, k, v, allow, scale, kernel):
    """The engine's SDPA call on one kernel: cuDNN forced, or the default."""
    def call():
        return F.scaled_dot_product_attention(
            q.unsqueeze(0), k.unsqueeze(0), v.unsqueeze(0),
            attn_mask=allow, scale=scale)[0]
    if kernel == "cudnn":
        with sdpa_kernel([SDPBackend.CUDNN_ATTENTION]):
            return call()
    return call()


def _event_ms(fn, device) -> float:
    torch.cuda.synchronize(device)
    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    start.record()
    fn()
    end.record()
    torch.cuda.synchronize(device)
    return float(start.elapsed_time(end))


def _stats(xs: list[float]) -> dict:
    return {
        "mean_ms": round(statistics.fmean(xs), 2),
        "median_ms": round(percentile(xs, 0.5), 2),
        "p90_ms": round(percentile(xs, 0.9), 2),
    }


def time_kernel(fn, device, warmups: int, repeats: int) -> dict:
    """First call (cuDNN builds its plan per (R, S) shape there), then
    ``warmups`` untimed calls, then ``repeats`` calls each timed with one
    event pair.  The summary is taken from the stored 2-dp samples."""
    first = _event_ms(fn, device)
    for _ in range(warmups):
        fn()
    torch.cuda.synchronize(device)
    xs = [round(_event_ms(fn, device), 2) for _ in range(repeats)]
    out = {"first_ms": round(first, 2), "samples_ms": xs}
    out.update(_stats(xs))
    return out


def valid_shapes(contexts: list[int], rows: list[int], query: int):
    """The (C, R) grid points with a representable selection: R - Q <= C."""
    for c in contexts:
        for r in rows:
            if r - query <= c:
                yield c, r


def _timed_row(q, k, v, allow, scale, warmups, repeats, device):
    """Time both kernels on one (q, k, v, allow) shape plus agreement."""
    row = {}
    outs = {}
    for kernel in KERNELS:
        fn = lambda kern=kernel: masked_attention(q, k, v, allow, scale, kern)
        try:
            row[kernel] = time_kernel(fn, device, warmups, repeats)
            outs[kernel] = fn()
        except RuntimeError as e:  # cuDNN rejects a shape: record, keep going
            row[kernel] = {"error": str(e).splitlines()[0][:120]}
    if "samples_ms" in row.get("cudnn", {}) and "samples_ms" in row.get("default", {}):
        a = masked_attention(q, k, v, allow, scale, "cudnn")
        b = masked_attention(q, k, v, allow, scale, "cudnn")
        row["cudnn_deterministic"] = bool(torch.equal(a, b))
        row["cudnn_vs_default_max_abs_diff"] = float(
            (outs["cudnn"].float() - outs["default"].float()).abs().max())
    torch.cuda.synchronize(device)
    return row


@torch.no_grad()
def probe_shape(H, Hkv, D, C, R, Q, seed, warmups, repeats, device):
    q, k, v, allow, _ = make_inputs(H, Hkv, R, C, Q, D, seed=seed, device=device)
    row = {"C": C, "rows": R, "n_selected": R - Q, "S": C + Q,
           "allow_frac": round(float(allow.float().mean()), 4)}
    row.update(_timed_row(q, k, v, allow, D ** -0.5, warmups, repeats, device))
    return row


@torch.no_grad()
def probe_real_masks(model_name, H, Hkv, D, ps, dataset, index, seed,
                     warmups, repeats, device):
    """Spot check on the engine's real selection masks: run example ``index``
    through query_pass, take T_p = select_top_p at each p, and time the same
    attention op with that real ``allow`` mask on random q/k/v of the same
    shape (the mask alone decides which (row, key) pairs are allowed)."""
    from transformers import AutoModelForCausalLM, AutoTokenizer

    from bench.common import build_example_tokens
    from prophetkv.hf_engine import BlendEngine
    from prophetkv.scoring import fuse_layer_scores, select_top_p

    tok = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForCausalLM.from_pretrained(model_name, dtype=torch.bfloat16).to(device)
    model.eval()
    engine = BlendEngine(model)
    with open(dataset) as f:
        ex = json.load(f)[index]
    prefix_ids, chunk_ids, query_ids = build_example_tokens(ex, tok)
    prefix_ids = prefix_ids.to(device)
    chunk_ids = [c.to(device) for c in chunk_ids]
    query_ids = query_ids.to(device)
    ctx_ids = torch.cat([prefix_ids] + chunk_ids)
    states = [engine.chunk_kv(prefix_ids)] + [engine.chunk_kv(ch) for ch in chunk_ids]
    ctx_k, ctx_v = engine.assemble_context(states)
    qp = engine.query_pass(ctx_k, ctx_v, query_ids)
    C = int(ctx_ids.numel())
    q_len = int(query_ids.numel())
    fused = fuse_layer_scores(qp["alpha"])
    rows = []
    for p in ps:
        T = select_top_p(fused, p).to(device)
        n_t = int(T.numel())
        R = n_t + q_len
        allow = stage2_mask(C, q_len, T)
        q, k, v = make_qkv(H, Hkv, R, C + q_len, D, seed=seed, device=device)
        row = {"p": p, "C": C, "rows": R, "n_selected": n_t, "S": C + q_len,
               "allow_frac": round(float(allow.float().mean()), 4),
               "mean_selected_pos": round(float(T.float().mean()), 1) if n_t else None,
               "sorted": bool(torch.all(T[1:] > T[:-1])) if n_t > 1 else True}
        row.update(_timed_row(q, k, v, allow, D ** -0.5, warmups, repeats, device))
        rows.append(row)
        print(f"  real mask p={p}: R={R} allow_frac={row['allow_frac']} "
              f"mean_pos={row['mean_selected_pos']} cudnn "
              f"{row.get('cudnn', {}).get('mean_ms')} ms", flush=True)
    del model, engine, ctx_k, ctx_v, states, qp
    torch.cuda.empty_cache()
    return rows


@torch.no_grad()
def run(args) -> dict:
    if not torch.cuda.is_available():
        raise SystemExit("masked_attn_scaling.py needs CUDA")
    if sdpa_kernel is None or SDPBackend is None:
        raise SystemExit("torch without torch.nn.attention.sdpa_kernel")
    device = torch.device("cuda")
    models = [m.strip() for m in args.models.split(",") if m.strip()]
    contexts = _int_list(args.contexts, "--contexts")
    rows = _int_list(args.rows, "--rows")
    ps = [float(x) for x in args.real_p.split(",") if x.strip()]
    result = {
        "tool": "bench/masked_attn_scaling.py",
        "torch": torch.__version__, "gpu": torch.cuda.get_device_name(device),
        "dtype": "bfloat16", "query": args.query, "seed": args.seed,
        "contexts": contexts, "rows": rows,
        "dataset": args.dataset or None, "index": args.index if args.dataset else None,
        "real_p": ps if args.dataset else [],
        "warmups": args.warmups, "repeats": args.repeats, "kernels": list(KERNELS),
        "timing": "one torch.cuda.Event pair per call; first_ms is the first call on a "
                  "new (R, S) shape (includes the cuDNN plan build); summary from the "
                  "stored per-call samples",
        "models": {},
    }
    for model in models:
        cfg = AutoConfig.from_pretrained(model)
        H, Hkv, D = head_config(cfg)
        tag = model_tag(model)
        shapes = []
        for c, r in valid_shapes(contexts, rows, args.query):
            row = probe_shape(H, Hkv, D, c, r, args.query, args.seed,
                              args.warmups, args.repeats, device)
            shapes.append(row)
            cu = row.get("cudnn", {}).get("mean_ms")
            de = row.get("default", {}).get("mean_ms")
            print(f"{tag} C={c} R={r}: cudnn {cu} ms, default {de} ms, "
                  f"allow {row['allow_frac']}", flush=True)
        entry = {
            "model": model, "num_heads": H, "num_kv_heads": Hkv, "head_dim": D,
            "num_layers": int(getattr(cfg, "num_hidden_layers", 0) or 0),
            "shapes": shapes,
        }
        if args.dataset:
            entry["real_masks"] = probe_real_masks(
                model, H, Hkv, D, ps, args.dataset, args.index, args.seed,
                args.warmups, args.repeats, device)
        result["models"][tag] = entry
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
