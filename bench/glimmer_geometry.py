#!/usr/bin/env python3
"""Muse-Glimmer-1.5-30B geometry and cost probe for ProphetKV (CPU only).

Usage (from the repo root, CPU):

    python bench/glimmer_geometry.py --out bench/results/glimmer_geometry.json

Production track P2 (``plan/PRODUCTION.md``).  The target model is
``meta-models/Muse-Glimmer-1.5-30B``; its public ``config.json`` (fetched
1 Jan 2027, 5,179 bytes, sha256
``31b40c168a3f00c9ad4c4c480733b3329a11223fdd50b95d286350b3098cb30e``) is
stored as ``bench/results/glimmer_1_5_config.json`` and is the only input.
The script checks the sha256, then computes with integer counts and rounded
float ratios:

* **KV cache per context length C.**  Per layer per token a KV head holds K
  and V of ``head_dim`` values: ``2 * num_key_value_heads * head_dim`` = 512
  values (1,024 bytes in bfloat16, 512 in fp8).  The 13 global layers keep
  every token (13 * 512 * C values); the 39 sliding-window layers keep at
  most the window: ``39 * 512 * min(C, W)`` with ``W = 2048`` (the engine's
  mask is ``col > row - W``, the row itself plus ``W - 1`` previous
  positions).  The all-full column is the same model with all 52 layers
  full-attention (52 * 512 * C values; 26,624 values = 53,248 bytes per
  token in bfloat16).
* **Stage I attention pairs.**  Stage I is the query-only pass: Q = 45 query
  rows (the real-shape query length of the 1.5B / 3B probes), each a query
  row at absolute position ``C + i``.  A full layer: each row attends all C
  context columns plus the causal query triangle (Q * C + Q(Q+1)/2 pairs).
  A sliding layer: row ``i`` attends the context columns ``c > C + i - W``,
  at most ``W - 1 - i`` of them, plus the query triangle (Q = 45 < W, so the
  query block is fully causal).  The hybrid total is 13 full-layer counts +
  39 sliding-layer counts; the all-full total is 52 full-layer counts.
* **Alpha layer composition** (at C = 6,005, the bench context).  The fused
  score is the uniform mean over the 52 layers (Eq. 7).  A sliding layer's
  ``alpha_l(t)`` is exactly 0 on every column outside the window of every
  query row; the earliest row (i = 0) has the widest window
  (``t >= C - (W - 1)``), so the columns ``t < C - (W - 1)`` -- the *old*
  columns -- receive votes from the 13 global layers only (13 of 52 = 25 %
  of the layer weight), and the in-window columns (``min(C, W - 1)`` of
  them) from up to all 52 layers.  Fused alpha on an old column is
  ``(13/52) * mean_global``; with zeroed sliding layers the fused alpha is
  the same on old columns and smaller on in-window columns.  The top-p set
  has size ``floor(p * C)`` (``prophetkv.scoring.top_p_count``); only
  in-window columns can receive sliding-layer votes, so when that size
  exceeds ``min(C, W - 1)`` the set must contain at least
  ``size - min(C, W - 1)`` old columns whatever the alpha values are.
* **Tiny-replica check.**  On the Muse-Glimmer-style tiny model of
  ``tests/glimmer_tiny.py`` ([S, S, S, F], window 4, C = 16, Q = 5,
  seed 0) the identities above are checked on the engine's own numbers:
  sliding-layer alpha on the 13 old columns is exactly 0; the fused alpha
  there equals ``alpha_full / 4`` bit for bit (1 full layer of 4); the
  sliding layers' contribution on the 3 in-window columns is positive.

``--out`` writes the JSON (config facts, the three tables and the tiny
check).  No pretrained weights, no GPU: the numbers are properties of the
stored config and of the engine's masks (``tiny_check`` builds a small
random-weight replica).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from prophetkv.scoring import fuse_layer_scores, top_p_count  # noqa: E402

CONFIG_PATH = ROOT / "bench" / "results" / "glimmer_1_5_config.json"
CONFIG_SHA256 = "31b40c168a3f00c9ad4c4c480733b3329a11223fdd50b95d286350b3098cb30e"
SOURCE_URL = "https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B/raw/main/config.json"
FETCHED = "1 Jan 2027"

# Context lengths of the tables.  6005 is the bench context of the real-shape
# probes (C = 6,005, Q = 45); 2048 is the window; 1048576 is the config's
# max_position_embeddings.
CONTEXTS = [512, 2048, 4096, 6005, 8192, 32768, 131072, 1048576]
QUERY_LEN = 45
ALPHA_CONTEXT = 6005
TOP_P = [0.02, 0.05, 0.1, 0.2, 0.5, 1.0]
BYTES_PER_VALUE = {"bf16": 2, "fp8": 1}


def load_config(config_path=CONFIG_PATH):
    """Read the stored config and check its sha256 against the pinned one."""
    raw = pathlib.Path(config_path).read_bytes()
    sha = hashlib.sha256(raw).hexdigest()
    if sha != CONFIG_SHA256:
        raise ValueError(
            f"config sha256 {sha} != pinned {CONFIG_SHA256}"
        )
    return json.loads(raw)


def _pattern(layer_types):
    """Short form of the layer pattern: its smallest repeating cycle, e.g.
    ``S,S,S,F x13`` (S = sliding_attention, F = full_attention).  Any other
    layer type keeps its full name."""
    short = {"sliding_attention": "S", "full_attention": "F"}
    n = len(layer_types)
    for period in range(1, n + 1):
        if n % period == 0 and all(layer_types[i] == layer_types[i % period] for i in range(n)):
            block = ",".join(short.get(t, t) for t in layer_types[:period])
            return block if period == n else f"{block} x{n // period}"
    return ",".join(short.get(t, t) for t in layer_types)


def geometry(cfg):
    """The text-model facts the probe reads, from the stored config."""
    t = cfg["text_config"]
    layer_types = t["layer_types"]
    if (not isinstance(layer_types, list) or not layer_types
            or not all(isinstance(x, str) for x in layer_types)):
        raise ValueError("layer_types must be a non-empty list of strings")
    n_full = sum(1 for x in layer_types if x == "full_attention")
    n_sliding = sum(1 for x in layer_types if x == "sliding_attention")
    if n_full + n_sliding != len(layer_types) or n_full + n_sliding != t["num_hidden_layers"]:
        raise ValueError("layer_types does not match num_hidden_layers")
    kv = 2 * t["num_key_value_heads"] * t["head_dim"]
    thetas = t["layer_rope_theta"]
    if not isinstance(thetas, list) or len(thetas) != t["num_hidden_layers"]:
        raise ValueError("layer_rope_theta does not match num_hidden_layers")
    if not all(not isinstance(x, bool) and isinstance(x, (int, float)) and x >= 0 for x in thetas):
        raise ValueError("layer_rope_theta entries must be non-negative numbers")
    return {
        "dtype": cfg["dtype"],
        "hidden_size": t["hidden_size"],
        "num_attention_heads": t["num_attention_heads"],
        "num_key_value_heads": t["num_key_value_heads"],
        "head_dim": t["head_dim"],
        "num_hidden_layers": t["num_hidden_layers"],
        "sliding_window": t["sliding_window"],
        "max_position_embeddings": t["max_position_embeddings"],
        "vocab_size": t["vocab_size"],
        "intermediate_size": t["intermediate_size"],
        "q_dim": t["num_attention_heads"] * t["head_dim"],
        "heads_per_kv_head": t["num_attention_heads"] // t["num_key_value_heads"],
        "n_full": n_full,
        "n_sliding": n_sliding,
        "pattern": _pattern(layer_types),
        "full_layer_indices": [i for i, x in enumerate(layer_types) if x == "full_attention"],
        "nope_layer_indices": [i for i, x in enumerate(thetas) if x == 0],
        "rope_theta_values": sorted({float(x) for x in thetas if x}),  # the RoPE layers' theta
        "kv_values_per_token_per_layer": kv,
        "kv_bf16_bytes_per_token_per_layer": kv * BYTES_PER_VALUE["bf16"],
        "kv_fp8_bytes_per_token_per_layer": kv * BYTES_PER_VALUE["fp8"],
    }


def kv_cache_row(c_len, geom):
    """KV values held for a C-token context: 13 layers full, 39 capped at W."""
    if c_len <= 0:
        raise ValueError(f"C must be positive, got {c_len}")
    kv = geom["kv_values_per_token_per_layer"]
    w = geom["sliding_window"]
    n_full, n_sliding, n_layers = geom["n_full"], geom["n_sliding"], geom["num_hidden_layers"]
    global_values = n_full * kv * c_len
    sliding_values = n_sliding * kv * min(c_len, w)
    hybrid_values = global_values + sliding_values
    all_full_values = n_layers * kv * c_len
    return {
        "C": c_len,
        "global_values": global_values,
        "sliding_values": sliding_values,
        "hybrid_values": hybrid_values,
        "hybrid_values_per_token": round(hybrid_values / c_len, 2),
        "hybrid_bf16_bytes_per_token": round(BYTES_PER_VALUE["bf16"] * hybrid_values / c_len, 2),
        "hybrid_fp8_bytes_per_token": round(BYTES_PER_VALUE["fp8"] * hybrid_values / c_len, 2),
        "all_full_values": all_full_values,
        "all_full_values_per_token": n_layers * kv,
        "all_full_bf16_bytes_per_token": BYTES_PER_VALUE["bf16"] * n_layers * kv,
        "fraction_of_all_full": round(hybrid_values / all_full_values, 6),
    }


def stage1_pair_counts(c_len, q_len, window):
    """(full layer, sliding layer) allowed query-to-key pairs of one layer.

    Row ``i`` is at absolute position ``c_len + i``.  Full layer: all C
    context columns + the causal query block.  Sliding layer: the context
    columns ``c > c_len + i - window`` (at most ``window - 1 - i``) + the
    query block capped at the window (``min(i + 1, window)`` allowed query
    columns: positions ``c_len + j``, ``j <= i``, with ``i - j < window``).
    """
    if c_len <= 0 or q_len <= 0 or window <= 0:
        raise ValueError(f"C, Q and window must be positive, got {c_len}, {q_len}, {window}")
    full = 0
    sliding = 0
    for i in range(q_len):
        full += c_len + (i + 1)
        sliding += max(0, min(c_len, window - 1 - i)) + min(i + 1, window)
    return full, sliding


def stage1_row(c_len, geom, q_len=QUERY_LEN):
    """The Stage I pair table row at context length C."""
    w = geom["sliding_window"]
    n_full, n_sliding, n_layers = geom["n_full"], geom["n_sliding"], geom["num_hidden_layers"]
    full_layer, sliding_layer = stage1_pair_counts(c_len, q_len, w)
    hybrid_total = n_full * full_layer + n_sliding * sliding_layer
    all_full_total = n_layers * full_layer
    return {
        "C": c_len,
        "full_layer_pairs": full_layer,
        "sliding_layer_pairs": sliding_layer,
        "sliding_layer_fraction_of_full_layer": round(sliding_layer / full_layer, 6),
        "hybrid_total_pairs": hybrid_total,
        "hybrid_mean_per_layer": round(hybrid_total / n_layers, 2),
        "all_full_total_pairs": all_full_total,
        "fraction_of_all_full": round(hybrid_total / all_full_total, 6),
    }


def alpha_composition(c_len, geom, q_len=QUERY_LEN, top_ps=TOP_P):
    """Which layers can vote on which columns, and the top-p size bounds."""
    if c_len <= 0 or q_len <= 0:
        raise ValueError(f"C and Q must be positive, got C={c_len}, Q={q_len}")
    w = geom["sliding_window"]
    n_full, n_layers = geom["n_full"], geom["num_hidden_layers"]
    in_window = min(c_len, w - 1)  # columns inside the earliest row's window
    old = c_len - in_window
    top_p = []
    for p in top_ps:
        size = top_p_count(c_len, p)
        min_old = max(0, size - in_window)
        top_p.append({
            "p": p,
            "size": size,
            "min_old_columns": min_old,
            "fits_in_window": min_old == 0,
        })
    return {
        "C": c_len,
        "query_len": q_len,
        "window": w,
        "old_columns": old,
        "in_window_columns": in_window,
        "in_window_fraction_of_context": round(in_window / c_len, 6),
        "per_row_old_columns": {
            "row0": min(c_len, max(0, c_len + 0 - w + 1)),
            f"row{q_len - 1}": min(c_len, max(0, c_len + (q_len - 1) - w + 1)),
        },
        "layer_votes": {"old_columns": n_full, "in_window_columns": n_layers},
        "weight_fraction_on_old_columns": round(n_full / n_layers, 6),
        "layer_weight_fraction": {
            "old_columns": {"global": round(n_full / n_layers, 6), "sliding": 0.0},
            "in_window_columns": {"global": round(n_full / n_layers, 6),
                                  "sliding": round(geom["n_sliding"] / n_layers, 6)},
        },
        "fused_formula": (
            "fused(t) = (n_full/L) * mean_global(t) + (n_sliding/L) * mean_sliding(t); "
            "mean_sliding(t) = 0 on old columns (t < C - (W - 1)); with the 39 sliding "
            "layers zeroed the fused alpha equals the hybrid one on old columns and is "
            "smaller on in-window columns"
        ),
        "top_p": top_p,
        "by_context": [
            {
                "C": c,
                "old_columns": c - min(c, w - 1),
                "in_window_columns": min(c, w - 1),
                "in_window_fraction_of_context": round(min(c, w - 1) / c, 6),
            }
            for c in (2048, 6005, 8192, 32768, 131072, 1048576)
        ],
    }


def tiny_check(seed=0):
    """The alpha-composition identities on the tiny Glimmer replica."""
    import torch
    from prophetkv.hf_engine import BlendEngine
    from tests.glimmer_tiny import GlimmerTinyConfig, TinyGlimmerForCausalLM

    w, c_len, q_len = 4, 16, 5
    n_layers = 4
    torch.manual_seed(seed)
    cfg = GlimmerTinyConfig(
        vocab_size=256, hidden_size=64, intermediate_size=128,
        num_hidden_layers=n_layers, num_attention_heads=4, num_key_value_heads=2,
        head_dim=16, max_position_embeddings=512,
        layer_types=["sliding_attention"] * 3 + ["full_attention"],
        sliding_window=w, qk_scale_factor=2.0,
    )
    model = TinyGlimmerForCausalLM(cfg)
    model.eval()
    engine = BlendEngine(model)
    states = [engine.chunk_kv(torch.arange(1, 9)), engine.chunk_kv(torch.arange(9, 17))]
    ctx_k, ctx_v = engine.assemble_context(states)
    query_ids = torch.arange(20, 20 + q_len)
    with torch.no_grad():
        qp = engine.query_pass(ctx_k, ctx_v, query_ids)
    alpha = qp["alpha"]  # [4, 16]: rows 0-2 sliding, row 3 full
    fused = fuse_layer_scores(alpha)
    old = c_len - (w - 1)  # 13
    zeroed = alpha[3] * (1 / n_layers)  # 1 full layer of 4
    return {
        "seed": seed,
        "layer_types": ["sliding_attention"] * 3 + ["full_attention"],
        "window": w,
        "C": c_len,
        "Q": q_len,
        "old_columns": old,
        "in_window_columns": c_len - old,
        # the float statistics are rounded (6 decimals): they come from a
        # random-weight CPU forward and may differ in the last bits across
        # torch builds; the torch.equal booleans below are exact
        "sliding_alpha_old_abs_max": round(float(alpha[:3, :old].abs().max()), 6),
        "full_alpha_old_min": round(float(alpha[3, :old].min()), 6),
        "sliding_alpha_in_window_min": round(float(alpha[:3, old:].min()), 6),
        "fused_old_equals_full_over_4": bool(torch.equal(fused[:old], alpha[3, :old] / n_layers)),
        "fused_old_equals_zeroed_sliding": bool(torch.equal(fused[:old], zeroed[:old])),
        "in_window_hybrid_excess_min": round(float((fused[old:] - zeroed[old:]).min()), 6),
    }


def build(config_path=CONFIG_PATH):
    """The whole probe result as a JSON-ready dict."""
    cfg = load_config(config_path)
    geom = geometry(cfg)
    return {
        "tool": "glimmer_geometry",
        "model": "meta-models/Muse-Glimmer-1.5-30B",
        "source_url": SOURCE_URL,
        "fetched": FETCHED,
        "config_file": "bench/results/glimmer_1_5_config.json",
        "config_sha256": CONFIG_SHA256,
        "config_bytes": len(pathlib.Path(config_path).read_bytes()),
        "config": geom,
        "kv_cache": {
            "sliding_cache_tokens": "min(C, W)",
            "bytes_per_value": dict(BYTES_PER_VALUE),
            "rows": [kv_cache_row(c, geom) for c in CONTEXTS],
        },
        "stage1_pairs": {
            "query_len": QUERY_LEN,
            "window": geom["sliding_window"],
            "rows": [stage1_row(c, geom) for c in CONTEXTS],
            # C where the last query row (position C + Q - 1) is past the
            # config's max_position_embeddings
            "query_end_beyond_max_pos": [
                c for c in CONTEXTS
                if c + QUERY_LEN - 1 >= geom["max_position_embeddings"]
            ],
        },
        "alpha_composition": alpha_composition(ALPHA_CONTEXT, geom),
        "tiny_check": tiny_check(),
    }


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--config", default=str(CONFIG_PATH),
                    help="stored config.json of the target model")
    ap.add_argument("--out", default=None, help="write the result JSON here")
    return ap.parse_args(argv)


def main(args):
    result = build(args.config)
    print(f"{result['model']}: {result['config']['n_full']} global + "
          f"{result['config']['n_sliding']} sliding layers, window "
          f"{result['config']['sliding_window']}")
    for r, s in zip(result["kv_cache"]["rows"], result["stage1_pairs"]["rows"]):
        print(f"C={r['C']:>7}: kv/token {r['hybrid_values_per_token']:>9} values "
              f"({100 * r['fraction_of_all_full']:5.1f}% of all-full), "
              f"stage1 pairs {100 * s['fraction_of_all_full']:5.1f}% of all-full")
    a = result["alpha_composition"]
    print(f"alpha at C={a['C']}: {a['old_columns']} old columns "
          f"({a['layer_votes']['old_columns']}/{result['config']['num_hidden_layers']} = "
          f"{a['weight_fraction_on_old_columns']} weight), "
          f"{a['in_window_columns']} in-window columns")
    t = result["tiny_check"]
    print(f"tiny check: sliding alpha on old columns max "
          f"{t['sliding_alpha_old_abs_max']}, fused old == full/4: "
          f"{t['fused_old_equals_full_over_4']}")
    if args.out:
        outp = pathlib.Path(args.out)
        outp.parent.mkdir(parents=True, exist_ok=True)
        outp.write_text(json.dumps(result, indent=1))
        print("wrote", outp)
    return result


if __name__ == "__main__":
    main(parse_args())
