#!/usr/bin/env python3
"""Equivalence of a reuse mode to a reference mode on paired F1 (two one-sided tests).

Each ``--setting NAME=FILE[,FILE...]`` is one configuration (a model and a
prompt layout); its files are ``bench/run_eval.py`` results, possibly segments
of one run (``--start 0``, ``500``, ...).  The reference mode is read from the
same files, or from ``--reference-run NAME=FILE[,...]`` when the mode files do
not store it (the stored p sweeps hold no ``full`` rows).  Examples are keyed by
(dataset file name, index).

For every question the difference ``F1(mode) - F1(reference)`` is averaged over
the settings; the primary result is the ``1 - 2*alpha`` confidence interval of
the mean of those differences (t-based, with a percentile bootstrap beside it).
"equivalent" means the t interval lies strictly inside ``(-margin, +margin)``,
which is the two one-sided tests at level ``alpha``.

``h1`` (the registered decision rule of docs/PARITY.md) requires both:
the interval inside ``(-margin, +margin)``, and every setting's own lower
bound above ``per_setting_floor`` (default ``-2 * margin``): a pooled mean
could hide a real loss in one setting.

``primary["demonstrably_worse"]`` is true when the whole interval is below
``-margin``: the test for the positive control (``naive`` must be shown worse
than the reference), and ``--control`` adds the control analysis to the
result with the share of the benefit kept.

``--expect-n``, ``--expect-p`` and ``--expect-dataset-sha256`` pin the
registered study: exactly the question indices ``0 .. N-1`` of one dataset,
that ratio in every setting, distinct ``(model, layout)`` pairs, and the
dataset hash recorded by ``run_eval.py``.

Usage (from the repo root):

    python bench/parity.py --setting 1.5b-raw=RUN_a.json,RUN_b.json ... \\
        --expect-n 1500 --expect-p 0.3 --margin 0.02 --out bench/results/parity.json
"""

from __future__ import annotations

import argparse
import json
import math
import pathlib
import re
import string
import sys
from statistics import NormalDist
from typing import Sequence

ROOT = pathlib.Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from bench.stats import bootstrap_ci  # noqa: E402

MIN_N = 30
RUN_SETTINGS = ("model", "layout", "p", "max_new_tokens", "check_layer", "softmax_domain",
                "stage1_attention", "dataset_sha256")
SHARED_SETTINGS = ("max_new_tokens", "check_layer", "softmax_domain", "stage1_attention")
_PUNCT = str.maketrans("", "", string.punctuation)


def t_quantile(q: float, df: int) -> float:
    """Student t quantile by the Cornish-Fisher expansion (error < 1e-3 for df >= 10)."""
    if df < 1:
        raise ValueError("df must be >= 1")
    z = NormalDist().inv_cdf(q)
    g1 = (z ** 3 + z) / 4
    g2 = (5 * z ** 5 + 16 * z ** 3 + 3 * z) / 96
    g3 = (3 * z ** 7 + 19 * z ** 5 + 17 * z ** 3 - 15 * z) / 384
    return z + g1 / df + g2 / df ** 2 + g3 / df ** 3


def _read(path: str) -> dict:
    with open(path) as f:
        run = json.load(f)
    for key in ("examples", "dataset", "model"):
        if key not in run:
            raise ValueError(f"{path}: not a run_eval result (no {key!r})")
    return run


STRICT = ("model", "layout", "max_new_tokens", "check_layer", "softmax_domain",
          "stage1_attention", "dataset_sha256")
ENV_FIELDS = ("device", "cuda_device_name", "torch", "transformers", "dtype", "git_commit",
              "git_dirty", "masked_attention", "cudnn_masked")


def _meta(run: dict) -> dict:
    return {"model": run["model"], "layout": run.get("layout", "raw"), "p": run.get("p"),
            **{k: run.get(k) for k in SHARED_SETTINGS},
            "dataset_sha256": run.get("dataset_sha256")}


def _strict(meta: dict) -> dict:
    return {k: meta.get(k) for k in STRICT}


def _env(run: dict) -> dict:
    return {**{k: run.get(k) for k in ENV_FIELDS}, "cudnn_warnings": list(run.get("cudnn_warnings") or [])}


def _merge_env(envs: Sequence[dict]) -> dict:
    """What produced these runs: the distinct values of each recorded field
    (a field the runner did not record stays an empty list)."""
    out = {k: sorted({e[k] for e in envs if e[k] is not None}) for k in ENV_FIELDS}
    out["cudnn_warnings"] = sorted({w for e in envs for w in e["cudnn_warnings"]})
    return out


def _rows(files: Sequence[str], mode: str, what: str) -> tuple[dict, dict]:
    """``{(dataset name, index): row}`` for one mode over segment files, and the run settings
    (the strict settings plus ``environment``: what produced the runs)."""
    rows: dict = {}
    base = None
    envs: list = []
    for path in files:
        run = _read(path)
        ds = pathlib.Path(run["dataset"]).name
        this = _meta(run)
        envs.append(_env(run))
        if base is None:
            base = this
        elif what == "mode":
            if this != base:
                raise ValueError(f"{path}: run settings differs from the earlier segment: {this} vs {base}")
        else:
            a = {k: v for k, v in this.items() if k != "p"}
            b = {k: v for k, v in base.items() if k != "p"}
            if a != b:
                raise ValueError(f"{path}: reference run settings differ within one setting: {a} vs {b}")
        for ex in run["examples"]:
            key = (ds, ex["index"])
            if mode not in ex["modes"]:
                raise ValueError(f"{path}: example {key} has no mode {mode!r}")
            if key in rows:
                raise ValueError(f"{path}: example {key} appears twice (overlapping segments?)")
            rows[key] = ex["modes"][mode]
    if not rows:
        raise ValueError(f"no examples in {list(files)}")
    meta = dict(base)
    meta["environment"] = _merge_env(envs)
    return rows, meta


def _norm_line(text: str) -> str:
    """First line, SQuAD-normalised (lowercase, no punctuation, no articles)."""
    line = text.strip().splitlines()[0].strip() if text.strip() else ""
    line = re.sub(r"\b(a|an|the)\b", " ", line.lower().translate(_PUNCT))
    return " ".join(line.split())


def load_setting(files: Sequence[str], mode: str, reference: str,
                 reference_files: Sequence[str] | None = None) -> tuple[dict, dict]:
    """Paired rows ``{key: {...}}`` of one setting and its run settings."""
    mode_rows, meta = _rows(files, mode, "mode")
    ref_rows, ref_meta = _rows(reference_files or files, reference, "reference")
    a, b = _strict(ref_meta), _strict(meta)
    if a != b:
        raise ValueError(f"reference runs are {a}, mode runs are {b}")
    paired = {}
    for key, row in mode_rows.items():
        if key not in ref_rows:
            raise ValueError(f"no reference row for example {key}")
        ref = ref_rows[key]
        paired[key] = {
            "d": float(row["f1"]) - float(ref["f1"]),
            "f1_mode": float(row["f1"]), "f1_ref": float(ref["f1"]),
            "em_mode": bool(row["em"]), "em_ref": bool(ref["em"]),
            "same_text": row["text"] == ref["text"],
            "same_first_line": _norm_line(row["text"]) == _norm_line(ref["text"]),
        }
    return paired, meta


def interval(diffs: Sequence[float], alpha: float, n_boot: int, seed: int) -> dict:
    n = len(diffs)
    mean = sum(diffs) / n
    sd = math.sqrt(sum((d - mean) ** 2 for d in diffs) / (n - 1)) if n > 1 else 0.0
    se = sd / math.sqrt(n)
    half = t_quantile(1 - alpha, n - 1) * se if n > 1 else float("inf")
    boot = bootstrap_ci(diffs, n_boot=n_boot, alpha=2 * alpha, seed=seed)
    return {"n": n, "mean": mean, "sd": sd, "se": se, "ci_t": [mean - half, mean + half], "ci_boot": list(boot)}


def analyze(settings: dict, margin: float, alpha: float = 0.05, n_boot: int = 10000,
            seed: int = 0, require_complete: bool = True, per_setting_floor: float | None = None,
            expect_n: int | None = None, expect_p: float | None = None,
            expect_settings: Sequence[tuple] | None = None) -> dict:
    """``settings``: ``{name: (paired rows, run settings)}``.

    ``expect_n`` / ``expect_p`` / ``expect_settings`` pin a registered study:
    when ``expect_n`` is given the analysis is complete by construction (no
    missing question, no ``require_complete=False``), the margin is 0.02,
    alpha is 0.05, and the set of ``(model, layout)`` pairs must equal
    ``expect_settings`` -- so a dropped or substituted setting cannot pass."""
    if not settings:
        raise ValueError("no settings")
    if margin <= 0:
        raise ValueError("margin must be positive")
    if not 0 < alpha < 0.5:
        raise ValueError("alpha must be in (0, 0.5)")
    if per_setting_floor is None:
        per_setting_floor = -2 * margin
    if per_setting_floor >= 0:
        raise ValueError("per_setting_floor must be negative")
    if expect_n is not None:
        if not require_complete:
            raise ValueError("a pinned study (--expect-n) needs complete settings; --allow-unbalanced is refused")
        if expect_p is None:
            raise ValueError("--expect-p is required with --expect-n")
        if abs(margin - 0.02) > 1e-12:
            raise ValueError("a pinned study (--expect-n) fixes the margin at 0.02")
        if abs(alpha - 0.05) > 1e-12:
            raise ValueError("a pinned study (--expect-n) fixes alpha at 0.05")
        if expect_settings is None:
            raise ValueError("--expect-setting is required with --expect-n")
    metas = {name: meta for name, (_, meta) in settings.items()}
    for field in SHARED_SETTINGS:
        vals = {m.get(field) for m in metas.values()} - {None}
        if len(vals) > 1:
            raise ValueError(f"settings differ in {field}: {sorted(map(str, vals))}")
    ps = {m.get("p") for m in metas.values()}
    if len(ps) > 1 or (expect_p is not None and None in ps):
        raise ValueError(f"settings differ in p: {sorted(map(str, ps))}")
    if expect_p is not None:
        for name, m in metas.items():
            if abs(m["p"] - expect_p) > 1e-9:
                raise ValueError(f"setting {name!r} has p={m['p']}, expected {expect_p}")
    if expect_settings is not None:
        want = sorted(tuple(x) for x in expect_settings)
        pairs = sorted((m.get("model"), m.get("layout")) for m in metas.values())
        if pairs != want:
            raise ValueError(f"settings (model, layout) pairs {pairs} do not equal the expected {want}")
    keys: dict = {}
    for name, (rows, _) in settings.items():
        for key in rows:
            keys.setdefault(key, []).append(name)
    if require_complete:
        missing = [k for k, names in keys.items() if len(names) != len(settings)]
        if missing:
            raise ValueError(f"{len(missing)} questions are missing from some settings, e.g. {missing[0]}")
    if expect_n is not None:
        datasets = sorted({k[0] for k in keys})
        if len(datasets) != 1:
            raise ValueError(f"expected one dataset, got {datasets}")
        idx = sorted({k[1] for k in keys})
        if len(idx) != expect_n or idx != list(range(expect_n)):
            raise ValueError(f"questions are not the indices 0..{expect_n - 1} (got {len(idx)})")
    per_q = [sum(settings[n][0][k]["d"] for n in names) / len(names) for k, names in sorted(keys.items())]
    if len(per_q) < MIN_N:
        raise ValueError(f"need at least {MIN_N} questions, got {len(per_q)}")
    primary = interval(per_q, alpha, n_boot, seed)
    lo, hi = primary["ci_t"]
    primary["equivalent"] = bool(-margin < lo and hi < margin)
    primary["demonstrably_worse"] = bool(hi < -margin)
    primary["non_inferior"] = bool(lo > -margin)
    if primary["se"] > 0:
        nd = NormalDist()
        p_low = 1 - nd.cdf((primary["mean"] + margin) / primary["se"])
        p_high = nd.cdf((primary["mean"] - margin) / primary["se"])
        primary["p_tost_normal"] = max(p_low, p_high)
    else:
        primary["p_tost_normal"] = 0.0 if primary["equivalent"] else 1.0
    per_setting = {}
    for name, (rows, meta) in settings.items():
        diffs = [rows[k]["d"] for k in sorted(rows)]
        s = interval(diffs, alpha, n_boot, seed)
        n = len(diffs)
        s.update(meta)
        s.update({
            "f1_mode": sum(r["f1_mode"] for r in rows.values()) / n,
            "f1_ref": sum(r["f1_ref"] for r in rows.values()) / n,
            "em_mode": sum(r["em_mode"] for r in rows.values()),
            "em_ref": sum(r["em_ref"] for r in rows.values()),
            "same_text": sum(r["same_text"] for r in rows.values()),
            "same_first_line": sum(r["same_first_line"] for r in rows.values()),
        })
        per_setting[name] = s
    worst = min(per_setting, key=lambda n: per_setting[n]["ci_t"][0])
    settings_ok = all(s["ci_t"][0] > per_setting_floor for s in per_setting.values())
    h1 = {"primary_within_margin": primary["equivalent"], "per_setting_floor": per_setting_floor,
          "worst_setting": worst, "worst_setting_ci_low": per_setting[worst]["ci_t"][0],
          "settings_ok": bool(settings_ok), "holds": bool(primary["equivalent"] and settings_ok)}
    envs = [m.get("environment") or {} for m in metas.values()]
    environment = {k: sorted({v for e in envs for v in e.get(k, [])})
                   for k in (*ENV_FIELDS, "cudnn_warnings")}
    return {"margin": margin, "alpha": alpha, "ci_level": 1 - 2 * alpha, "n_boot": n_boot, "seed": seed,
            "n_questions": len(per_q), "primary": primary, "h1": h1, "settings": per_setting,
            "environment": environment}


def combine_control(result: dict, control: dict, margin: float) -> dict:
    """Positive control: the reference test run on ``naive`` must show naive
    demonstrably worse (90 % upper bound below ``-margin``) for H1 to mean
    anything; ``benefit_kept`` is (mode - naive) / (full - naive).

    The control must be the same study: mode ``naive``, the same reference,
    alpha, margin, question count, expectations and inputs (the same files)."""
    if control.get("mode") != "naive":
        raise ValueError("the control analysis must be --mode naive")
    for key in ("reference", "alpha", "n_questions", "expect_n", "expect_p", "expect_dataset_sha256"):
        if control.get(key) != result.get(key):
            raise ValueError(f"control analysis differs in {key}: {control.get(key)!r} vs {result.get(key)!r}")
    if abs(control.get("margin", 0.0) - margin) > 1e-12:
        raise ValueError("control analysis used a different margin")
    if control.get("inputs") != result.get("inputs"):
        raise ValueError("control analysis used different inputs")
    c = control["primary"]
    p = result["primary"]
    return {"mode": control.get("mode"), "mean": c["mean"], "ci_t": c["ci_t"],
            "demonstrated": bool(c["ci_t"][1] < -margin),
            "benefit_kept": None if c["mean"] >= 0 else (p["mean"] - c["mean"]) / (-c["mean"])}


def _split(items: Sequence[str], flag: str) -> dict:
    out = {}
    for item in items:
        name, sep, files = item.partition("=")
        if not sep or not name or not files:
            raise SystemExit(f"{flag} must be NAME=FILE[,FILE...], got {item!r}")
        if name in out:
            raise SystemExit(f"{flag}: setting {name!r} given twice")
        out[name] = files.split(",")
    return out


def parse_args(argv=None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--setting", action="append", default=[], required=True)
    ap.add_argument("--reference-run", action="append", default=[])
    ap.add_argument("--mode", default="prophetkv")
    ap.add_argument("--reference", default="full")
    ap.add_argument("--margin", type=float, default=0.02)
    ap.add_argument("--alpha", type=float, default=0.05)
    ap.add_argument("--bootstrap", type=int, default=10000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--expect-n", type=int, default=0)
    ap.add_argument("--expect-p", type=float, default=None)
    ap.add_argument("--expect-setting", action="append", default=[],
                    help="MODEL:LAYOUT that must be one of the settings (repeat; the set must match exactly)")
    ap.add_argument("--expect-dataset-sha256", default="")
    ap.add_argument("--control", default="", help="analysis JSON of the positive control (naive vs full)")
    ap.add_argument("--allow-unbalanced", action="store_true",
                    help="questions may be missing from some settings (pooling different datasets)")
    ap.add_argument("--out", default="")
    return ap.parse_args(argv)


def main(argv=None) -> None:
    args = parse_args(argv)
    files = _split(args.setting, "--setting")
    refs = _split(args.reference_run, "--reference-run")
    unknown = set(refs) - set(files)
    if unknown:
        raise SystemExit(f"--reference-run for unknown settings: {sorted(unknown)}")
    owner: dict = {}
    for name, paths in files.items():
        for path in paths:
            if path in owner and owner[path] != name:
                raise SystemExit(f"{path} is given under two settings ({owner[path]!r} and {name!r})")
            owner[path] = name
    expect_settings = []
    for item in args.expect_setting:
        model, sep, layout = item.rpartition(":")
        if not sep or not model or not layout:
            raise SystemExit(f"--expect-setting must be MODEL:LAYOUT, got {item!r}")
        expect_settings.append((model, layout))
    if args.expect_n and args.reference != "full":
        raise SystemExit("a pinned study (--expect-n) compares against --reference full")
    try:
        settings = {n: load_setting(f, args.mode, args.reference, refs.get(n)) for n, f in files.items()}
        if args.expect_dataset_sha256:
            for n, (_, meta) in settings.items():
                if meta.get("dataset_sha256") != args.expect_dataset_sha256:
                    raise SystemExit(f"setting {n!r} has dataset_sha256 {meta.get('dataset_sha256')!r}, "
                                     f"expected {args.expect_dataset_sha256!r}")
        result = analyze(settings, args.margin, args.alpha, args.bootstrap, args.seed,
                         require_complete=not args.allow_unbalanced,
                         expect_n=args.expect_n or None, expect_p=args.expect_p,
                         expect_settings=expect_settings or None)
    except ValueError as e:
        raise SystemExit(str(e))
    result = {"mode": args.mode, "reference": args.reference, "allow_unbalanced": bool(args.allow_unbalanced),
              "inputs": {n: {"files": f, "reference_files": refs.get(n)} for n, f in files.items()},
              "expect_n": args.expect_n or None, "expect_p": args.expect_p,
              "expect_settings": [list(x) for x in expect_settings] or None,
              "expect_dataset_sha256": args.expect_dataset_sha256 or None, **result}
    if args.control:
        try:
            control = json.loads(pathlib.Path(args.control).read_text())
            result["control"] = combine_control(result, control, args.margin)
        except (OSError, ValueError, KeyError) as e:
            raise SystemExit(f"--control: {e}")
        result["claim_supported"] = bool(result["h1"]["holds"] and result["control"]["demonstrated"])
    p = result["primary"]
    print(f"{args.mode} vs {args.reference}: {result['n_questions']} questions, mean {p['mean']:+.4f}, "
          f"{result['ci_level']:.0%} CI t [{p['ci_t'][0]:+.4f}, {p['ci_t'][1]:+.4f}] "
          f"boot [{p['ci_boot'][0]:+.4f}, {p['ci_boot'][1]:+.4f}] "
          f"-> {'equivalent' if p['equivalent'] else 'NOT shown equivalent'} within ±{args.margin}"
          f"{' (demonstrably worse)' if p['demonstrably_worse'] else ''}")
    h = result["h1"]
    print(f"  H1: primary {'ok' if h['primary_within_margin'] else 'FAIL'}; every setting's 90% lower bound "
          f"> {h['per_setting_floor']:+.4f}: {'ok' if h['settings_ok'] else 'FAIL'} "
          f"(worst {h['worst_setting']} {h['worst_setting_ci_low']:+.4f}) -> "
          f"{'H1 HOLDS' if h['holds'] else 'H1 DOES NOT HOLD'}")
    for name, s in result["settings"].items():
        print(f"  {name:12} F1 {s['f1_mode']:.4f} vs {s['f1_ref']:.4f}  diff {s['mean']:+.4f} "
              f"[{s['ci_t'][0]:+.4f}, {s['ci_t'][1]:+.4f}]  same text {s['same_text']}/{s['n']} "
              f"first line {s['same_first_line']}/{s['n']}")
    env = result.get("environment") or {}
    if env:
        print(f"  environment: device {env.get('device')} torch {env.get('torch')} "
              f"transformers {env.get('transformers')} dtype {env.get('dtype')} "
              f"git_commit {env.get('git_commit')} cudnn_warnings {env.get('cudnn_warnings')}")
    if "control" in result:
        c = result["control"]
        print(f"  control ({c['mode']} vs {args.reference}): mean {c['mean']:+.4f} "
              f"[{c['ci_t'][0]:+.4f}, {c['ci_t'][1]:+.4f}] -> "
              f"{'demonstrated worse' if c['demonstrated'] else 'NOT shown worse'}; "
              f"benefit kept {c['benefit_kept']}; claim supported: {result['claim_supported']}")
    if args.out:
        outp = pathlib.Path(args.out)
        outp.parent.mkdir(parents=True, exist_ok=True)
        outp.write_text(json.dumps(result, indent=1) + "\n")
        print("wrote", outp)


if __name__ == "__main__":
    main()
