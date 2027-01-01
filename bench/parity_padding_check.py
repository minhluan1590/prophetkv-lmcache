#!/usr/bin/env python3
"""Describe the built parity dataset: the figures docs/PARITY.md quotes.

Reads the built HotpotQA set (``bench/make_hotpot_long.py`` output), its
source parquet and the tokenizer, and writes one JSON with:

* sizes: passage tokens / chunks / paragraphs per question (min, median, max);
* chunks over the 512-token limit: the builder gives a paragraph longer than
  the limit its own chunk (the chunk is ``title\\n\\ntext\\n\\n``);
* supporting chunks: questions whose supporting paragraphs share one chunk;
* answer flags (SQuAD normalisation, ``bench.common.normalize_answer``):
  yes/no; answer in question as an exact substring (case-sensitive), as a
  lower-case substring, and as a normalised substring; answers over 5 words;
* a lexical check of the padding: for the first ``--rank-questions``
  questions, the context paragraphs are rebuilt (the question's own
  paragraphs + the padding the builder selects), a BM25 ranker is fitted to
  just that context, and the supporting paragraphs' ranks are recorded.

Usage (from the repo root):

    python bench/parity_padding_check.py --dataset ../ref/hotpot-long/hotpot_long_1500.json \\
        --source ../ref/hotpot-long/validation.parquet --tokenizer Qwen/Qwen2.5-1.5B-Instruct \\
        --out bench/results/parity_dataset_description.json
"""

from __future__ import annotations

import argparse
import hashlib
import json
import pathlib
import sys
from typing import Callable, Sequence

ROOT = pathlib.Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from bench import make_hotpot_long as mh  # noqa: E402
from bench.common import normalize_answer  # noqa: E402


def _median(xs: Sequence):
    s = sorted(xs)
    return s[len(s) // 2] if s else None


def answer_stats(data: Sequence[dict]) -> dict:
    flags = {"yes_no": 0, "in_question_raw": 0, "in_question_lowercase": 0,
             "in_question_normalised": 0, "over_5_words": 0}
    for d in data:
        ans_raw = str(d["answers"][0]) if d.get("answers") else ""
        ans = normalize_answer(ans_raw)
        q_raw = str(d.get("question", ""))
        q = normalize_answer(q_raw)
        if ans in ("yes", "no"):
            flags["yes_no"] += 1
        else:
            if ans and ans_raw in q_raw:
                flags["in_question_raw"] += 1
            if ans and ans_raw.lower() in q_raw.lower():
                flags["in_question_lowercase"] += 1
            if ans and ans in q:
                flags["in_question_normalised"] += 1
        if len(ans.split()) > 5:
            flags["over_5_words"] += 1
    return flags


def chunk_text(c: dict) -> str:
    return f"{c['title']}\n\n{c['text']}\n\n"


def size_stats(data: Sequence[dict], count: Callable[[str], int], chunk_tokens: int) -> dict:
    over, over_q, over_max = 0, set(), 0
    total_chunks = 0
    for i, d in enumerate(data):
        for c in d["ctxs"]:
            total_chunks += 1
            n = count(chunk_text(c))
            if n > chunk_tokens:
                over += 1
                over_q.add(i)
                over_max = max(over_max, n)
    pt = [d["passage_tokens"] for d in data]
    ch = [len(d["ctxs"]) for d in data]
    pa = [d["n_paragraphs"] for d in data]
    return {
        "n_questions": len(data), "chunks": total_chunks, "chunk_tokens": chunk_tokens,
        "passage_tokens": {"min": min(pt), "median": _median(pt), "max": max(pt)},
        "chunks_per_question": {"min": min(ch), "median": _median(ch), "max": max(ch)},
        "paragraphs_per_question": {"min": min(pa), "median": _median(pa), "max": max(pa)},
        "chunks_over_limit": {"count": over, "questions": len(over_q), "max_tokens": over_max},
    }


def context_paragraphs(record: dict, question: str, pool: Sequence[tuple], ranker, count: Callable[[str], int],
                       context_tokens: int) -> list[tuple]:
    """The question's own paragraphs plus the padding the builder selects
    (top BM25 pool matches until the passages reach ``context_tokens``)."""
    own = [p for p in mh.paragraphs(record) if p[1]]
    total = sum(count(mh.block(*p)) for p in own)
    own_titles = {t for t, _ in own}
    extra, used = [], set()
    for i in ranker.top(question, len(pool)):
        if total >= context_tokens:
            break
        title, text = pool[i]
        if title in own_titles or title in used:
            continue
        used.add(title)
        extra.append((title, text))
        total += count(mh.block(title, text))
    return own + extra


def supporting_rank_stats(data: Sequence[dict], records: Sequence[dict], count: Callable[[str], int],
                          n_questions: int, context_tokens: int) -> dict:
    by_id = {r["id"]: r for r in records}
    ids = {d["id"] for d in data}
    pool, seen = [], set()
    for r in sorted(records, key=lambda r: r["id"]):
        if r["id"] in ids:
            continue
        for title, text in mh.paragraphs(r):
            if title not in seen and text:
                seen.add(title)
                pool.append((title, text))
    ranker = mh.BM25([mh.block(t, x) for t, x in pool])
    ranks, mismatches = [], 0
    for d in data[:n_questions]:
        ctx = context_paragraphs(by_id[d["id"]], d["question"], pool, ranker, count, context_tokens)
        mismatches += len(ctx) != d["n_paragraphs"]
        order = mh.BM25([mh.block(t, x) for t, x in ctx]).top(d["question"], len(ctx))
        pos = {ctx[i][0]: k + 1 for k, i in enumerate(order)}
        for t in d["supporting_titles"]:
            ranks.append(pos.get(t))
    ok = [r for r in ranks if r is not None]
    return {"n_questions": n_questions, "n_supporting": len(ranks),
            "supporting_in_context": len(ok), "reconstruction_mismatches": mismatches,
            "median_rank": _median(ok), "top3": sum(1 for r in ok if r <= 3), "ranks": ranks}


def parse_args(argv=None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--source", required=True)
    ap.add_argument("--tokenizer", default="Qwen/Qwen2.5-1.5B-Instruct")
    ap.add_argument("--chunk-tokens", type=int, default=512)
    ap.add_argument("--rank-questions", type=int, default=25)
    ap.add_argument("--context-tokens", type=int, default=5800)
    ap.add_argument("--out", required=True)
    return ap.parse_args(argv)


def main(argv=None) -> None:
    args = parse_args(argv)
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(args.tokenizer)

    def count(s: str) -> int:
        return len(tok(s, add_special_tokens=False).input_ids)

    raw = pathlib.Path(args.dataset).read_bytes()
    data = json.loads(raw)
    src = pathlib.Path(args.source).read_bytes()
    out = {"dataset": str(args.dataset), "dataset_sha256": hashlib.sha256(raw).hexdigest(),
           "source": str(args.source), "source_sha256": hashlib.sha256(src).hexdigest()}
    out.update(size_stats(data, count, args.chunk_tokens))
    sc = [d["supporting_chunks"] for d in data]
    out["supporting_chunks"] = {"one": sum(1 for x in sc if x == 1), "several": sum(1 for x in sc if x >= 2)}
    out["answers"] = answer_stats(data)
    out["supporting_bm25_rank"] = supporting_rank_stats(
        data, mh.load_records(args.source), count, args.rank_questions, args.context_tokens)
    outp = pathlib.Path(args.out)
    outp.parent.mkdir(parents=True, exist_ok=True)
    outp.write_text(json.dumps(out, indent=1) + "\n")
    print(json.dumps({k: v for k, v in out.items() if k != "supporting_bm25_rank"}, indent=1))
    r = out["supporting_bm25_rank"]
    print("supporting BM25 rank:", {k: v for k, v in r.items() if k != "ranks"})
    print("wrote", outp)


if __name__ == "__main__":
    main()
