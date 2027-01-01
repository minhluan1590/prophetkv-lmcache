#!/usr/bin/env python3
"""Build a long-context RAG test set from HotpotQA's distractor setting.

Each sampled question keeps its own 10 paragraphs (two of them support the
answer) and is padded, until the passages reach ``--context-tokens``, with the
paragraphs of *other* questions that a lexical retriever would return for it:
the top Okapi BM25 matches to the question from the non-sampled pool (skipping
titles the question already has).  Random padding would be unlike a real RAG
context, where every retrieved passage is on-topic, and would make the
question's own paragraphs easy to spot (the first review found this: random
padding made the task easier for a question-guided selector).  All paragraphs
are shuffled and packed, on paragraph boundaries, into chunks of at most
``--chunk-tokens`` tokens -- except that a single paragraph longer than that
limit is a chunk of its own (title and closing blank line included: in the
built set 112 chunks in 107 questions exceed 512 tokens, max 1,992; see
``bench/parity_padding_check.py``).  The output is the CacheBlend input format
``bench/run_eval.py`` reads (``question``, ``answers``, ``ctxs`` of
``{title, text}``, plus ``supporting_titles`` and ``supporting_chunks``, the
number of chunks holding supporting paragraphs).  Deterministic for a given
source file, tokenizer, seed and sizes.

Source: ``hotpotqa/hotpot_qa`` config ``distractor``, split ``validation``
(parquet; CC BY-SA 4.0), or a JSON list of the same records.

Usage (from the repo root):

    python bench/make_hotpot_long.py --source validation.parquet \\
        --tokenizer Qwen/Qwen2.5-1.5B-Instruct --n 1500 --out hotpot_long.json
"""

from __future__ import annotations

import argparse
import array
import hashlib
import json
import pathlib
import random
import re
import sys
from typing import Callable, Sequence

DEFAULT_SEED = 20270101


def load_records(path: str) -> list[dict]:
    if path.endswith(".parquet"):
        import pyarrow.parquet as pq  # only needed to read the published file

        return pq.read_table(path).to_pylist()
    with open(path) as f:
        return json.load(f)


def paragraphs(record: dict) -> list[tuple[str, str]]:
    """``(title, text)`` of a record's context paragraphs."""
    ctx = record["context"]
    return [(t, "".join(s).strip()) for t, s in zip(ctx["title"], ctx["sentences"])]


def block(title: str, text: str) -> str:
    return f"{title}\n\n{text}\n\n"


def tokenize(text: str) -> list[str]:
    return re.findall(r"[a-z0-9]+", text.lower())


class BM25:
    """Okapi BM25 (k1 = 1.5, b = 0.75) over document texts, the Lucene idf
    ``log(1 + (N - df + 0.5) / (df + 0.5))``.  ``top(query, k)`` ranks by score
    descending, ties by document index; a query with no known term returns the
    first ``k`` documents."""

    k1 = 1.5
    b = 0.75

    def __init__(self, docs: Sequence[str]):
        import numpy as np

        if not docs:
            raise ValueError("BM25 needs at least one document")
        self.n = len(docs)
        vocab: dict = {}
        flat = array.array("i")
        lens = np.empty(self.n, dtype=np.int64)
        for i, d in enumerate(docs):
            toks = tokenize(d)
            lens[i] = len(toks)
            for t in toks:
                flat.append(vocab.setdefault(t, len(vocab)))
        self.dl = lens.astype(np.float64)
        self.avgdl = float(self.dl.mean()) if self.dl.sum() > 0 else 1.0
        flat_np = np.frombuffer(flat, dtype=np.int32)
        doc_of = np.repeat(np.arange(self.n, dtype=np.int32), lens)
        order = np.lexsort((doc_of, flat_np))
        st, sd = flat_np[order], doc_of[order]
        if len(st):
            run = np.flatnonzero(np.r_[True, (st[1:] != st[:-1]) | (sd[1:] != sd[:-1])])
            self.post_term = st[run]
            self.post_doc = sd[run]
            self.post_tf = np.diff(np.r_[run, len(st)]).astype(np.float64)
        else:
            self.post_term = np.zeros(0, dtype=np.int32)
            self.post_doc = np.zeros(0, dtype=np.int32)
            self.post_tf = np.zeros(0, dtype=np.float64)
        df = np.bincount(self.post_term, minlength=len(vocab)).astype(np.float64)
        self.idf = np.log(1.0 + (self.n - df + 0.5) / (df + 0.5))
        self.ptr = np.searchsorted(self.post_term, np.arange(len(vocab) + 1))
        self.vocab = vocab

    def top(self, query: str, k: int) -> list[int]:
        import numpy as np

        scores = np.zeros(self.n, dtype=np.float64)
        k1, b = self.k1, self.b
        for t in sorted({self.vocab[w] for w in tokenize(query) if w in self.vocab}):
            a, e = int(self.ptr[t]), int(self.ptr[t + 1])
            d, tf = self.post_doc[a:e], self.post_tf[a:e]
            scores[d] += self.idf[t] * tf * (k1 + 1) / (tf + k1 * (1 - b + b * self.dl[d] / self.avgdl))
        return np.argsort(-scores, kind="stable")[: min(k, self.n)].tolist()


def pack_groups(paras: Sequence[tuple[str, str]], count: Callable[[str], int],
                chunk_tokens: int) -> list[list[tuple[str, str]]]:
    """Greedy packing of whole paragraphs into chunks of at most ``chunk_tokens``
    (a longer paragraph is a chunk of its own)."""
    chunks: list[list[tuple[str, str]]] = []
    size = 0
    for title, text in paras:
        n = count(block(title, text))
        if not chunks or size + n > chunk_tokens:
            chunks.append([])
            size = 0
        chunks[-1].append((title, text))
        size += n
    return chunks


def _group_ctx(group: Sequence[tuple[str, str]]) -> dict:
    """A chunk's ``{title, text}``: its first paragraph's title and text, then
    each next paragraph as ``\\n\\n<title>\\n\\n<text>``, so every title shows."""
    title, text = group[0]
    rest = "".join("\n\n" + block(t, x).rstrip("\n") for t, x in group[1:])
    return {"title": title, "text": text + rest}


def pack(paras: Sequence[tuple[str, str]], count: Callable[[str], int], chunk_tokens: int) -> list[dict]:
    return [_group_ctx(g) for g in pack_groups(paras, count, chunk_tokens)]


def build(records: Sequence[dict], count: Callable[[str], int], n: int, seed: int,
          context_tokens: int, chunk_tokens: int) -> list[dict]:
    if n < 1 or context_tokens < 1 or chunk_tokens < 1:
        raise ValueError("n, context_tokens and chunk_tokens must be positive")
    records = sorted(records, key=lambda r: r["id"])
    if len({r["id"] for r in records}) != len(records):
        raise ValueError("record ids are not unique")
    if n >= len(records):
        raise ValueError(f"n={n} leaves no records for distractors ({len(records)} records)")
    rng = random.Random(seed)
    chosen = rng.sample(records, n)
    chosen_ids = {r["id"] for r in chosen}
    pool, seen = [], set()
    for r in records:
        if r["id"] in chosen_ids:
            continue
        for title, text in paragraphs(r):
            if title not in seen and text:
                seen.add(title)
                pool.append((title, text))
    sizes: dict = {}

    def tokens(p: tuple[str, str]) -> int:
        if p not in sizes:
            sizes[p] = count(block(*p))
        return sizes[p]

    ranker = BM25([block(t, x) for t, x in pool])
    out = []
    for r in chosen:
        own = [p for p in paragraphs(r) if p[1]]
        titles = {t for t, _ in own}
        total = sum(tokens(p) for p in own)
        extra: list[tuple[str, str]] = []
        for i in ranker.top(r["question"], len(pool)):
            if total >= context_tokens:
                break
            title, text = pool[i]
            if title in titles:
                continue
            extra.append((title, text))
            total += tokens(pool[i])
        if total < context_tokens:
            raise ValueError("distractor pool exhausted")
        all_paras = own + extra
        rng.shuffle(all_paras)
        groups = pack_groups(all_paras, count, chunk_tokens)
        supporting = sorted(set(r.get("supporting_facts", {}).get("title", [])))
        supp = set(supporting)
        out.append({
            "id": r["id"], "question": r["question"], "answers": [r["answer"]],
            "ctxs": [_group_ctx(g) for g in groups],
            "n_paragraphs": len(all_paras), "passage_tokens": total,
            "supporting_titles": supporting,
            "supporting_chunks": sum(1 for g in groups if any(t in supp for t, _ in g)),
        })
    return out


def parse_args(argv=None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--source", required=True)
    ap.add_argument("--tokenizer", default="Qwen/Qwen2.5-1.5B-Instruct")
    ap.add_argument("--n", type=int, default=1500)
    ap.add_argument("--seed", type=int, default=DEFAULT_SEED)
    ap.add_argument("--context-tokens", type=int, default=5800)
    ap.add_argument("--chunk-tokens", type=int, default=512)
    ap.add_argument("--out", required=True)
    return ap.parse_args(argv)


def main(argv=None) -> None:
    args = parse_args(argv)
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(args.tokenizer)

    def count(s: str) -> int:
        return len(tok(s, add_special_tokens=False).input_ids)

    try:
        data = build(load_records(args.source), count, args.n, args.seed, args.context_tokens, args.chunk_tokens)
    except ValueError as e:
        raise SystemExit(str(e))
    out = pathlib.Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    payload = json.dumps(data, ensure_ascii=False)
    out.write_text(payload, encoding="utf-8")
    sha = hashlib.sha256(payload.encode("utf-8")).hexdigest()
    ctx = sorted(d["passage_tokens"] for d in data)
    ch = sorted(len(d["ctxs"]) for d in data)
    same = sum(1 for d in data if d["supporting_chunks"] == 1)
    print(f"wrote {out}: {len(data)} questions, passage tokens median {ctx[len(ctx)//2]} "
          f"[{ctx[0]}, {ctx[-1]}], chunks median {ch[len(ch)//2]} [{ch[0]}, {ch[-1]}], "
          f"supporting paragraphs in one chunk {same}/{len(data)}, sha256 {sha}")


if __name__ == "__main__":
    sys.exit(main())
