"""Prompt construction and scoring helpers for the evaluation scripts.

The prompt layout follows the CacheBlend drivers
(``YaoJiayi/CacheBlend``: ``example/blend_musique.py`` + ``example/utils.py``):
a static instruction prefix, one chunk per retrieved passage, then the
query-side instruction + question + ``\\nAnswer:`` cue.
"""

from __future__ import annotations

import re
import string
from typing import Sequence

import torch

PREFIX_PROMPT = (
    "You will be asked a question after reading several passages. "
    "Please directly answer the question based on the given passages. "
    "Do NOT repeat the question. The answer should be within 5 words.\nPassages:\n"
)
QUERY_PROMPT = (
    "\n\nAnswer the question directly based on the given passages. "
    "Do NOT repeat the question. The answer should be within 5 words. "
    "\nQuestion:"
)


def normalize_question(question: str) -> str:
    if not question.endswith("?"):
        question = question + "?"
    return question[0].lower() + question[1:]


def chunk_texts(example: dict) -> list[str]:
    return [f"{c['title']}\n\n{c['text']}\n\n" for c in example["ctxs"]]


def build_example_tokens(example: dict, tokenizer):
    """Return ``(prefix_ids, chunk_ids_list, query_ids)`` as CPU LongTensors.

    Every piece is tokenised separately (no special tokens), exactly as the
    CacheBlend drivers tokenise each chunk separately.  ``context`` = prefix +
    all chunks; ``query`` = the rest.
    """
    prefix_ids = torch.tensor(
        tokenizer(PREFIX_PROMPT, add_special_tokens=False).input_ids, dtype=torch.long
    )
    chunk_ids = [
        torch.tensor(tokenizer(t, add_special_tokens=False).input_ids, dtype=torch.long)
        for t in chunk_texts(example)
    ]
    q = normalize_question(example["question"])
    query_text = f"{QUERY_PROMPT}{q}\nAnswer:"
    query_ids = torch.tensor(
        tokenizer(query_text, add_special_tokens=False).input_ids, dtype=torch.long
    )
    return prefix_ids, chunk_ids, query_ids


# ----------------------------------------------------------------- scoring
def normalize_answer(s: str) -> str:
    """SQuAD-style normalisation: lowercase, no punctuation/articles."""

    def remove_articles(text):
        return re.sub(r"\b(a|an|the)\b", " ", text)

    def white_space_fix(text):
        return " ".join(text.split())

    def remove_punc(text):
        exclude = set(string.punctuation)
        return "".join(ch for ch in text if ch not in exclude)

    return white_space_fix(remove_articles(remove_punc(s.lower())))


def f1_score(pred: str, gold: str) -> float:
    """SQuAD token-F1 on normalised whitespace tokens."""
    import collections

    pred_toks = normalize_answer(pred).split()
    gold_toks = normalize_answer(gold).split()
    if len(gold_toks) == 0 or len(pred_toks) == 0:
        return float(gold_toks == pred_toks)
    common = collections.Counter(pred_toks) & collections.Counter(gold_toks)
    num_same = sum(common.values())
    if num_same == 0:
        return 0.0
    precision = num_same / len(pred_toks)
    recall = num_same / len(gold_toks)
    return float(2 * precision * recall / (precision + recall))


def best_f1(pred: str, answers: Sequence) -> float:
    """Max F1 over the gold answers (answers may be strings or nested lists)."""
    flat = []
    for a in answers:
        if isinstance(a, (list, tuple)):
            flat.extend(str(x) for x in a)
        else:
            flat.append(str(a))
    return max(f1_score(pred, g) for g in flat) if flat else 0.0


def exact_match(pred: str, answers: Sequence) -> bool:
    flat = []
    for a in answers:
        if isinstance(a, (list, tuple)):
            flat.extend(str(x) for x in a)
        else:
            flat.append(str(a))
    p = normalize_answer(pred)
    return any(p == normalize_answer(g) for g in flat)


def first_line(text: str) -> str:
    return text.strip().splitlines()[0].strip() if text.strip() else ""
