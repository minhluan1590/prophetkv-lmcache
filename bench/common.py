"""Prompt construction and scoring helpers for the evaluation scripts.

The prompt layout follows the CacheBlend drivers
(``YaoJiayi/CacheBlend``: ``example/blend_musique.py`` + ``example/utils.py``):
a static instruction prefix, one chunk per retrieved passage, then the
query-side instruction + question + ``\\nAnswer:`` cue.  One deviation: the
reference Musique driver prints "within 5 words.." with two periods, this
repo uses one (both are 40 Qwen2.5 tokens, differing at token 36); every
stored result uses the one-period prefix, so it is kept.
"""

from __future__ import annotations

import bisect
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


CHAT_SYSTEM_PROMPT = (
    "You will be asked a question after reading several passages. "
    "Please directly answer the question based on the given passages. "
    "Do NOT repeat the question. The answer should be within 5 words."
)


def build_chat_example_tokens(example: dict, tokenizer):
    """Same three pieces as ``build_example_tokens``, but with the model's
    chat template (``tokenizer.apply_chat_template``) instead of the CacheBlend
    raw completion prompt.

    The templated string is tokenised once with character offsets; the piece
    boundaries are the character spans of each chunk text inside it, so
    ``prefix + chunks + query`` equals the templated token sequence exactly
    (``cut_at(p)`` = first token whose start offset is >= ``p``; a token that
    straddles a boundary stays in the previous piece).

    The chunk spans are anchored at the user message content (the template
    embeds it verbatim; the last occurrence in the templated text, since the
    generation prompt follows it), not searched from the start of the text: a
    chunk whose text also occurs in the template header (special tokens, the
    system prompt) would otherwise match there and put the boundaries in the
    wrong place.
    """
    chunks = chunk_texts(example)
    q = normalize_question(example["question"])
    user_content = "Passages:\n" + "".join(chunks) + "\nQuestion: " + q
    messages = [
        {"role": "system", "content": CHAT_SYSTEM_PROMPT},
        {"role": "user", "content": user_content},
    ]
    text = tokenizer.apply_chat_template(messages, add_generation_prompt=True, tokenize=False)
    user_start = text.rfind(user_content)
    if user_start < 0:
        raise ValueError("chat template does not embed the user message content verbatim")
    enc = tokenizer(text, add_special_tokens=False, return_offsets_mapping=True)
    ids = torch.tensor(enc.input_ids, dtype=torch.long)
    starts = [int(o[0]) for o in enc.offset_mapping]

    def cut_at(char_pos: int) -> int:
        return bisect.bisect_left(starts, char_pos)

    spans, pos = [], user_start + len("Passages:\n")
    for c in chunks:
        spans.append((pos, pos + len(c)))
        pos += len(c)
    prev = cut_at(spans[0][0])
    prefix_ids = ids[:prev]
    chunk_ids = []
    for _, end in spans:
        nxt = cut_at(end)
        chunk_ids.append(ids[prev:nxt])
        prev = nxt
    query_ids = ids[prev:]
    if prefix_ids.numel() == 0 or query_ids.numel() == 0 or any(c.numel() == 0 for c in chunk_ids):
        raise ValueError("chat template produced an empty prompt piece")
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
    """Max F1 over the gold answers (answers may be strings or nested lists).

    A bare string is one answer, not an iterable of characters."""
    if isinstance(answers, str):
        answers = [answers]
    flat = []
    for a in answers:
        if isinstance(a, (list, tuple)):
            flat.extend(str(x) for x in a)
        else:
            flat.append(str(a))
    return max(f1_score(pred, g) for g in flat) if flat else 0.0


def exact_match(pred: str, answers: Sequence) -> bool:
    if isinstance(answers, str):
        answers = [answers]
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


def select_examples(data: list, start: int, n: int) -> list:
    """Rows ``start .. start + n - 1`` of a dataset list.

    Refuses a negative ``start`` or ``n < 1`` and a ``start`` past the end of
    the dataset: a plain ``data[start:start + n]`` slice would quietly take
    the tail for a negative start, or an empty list (and a zero average for
    every mode) when the window starts past the end.
    """
    if start < 0:
        raise ValueError(f"--start must be >= 0, got {start}")
    if n < 1:
        raise ValueError(f"--n must be >= 1, got {n}")
    if start >= len(data):
        raise ValueError(
            f"--start {start} is past the end of the dataset ({len(data)} examples)"
        )
    return data[start: start + n]


def parse_modes(text: str, modes=("full", "naive", "cacheblend", "prophetkv")) -> list[str]:
    """Split ``--modes`` on commas and refuse empty entries, unknown or repeated names."""
    chosen = [m.strip() for m in text.split(",")]
    if not any(chosen):
        raise ValueError("--modes must name at least one mode")
    if any(not m for m in chosen):
        raise ValueError("--modes has an empty entry")
    unknown = [m for m in chosen if m not in modes]
    if unknown:
        raise ValueError(f"unknown mode(s) {', '.join(unknown)}; choose from {', '.join(modes)}")
    repeated = sorted({m for m in chosen if chosen.count(m) > 1})
    if repeated:
        raise ValueError(f"--modes lists {', '.join(repeated)} more than once")
    return chosen
