"""Tests for bench/common.py (prompt layout, normalisation, F1, EM)."""

import sys
import unittest
from pathlib import Path
from types import SimpleNamespace

import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from bench import common  # noqa: E402


class FakeTok:
    """Character-id tokenizer: one id per character, deterministic."""

    def __call__(self, text, add_special_tokens=False):
        return SimpleNamespace(input_ids=[ord(c) for c in text])


class FakeChatTok:
    """Character-id tokenizer with a fake ChatML-style chat template."""

    def apply_chat_template(self, messages, add_generation_prompt=False, tokenize=False):
        out = "".join(f"<|{m['role']}|>{m['content']}<|end|>" for m in messages)
        if add_generation_prompt:
            out += "<|assistant|>"
        return out

    def __call__(self, text, add_special_tokens=False, return_offsets_mapping=False):
        ids = [ord(c) for c in text]
        if return_offsets_mapping:
            return SimpleNamespace(input_ids=ids,
                                   offset_mapping=[(i, i + 1) for i in range(len(text))])
        return SimpleNamespace(input_ids=ids)


class PairChatTok(FakeChatTok):
    """Chat template as above, but tokens are 2-character slices, so a token
    can straddle a piece boundary."""

    def __call__(self, text, add_special_tokens=False, return_offsets_mapping=False):
        spans = [(i, min(i + 2, len(text))) for i in range(0, len(text), 2)]
        ids = [ord(text[a]) * 1000 + ord(text[b - 1]) for a, b in spans]
        if return_offsets_mapping:
            return SimpleNamespace(input_ids=ids, offset_mapping=spans)
        return SimpleNamespace(input_ids=ids)


class TestChatExampleTokens(unittest.TestCase):
    EX = {
        "question": "What is X",
        "answers": ["x"],
        "ctxs": [{"title": "T1", "text": "body one"}, {"title": "T2", "text": "two"}],
    }

    def _full(self, tok):
        chunks = common.chunk_texts(self.EX)
        msgs = [
            {"role": "system", "content": common.CHAT_SYSTEM_PROMPT},
            {"role": "user", "content": "Passages:\n" + "".join(chunks) + "\nQuestion: what is X?"},
        ]
        text = tok.apply_chat_template(msgs, add_generation_prompt=True, tokenize=False)
        return text, tok(text, add_special_tokens=False, return_offsets_mapping=True)

    def test_char_tokenizer_pieces_reconstruct_the_template(self):
        tok = FakeChatTok()
        text, enc = self._full(tok)
        prefix, chunks, query = common.build_chat_example_tokens(self.EX, tok)
        joined = torch.cat([prefix, *chunks, query]).tolist()
        self.assertEqual(joined, enc.input_ids)  # exact partition of the template
        self.assertEqual("".join(map(chr, prefix.tolist())), text[:text.index("T1\n\nbody one\n\n")])
        self.assertEqual("".join(map(chr, chunks[0].tolist())), "T1\n\nbody one\n\n")
        self.assertEqual("".join(map(chr, chunks[1].tolist())), "T2\n\ntwo\n\n")
        self.assertTrue("".join(map(chr, query.tolist())).endswith("<|assistant|>"))
        self.assertIn("Question: what is X?", "".join(map(chr, query.tolist())))

    def test_straddling_token_stays_in_previous_piece(self):
        tok = PairChatTok()
        text, enc = self._full(tok)
        prefix, chunks, query = common.build_chat_example_tokens(self.EX, tok)
        joined = torch.cat([prefix, *chunks, query]).tolist()
        self.assertEqual(joined, enc.input_ids)
        # every chunk piece is non-empty and the pieces are a pure partition
        self.assertEqual(len(chunks), 2)
        self.assertGreater(prefix.numel(), 0)
        self.assertGreater(query.numel(), 0)
        # the last token of the prefix starts before the chunk start character
        chunk0_start = text.index("T1\n\nbody one\n\n")
        starts = [o[0] for o in enc.offset_mapping]
        self.assertLessEqual(starts[prefix.numel() - 1], chunk0_start)
        self.assertGreaterEqual(starts[prefix.numel()], chunk0_start)


class TestCommon(unittest.TestCase):
    def test_normalize_question(self):
        self.assertEqual(common.normalize_question("What is X"), "what is X?")
        self.assertEqual(common.normalize_question("What is X?"), "what is X?")
        self.assertEqual(common.normalize_question("who?"), "who?")

    def test_chunk_texts_format(self):
        ex = {"ctxs": [{"title": "T1", "text": "body one"}, {"title": "T2", "text": "two"}]}
        self.assertEqual(common.chunk_texts(ex), ["T1\n\nbody one\n\n", "T2\n\ntwo\n\n"])

    def test_build_example_tokens_layout(self):
        ex = {
            "question": "What is X",
            "answers": ["x"],
            "ctxs": [{"title": "T1", "text": "body one"}, {"title": "T2", "text": "two"}],
        }
        prefix, chunks, query = common.build_example_tokens(ex, FakeTok())
        self.assertEqual(prefix.dtype, torch.long)
        self.assertEqual(prefix.tolist(), [ord(c) for c in common.PREFIX_PROMPT])
        self.assertEqual(chunks[0].tolist(), [ord(c) for c in "T1\n\nbody one\n\n"])
        self.assertEqual(chunks[1].tolist(), [ord(c) for c in "T2\n\ntwo\n\n"])
        expect_q = f"{common.QUERY_PROMPT}what is X?\nAnswer:"
        self.assertEqual(query.tolist(), [ord(c) for c in expect_q])

    def test_normalize_answer(self):
        self.assertEqual(common.normalize_answer("The  a  CAT!"), "cat")
        self.assertEqual(common.normalize_answer("  An apple, and a pear. "), "apple and pear")
        self.assertEqual(common.normalize_answer(""), "")

    def test_f1_score(self):
        self.assertEqual(common.f1_score("foo bar", "foo bar"), 1.0)
        self.assertAlmostEqual(common.f1_score("foo bar", "foo baz"), 0.5)
        self.assertEqual(common.f1_score("the cat sat", "cat sat"), 1.0)
        self.assertEqual(common.f1_score("", ""), 1.0)
        self.assertEqual(common.f1_score("x", ""), 0.0)
        self.assertEqual(common.f1_score("", "x"), 0.0)
        self.assertEqual(common.f1_score("x", "y z"), 0.0)

    def test_best_f1_and_exact_match_flat_and_nested(self):
        answers = [["foo bar", "baz"], "qux"]
        self.assertEqual(common.best_f1("baz", answers), 1.0)
        self.assertEqual(common.best_f1("qux", answers), 1.0)
        # max over the golds: "foo bar" (0.8) beats "baz" (0.5) and "qux" (0.0)
        self.assertAlmostEqual(common.best_f1("foo bar baz", answers), 0.8)
        self.assertEqual(common.best_f1("x", []), 0.0)
        self.assertTrue(common.exact_match("The Qux!", answers))
        self.assertFalse(common.exact_match("nope", answers))

    def test_first_line(self):
        self.assertEqual(common.first_line("  hello\nworld "), "hello")
        self.assertEqual(common.first_line(""), "")
        self.assertEqual(common.first_line("   \n  "), "")
        self.assertEqual(common.first_line("one line"), "one line")


if __name__ == "__main__":
    unittest.main()
