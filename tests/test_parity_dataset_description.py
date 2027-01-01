"""bench/parity_padding_check.py and the stored dataset description."""

import json
import pathlib
import unittest

from bench import make_hotpot_long as mh
from bench import parity_padding_check as ppc
from tests.test_make_hotpot_long import records, words

ROOT = pathlib.Path(__file__).resolve().parents[1]
DESCRIPTION = ROOT / "bench" / "results" / "parity_dataset_description.json"


class TestFunctions(unittest.TestCase):
    def test_answer_stats_use_normalised_answers(self):
        data = [
            {"answers": ["yes"], "question": "Is it yes?"},
            {"answers": ["The Eiffel Tower"], "question": "Where is the eiffel tower?"},
            {"answers": ["Eiffel"], "question": "the Eiffel tower is where?"},
            {"answers": ["1969"], "question": "What year?"},
            {"answers": ["one two three four five six"], "question": "Count?"},
        ]
        st = ppc.answer_stats(data)
        self.assertEqual(st["yes_no"], 1)
        self.assertEqual(st["in_question_raw"], 1)          # "Eiffel" in the question, exact
        self.assertEqual(st["in_question_lowercase"], 2)    # + "The Eiffel Tower"
        self.assertEqual(st["in_question_normalised"], 2)   # + "the Eiffel tower ..."; "eiffel tower" normalised
        self.assertEqual(st["over_5_words"], 1)

    def test_size_stats_count_chunks_over_the_limit(self):
        data = [
            {"ctxs": [{"title": "A", "text": "xxxx"}, {"title": "B", "text": "yyyyyyyy"}],
             "passage_tokens": 10, "n_paragraphs": 2},
            {"ctxs": [{"title": "C", "text": "zz"}], "passage_tokens": 20, "n_paragraphs": 1},
        ]
        st = ppc.size_stats(data, len, chunk_tokens=9)
        self.assertEqual(st["chunks"], 3)
        # chunk text = title + "\n\n" + text + "\n\n": len 8, 13, 7 -> one over 9
        self.assertEqual(st["chunks_over_limit"], {"count": 1, "questions": 1, "max_tokens": 13})
        self.assertEqual(st["passage_tokens"], {"min": 10, "median": 20, "max": 20})

    def test_supporting_rank_reconstructs_the_builder_context(self):
        recs = records(n=6, paras=3, words_each=20)
        recs[0]["question"] = "which creature is a striped equine zebra?"
        recs[1]["context"]["sentences"][0] = ["the zebra is a striped equine creature of africa " + "w " * 12]
        recs[1]["context"]["title"][0] = "Zebra"
        recs = recs[:2]
        data = mh.build(recs, words, n=1, seed=1, context_tokens=110, chunk_tokens=60)
        st = ppc.supporting_rank_stats(data, recs, words, n_questions=1, context_tokens=110)
        self.assertEqual(st["reconstruction_mismatches"], 0)
        self.assertEqual(st["supporting_in_context"], 2)
        self.assertEqual(len(st["ranks"]), 2)
        # the zebra padding shares the question's words and can outrank a supporting paragraph
        self.assertLessEqual(min(st["ranks"]), 3)


class TestStoredDescription(unittest.TestCase):
    def test_stored_numbers_match_parity_md(self):
        d = json.loads(DESCRIPTION.read_text())
        self.assertEqual(d["n_questions"], 1500)
        self.assertEqual(d["chunks_over_limit"], {"count": 112, "questions": 107, "max_tokens": 1992})
        self.assertEqual(d["supporting_chunks"], {"one": 104, "several": 1396})
        self.assertEqual(d["answers"], {"yes_no": 97, "in_question_raw": 113, "in_question_lowercase": 116,
                                        "in_question_normalised": 123, "over_5_words": 66})
        self.assertEqual(d["passage_tokens"], {"min": 5800, "median": 5871, "max": 6588})
        self.assertEqual(d["chunks_per_question"], {"min": 10, "median": 14, "max": 16})
        self.assertEqual(d["paragraphs_per_question"], {"min": 25, "median": 43, "max": 70})
        self.assertEqual((d["supporting_bm25_rank"]["median_rank"], d["supporting_bm25_rank"]["top3"]), (2, 31))
        self.assertEqual(d["supporting_bm25_rank"]["reconstruction_mismatches"], 0)
        text = " ".join((ROOT / "docs" / "PARITY.md").read_text().split())
        for s in ("112 chunks in 107 questions, max 1,992 tokens", "median 5,871 passage tokens [5,800, 6,588], median 14 chunks [10, 16], median 43 paragraphs [25, 70]",
                  "97 answers are yes/no", "123 other answers appear in the question",
                  "exact case-sensitive substring 113, lower-case 116", "66 answers are longer than 5 words",
                  "median rank 2, with 31 of 50 in the top 3"):
            self.assertIn(s, text)


if __name__ == "__main__":
    unittest.main()
