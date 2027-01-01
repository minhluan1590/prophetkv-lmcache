"""bench/make_hotpot_long.py: the long-context HotpotQA builder (synthetic records)."""

import contextlib
import io
import json
import pathlib
import tempfile
import unittest

from bench import make_hotpot_long as mh


def words(s: str) -> int:
    return len(s.split())


def records(n=30, paras=4, words_each=10):
    out = []
    for i in range(n):
        titles = [f"T{i}-{j}" for j in range(paras)]
        sents = [[f"record {i} para {j} " + "w " * (words_each - 4)] for j in range(paras)]
        out.append({"id": f"q{i:03d}", "question": f"question {i}?", "answer": f"a{i}",
                    "context": {"title": titles, "sentences": sents},
                    "supporting_facts": {"title": titles[:2], "sent_id": [0, 0]}})
    return out


class TestBuild(unittest.TestCase):
    def test_contents_and_limits(self):
        recs = records()
        data = mh.build(recs, words, n=5, seed=3, context_tokens=200, chunk_tokens=40)
        self.assertEqual(len(data), 5)
        chosen = {d["id"] for d in data}
        by_id = {r["id"]: r for r in recs}
        for d in data:
            joined = " ".join(c["title"] + "\n\n" + c["text"] for c in d["ctxs"])
            own = [t for t, _ in mh.paragraphs(by_id[d["id"]])]
            for t in own:
                self.assertIn(t, joined)
            self.assertEqual(d["answers"], [by_id[d["id"]]["answer"]])
            self.assertGreaterEqual(d["passage_tokens"], 200)
            self.assertEqual(d["supporting_titles"], sorted(own[:2]))
            for c in d["ctxs"]:
                self.assertLessEqual(words(mh.block(c["title"], c["text"])), 40)
            # distractors come only from records outside the sample
            for other in chosen - {d["id"]}:
                self.assertNotIn(by_id[other]["context"]["title"][0] + "\n", joined)
        self.assertEqual(data, mh.build(recs, words, n=5, seed=3, context_tokens=200, chunk_tokens=40))
        self.assertNotEqual([d["id"] for d in data],
                            [d["id"] for d in mh.build(recs, words, n=5, seed=4, context_tokens=200, chunk_tokens=40)])

    def test_pack_keeps_a_long_paragraph_alone(self):
        chunks = mh.pack([("A", "x " * 50), ("B", "y"), ("C", "z")], words, chunk_tokens=10)
        self.assertEqual([c["title"] for c in chunks], ["A", "B"])
        self.assertEqual(chunks[1]["text"], "y\n\nC\n\nz")

    def test_validation(self):
        with self.assertRaisesRegex(ValueError, "distractors"):
            mh.build(records(3), words, n=3, seed=0, context_tokens=10, chunk_tokens=10)
        with self.assertRaisesRegex(ValueError, "exhausted"):
            mh.build(records(3), words, n=1, seed=0, context_tokens=10**6, chunk_tokens=50)
        with self.assertRaisesRegex(ValueError, "unique"):
            mh.build(records(3) + records(1), words, n=1, seed=0, context_tokens=10, chunk_tokens=10)
        with self.assertRaises(ValueError):
            mh.build(records(3), words, n=0, seed=0, context_tokens=10, chunk_tokens=10)

    def test_json_source(self):
        with tempfile.TemporaryDirectory() as tmp:
            src = pathlib.Path(tmp) / "r.json"
            src.write_text(json.dumps(records(4)))
            self.assertEqual(mh.load_records(str(src))[0]["id"], "q000")

    def test_cli_defaults(self):
        a = mh.parse_args(["--source", "s.parquet", "--out", "o.json"])
        self.assertEqual((a.n, a.seed, a.context_tokens, a.chunk_tokens), (1500, mh.DEFAULT_SEED, 5800, 512))
        with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
            mh.parse_args(["--out", "o.json"])


class TestBM25(unittest.TestCase):
    def test_ranks_matching_documents_first_and_ties_by_index(self):
        idx = mh.BM25(["alpha beta gamma", "delta epsilon", "zebra question answer", "beta gamma delta"])
        self.assertEqual(idx.top("where is the zebra?", 1), [2])
        # no known term: pool order; ties broken by document index
        self.assertEqual(idx.top("zzzz", 4), [0, 1, 2, 3])
        self.assertEqual(idx.top("where is the zebra?", 4)[0], 2)
        with self.assertRaises(ValueError):
            mh.BM25([])

    def test_build_pads_with_bm25_matches(self):
        recs = records(n=6, paras=3, words_each=20)
        recs[0]["question"] = "which creature is a striped equine zebra?"
        recs[1]["context"]["sentences"][0] = ["the zebra is a striped equine creature of africa " + "w " * 12]
        recs[1]["context"]["title"][0] = "Zebra"
        # seed 1 samples q000, so q001's zebra paragraph is in the distractor pool
        recs = recs[:2]
        data = mh.build(recs, words, n=1, seed=1, context_tokens=110, chunk_tokens=60)
        self.assertEqual(data[0]["id"], "q000")
        joined = " ".join(c["title"] + "\n" + c["text"] for c in data[0]["ctxs"])
        self.assertIn("Zebra", joined)
        self.assertIn(data[0]["supporting_chunks"], (1, 2))
        for t in data[0]["supporting_titles"]:
            self.assertIn(t, joined)


if __name__ == "__main__":
    unittest.main()
