"""bench/parity_subsets.py: registered secondary subset analyses."""

import contextlib
import io
import json
import pathlib
import tempfile
import unittest

from bench import parity_subsets as ps
from tests.test_parity import make_run


def small_dataset(n=60):
    data = []
    for i in range(n):
        if i < 5:
            data.append({"answers": ["yes"], "question": f"Question {i}?", "supporting_chunks": 1})
        elif i < 10:
            data.append({"answers": ["Paris"], "question": f"Which city is Paris in? Q{i}",
                         "supporting_chunks": 1})
        elif i < 20:
            data.append({"answers": ["1969"], "question": f"What year? Q{i}", "supporting_chunks": 1})
        else:
            data.append({"answers": ["1969"], "question": f"What year? Q{i}", "supporting_chunks": 2})
    return data


class TestFlags(unittest.TestCase):
    def test_flags_use_normalised_answers(self):
        data = [
            {"answers": ["The Eiffel Tower"], "question": "Where is the eiffel tower?", "supporting_chunks": 2},
            {"answers": ["yes"], "question": "Is it yes?", "supporting_chunks": 1},
            {"answers": ["1969"], "question": "What year?", "supporting_chunks": 2},
        ]
        f = ps.question_flags(data)
        self.assertEqual([x["index"] for x in f], [0, 1, 2])
        self.assertEqual([x["answer_in_question"] for x in f], [True, False, False])
        self.assertEqual([x["yes_no"] for x in f], [False, True, False])
        self.assertEqual([x["cross_chunk"] for x in f], [True, False, True])
        self.assertEqual(ps.question_flags(small_dataset())[7]["answer_in_question"], True)
        self.assertEqual(ps.question_flags(small_dataset())[25]["cross_chunk"], True)


class TestAnalyzeSubsets(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.d = pathlib.Path(self.tmp.name)
        self.addCleanup(self.tmp.cleanup)
        self.data = small_dataset()
        flags = ps.question_flags(self.data)
        full = [1.0] * 60
        mode = []
        for f in flags:
            mode.append(0.0 if f["yes_no"] else 0.5 if f["answer_in_question"] else 1.0)
        self.run = make_run(self.d / "a.json", range(60), mode, full)
        self.settings = {"a": __import__("bench.parity", fromlist=["parity"]).load_setting([self.run],
                                                                                          "prophetkv", "full")}

    def test_subsets_and_counts(self):
        out = ps.analyze_subsets(self.settings, ps.question_flags(self.data), margin=0.02, n_boot=100)
        self.assertEqual(list(out), list(ps.SUBSETS))
        self.assertEqual(out["all"]["n_questions"], 60)
        self.assertEqual(out["exclude_yesno_in_question"]["n_questions"], 50)
        self.assertEqual(out["cross_chunk"]["n_questions"], 40)
        self.assertAlmostEqual(out["all"]["primary"]["mean"], -0.125 / 1.0 * 1.0)  # (-5 - 2.5) / 60
        self.assertAlmostEqual(out["exclude_yesno_in_question"]["primary"]["mean"], 0.0)
        self.assertTrue(out["exclude_yesno_in_question"]["h1"]["holds"])
        self.assertFalse(out["all"]["h1"]["holds"])
        self.assertEqual(out["all"]["settings"]["a"]["n"], 60)
        self.assertEqual(out["exclude_yesno_in_question"]["settings"]["a"]["n"], 50)

    def test_missing_question_index_is_refused(self):
        flags = ps.question_flags(self.data)[:50]
        with self.assertRaisesRegex(ValueError, "not in the dataset"):
            ps.analyze_subsets(self.settings, flags, margin=0.02, n_boot=50)
        with self.assertRaisesRegex(ValueError, "index order"):
            ps.analyze_subsets(self.settings, list(reversed(ps.question_flags(self.data))), n_boot=50)

    def test_cli_writes_the_result(self):
        ds = self.d / "data.json"
        ds.write_text(json.dumps(self.data))
        out = self.d / "subsets.json"
        with contextlib.redirect_stdout(io.StringIO()) as buf:
            ps.main(["--dataset", str(ds), "--setting", f"a={self.run}", "--bootstrap", "100", "--out", str(out)])
        res = json.loads(out.read_text())
        self.assertEqual(res["mode"], "prophetkv")
        self.assertEqual(res["subsets"]["cross_chunk"]["n_questions"], 40)
        self.assertIn("exclude_yesno_in_question", buf.getvalue())
        with self.assertRaises(SystemExit):
            ps.main(["--dataset", str(ds), "--setting", "nofile"])
        short = self.d / "short.json"
        short.write_text(json.dumps(self.data[:10]))
        with self.assertRaises(SystemExit):
            ps.main(["--dataset", str(short), "--setting", f"a={self.run}", "--bootstrap", "50"])


if __name__ == "__main__":
    unittest.main()
