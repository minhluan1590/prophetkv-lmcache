"""CPU tests for bench/sweep_table.py."""

import io
import json
import pathlib
import tempfile
import unittest
from contextlib import redirect_stdout

from bench.sweep_table import build_table, main, print_markdown, summarize_file


def _ex(f1_full, f1_cb=None, f1_pkv=None, sel=10):
    modes = {"full": {"f1": f1_full, "em": 1.0 if f1_full > 0.5 else 0.0}}
    if f1_cb is not None:
        modes["cacheblend"] = {"f1": f1_cb, "em": 0.0, "selected": sel}
    if f1_pkv is not None:
        modes["prophetkv"] = {"f1": f1_pkv, "em": 0.0, "selected": sel}
    return {"modes": modes}


class TestSummarize(unittest.TestCase):
    def test_rows_per_mode_present(self):
        data = {"p": 0.2, "examples": [
            _ex(0.5, 0.4, 0.6, sel=10), _ex(0.3, 0.2, 0.4, sel=20)]}
        rows = summarize_file(data)
        self.assertEqual([r["mode"] for r in rows], ["cacheblend", "prophetkv"])
        cb = rows[0]
        self.assertEqual(cb["n"], 2)
        self.assertAlmostEqual(cb["f1"], 0.3)
        self.assertEqual(cb["selected"], 15.0)
        self.assertNotIn("vs_full_df1", cb)

    def test_vs_full_when_reference_given(self):
        ref = [_ex(0.5), _ex(0.3)]
        data = {"p": 0.2, "examples": [_ex(0.5, 0.6, None), _ex(0.3, 0.2, None)]}
        rows = summarize_file(data, ref_examples=ref)
        row = rows[0]
        self.assertAlmostEqual(row["vs_full_df1"], 0.0)  # (+0.1 - 0.1) / 2
        self.assertIn("vs_full_p", row)

    def test_p1_only_prophetkv(self):
        data = {"p": 1.0, "examples": [_ex(0.5, f1_pkv=0.5, sel=100)]}
        rows = summarize_file(data)
        self.assertEqual([r["mode"] for r in rows], ["prophetkv"])


class TestTableAndCLI(unittest.TestCase):
    def test_build_table_sorted_by_p(self):
        files = [
            {"p": 0.5, "examples": [_ex(0.5, 0.4, 0.45)]},
            {"p": 0.1, "examples": [_ex(0.5, 0.5, 0.48)]},
        ]
        rows = build_table(files)
        ps = [r["p"] for r in rows]
        self.assertEqual(ps, [0.1, 0.1, 0.5, 0.5])

    def test_print_markdown(self):
        rows = build_table([
            {"p": 0.2, "examples": [_ex(0.5, 0.4, 0.6)]},
            {"p": 1.0, "examples": [_ex(0.5, f1_pkv=0.5, sel=100)]},
        ], ref_data={"examples": [_ex(0.5)]})
        buf = io.StringIO()
        with redirect_stdout(buf):
            print_markdown(rows)
        out = buf.getvalue()
        self.assertIn("| p | mode | mean selected | F1 | EM |", out)
        self.assertIn("| 0.2 | cacheblend | 10 | 0.4000 | 0.0000 |", out)
        self.assertIn("| 1.0 | prophetkv | 100 | 0.5000 | 0.0000 |", out)

    def test_main_writes_json(self):
        with tempfile.TemporaryDirectory() as d:
            p1 = pathlib.Path(d) / "a.json"
            p2 = pathlib.Path(d) / "b.json"
            ref = pathlib.Path(d) / "ref.json"
            out = pathlib.Path(d) / "table.json"
            p1.write_text(json.dumps({"p": 0.1, "examples": [_ex(0.5, 0.4, 0.45)]}))
            p2.write_text(json.dumps({"p": 0.5, "examples": [_ex(0.5, 0.5, 0.49)]}))
            ref.write_text(json.dumps({"examples": [_ex(0.5)]}))
            with redirect_stdout(io.StringIO()):
                rc = main([str(p1), str(p2), "--reference", str(ref), "--out", str(out), "--n-boot", "50"])
            self.assertEqual(rc, 0)
            t = json.loads(out.read_text())
            self.assertEqual(len(t["rows"]), 4)
            self.assertEqual(t["rows"][0]["p"], 0.1)


if __name__ == "__main__":
    unittest.main()
