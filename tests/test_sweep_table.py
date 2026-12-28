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

    def test_reference_paired_by_index_not_position(self):
        # the reference is shuffled and longer than the sweep, so index pairing
        # (+0.3) and positional pairing (+0.4) give different answers here
        ref = [_ex(0.1), _ex(0.2), _ex(0.9)]
        for r, k in zip(ref, (2, 0, 1)):
            r["index"] = k
        data = {"p": 0.2, "examples": [_ex(0.5, 0.5, None)]}
        data["examples"][0]["index"] = 0
        rows = summarize_file(data, ref_examples=ref)
        # index 0 is the ref row with full 0.2: 0.5 - 0.2 = +0.3 (positional: +0.4)
        self.assertAlmostEqual(rows[0]["vs_full_df1"], 0.3, places=4)
        self.assertEqual(rows[0]["vs_full_unpaired"], 0)

    def test_mixed_index_and_position_is_not_paired_by_index(self):
        # only the reference carries index: pairing falls back to position and
        # never compares an index against a position
        ref = [_ex(0.5), _ex(0.9)]
        ref[0]["index"] = 1
        ref[1]["index"] = 0
        data = {"p": 0.2, "examples": [_ex(0.5, 0.4, None)]}  # no index field
        rows = summarize_file(data, ref_examples=ref)
        # positional: ref_examples[0] = full 0.5 -> -0.1 (index 0 would be 0.9)
        self.assertAlmostEqual(rows[0]["vs_full_df1"], -0.1, places=4)

    def test_duplicate_reference_index_raises(self):
        ref = [_ex(0.5), _ex(0.9)]
        for r in ref:
            r["index"] = 0
        data = {"p": 0.2, "examples": [_ex(0.5, 0.4, None)]}
        data["examples"][0]["index"] = 0
        with self.assertRaises(ValueError):
            summarize_file(data, ref_examples=ref)

    def test_unpaired_examples_are_counted(self):
        ref = [_ex(0.5)]
        ref[0]["index"] = 0
        data = {"p": 0.2, "examples": [_ex(0.5, 0.4, None), _ex(0.5, 0.4, None)]}
        data["examples"][0]["index"] = 0
        data["examples"][1]["index"] = 7
        rows = summarize_file(data, ref_examples=ref)
        self.assertEqual(rows[0]["vs_full_unpaired"], 1)

    def test_selected_all_zero_is_zero_not_none(self):
        data = {"p": 0.2, "examples": [_ex(0.5, 0.4, None, sel=0), _ex(0.5, 0.4, None, sel=0)]}
        rows = summarize_file(data)
        self.assertEqual(rows[0]["selected"], 0.0)

    def test_missing_selected_field_gives_none(self):
        ex = {"modes": {"full": {"f1": 0.5, "em": 0.0},
                        "prophetkv": {"f1": 0.4, "em": 0.0}}}
        rows = summarize_file({"p": 0.2, "examples": [ex]})
        self.assertIsNone(rows[0]["selected"])

    def test_ci_stored_and_n_boot_has_an_effect(self):
        ref = [_ex(0.5), _ex(0.5), _ex(0.5)]
        data = {"p": 0.2, "examples": [_ex(0.5, 0.6, None), _ex(0.5, 0.4, None), _ex(0.5, 0.7, None)]}
        for i in range(3):
            ref[i]["index"] = data["examples"][i]["index"] = i
        r1 = summarize_file(data, ref_examples=ref, n_boot=1)[0]
        r2 = summarize_file(data, ref_examples=ref, n_boot=2000)[0]
        self.assertIn("vs_full_ci_low", r1)
        self.assertEqual(r1["vs_full_ci_low"], r1["vs_full_ci_high"])  # n_boot=1 -> the mean
        self.assertLess(r2["vs_full_ci_low"], r2["vs_full_ci_high"])


class TestTableAndCLI(unittest.TestCase):
    def test_build_table_sorted_by_p(self):
        files = [
            {"p": 0.5, "examples": [_ex(0.5, 0.4, 0.45)]},
            {"p": 0.1, "examples": [_ex(0.5, 0.5, 0.48)]},
        ]
        rows = build_table(files)
        ps = [r["p"] for r in rows]
        self.assertEqual(ps, [0.1, 0.1, 0.5, 0.5])

    def test_duplicate_p_mode_raises(self):
        f = {"p": 0.2, "examples": [_ex(0.5, 0.4, 0.45)]}
        with self.assertRaises(ValueError):
            build_table([f, dict(f)])

    def test_half_up_display(self):
        # selected mean 600.5 -> "601" (half-up, not banker's rounding)
        data = {"p": 0.2, "examples": [_ex(0.5, 0.4, None, sel=600), _ex(0.5, 0.4, None, sel=601)]}
        rows = summarize_file(data)
        self.assertEqual(rows[0]["selected"], 600.5)
        buf = io.StringIO()
        with redirect_stdout(buf):
            print_markdown(rows)
        self.assertIn("| 0.2 | cacheblend | 601 |", buf.getvalue())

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

    def test_print_markdown_ci_column(self):
        rows = build_table([
            {"p": 0.2, "examples": [_ex(0.5, 0.4, 0.6)]},
            {"p": 1.0, "examples": [_ex(0.5, f1_pkv=0.5, sel=100)]},
        ], ref_data={"examples": [_ex(0.5)]})
        buf = io.StringIO()
        with redirect_stdout(buf):
            print_markdown(rows)
        lines = buf.getvalue().splitlines()
        self.assertIn("| ΔF1 95% CI |", lines[0])
        self.assertEqual(lines[1].count("---"), 7)  # seven columns
        self.assertTrue(lines[2].endswith("| -0.1000 (-, -) | [-0.1000, -0.1000] |"))
        self.assertTrue(lines[4].endswith("| +0.0000 (-, -) | [+0.0000, +0.0000] |"))

    def test_print_markdown_ci_column_absent_without_ci_fields(self):
        # a table stored before the CI fields existed must still print cleanly
        rows = build_table([{"p": 0.2, "examples": [_ex(0.5, 0.4, 0.6)]}],
                           ref_data={"examples": [_ex(0.5)]})
        for r in rows:
            for k in ("vs_full_ci_low", "vs_full_ci_high"):
                r.pop(k, None)
        buf = io.StringIO()
        with redirect_stdout(buf):
            print_markdown(rows)
        out = buf.getvalue()
        self.assertNotIn("95% CI", out)
        self.assertIn("ΔF1 vs full (t, p) |", out)

    def test_print_markdown_ci_dash_for_partial_rows(self):
        rows = build_table([{"p": 0.2, "examples": [_ex(0.5, 0.4, None)]}],
                           ref_data={"examples": [_ex(0.5)]})
        rows[0]["vs_full_ci_low"] = None
        buf = io.StringIO()
        with redirect_stdout(buf):
            print_markdown(rows)
        out = buf.getvalue()
        self.assertIn("| ΔF1 95% CI |", out)
        self.assertTrue(out.splitlines()[-1].endswith("| - |"))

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

    def test_missing_file_exits_cleanly(self):
        with self.assertRaises(SystemExit):
            main(["/nonexistent/sweep_*.json"])


if __name__ == "__main__":
    unittest.main()
