"""CPU tests for bench/multiplicity.py (Holm adjustment of sweep table p-values)."""

import io
import json
import pathlib
import tempfile
import unittest
from contextlib import redirect_stdout

from bench.multiplicity import adjust_rows, main, print_markdown


def _row(p, mode, pval):
    return {"p": p, "mode": mode, "vs_full_p": pval}


class TestAdjustRows(unittest.TestCase):
    def test_known_adjustment_in_table_order(self):
        rows = [_row(0.1, "cacheblend", 0.04), _row(0.1, "prophetkv", 0.01),
                _row(1.0, "prophetkv", None)]
        out = adjust_rows(rows)
        # family = the two real p-values: 0.01 -> 2*0.01 = 0.02; 0.04 -> 0.04
        self.assertEqual(out[0]["holm_p"], 0.04)
        self.assertEqual(out[1]["holm_p"], 0.02)
        self.assertIsNone(out[2]["holm_p"])
        self.assertEqual([r["p"] for r in out], [0.1, 0.1, 1.0])
        self.assertEqual([r["mode"] for r in out], ["cacheblend", "prophetkv", "prophetkv"])

    def test_holm_p_never_below_raw_p(self):
        rows = [_row(0.1, "cacheblend", 0.096), _row(0.1, "prophetkv", 0.216),
                _row(0.2, "cacheblend", 0.018), _row(0.2, "prophetkv", 0.224)]
        out = adjust_rows(rows)
        for r in out:
            self.assertGreaterEqual(r["holm_p"], r["vs_full_p"])
            self.assertLessEqual(r["holm_p"], 1.0)

    def test_raw_p_is_rounded_like_holm_p(self):
        # a 6-decimal raw p must not leave holm_p below it after rounding
        rows = [_row(0.1, "cacheblend", 0.123456)]
        out = adjust_rows(rows)
        self.assertEqual(out[0]["vs_full_p"], 0.1235)
        self.assertEqual(out[0]["holm_p"], 0.1235)
        self.assertGreaterEqual(out[0]["holm_p"], out[0]["vs_full_p"])

    def test_tied_raw_p_values_get_the_same_adjusted_p(self):
        rows = [_row(0.1, "cacheblend", 0.01), _row(0.1, "prophetkv", 0.01),
                _row(0.2, "cacheblend", 0.01), _row(0.2, "prophetkv", 0.5)]
        out = adjust_rows(rows)
        self.assertEqual([r["holm_p"] for r in out], [0.04, 0.04, 0.04, 0.5])

    def test_print_markdown(self):
        rows = [_row(0.1, "cacheblend", 0.018), _row(0.2, "prophetkv", 0.2),
                _row(1.0, "prophetkv", None)]
        settings = [{"table": "bench/results/sweep_x.json", "rows": adjust_rows(rows)}]
        buf = io.StringIO()
        with redirect_stdout(buf):
            print_markdown(settings)
        lines = buf.getvalue().splitlines()
        self.assertEqual(lines[0], "| table | p | mode | p (raw) | Holm p |")
        # family of 2: 0.018 -> 0.036; 0.2 -> 0.2 (step-down max stays 0.2)
        self.assertEqual(lines[2], "| sweep_x.json | 0.1 | cacheblend | 0.0180 | 0.0360 |")
        self.assertEqual(lines[3], "| sweep_x.json | 0.2 | prophetkv | 0.2000 | 0.2000 |")
        self.assertEqual(lines[4], "| sweep_x.json | 1.0 | prophetkv | - | - |")

    def test_cli_writes_json(self):
        with tempfile.TemporaryDirectory() as d:
            t = pathlib.Path(d) / "table.json"
            out = pathlib.Path(d) / "holm.json"
            t.write_text(json.dumps({"rows": [
                _row(0.1, "cacheblend", 0.04), _row(0.1, "prophetkv", 0.01)]}))
            with redirect_stdout(io.StringIO()):
                rc = main([str(t), "--out", str(out)])
            self.assertEqual(rc, 0)
            j = json.loads(out.read_text())
            self.assertEqual(j["tables"], [str(t)])
            self.assertEqual(len(j["settings"]), 1)
            self.assertEqual(j["settings"][0]["rows"][1]["holm_p"], 0.02)


if __name__ == "__main__":
    unittest.main()
