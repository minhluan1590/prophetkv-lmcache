"""CPU tests for bench/sweep_report.py (build + summary of one sweep setting)."""

import io
import json
import pathlib
import shutil
import tempfile
import unittest
from contextlib import redirect_stdout

from bench import sweep_report, sweep_settings
from bench.sweep_report import build, main, summarise, table_markdown

ROOT = pathlib.Path(__file__).resolve().parents[1]
RES = ROOT / "bench" / "results"
FINDINGS = (ROOT / "docs" / "FINDINGS.md").read_text()


def _run(argv):
    buf = io.StringIO()
    with redirect_stdout(buf):
        rc = main(argv)
    return rc, buf.getvalue()


class TestSummary(unittest.TestCase):
    def setUp(self):
        self.s = sweep_settings.BY_KEY["wikimqa_1.5b_chat"]
        self.d = summarise(self.s)

    def test_known_values(self):
        self.assertEqual(self.d["n"], 150)
        self.assertEqual(round(self.d["ref_full"], 4), 0.2758)
        self.assertEqual(self.d["identity"], 150)
        self.assertEqual(self.d["reproduced"], {"cacheblend": 150, "prophetkv": 150})
        self.assertEqual([round(c["mean"], 4) for c in self.d["pkv_cb"]],
                         [0.0098, -0.0237, 0.0042, -0.0403])
        self.assertEqual([round(x, 4) for x in self.d["f1_seq"]["cacheblend"]],
                         [0.2323, 0.2481, 0.2648, 0.3038])
        g = self.d["gain"]["cacheblend"]
        self.assertEqual((round(g["mean"], 4), round(g["t"], 2)), (0.0715, 3.31))
        pw = self.d["power"]
        self.assertEqual((pw["rows"], pw["live"], pw["all_below_mde"]), (13, 12, True))
        self.assertEqual((round(pw["se"][0], 3), round(pw["se"][1], 3)), (0.017, 0.027))
        h = self.d["holm"]
        self.assertEqual((len(h["rows"]), h["nominal"], h["any_below_005"]), (8, [], False))
        self.assertEqual((h["smallest"]["vs_full_p"], h["smallest"]["holm_p"]), (0.052, 0.416))
        self.assertEqual([x["pairs"]["full-prophetkv"]["same"] for x in self.d["agreement"]],
                         [71, 86, 88, 112, 150])

    def test_printed_summary(self):
        rc, out = _run(["wikimqa_1.5b_chat"])
        self.assertEqual(rc, 0)
        self.assertIn("identity at p = 1.0: 150/150", out)
        self.assertIn("0.1: +0.0098 (t 0.40, p 0.69; 13/10/127)", out)
        self.assertIn("F1 CacheBlend  0.2323 0.2481 0.2648 0.3038 p 0.1-0.5 monotone=True "
                      "gain +0.0715 t 3.31 p 0.001 = 3.31 SE", out)
        self.assertIn("smallest raw 0.052 (ProphetKV p=0.2) \u2192 Holm 0.416", out)
        self.assertIn("| WikiMQA chat | 0.5 | 97 | 112 | 93 |", out)


class TestTableMatchesFindings(unittest.TestCase):
    def test_every_registered_table_is_verbatim_in_findings(self):
        """The tool's table rows are exactly the rows of docs/FINDINGS.md."""
        for s in sweep_settings.SETTINGS:
            rows = json.loads((RES / s.table).read_text())["rows"]
            md = table_markdown(s, rows, summarise(s)["ref_full"])
            title, *lines = md.splitlines()
            self.assertIn(title, FINDINGS, s.key)
            body = [l for l in lines if l.startswith("|")]
            header, sep, *data = body
            # one header per registered sweep table
            self.assertEqual(FINDINGS.count(header), len(sweep_settings.SETTINGS), s.key)
            self.assertEqual(FINDINGS.count(sep), len(sweep_settings.SETTINGS), s.key)
            for line in data:
                self.assertEqual(FINDINGS.count(line), 1, (s.key, line))
            self.assertEqual(len([l for l in body if l.startswith("| 0.1 ")]), 2)

    def test_agreement_rows_are_verbatim_in_findings(self):
        for s in sweep_settings.SETTINGS:
            for st in json.loads((RES / s.agreement).read_text())["settings"]:
                pr = st["pairs"]
                cb = pr.get("full-cacheblend", {}).get("same", "\u2013")
                cp = pr.get("cacheblend-prophetkv", {}).get("same", "\u2013")
                row = (f"| {s.label} | {st['p']} | {cb} | "
                       f"{pr['full-prophetkv']['same']} | {cp} |")
                self.assertEqual(FINDINGS.count(row), 1, (s.key, row))


class TestBuild(unittest.TestCase):
    def test_build_reproduces_the_stored_artifacts(self):
        s = sweep_settings.BY_KEY["wikimqa_1.5b_chat"]
        with tempfile.TemporaryDirectory() as d:
            tmp = pathlib.Path(d)
            for f in s.sweep_files() + [s.reference]:
                shutil.copy(RES / f, tmp / f)
            old = sweep_report.RES
            sweep_report.RES = str(tmp) + "/"
            try:
                written = build(s)
            finally:
                sweep_report.RES = old
            self.assertEqual([pathlib.Path(w).name for w in written],
                             [s.table, s.power, s.holm, s.agreement])

            def canon(obj):
                """drop path strings that depend on the directory"""
                if isinstance(obj, dict):
                    return {k: canon(v) for k, v in obj.items()
                            if k not in ("files", "file", "reference", "table", "tables")}
                if isinstance(obj, list):
                    return [canon(v) for v in obj]
                return obj

            for name in written:
                new = json.loads(pathlib.Path(name).read_text())
                old_json = json.loads((RES / pathlib.Path(name).name).read_text())
                # the grouped Holm file holds three settings; compare this one's family
                if pathlib.Path(name).name == s.holm:
                    key = str(tmp) + "/" + s.table
                    new = {"settings": [x for x in new["settings"]
                                        if pathlib.Path(x["table"]).name == s.table]}
                    old_json = {"settings": [x for x in old_json["settings"]
                                             if pathlib.Path(x["table"]).name == s.table]}
                    self.assertIn(key, [x["table"] for x in json.loads(
                        pathlib.Path(name).read_text())["settings"]])
                self.assertEqual(canon(new), canon(old_json), name)

    def test_build_refuses_when_an_input_is_missing(self):
        fake = sweep_settings.Setting("fake", "Fake", "1.5b", "musique", "raw",
                                      "nope_sweep_p{}.json", "nope_ref.json",
                                      "nope_table.json", "nope_power.json", "nope_holm.json",
                                      "nope_agreement.json")
        old = dict(sweep_settings.BY_KEY)
        sweep_settings.BY_KEY["fake"] = fake
        try:
            with self.assertRaises(SystemExit) as cm:
                main(["fake", "--build"])
        finally:
            sweep_settings.BY_KEY.clear()
            sweep_settings.BY_KEY.update(old)
        self.assertIn("missing inputs", str(cm.exception))

    def test_unknown_key_exits(self):
        with self.assertRaises(SystemExit) as cm:
            main(["no_such_setting"])
        self.assertIn("unknown setting", str(cm.exception))


if __name__ == "__main__":
    unittest.main()
