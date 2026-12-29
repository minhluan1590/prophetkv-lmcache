"""Tests for bench/cost_vs_timing.py on a small synthetic stored sweep (CPU)."""

import json
import pathlib
import sys
import tempfile
import unittest

ROOT = pathlib.Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from bench import cost_model as cm  # noqa: E402
from bench import cost_vs_timing as cvt  # noqa: E402

MODEL = "Qwen/Qwen2.5-3B-Instruct"


def _make_fixture(tmp: pathlib.Path, L=2, C=100, Q=10, probe_p=(0.02, 0.05, 0.1, 0.2)):
    """Six tiny timing files (time linear in n) and a probe JSON."""
    res = tmp / "results"
    res.mkdir()
    for p in cvt.PS:
        n = cm.top_p_count(C, p)
        d = {
            "model": MODEL, "dataset": "d.json", "n": 1, "start": 0, "p": p,
            "check_layer": 1, "warmups": 1, "repeats": 2, "layout": "raw",
            "softmax_domain": "context", "masked_attention": "auto",
            "torch": "t", "gpu": "g",
            "examples": [{"index": 0, "C": C, "Q": Q, "modes": {}}],
            "summary": {"full": {"mean_ms": 100.0},
                        "cacheblend": {"mean_ms": round(10.0 + 0.5 * n, 2)},
                        "prophetkv": {"mean_ms": round(12.0 + 0.6 * n, 2)}},
        }
        (res / f"timing_3b_n1_p{p:g}.json").write_text(json.dumps(d))
    picks = {"cacheblend": {}, "prophetkv": {}}
    for p in probe_p:
        n = cm.top_p_count(C, p)
        for rule in ("cacheblend", "prophetkv"):
            picks[rule][f"{p:g}"] = {"selected": n, "mean_pos": 30.0}
    probe = {"tool": "bench/mask_position.py", "check_layer": 1, "dataset": "d.json",
             "models": {"3B": {"model": MODEL, "num_layers": L, "examples": [
                 {"index": 0, "layout": "raw", "C": C, "Q": Q, "picks": picks}]}}}
    probe_path = tmp / "probe.json"
    probe_path.write_text(json.dumps(probe))
    return res, probe_path


class TestParseAndFit(unittest.TestCase):
    def test_parse_args_defaults(self):
        a = cvt.parse_args([])
        self.assertEqual(a.model, MODEL)
        self.assertEqual(a.check_layer, 1)
        self.assertTrue(a.probe.endswith("mask_position_musique_n30_p4.json"))
        self.assertEqual(a.out, "")
        a = cvt.parse_args(["--model", "Qwen/Qwen2.5-0.5B-Instruct", "--check-layer", "1",
                            "--out", "x.json"])
        self.assertEqual((a.model, a.check_layer, a.out),
                         ("Qwen/Qwen2.5-0.5B-Instruct", 1, "x.json"))

    def test_fit_line_exact_line_and_errors(self):
        f = cvt.fit_line([1.0, 2.0, 4.0], [5.0, 7.0, 11.0])  # y = 3 + 2x
        self.assertAlmostEqual(f["slope"], 2.0)
        self.assertAlmostEqual(f["intercept"], 3.0)
        self.assertAlmostEqual(f["r2"], 1.0)
        with self.assertRaises(ValueError):
            cvt.fit_line([1.0], [1.0])
        with self.assertRaises(ValueError):
            cvt.fit_line([1.0, 1.0], [1.0, 2.0])
        with self.assertRaises(ValueError):
            cvt.fit_line([1.0, 2.0], [1.0])


class TestBuildSynthetic(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.res, self.probe = _make_fixture(pathlib.Path(self.tmp.name))
        self.r = cvt.build(MODEL, self.res, self.probe, 1)

    def test_metadata_and_points(self):
        r = self.r
        self.assertEqual((r["tool"], r["model"], r["dataset"], r["num_layers"],
                          r["check_layer"], r["C"], r["Q"], r["warmups"], r["repeats"]),
                         ("bench/cost_vs_timing.py", MODEL, "d.json", 2, 1, 100, 10, 1, 2))
        self.assertEqual(r["full"], {"rows": 220, "pairs": 12210})
        self.assertEqual([pt["p"] for pt in r["points"]], list(cvt.PS))
        self.assertEqual([pt["selected"] for pt in r["points"]], [2, 5, 10, 20, 30, 50])
        pt = r["points"][0]  # p = 0.02, n = 2
        self.assertEqual(pt["rows_frac"], {"cacheblend": round(122 / 220, 4),
                                           "prophetkv": round(44 / 220, 4)})
        self.assertEqual(pt["pairs_frac"], {"cacheblend": round(7261 / 12210, 4),
                                            "prophetkv": round(4422 / 12210, 4)})
        self.assertEqual(pt["pairs_frac_pos"], {"cacheblend": round(7222 / 12210, 4),
                                                "prophetkv": round(4344 / 12210, 4)})
        self.assertEqual(pt["mean_pos"], {"cacheblend": 30.0, "prophetkv": 30.0})
        self.assertEqual(pt["time_frac"], {"cacheblend": 0.11, "prophetkv": 0.132})
        # positions exist only where the probe has picks
        self.assertIn("pairs_frac_pos", r["points"][3])
        for pt in r["points"][4:]:
            self.assertNotIn("pairs_frac_pos", pt)
            self.assertNotIn("mean_pos", pt)

    def test_fit_marginal_and_intercept(self):
        r = self.r
        f = r["fit"]["cacheblend"]
        self.assertEqual((f["slope_ms_per_1000"], f["intercept_ms"], f["r2"]),
                         (500.0, 10.0, 1.0))
        f = r["fit"]["prophetkv"]
        self.assertEqual((f["slope_ms_per_1000"], f["intercept_ms"], f["r2"]),
                         (600.0, 12.0, 1.0))
        self.assertEqual(r["mean_full_ms"], 100.0)
        m = r["marginal"]
        self.assertEqual(m["rows_per_1000"], {"cacheblend": 1000, "prophetkv": 2000})
        self.assertEqual(m["rows_ms_per_1000"], {"cacheblend": 454.55, "prophetkv": 909.09})
        # analytic intercepts at n = 0: CacheBlend runs the full prompt on
        # the layers below the check layer (layer 0 here: 110 rows, 6105
        # pairs) plus the query rows of the partial layer (10 rows, 1055
        # pairs); ProphetKV runs the query rows
        # twice in all L = 2 layers: 2 * L * Q = 40 rows, 2 * L * qp = 4220
        # pairs (qp = 10 * 100 + 10 * 11 / 2 = 1055)
        ia = r["intercept_analytic"]
        self.assertEqual(ia["rows"], {"cacheblend": 120, "prophetkv": 40})
        self.assertEqual(ia["pairs"], {"cacheblend": 7160, "prophetkv": 4220})
        self.assertEqual(ia["rows_ms"], {"cacheblend": 54.55, "prophetkv": 18.18})
        self.assertEqual(ia["pairs_ms"], {"cacheblend": 58.64, "prophetkv": 34.56})

    def test_probe_optional_for_positions(self):
        probe = json.loads(self.probe.read_text())
        probe["models"]["3B"]["examples"] = []
        self.probe.write_text(json.dumps(probe))
        r = cvt.build(MODEL, self.res, self.probe, 1)
        for pt in r["points"]:
            self.assertNotIn("pairs_frac_pos", pt)

    def test_validation_errors(self):
        with self.assertRaises(ValueError):
            cvt.build("Qwen/Qwen2.5-7B-Instruct", self.res, self.probe, 1)
        with self.assertRaises(ValueError):
            cvt.build(MODEL, self.res, self.probe, 0)  # probe check_layer
        fn01 = self.res / "timing_3b_n1_p0.02.json"
        orig01 = fn01.read_text()
        d01 = json.loads(orig01)
        d01["check_layer"] = 2
        fn01.write_text(json.dumps(d01))
        with self.assertRaisesRegex(ValueError, "expected"):
            cvt.build(MODEL, self.res, self.probe, 1)
        fn01.write_text(orig01)
        probe = json.loads(self.probe.read_text())
        probe["dataset"] = "other.json"
        self.probe.write_text(json.dumps(probe))
        with self.assertRaisesRegex(ValueError, "probe dataset"):
            cvt.build(MODEL, self.res, self.probe, 1)
        probe["dataset"] = "d.json"
        self.probe.write_text(json.dumps(probe))
        d01 = json.loads(orig01)
        d01["gpu"] = "another GPU"
        fn01.write_text(json.dumps(d01))
        with self.assertRaisesRegex(ValueError, "torch / gpu"):
            cvt.build(MODEL, self.res, self.probe, 1)
        fn01.write_text(orig01)
        fn = self.res / "timing_3b_n1_p0.1.json"
        orig = fn.read_text()
        d = json.loads(orig)
        d["model"] = "Qwen/Qwen2.5-0.5B-Instruct"
        fn.write_text(json.dumps(d))
        with self.assertRaisesRegex(ValueError, "expected"):
            cvt.build(MODEL, self.res, self.probe, 1)
        d = json.loads(orig)
        d["examples"][0]["C"] = 101
        fn.write_text(json.dumps(d))
        with self.assertRaisesRegex(ValueError, "differ in C"):
            cvt.build(MODEL, self.res, self.probe, 1)
        fn.write_text(orig)
        probe = json.loads(self.probe.read_text())
        probe["models"]["3B"]["model"] = "other"
        self.probe.write_text(json.dumps(probe))
        with self.assertRaisesRegex(ValueError, "not found in probe"):
            cvt.build(MODEL, self.res, self.probe, 1)


if __name__ == "__main__":
    unittest.main()
