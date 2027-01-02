"""bench/parity.py: pairing, interval and equivalence decision."""

import contextlib
import io
import json
import math
import pathlib
import random
import tempfile
import unittest

from bench import parity

ROOT = pathlib.Path(__file__).resolve().parents[1]
RESULTS = ROOT / "bench" / "results"


def make_run(path, keys, f1_mode, f1_full, model="m", layout="raw", p=0.3, dataset="d.json", text_same=(),
             texts=None, **extra):
    """``texts``: optional ``{index: (mode_text, full_text)}`` overriding the default texts."""
    examples = []
    for k, fm, ff in zip(keys, f1_mode, f1_full):
        mt, ft = (texts or {}).get(k, ("x" if k in text_same else f"a{k}", "x" if k in text_same else f"b{k}"))
        examples.append({"index": k, "modes": {
            "prophetkv": {"f1": fm, "em": fm == 1, "text": mt},
            "full": {"f1": ff, "em": ff == 1, "text": ft}}})
    path.write_text(json.dumps({"model": model, "layout": layout, "p": p, "dataset": dataset,
                                "examples": examples, **extra}))
    return str(path)


class TestTQuantile(unittest.TestCase):
    def test_known_values(self):
        for q, df, t in ((0.95, 10, 1.812461), (0.975, 30, 2.042272), (0.95, 999, 1.646380), (0.95, 100000, 1.644869)):
            self.assertAlmostEqual(parity.t_quantile(q, df), t, delta=2e-3)
        with self.assertRaises(ValueError):
            parity.t_quantile(0.95, 0)


class TestAnalyze(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.d = pathlib.Path(self.tmp.name)
        self.addCleanup(self.tmp.cleanup)

    def _settings(self, shift, noise=0.0, n=100):
        rng = random.Random(1)
        out = {}
        for name, model in (("a", "m1"), ("b", "m2")):
            full = [rng.choice([0.0, 0.5, 1.0]) for _ in range(n)]
            mode = [f + shift + rng.uniform(-noise, noise) for f in full]
            run = make_run(self.d / f"{name}.json", range(n), mode, full, model=model)
            out[name] = parity.load_setting([run], "prophetkv", "full")
        return out

    def test_identical_scores_are_equivalent(self):
        r = parity.analyze(self._settings(0.0), margin=0.02)
        self.assertEqual(r["primary"]["mean"], 0.0)
        self.assertEqual(r["primary"]["ci_t"], [0.0, 0.0])
        self.assertTrue(r["primary"]["equivalent"])
        self.assertEqual(r["primary"]["p_tost_normal"], 0.0)
        self.assertEqual(r["n_questions"], 100)

    def test_a_real_drop_is_not_equivalent(self):
        r = parity.analyze(self._settings(-0.1, noise=0.2), margin=0.02)
        self.assertFalse(r["primary"]["equivalent"])
        self.assertGreater(r["primary"]["p_tost_normal"], 0.5)

    def test_interval_matches_the_formula_and_averages_settings(self):
        keys = range(40)
        full = [0.0] * 40
        a = make_run(self.d / "a.json", keys, [0.02 * (k % 3) for k in keys], full)
        b = make_run(self.d / "b.json", keys, [0.0] * 40, full, model="m2")
        st = {"a": parity.load_setting([a], "prophetkv", "full"), "b": parity.load_setting([b], "prophetkv", "full")}
        r = parity.analyze(st, margin=0.05, n_boot=200)
        d = [0.01 * (k % 3) for k in keys]  # mean of the two settings per question
        m = sum(d) / 40
        se = math.sqrt(sum((x - m) ** 2 for x in d) / 39 / 40)
        half = parity.t_quantile(0.95, 39) * se
        self.assertAlmostEqual(r["primary"]["mean"], m)
        self.assertAlmostEqual(r["primary"]["ci_t"][0], m - half)
        self.assertAlmostEqual(r["primary"]["ci_t"][1], m + half)
        self.assertEqual(r["settings"]["a"]["n"], 40)
        self.assertLess(r["primary"]["ci_boot"][0], m)

    def test_segments_reference_runs_and_validation(self):
        keys = list(range(60))
        full = [1.0] * 60
        s1 = make_run(self.d / "s1.json", keys[:30], [1.0] * 30, full[:30], text_same=keys[:10])
        s2 = make_run(self.d / "s2.json", keys[30:], [1.0] * 30, full[30:])
        rows, meta = parity.load_setting([s1, s2], "prophetkv", "full")
        self.assertEqual(len(rows), 60)
        self.assertEqual(sum(r["same_text"] for r in rows.values()), 10)
        with self.assertRaisesRegex(ValueError, "twice"):
            parity.load_setting([s1, s1], "prophetkv", "full")
        other = make_run(self.d / "o.json", keys[30:], [1.0] * 30, full[30:], model="other")
        with self.assertRaisesRegex(ValueError, "differs"):
            parity.load_setting([s1, other], "prophetkv", "full")
        # reference read from a separate run, and a missing reference row
        ref = make_run(self.d / "ref.json", keys, [0.0] * 60, full)
        rows, _ = parity.load_setting([s1, s2], "prophetkv", "full", [ref])
        self.assertEqual(sum(r["d"] for r in rows.values()), 0.0)
        with self.assertRaisesRegex(ValueError, "no reference row"):
            parity.load_setting([s1, s2], "prophetkv", "full", [s1])
        with self.assertRaisesRegex(ValueError, "no mode"):
            parity.load_setting([s1], "naive", "full")

    def test_incomplete_and_too_small(self):
        a = make_run(self.d / "a.json", range(40), [0.0] * 40, [0.0] * 40)
        b = make_run(self.d / "b.json", range(35), [0.0] * 35, [0.0] * 35, model="m2")
        st = {"a": parity.load_setting([a], "prophetkv", "full"), "b": parity.load_setting([b], "prophetkv", "full")}
        with self.assertRaisesRegex(ValueError, "missing"):
            parity.analyze(st, margin=0.02)
        self.assertEqual(parity.analyze(st, margin=0.02, require_complete=False, n_boot=100)["n_questions"], 40)
        small = make_run(self.d / "c.json", range(20), [0.0] * 20, [0.0] * 20)
        with self.assertRaisesRegex(ValueError, "at least"):
            parity.analyze({"c": parity.load_setting([small], "prophetkv", "full")}, margin=0.02)
        with self.assertRaises(ValueError):
            parity.analyze(st, margin=0.0)

    def test_cli_writes_the_result(self):
        a = make_run(self.d / "a.json", range(40), [0.5] * 40, [0.5] * 40)
        out = self.d / "res.json"
        with contextlib.redirect_stdout(io.StringIO()) as buf:
            parity.main(["--setting", f"a={a}", "--margin", "0.02", "--bootstrap", "100", "--out", str(out)])
        self.assertIn("equivalent", buf.getvalue())
        res = json.loads(out.read_text())
        self.assertTrue(res["primary"]["equivalent"])
        self.assertEqual(res["inputs"]["a"]["files"], [a])
        with self.assertRaises(SystemExit):
            parity.main(["--setting", "nofile"])
        with self.assertRaises(SystemExit):
            parity.main(["--setting", f"a={a}", "--reference-run", f"z={a}"])


class TestDecisionRule(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.d = pathlib.Path(self.tmp.name)
        self.addCleanup(self.tmp.cleanup)

    def _const(self, shifts, n=40):
        out = {}
        for name, (shift, model) in shifts.items():
            run = make_run(self.d / f"{name}.json", range(n), [shift] * n, [0.0] * n, model=model)
            out[name] = parity.load_setting([run], "prophetkv", "full")
        return out

    def test_per_setting_floor_blocks_a_hidden_loss(self):
        # pooled mean is 0 (equivalent), but setting b is 0.06 below full: H1 fails
        r = parity.analyze(self._const({"a": (0.06, "m1"), "b": (-0.06, "m2")}), margin=0.02, n_boot=100)
        self.assertTrue(r["primary"]["equivalent"])
        self.assertFalse(r["h1"]["settings_ok"])
        self.assertEqual(r["h1"]["worst_setting"], "b")
        self.assertAlmostEqual(r["h1"]["worst_setting_ci_low"], -0.06)
        self.assertFalse(r["h1"]["holds"])
        # both settings within -0.04: holds
        r = parity.analyze(self._const({"a": (0.03, "m1"), "b": (-0.03, "m2")}), margin=0.02, n_boot=100)
        self.assertTrue(r["h1"]["holds"])
        # a custom floor
        r = parity.analyze(self._const({"a": (0.03, "m1"), "b": (-0.03, "m2")}), margin=0.02, n_boot=100,
                           per_setting_floor=-0.02)
        self.assertFalse(r["h1"]["settings_ok"])

    def test_demonstrably_worse_and_control(self):
        ctrl_run = make_run(self.d / "naive.json", range(40), [-0.1] * 40, [0.0] * 40, model="m1")
        # add a naive mode equal to the mode rows above (make_run writes prophetkv and full)
        raw = json.loads(pathlib.Path(ctrl_run).read_text())
        for ex in raw["examples"]:
            ex["modes"]["naive"] = ex["modes"]["prophetkv"]
        pathlib.Path(ctrl_run).write_text(json.dumps(raw))
        ctrl = parity.analyze({"naive": parity.load_setting([ctrl_run], "naive", "full")}, margin=0.02, n_boot=100)
        self.assertTrue(ctrl["primary"]["demonstrably_worse"])
        self.assertFalse(ctrl["primary"]["equivalent"])
        main = parity.analyze(self._const({"a": (0.01, "m1"), "b": (0.01, "m2")}), margin=0.02, n_boot=100)
        main.update({"mode": "prophetkv", "reference": "full",
                     "inputs": {"a": {"files": ["x"], "reference_files": None}}})
        self.assertFalse(main["primary"]["demonstrably_worse"])
        self.assertTrue(main["primary"]["non_inferior"])
        good = {"mode": "naive", "reference": "full", "inputs": main["inputs"], **ctrl}
        c = parity.combine_control(main, good, 0.02)
        self.assertTrue(c["demonstrated"])
        self.assertEqual(c["mode"], "naive")
        # benefit kept = (0.01 - (-0.1)) / (0 - (-0.1)) = 1.1
        self.assertAlmostEqual(c["benefit_kept"], 1.1)
        for key, value, msg in (("n_questions", 39, "n_questions"), ("margin", 0.03, "margin"),
                                ("mode", "cacheblend", "naive"), ("alpha", 0.1, "alpha"),
                                ("reference", "naive", "reference"),
                                ("inputs", {"a": {"files": ["y"], "reference_files": None}}, "inputs")):
            with self.assertRaisesRegex(ValueError, msg):
                parity.combine_control(main, dict(good, **{key: value}), 0.02)

    def test_not_demonstrated_when_control_is_close_to_full(self):
        run = make_run(self.d / "naive.json", range(40), [-0.01] * 40, [0.0] * 40, model="m1")
        raw = json.loads(pathlib.Path(run).read_text())
        for ex in raw["examples"]:
            ex["modes"]["naive"] = ex["modes"]["prophetkv"]
        pathlib.Path(run).write_text(json.dumps(raw))
        ctrl = parity.analyze({"naive": parity.load_setting([run], "naive", "full")}, margin=0.02, n_boot=100)
        self.assertFalse(ctrl["primary"]["demonstrably_worse"])

    def test_first_line_agreement_is_normalised(self):
        texts = {0: ("The Paris.\nmore", "paris"), 1: ("London\nx", "LONDON!\ny"), 2: ("a", "b")}
        run = make_run(self.d / "a.json", range(3), [1.0] * 3, [1.0] * 3, texts=texts)
        rows, _ = parity.load_setting([run], "prophetkv", "full")
        self.assertEqual([rows[("d.json", k)]["same_first_line"] for k in range(3)], [True, True, False])
        self.assertTrue(rows[("d.json", 0)]["same_text"] is False)

    def test_expectations(self):
        a = make_run(self.d / "a.json", range(40), [0.0] * 40, [0.0] * 40, model="m1", max_new_tokens=16)
        b = make_run(self.d / "b.json", range(40), [0.0] * 40, [0.0] * 40, model="m2", max_new_tokens=16)
        st = {"a": parity.load_setting([a], "prophetkv", "full"), "b": parity.load_setting([b], "prophetkv", "full")}
        both = [("m1", "raw"), ("m2", "raw")]
        r = parity.analyze(st, margin=0.02, n_boot=100, expect_n=40, expect_p=0.3, expect_settings=both)
        self.assertTrue(r["h1"]["holds"])
        with self.assertRaisesRegex(ValueError, "indices 0..49"):
            parity.analyze(st, margin=0.02, n_boot=100, expect_n=50, expect_p=0.3, expect_settings=both)
        # a pinned study is complete by construction and fixes margin, alpha, p and the settings
        with self.assertRaisesRegex(ValueError, "allow-unbalanced"):
            parity.analyze(st, margin=0.02, n_boot=100, require_complete=False, expect_n=40, expect_p=0.3,
                           expect_settings=both)
        with self.assertRaisesRegex(ValueError, "margin at 0.02"):
            parity.analyze(st, margin=0.05, n_boot=100, expect_n=40, expect_p=0.3, expect_settings=both)
        with self.assertRaisesRegex(ValueError, "alpha at 0.05"):
            parity.analyze(st, margin=0.02, alpha=0.1, n_boot=100, expect_n=40, expect_p=0.3,
                           expect_settings=both)
        with self.assertRaisesRegex(ValueError, "expect-p is required"):
            parity.analyze(st, margin=0.02, n_boot=100, expect_n=40, expect_settings=both)
        with self.assertRaisesRegex(ValueError, "expect-setting is required"):
            parity.analyze(st, margin=0.02, n_boot=100, expect_n=40, expect_p=0.3)
        # dropping a setting (a one-setting study) is refused by the expected set
        one = {"a": st["a"]}
        with self.assertRaisesRegex(ValueError, "do not equal the expected"):
            parity.analyze(one, margin=0.02, n_boot=100, expect_n=40, expect_p=0.3, expect_settings=both)
        with self.assertRaisesRegex(ValueError, "expected 0.2"):
            parity.analyze(st, margin=0.02, n_boot=100, expect_p=0.2)
        st_p = {"a": parity.load_setting([a], "prophetkv", "full"),
                "b": parity.load_setting([b], "prophetkv", "full")}
        st_p["b"][1]["p"] = 0.2
        with self.assertRaisesRegex(ValueError, "differ in p"):
            parity.analyze(st_p, margin=0.02, n_boot=100)
        c = make_run(self.d / "c.json", range(40), [0.0] * 40, [0.0] * 40, model="m1", max_new_tokens=8)
        st2 = {"a": parity.load_setting([a], "prophetkv", "full"),
               "c": parity.load_setting([c], "prophetkv", "full")}
        with self.assertRaisesRegex(ValueError, "max_new_tokens"):
            parity.analyze(st2, margin=0.02, n_boot=100)
        # same (model, layout) twice is refused in a pinned study only
        d = make_run(self.d / "d.json", range(40), [0.0] * 40, [0.0] * 40, model="m1", layout="raw")
        st3 = {"a": parity.load_setting([a], "prophetkv", "full"),
               "d": parity.load_setting([d], "prophetkv", "full")}
        parity.analyze(st3, margin=0.02, n_boot=100)
        with self.assertRaisesRegex(ValueError, "do not equal the expected"):
            parity.analyze(st3, margin=0.02, n_boot=100, expect_n=40, expect_p=0.3,
                           expect_settings=[("m1", "raw")])
        # dataset hash recorded and checked by the CLI
        h = make_run(self.d / "h.json", range(40), [0.0] * 40, [0.0] * 40, dataset_sha256="abc")
        sh = {"a": parity.load_setting([h], "prophetkv", "full")}
        with contextlib.redirect_stdout(io.StringIO()):
            parity.main(["--setting", f"a={h}", "--bootstrap", "50", "--expect-dataset-sha256", "abc"])
        with self.assertRaises(SystemExit):
            parity.main(["--setting", f"a={h}", "--bootstrap", "50", "--expect-dataset-sha256", "zzz"])
        # one file under two setting names is refused
        with self.assertRaises(SystemExit):
            parity.main(["--setting", f"a={a}", "--setting", f"b={a}", "--bootstrap", "50"])


class TestEnvironmentAndCli(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.d = pathlib.Path(self.tmp.name)
        self.addCleanup(self.tmp.cleanup)

    def test_environment_is_recorded_and_merged(self):
        a = make_run(self.d / "a.json", range(40), [0.0] * 40, [0.0] * 40, model="m1",
                     device="cuda", torch="2.12.1", transformers="4.57.6", git_commit="aaa1111",
                     git_dirty=True, masked_attention="auto", cudnn_masked=True, cudnn_warnings=[])
        b = make_run(self.d / "b.json", range(40), [0.0] * 40, [0.0] * 40, model="m2",
                     device="cuda", torch="2.12.1", transformers="4.57.6", git_commit="bbb2222",
                     git_dirty=False, masked_attention="auto", cudnn_masked=False, cudnn_warnings=["cuDNN error: test"])
        r = parity.analyze({"a": parity.load_setting([a], "prophetkv", "full"),
                            "b": parity.load_setting([b], "prophetkv", "full")}, margin=0.02, n_boot=50)
        env = r["environment"]
        self.assertEqual(env["device"], ["cuda"])
        self.assertEqual(env["git_commit"], ["aaa1111", "bbb2222"])
        self.assertEqual(env["git_dirty"], [False, True])
        self.assertEqual(env["masked_attention"], ["auto"])
        self.assertEqual(env["cudnn_masked"], [False, True])
        self.assertEqual(env["cudnn_warnings"], ["cuDNN error: test"])
        self.assertEqual(r["settings"]["a"]["environment"]["git_commit"], ["aaa1111"])
        self.assertEqual(r["settings"]["a"]["environment"]["cudnn_masked"], [True])

    def test_unrecorded_env_fields_stay_empty(self):
        # runs written before the runner recorded dtype / dirty / kernel fields
        a = make_run(self.d / "a.json", range(40), [0.0] * 40, [0.0] * 40, model="m1",
                     git_commit="aaa1111", cudnn_warnings=[])
        r = parity.analyze({"a": parity.load_setting([a], "prophetkv", "full")}, margin=0.02, n_boot=50)
        env = r["environment"]
        for k in ("dtype", "git_dirty", "masked_attention", "cudnn_masked"):
            self.assertEqual(env[k], [], k)

    def test_cli_expect_setting_parsing(self):
        a = make_run(self.d / "a.json", range(40), [0.0] * 40, [0.0] * 40, model="m1", layout="raw")
        b = make_run(self.d / "b.json", range(40), [0.0] * 40, [0.0] * 40, model="m2", layout="chat")
        out = self.d / "res.json"
        with contextlib.redirect_stdout(io.StringIO()) as buf:
            parity.main(["--setting", f"a={a}", "--setting", f"b={b}", "--bootstrap", "50",
                         "--expect-n", "40", "--expect-p", "0.3",
                         "--expect-setting", "m1:raw", "--expect-setting", "m2:chat", "--out", str(out)])
        res = json.loads(out.read_text())
        self.assertEqual(res["expect_settings"], [["m1", "raw"], ["m2", "chat"]])
        self.assertFalse(res["allow_unbalanced"])
        self.assertIn("H1 HOLDS", buf.getvalue())
        # one setting alone passes only if that is the whole expected set; a study
        # that lost a setting fails against the full expected set
        with self.assertRaises(SystemExit):
            parity.main(["--setting", f"a={a}", "--bootstrap", "50", "--expect-n", "40", "--expect-p", "0.3",
                         "--expect-setting", "m1:raw", "--expect-setting", "m2:chat"])
        with self.assertRaises(SystemExit):
            parity.main(["--setting", f"a={a}", "--bootstrap", "50", "--expect-n", "40", "--expect-p", "0.3"])
        with self.assertRaises(SystemExit):
            parity.main(["--setting", f"a={a}", "--bootstrap", "50", "--expect-setting", "nocolon"])
        with self.assertRaises(SystemExit):
            parity.main(["--setting", f"a={a}", "--bootstrap", "50", "--expect-n", "40", "--expect-p", "0.3",
                         "--expect-setting", "m1:raw", "--reference", "naive"])


class TestStoredExploratory(unittest.TestCase):
    def test_exploratory_result_rebuilds_from_stored_sweeps(self):
        stored = json.loads((RESULTS / "parity_exploratory_p03.json").read_text())
        settings = {}
        for name, spec in stored["inputs"].items():
            files = [str(ROOT / f) for f in spec["files"]]
            refs = [str(ROOT / f) for f in spec["reference_files"]]
            settings[name] = parity.load_setting(files, stored["mode"], stored["reference"], refs)
        r = parity.analyze(settings, stored["margin"], stored["alpha"], n_boot=stored["n_boot"],
                           seed=stored["seed"], require_complete=False)
        self.assertEqual(r["n_questions"], stored["n_questions"])
        for key in ("mean", "sd", "se"):
            self.assertAlmostEqual(r["primary"][key], stored["primary"][key], places=12)
        for key in ("ci_t", "ci_boot"):
            for got, want in zip(r["primary"][key], stored["primary"][key]):
                self.assertAlmostEqual(got, want, places=12)
        self.assertFalse(r["primary"]["equivalent"])
        text = " ".join((ROOT / "docs" / "PARITY.md").read_text().split())
        p = r["primary"]
        self.assertIn(f"difference is −{abs(p['mean']):.4f} (90 % interval −{abs(p['ci_t'][0]):.3f} to "
                      f"+{p['ci_t'][1]:.3f}, {r['n_questions']} questions", text)


if __name__ == "__main__":
    unittest.main()
