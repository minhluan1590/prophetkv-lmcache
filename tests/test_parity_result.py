"""Registered parity study (docs/PARITY.md): the stored p = 0.3 result JSONs and the FINDINGS §8 quotes."""

import json
import pathlib
import unittest

from bench import parity

ROOT = pathlib.Path(__file__).resolve().parents[1]
R = ROOT / "bench" / "results"
SETTINGS = {"1.5b-raw": ("1.5B", "raw"), "1.5b-chat": ("1.5B", "chat"),
            "3b-raw": ("3B", "raw"), "3b-chat": ("3B", "chat")}
MODEL = {"1.5B": "Qwen/Qwen2.5-1.5B-Instruct", "3B": "Qwen/Qwen2.5-3B-Instruct"}


def files(size, layout, tag):
    return [str(R / f"parity_hotpot_{size}_{layout}_{tag}_s{st}.json") for st in (0, 500, 1000)]


class TestStoredPrimary(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.pkv = json.loads((R / "parity_hotpot_p03_prophetkv.json").read_text())
        cls.naive = json.loads((R / "parity_hotpot_p03_naive.json").read_text())
        cls.cb = json.loads((R / "parity_hotpot_p03_cacheblend.json").read_text())
        cls.sub = json.loads((R / "parity_hotpot_p03_subsets.json").read_text())

    def test_decision_and_control(self):
        p = self.pkv["primary"]
        self.assertFalse(p["equivalent"])
        self.assertTrue(p["demonstrably_worse"])
        self.assertFalse(p["non_inferior"])
        self.assertFalse(self.pkv["h1"]["holds"])
        self.assertFalse(self.pkv["h1"]["settings_ok"])
        self.assertEqual(self.pkv["h1"]["worst_setting"], "3b-raw")
        self.assertEqual(self.pkv["n_questions"], 1500)
        self.assertEqual(self.pkv["expect_settings"],
                         [["Qwen/Qwen2.5-1.5B-Instruct", "raw"], ["Qwen/Qwen2.5-1.5B-Instruct", "chat"],
                          ["Qwen/Qwen2.5-3B-Instruct", "raw"], ["Qwen/Qwen2.5-3B-Instruct", "chat"]])
        c = self.pkv["control"]
        self.assertTrue(c["demonstrated"])
        self.assertEqual(c["mode"], "naive")
        self.assertAlmostEqual(c["benefit_kept"], 0.7536145614403943, places=9)
        self.assertFalse(self.pkv["claim_supported"])
        self.assertTrue(self.naive["primary"]["demonstrably_worse"])
        self.assertFalse(self.cb["primary"]["equivalent"])
        self.assertTrue(self.cb["primary"]["demonstrably_worse"])
        env = self.pkv["environment"]
        self.assertEqual(env["device"], ["cuda"])
        self.assertEqual(env["torch"], ["2.12.1+cu130"])
        self.assertEqual(env["transformers"], ["4.57.6"])
        self.assertEqual(env["dtype"], [])
        self.assertEqual(env["cudnn_warnings"], [])
        self.assertEqual(sorted(s[:7] for s in env["git_commit"]), ["5717c04", "9447473"])

    def test_rebuild_from_the_twelve_segments(self):
        settings = {n: parity.load_setting(files(s, l, "p03"), "prophetkv", "full")
                    for n, (s, l) in SETTINGS.items()}
        r = parity.analyze(settings, 0.02, 0.05, n_boot=10000, seed=0, expect_n=1500, expect_p=0.3,
                           expect_settings=[(MODEL[s], l) for s, l in SETTINGS.values()])
        for key in ("mean", "sd", "se"):
            self.assertAlmostEqual(r["primary"][key], self.pkv["primary"][key], places=12)
        for key in ("ci_t", "ci_boot"):
            for got, want in zip(r["primary"][key], self.pkv["primary"][key]):
                self.assertAlmostEqual(got, want, places=12)
        self.assertEqual(r["h1"], self.pkv["h1"])
        for n, s in r["settings"].items():
            self.assertAlmostEqual(s["mean"], self.pkv["settings"][n]["mean"], places=12)
            self.assertEqual(s["same_first_line"], self.pkv["settings"][n]["same_first_line"])
            self.assertEqual(s["same_text"], self.pkv["settings"][n]["same_text"])
            for key in ("f1_mode", "f1_ref"):
                self.assertAlmostEqual(s[key], self.pkv["settings"][n][key], places=12)
        self.assertEqual([self.pkv["settings"][n]["same_text"] for n in ("1.5b-raw", "1.5b-chat", "3b-raw", "3b-chat")],
                         [629, 789, 297, 888])
        # the control rebuilds too
        naive = {n: parity.load_setting(files(s, l, "p03"), "naive", "full") for n, (s, l) in SETTINGS.items()}
        rn = parity.analyze(naive, 0.02, 0.05, n_boot=10000, seed=0, expect_n=1500, expect_p=0.3,
                            expect_settings=[(MODEL[s], l) for s, l in SETTINGS.values()])
        self.assertAlmostEqual(rn["primary"]["mean"], self.naive["primary"]["mean"], places=12)

    def test_subsets(self):
        s = self.sub["subsets"]
        self.assertEqual(s["all"]["n_questions"], 1500)
        self.assertEqual(s["exclude_yesno_in_question"]["n_questions"], 1280)
        self.assertEqual(s["cross_chunk"]["n_questions"], 1396)
        self.assertAlmostEqual(s["all"]["primary"]["mean"], self.pkv["primary"]["mean"], places=12)
        for name in s:
            self.assertFalse(s[name]["h1"]["holds"])
            self.assertFalse(s[name]["primary"]["non_inferior"])

    def test_secondary_p02_rebuilds_and_matches_findings(self):
        d = json.loads((R / "parity_hotpot_p02_prophetkv.json").read_text())
        p = d["primary"]
        self.assertEqual(d["expect_p"], 0.2)
        self.assertAlmostEqual(p["mean"], -0.0800, places=4)
        self.assertFalse(p["equivalent"])
        self.assertTrue(p["demonstrably_worse"])
        settings = {n: parity.load_setting(files(s, l, "p02"), "prophetkv", "full")
                    for n, (s, l) in SETTINGS.items()}
        r = parity.analyze(settings, 0.02, 0.05, n_boot=10000, seed=0, expect_n=1500, expect_p=0.2,
                           expect_settings=[(MODEL[s], l) for s, l in SETTINGS.values()])
        for key in ("mean", "sd", "se"):
            self.assertAlmostEqual(r["primary"][key], p[key], places=12)
        for got, want in zip(r["primary"]["ci_t"], p["ci_t"]):
            self.assertAlmostEqual(got, want, places=12)
        self.assertEqual([d["settings"][n]["same_text"] for n in ("1.5b-raw", "1.5b-chat", "3b-raw", "3b-chat")],
                         [520, 683, 198, 760])
        self.assertEqual([d["settings"][n]["same_first_line"] for n in ("1.5b-raw", "1.5b-chat", "3b-raw", "3b-chat")],
                         [614, 696, 765, 797])
        for n, s in r["settings"].items():
            self.assertAlmostEqual(s["mean"], d["settings"][n]["mean"], places=12)
            for got, want in zip(s["ci_t"], d["settings"][n]["ci_t"]):
                self.assertAlmostEqual(got, want, places=12)
        for got, want in zip(r["primary"]["ci_boot"], p["ci_boot"]):
            self.assertAlmostEqual(got, want, places=12)
        self.assertEqual(sorted({s[:7] for s in d["environment"]["git_commit"]}), ["091ce17", "9447473"])

    def test_timing_runs(self):
        expect = {"parity_timing_1.5B_p03.json": (0.3, 346.4, 145.1, 160.4, 412.4),
                  "parity_timing_1.5B_p02.json": (0.2, 358.2, 111.7, 125.3, 422.8),
                  "parity_timing_3B_p03.json": (0.3, 718.0, 284.7, 310.2, 803.6),
                  "parity_timing_3B_p02.json": (0.2, 722.8, 214.0, 236.9, 810.7)}
        slows = []
        for name, (p, full, cb, pkv, chunks) in expect.items():
            d = json.loads((R / name).read_text())
            self.assertEqual((d["n"], d["start"], d["p"], d["warmups"], d["repeats"]), (3, 0, p, 1, 20))
            s = d["summary"]
            self.assertAlmostEqual(s["full"]["mean_ms"], full, places=1)
            self.assertAlmostEqual(s["cacheblend"]["mean_ms"], cb, places=1)
            self.assertAlmostEqual(s["prophetkv"]["mean_ms"], pkv, places=1)
            self.assertAlmostEqual(s["chunks"]["mean_ms"], chunks, places=1)
            self.assertEqual(s["prophetkv"]["n_samples"], 60)
            # the summary means are the means of the stored raw samples (3 examples x 20)
            for mode in ("full", "cacheblend", "prophetkv"):
                samples = [x for ex in d["examples"] for x in ex["modes"][mode]["samples_ms"]]
                self.assertEqual(len(samples), 60, (name, mode))
                self.assertAlmostEqual(sum(samples) / len(samples), s[mode]["mean_ms"], places=2)
            cs = [x for ex in d["examples"] for x in ex["chunks_samples_ms"]]
            self.assertEqual(len(cs), 60, name)
            self.assertAlmostEqual(sum(cs) / len(cs), s["chunks"]["mean_ms"], places=2)
            slows.append((s["prophetkv"]["mean_ms"] / s["cacheblend"]["mean_ms"] - 1) * 100)
        self.assertEqual(f"{round(min(slows))}–{round(max(slows))} % slower than CacheBlend",
                         "9–12 % slower than CacheBlend")
        text = " ".join((ROOT / "docs" / "FINDINGS.md").read_text().split())
        self.assertIn("9–12 % slower than CacheBlend", text)
        mem = {"parity_timing_1.5B_p03.json": (3698.2, 3477.0), "parity_timing_1.5B_p02.json": (3698.2, 3458.1),
               "parity_timing_3B_p03.json": (6947.3, 6668.5), "parity_timing_3B_p02.json": (6947.3, 6616.6)}
        for name, (full, pkv) in mem.items():
            s = json.loads((R / name).read_text())["summary"]
            self.assertAlmostEqual(s["full"]["mean_peak_mb"], full, places=1)
            self.assertAlmostEqual(s["prophetkv"]["mean_peak_mb"], pkv, places=1)

    def test_findings_quotes_the_stored_numbers(self):
        text = " ".join((ROOT / "docs" / "FINDINGS.md").read_text().split())
        for quote in (
            "mean F1(prophetkv) − F1(full) = −0.0585, 90 % CI t [−0.0681, −0.0488]",
            "−0.0533 [−0.0674, −0.0392]", "−0.0546 [−0.0698, −0.0395]",
            "−0.0716 [−0.0876, −0.0555]", "−0.0544 [−0.0690, −0.0397]",
            "−0.2373, 90 % CI [−0.2507, −0.2238]", "(prophetkv − naive)/(full − naive) = 0.754",
            "−0.0994, 90 % CI [−0.1107, −0.0880]", "ProphetKV is 0.0409 above CacheBlend",
            "−0.0688 [−0.0796, −0.0580]", "−0.0580 [−0.0680, −0.0480]",
            "H1 does not hold. ProphetKV at p = 0.3 is 0.0585 F1 below full re-reading",
            "mean −0.0800, 90 % CI [−0.0907, −0.0694]",
            "−0.0748 [−0.0900, −0.0595]", "−0.0784 [−0.0951, −0.0617]",
            "−0.0932 [−0.1100, −0.0763]", "−0.0739 [−0.0903, −0.0574]",
            "| 1.5B, p = 0.3 | 346.4 | 145.1 | 160.4 | 2.16× faster |",
            "| 1.5B, p = 0.2 | 358.2 | 111.7 | 125.3 | 2.86× faster |",
            "| 3B, p = 0.3 | 718.0 | 284.7 | 310.2 | 2.31× faster |",
            "| 3B, p = 0.2 | 722.8 | 214.0 | 236.9 | 3.05× faster |",
            "The Eiffel Tower is 330 metres tall.",
        ):
            self.assertIn(quote, text, quote)
        readme = " ".join((ROOT / "README.md").read_text().split())
        self.assertIn("at p = 0.3 ProphetKV is 0.0585 F1 below full re-reading (90 % CI −0.0681 to −0.0488; "
                      "naive reuse is 0.2373 below)", readme)

    def test_findings_numbers_are_derived_from_the_json(self):
        """The quotes must match values formatted from the stored JSON, not only a literal list."""
        text = " ".join((ROOT / "docs" / "FINDINGS.md").read_text().split())

        def m(x, nd=4):
            return f"{x:.{nd}f}".replace("-", "−")

        p = self.pkv["primary"]
        self.assertIn(f"mean F1(prophetkv) − F1(full) = {m(p['mean'])}, 90 % CI t [{m(p['ci_t'][0])}, {m(p['ci_t'][1])}]", text)
        for s in self.pkv["settings"].values():
            self.assertIn(f"{m(s['mean'])} [{m(s['ci_t'][0])}, {m(s['ci_t'][1])}]", text)
        pcts = [abs(s["mean"]) / s["f1_ref"] * 100 for s in self.pkv["settings"].values()]
        self.assertIn(f"{min(pcts):.1f}–{max(pcts):.1f} %", text)
        n = self.naive["primary"]
        self.assertIn(f"{m(n['mean'])}, 90 % CI [{m(n['ci_t'][0])}, {m(n['ci_t'][1])}]", text)
        self.assertIn(f"(prophetkv − naive)/(full − naive) = {self.pkv['control']['benefit_kept']:.3f}", text)
        c = self.cb["primary"]
        self.assertIn(f"{m(c['mean'])}, 90 % CI [{m(c['ci_t'][0])}, {m(c['ci_t'][1])}]", text)
        self.assertIn(f"ProphetKV is {p['mean'] - c['mean']:.4f} above CacheBlend", text)
        for name in ("exclude_yesno_in_question", "cross_chunk"):
            s = self.sub["subsets"][name]["primary"]
            self.assertIn(f"{m(s['mean'])} [{m(s['ci_t'][0])}, {m(s['ci_t'][1])}]", text)
        d2 = json.loads((R / "parity_hotpot_p02_prophetkv.json").read_text())
        q = d2["primary"]
        self.assertIn(f"mean {m(q['mean'])}, 90 % CI [{m(q['ci_t'][0])}, {m(q['ci_t'][1])}]", text)
        for size, ptag, label in (("1.5B", "p03", "0.3"), ("1.5B", "p02", "0.2"), ("3B", "p03", "0.3"), ("3B", "p02", "0.2")):
            s = json.loads((R / f"parity_timing_{size}_{ptag}.json").read_text())["summary"]
            row = (f"| {size}, p = {label} | {s['full']['mean_ms']:.1f} | {s['cacheblend']['mean_ms']:.1f} | "
                   f"{s['prophetkv']['mean_ms']:.1f} | {s['full']['mean_ms'] / s['prophetkv']['mean_ms']:.2f}× faster |")
            self.assertIn(row, text, row)
        sm = json.loads((R / "serve_smoke_0.5b.json").read_text())
        a = sm["answers"]["prophetkv"]
        self.assertEqual([x["tokens"] for x in sm["documents_added"]], [68, 52])
        self.assertEqual(sm["health_after"]["documents"], 2)
        self.assertEqual(sm["health_after"]["cached_tokens"], 120)
        self.assertIn(a["choices"][0]["message"]["content"], text)
        self.assertIn(f"{a['prophetkv']['recomputed_context_tokens']} of {a['prophetkv']['context_tokens']} "
                      "context tokens recomputed", text)
        self.assertIn("reported 2 documents and 120 cached tokens", text)


if __name__ == "__main__":
    unittest.main()
