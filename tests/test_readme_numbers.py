"""The README result tables must equal the stored result JSON (3 decimals)."""

import json
import pathlib
import re
import sys
import unittest

ROOT = pathlib.Path(__file__).resolve().parents[1]
README = (ROOT / "README.md").read_text()
RES = ROOT / "bench" / "results"
ROWS = re.compile(r"^\| ([^|]+?) \| ([0-9.]+) \| ([0-9.]+) \|$")


def readme_table(json_name: str) -> dict:
    """Rows of the table that directly follows a line citing ``json_name``."""
    lines = README.splitlines()
    i = next(k for k, l in enumerate(lines) if json_name in l)
    out = {}
    for l in lines[i + 1:]:
        m = ROWS.match(l)
        if m:
            label = m.group(1).strip()
            if label.lower() != "mode":
                out[label] = (m.group(2), m.group(3))
        elif out:
            break
    return out


def json_means(json_name: str) -> dict:
    data = json.loads((ROOT / "bench" / "results" / json_name).read_text())
    ex = data["examples"]
    out = {}
    for m in ("full", "naive", "cacheblend", "prophetkv"):
        f1 = sum(r["modes"][m]["f1"] for r in ex) / len(ex)
        em = sum(r["modes"][m]["em"] for r in ex) / len(ex)
        out[m] = (f"{f1:.3f}", f"{em:.3f}")
    return out


class TestReadmeNumbers(unittest.TestCase):
    def test_3b_table_matches_result_json(self):
        tab = readme_table("bench/results/musique_3b_n150_p02_cudnn.json")
        means = json_means("musique_3b_n150_p02_cudnn.json")
        self.assertEqual(len(tab), 4)
        labels = list(tab)
        self.assertEqual(tab[labels[0]], means["full"])
        self.assertEqual(tab[labels[1]], means["naive"])
        self.assertEqual(tab[labels[2]], means["cacheblend"])
        self.assertEqual(tab[labels[3]], means["prophetkv"])

    def test_wikimqa_3b_table_matches_result_json(self):
        tab = readme_table("bench/results/wikimqa_3b_n150_p02.json")
        means = json_means("wikimqa_3b_n150_p02.json")
        self.assertEqual(len(tab), 4)
        labels = list(tab)
        self.assertEqual(tab[labels[0]], means["full"])
        self.assertEqual(tab[labels[1]], means["naive"])
        self.assertEqual(tab[labels[2]], means["cacheblend"])
        self.assertEqual(tab[labels[3]], means["prophetkv"])

    def test_05b_table_matches_result_json(self):
        tab = readme_table("bench/results/musique_0.5b_n150_p02.json")
        means = json_means("musique_0.5b_n150_p02.json")
        self.assertEqual(len(tab), 4)
        labels = list(tab)
        self.assertEqual(tab[labels[0]], means["full"])
        self.assertEqual(tab[labels[1]], means["naive"])
        self.assertEqual(tab[labels[2]], means["cacheblend"])
        self.assertEqual(tab[labels[3]], means["prophetkv"])

    def test_15b_table_matches_result_json(self):
        tab = readme_table("bench/results/musique_1.5b_n150_p02.json")
        means = json_means("musique_1.5b_n150_p02.json")
        self.assertEqual(len(tab), 4)
        labels = list(tab)
        self.assertEqual(tab[labels[0]], means["full"])
        self.assertEqual(tab[labels[1]], means["naive"])
        self.assertEqual(tab[labels[2]], means["cacheblend"])
        self.assertEqual(tab[labels[3]], means["prophetkv"])

    def test_musique_15b_chat_table_matches_result_json(self):
        tab = readme_table("bench/results/musique_1.5b_n150_p02_chat.json")
        means = json_means("musique_1.5b_n150_p02_chat.json")
        self.assertEqual(len(tab), 4)
        labels = list(tab)
        self.assertEqual(tab[labels[0]], means["full"])
        self.assertEqual(tab[labels[1]], means["naive"])
        self.assertEqual(tab[labels[2]], means["cacheblend"])
        self.assertEqual(tab[labels[3]], means["prophetkv"])

    def test_musique_05b_chat_table_matches_result_json(self):
        tab = readme_table("bench/results/musique_0.5b_n150_p02_chat.json")
        means = json_means("musique_0.5b_n150_p02_chat.json")
        self.assertEqual(len(tab), 4)
        labels = list(tab)
        self.assertEqual(tab[labels[0]], means["full"])
        self.assertEqual(tab[labels[1]], means["naive"])
        self.assertEqual(tab[labels[2]], means["cacheblend"])
        self.assertEqual(tab[labels[3]], means["prophetkv"])

    def test_wikimqa_15b_table_matches_result_json(self):
        tab = readme_table("bench/results/wikimqa_1.5b_n150_p02.json")
        means = json_means("wikimqa_1.5b_n150_p02.json")
        self.assertEqual(len(tab), 4)
        labels = list(tab)
        self.assertEqual(tab[labels[0]], means["full"])
        self.assertEqual(tab[labels[1]], means["naive"])
        self.assertEqual(tab[labels[2]], means["cacheblend"])
        self.assertEqual(tab[labels[3]], means["prophetkv"])


    def test_wikimqa_05b_table_matches_result_json(self):
        tab = readme_table("bench/results/wikimqa_0.5b_n150_p02.json")
        means = json_means("wikimqa_0.5b_n150_p02.json")
        self.assertEqual(len(tab), 4)
        labels = list(tab)
        self.assertEqual(tab[labels[0]], means["full"])
        self.assertEqual(tab[labels[1]], means["naive"])
        self.assertEqual(tab[labels[2]], means["cacheblend"])
        self.assertEqual(tab[labels[3]], means["prophetkv"])


    def test_wikimqa_15b_chat_table_matches_result_json(self):
        tab = readme_table("bench/results/wikimqa_1.5b_n150_p02_chat.json")
        means = json_means("wikimqa_1.5b_n150_p02_chat.json")
        self.assertEqual(len(tab), 4)
        labels = list(tab)
        self.assertEqual(tab[labels[0]], means["full"])
        self.assertEqual(tab[labels[1]], means["naive"])
        self.assertEqual(tab[labels[2]], means["cacheblend"])
        self.assertEqual(tab[labels[3]], means["prophetkv"])

    def test_0p5b_wikimqa_chat_table_matches_result_json(self):
        tab = readme_table("bench/results/wikimqa_0.5b_n150_p02_chat.json")
        means = json_means("wikimqa_0.5b_n150_p02_chat.json")
        self.assertEqual(len(tab), 4)
        labels = list(tab)
        self.assertEqual(tab[labels[0]], means["full"])
        self.assertEqual(tab[labels[1]], means["naive"])
        self.assertEqual(tab[labels[2]], means["cacheblend"])
        self.assertEqual(tab[labels[3]], means["prophetkv"])


class TestReadmeAtAGlance(unittest.TestCase):
    """The summary block at the top of the Evaluation section quotes stored files."""

    EVALS = ["musique_3b_n150_p02_cudnn.json", "musique_0.5b_n150_p02.json",
             "musique_1.5b_n150_p02.json", "wikimqa_1.5b_n150_p02.json",
             "wikimqa_0.5b_n150_p02.json", "wikimqa_0.5b_n150_p02_chat.json",
             "wikimqa_1.5b_n150_p02_chat.json", "musique_1.5b_n150_p02_chat.json",
             "musique_0.5b_n150_p02_chat.json", "wikimqa_3b_n150_p02.json"]
    SWEEPS = ["agreement_sweep_1.5b.json", "agreement_sweep_wikimqa_1.5b.json",
              "agreement_sweep_wikimqa_1.5b_chat.json", "agreement_sweep_0.5b.json",
              "agreement_sweep_0.5b_wikimqa.json", "agreement_sweep_musique_1.5b_chat.json",
              "agreement_sweep_musique_0.5b_chat.json",
              "agreement_sweep_wikimqa_0.5b_chat.json", "agreement_sweep_musique_3b.json"]
    # the nine sweep settings as (result pattern, power file)
    SETTINGS = [("musique_1.5b_n150_sweep_p{}.json", "power_1.5b.json"),
                ("wikimqa_1.5b_n150_sweep_p{}.json", "power_wikimqa_1.5b.json"),
                ("wikimqa_1.5b_n150_sweep_chat_p{}.json", "power_wikimqa_1.5b_chat.json"),
                ("musique_0.5b_n150_sweep_p{}.json", "power_0.5b.json"),
                ("wikimqa_0.5b_n150_sweep_p{}.json", "power_wikimqa_0.5b.json"),
                ("musique_1.5b_n150_sweep_chat_p{}.json", "power_musique_1.5b_chat.json"),
                ("musique_0.5b_n150_sweep_chat_p{}.json", "power_musique_0.5b_chat.json"),
                ("wikimqa_0.5b_n150_sweep_chat_p{}.json", "power_wikimqa_0.5b_chat.json"),
                ("musique_3b_n150_sweep_p{}.json", "power_musique_3b.json")]

    def setUp(self):
        text = README
        i = text.index("What the measurements show at a glance")
        self.block = " ".join(text[i:text.index("**Qwen2.5-3B-Instruct**", i)].split())
        sys.path.insert(0, str(ROOT))
        from bench import stats
        self.stats = stats

    def test_agreement_sequence_quoted_from_the_sweep_file(self):
        d = json.loads((RES / "agreement_sweep_1.5b.json").read_text())
        seq = [s["pairs"]["full-prophetkv"]["same"] for s in d["settings"][:4]]
        self.assertEqual(seq, [31, 38, 50, 71])
        self.assertIn("ProphetKV " + " \u2192 ".join(map(str, seq)) + " of 150", self.block)
        self.assertEqual(len(self.SWEEPS), len(self.SETTINGS))
        # "rises with the recompute ratio in every n = 150 sweep": agreement with
        # full is non-decreasing in p for both rules wherever both were run
        for name in self.SWEEPS:
            d = json.loads((RES / name).read_text())
            prev = {}
            for s in d["settings"]:
                for key, v in s["pairs"].items():
                    if key.startswith("full-"):
                        if key in prev:
                            self.assertGreaterEqual(v["same"], prev[key], (name, key))
                        prev[key] = v["same"]

    def test_p1_identity_in_every_sweep(self):
        for name in self.SWEEPS:
            last = json.loads((RES / name).read_text())["settings"][-1]
            self.assertEqual((last["p"], last["pairs"]["full-prophetkv"]["same"]), (1.0, 150), name)
        self.assertIn("150/150 examples in every sweep", self.block)

    def test_against_naive_reuse_counts(self):
        above, level = 0, []
        for name in self.EVALS:
            ex = json.loads((RES / name).read_text())["examples"]
            f = lambda m: [e["modes"][m]["f1"] for e in ex]
            a = self.stats.summarize(self.stats.paired_diffs(f("cacheblend"), f("naive")))
            b = self.stats.summarize(self.stats.paired_diffs(f("prophetkv"), f("naive")))
            self.assertGreater(a["mean"], 0, name)
            if b["mean"] > 0:
                above += 1
            else:
                level.append((name, b["mean"]))
        self.assertEqual(len(self.EVALS), 10)
        self.assertEqual(above, 9)
        self.assertEqual(len(level), 1)
        self.assertIn("CacheBlend scores above naive reuse in all ten n = 150 evaluations "
                      "below and ProphetKV in nine", self.block)
        # the exception is quoted to three decimals with a real minus sign
        name, mean = level[0]
        self.assertEqual(name, "wikimqa_1.5b_n150_p02_chat.json")
        self.assertIn(f"level with naive reuse (\u2212{abs(mean):.3f})", self.block)

    def test_wikimqa_1p5b_examples_quoted(self):
        ex = json.loads((RES / "wikimqa_1.5b_n150_p02.json").read_text())["examples"]
        f = lambda m: [e["modes"][m]["f1"] for e in ex]
        cb = self.stats.summarize(self.stats.paired_diffs(f("cacheblend"), f("naive")))["mean"]
        pk = self.stats.summarize(self.stats.paired_diffs(f("prophetkv"), f("naive")))["mean"]
        self.assertIn(f"CacheBlend +{cb:.3f}, ProphetKV +{pk:.3f}", self.block)

    def test_prophetkv_vs_cacheblend_n_150(self):
        tmax = 0.0
        n_pairs = 0
        s15 = [x for x in self.SETTINGS if "1.5b" in x[0]]   # the four 1.5B sweeps
        self.assertEqual(len(s15), 4)
        for pat, _ in s15:
            for p in ("0.1", "0.2", "0.3", "0.5"):
                ex = json.loads((RES / pat.format(p)).read_text())["examples"]
                f = lambda m: [e["modes"][m]["f1"] for e in ex]
                c = self.stats.summarize(self.stats.paired_diffs(f("prophetkv"), f("cacheblend")))
                tmax = max(tmax, abs(c["t"]))
                n_pairs += 1
        self.assertEqual(n_pairs, 16)
        self.assertIn(f"Across the sixteen ratio pairs of the 1.5B sweeps |t| \u2264 {tmax:.2f}",
                      self.block)
        # the MDE range is quoted for those sixteen ProphetKV-CacheBlend pairs
        mdes = [r["mde"] for _, pf in s15
                for r in json.loads((RES / pf).read_text())["rows"]
                if r["pair"] == "prophetkv-cacheblend"]
        self.assertEqual(len(mdes), 16)
        self.assertIn("for those pairs the minimum detectable effect at 80 % power is "
                      f"{min(mdes):.3f}\u2013{max(mdes):.3f} F1", self.block)
        # the one significant n = 150 pair is 3B / WikiMQA
        sig = []
        for name in self.EVALS:
            ex = json.loads((RES / name).read_text())["examples"]
            f = lambda m: [e["modes"][m]["f1"] for e in ex]
            c = self.stats.summarize(self.stats.paired_diffs(f("prophetkv"), f("cacheblend")))
            if c["p"] < 0.05:
                sig.append((name, c))
        self.assertEqual(len(sig), 1)
        name, c = sig[0]
        self.assertEqual(name, "wikimqa_3b_n150_p02.json")
        self.assertIn("In nine of the ten n = 150 evaluations at p = 0.2 the ProphetKV "
                      "\u2212 CacheBlend difference is not significant; the exception is "
                      f"3B / WikiMQA (ProphetKV +{c['mean']:.3f}, SE {c['se']:.3f}, "
                      f"t {c['t']:.2f}, p {c['p']:.3f}, one of five comparisons "
                      f"\u2014 three of the five pass 0.05/5 = 0.01)", self.block)
        self.assertNotIn("not resolved at n = 150", self.block)

    def test_f1_trend_sentence(self):
        """'Mean F1 follows in only six of the eighteen rule columns ... in eight ...'"""
        monotone, small = [], 0
        gains = {}
        for pat, _ in self.SETTINGS:
            runs = [json.loads((RES / pat.format(q)).read_text())["examples"]
                    for q in ("0.1", "0.2", "0.3", "0.5")]
            for m in ("cacheblend", "prophetkv"):
                f = lambda ex, m=m: [e["modes"][m]["f1"] for e in ex]
                seq = [sum(f(ex)) / len(ex) for ex in runs]
                if [round(x, 4) for x in seq] == sorted(round(x, 4) for x in seq):
                    monotone.append((pat, m))
                c = self.stats.summarize(self.stats.paired_diffs(f(runs[-1]), f(runs[0])))
                gains[(pat, m)] = c
                small += abs(c["mean"]) < c["se"]
        self.assertEqual(len(monotone), 6)
        self.assertEqual(small, 8)
        self.assertIn("Mean F1 follows in only six of the eighteen rule columns (both rules in the "
                      "two 0.5B chat-layout sweeps, plus two 1.5B columns); in eight the change "
                      "from p = 0.1 to 0.5 is smaller than its standard error.", self.block)
        # the strongest column survives Bonferroni over the eighteen columns
        strongest = max(gains.values(), key=lambda c: abs(c["mean"]) / c["se"])
        self.assertLess(strongest["p"] * 18, 0.05)
        self.assertNotIn("shows no trend", self.block)

    def test_reuse_below_full_at_small_ratios_bullet(self):
        """ProphetKV 0.066–0.069 below full and survives Holm in both sweeps;
        CacheBlend 0.058–0.064 below, surviving Holm only in Musique chat."""
        loss, holm = {}, {}
        for key, name in (("Musique chat 0.5B", "sweep_musique_0.5b_chat_table.json"),
                          ("WikiMQA chat 0.5B", "sweep_wikimqa_0.5b_chat_table.json")):
            rows = json.loads((RES / name).read_text())["rows"]
            for r in rows:
                if r["p"] == 0.1 and r.get("vs_full_t") is not None:
                    loss[(key, r["mode"])] = r["vs_full_df1"]
            h = json.loads((RES / ("holm_" + name.replace("sweep_", "").replace("_table", ""))).read_text())
            for r in h["settings"][0]["rows"]:
                if r["p"] == 0.1:
                    holm[(key, r["mode"])] = r["holm_p"]
        self.assertEqual(len(loss), 4)
        self.assertTrue(all(v < 0 for v in loss.values()))
        keys = ("Musique chat 0.5B", "WikiMQA chat 0.5B")
        pkv = [abs(loss[(k, "prophetkv")]) for k in keys]
        cb = [abs(loss[(k, "cacheblend")]) for k in keys]
        self.assertEqual(f"{min(pkv):.3f}\u2013{max(pkv):.3f}", "0.066\u20130.069")
        self.assertEqual(f"{min(cb):.3f}\u2013{max(cb):.3f}", "0.058\u20130.064")
        self.assertIn(f"ProphetKV is {min(pkv):.3f}\u2013{max(pkv):.3f} F1 below full and "
                      "survives the Holm adjustment in both settings", self.block)
        self.assertIn(f"(Musique \u2212{pkv[0]:.3f}, WikiMQA \u2212{pkv[1]:.3f}; adjusted p "
                      f"{holm[(keys[0], 'prophetkv')]:.3f}, {holm[(keys[1], 'prophetkv')]:.3f})",
                      self.block)
        self.assertIn(f"CacheBlend is {min(cb):.3f}\u2013{max(cb):.3f} below full and survives Holm "
                      "only in Musique chat", self.block)
        self.assertIn(f"(\u2212{cb[0]:.3f}, adjusted p {holm[(keys[0], 'cacheblend')]:.3f}; "
                      f"WikiMQA \u2212{cb[1]:.3f}, {holm[(keys[1], 'cacheblend')]:.3f})", self.block)
        self.assertLess(holm[(keys[0], "prophetkv")], 0.05)
        self.assertLess(holm[(keys[1], "prophetkv")], 0.05)
        self.assertLess(holm[(keys[0], "cacheblend")], 0.05)
        self.assertGreaterEqual(holm[(keys[1], "cacheblend")], 0.05)
        # both rules in both sweeps rise monotonically with the ratio
        for pat in ("musique_0.5b_n150_sweep_chat_p{}.json", "wikimqa_0.5b_n150_sweep_chat_p{}.json"):
            for m in ("cacheblend", "prophetkv"):
                seq = [sum(e["modes"][m]["f1"] for e in json.loads((RES / pat.format(q)).read_text())["examples"]) / 150
                       for q in ("0.1", "0.2", "0.3", "0.5")]
                self.assertEqual([round(x, 4) for x in seq], sorted(round(x, 4) for x in seq), (pat, m))

    def test_3b_sweep_bullet_quoted_from_files(self):
        """README 3B / Musique sweep bullet: every figure from the stored table,
        Holm and sweep files."""
        rows = {(r["p"], r["mode"]): r
                for r in json.loads((RES / "sweep_musique_3b_table.json").read_text())["rows"]}
        real = [r for r in rows.values() if r.get("vs_full_t") is not None]
        self.assertEqual(len(real), 8)
        self.assertTrue(all(r["vs_full_df1"] > 0 for r in real))
        self.assertIn(f"from +{min(r['vs_full_df1'] for r in real):.3f} to "
                      f"+{max(r['vs_full_df1'] for r in real):.3f}", self.block)
        for m, lab in (("prophetkv", "ProphetKV"), ("cacheblend", "CacheBlend")):
            seq = ", ".join(f"{rows[(p, m)]['vs_full_df1']:+.3f}".replace("-", "\u2212")
                            for p in (0.1, 0.2, 0.3, 0.5))
            self.assertIn(f"{lab} {seq}", self.block)
        self.assertIn(f"raw p {rows[(0.2, 'prophetkv')]['vs_full_p']:.3f}", self.block)
        self.assertIn(f"CacheBlend at p = 0.5, {rows[(0.5, 'cacheblend')]['vs_full_p']:.3f}",
                      self.block)
        fam = {(r["p"], r["mode"]): r["holm_p"]
               for r in json.loads((RES / "holm_musique_3b.json").read_text())["settings"][0]["rows"]
               if r["holm_p"] is not None}
        self.assertIn(f"neither survives Holm ({fam[(0.2, 'prophetkv')]:.3f}, "
                      f"{fam[(0.5, 'cacheblend')]:.3f})", self.block)
        pairs = {}
        for p in (0.1, 0.2, 0.3, 0.5):
            ex = json.loads((RES / f"musique_3b_n150_sweep_p{p}.json").read_text())["examples"]
            pairs[p] = self.stats.compare([e["modes"]["prophetkv"]["f1"] for e in ex],
                                          [e["modes"]["cacheblend"]["f1"] for e in ex])
        frag = (f"flips sign: {pairs[0.1]['mean']:+.3f} at p = 0.1 (t {pairs[0.1]['t']:.2f}, "
                f"p {pairs[0.1]['p']:.3f}), {pairs[0.2]['mean']:+.3f} at 0.2, "
                f"{pairs[0.3]['mean']:+.3f} at 0.3, {pairs[0.5]['mean']:+.3f} at 0.5")
        self.assertIn(frag.replace("-", "\u2212"), self.block)

    def test_first_token_settings_count(self):
        probes = sorted(p.name for p in RES.glob("first_token_1.5b*_n150_p02*.json"))
        self.assertEqual(len(probes), 4)
        self.assertIn("in the four 1.5B settings probed", self.block)
        # the 3B probe reverses the sharpness order: ProphetKV entropy > full
        d = json.loads((RES / "first_token_3b_n150_p02.json").read_text())
        s = d["summary"]["modes"]
        self.assertGreater(s["prophetkv"]["mean_entropy"], s["full"]["mean_entropy"])
        self.assertAlmostEqual(s["prophetkv"]["mean_entropy"] - s["full"]["mean_entropy"],
                               0.2221, places=3)
        self.assertIn("At 3B (Musique raw) the order reverses: ProphetKV is flatter than full",
                      self.block)
        self.assertNotIn("flattest", self.block)
        # the 3B WikiMQA probe: all nine paired differences n.s., no split
        d = json.loads((RES / "first_token_3b_wikimqa_n150_p02.json").read_text())
        ex = d["examples"]
        vals = lambda m, f: [e["modes"][m][f] for e in ex]
        for a, b in (("prophetkv", "full"), ("cacheblend", "full"), ("prophetkv", "cacheblend")):
            for f in ("gold_prob", "top1_prob", "entropy"):
                self.assertGreaterEqual(self.stats.compare(vals(a, f), vals(b, f))["p"], 0.05,
                                        (a, b, f))
        self.assertIn("On the second dataset at 3B (WikiMQA raw) there is no significant "
                      "split: all nine paired differences are non-significant (the confidence "
                      "intervals are wide), so ProphetKV, CacheBlend and full are statistically "
                      "indistinguishable in first-token sharpness", self.block)


if __name__ == "__main__":
    unittest.main()
