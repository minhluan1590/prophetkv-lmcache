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
        tab = readme_table("bench/results/musique_3b_n150_p02.json")
        means = json_means("musique_3b_n150_p02.json")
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

class TestReadmeAtAGlance(unittest.TestCase):
    """The summary block at the top of the Evaluation section quotes stored files."""

    EVALS = ["musique_3b_n150_p02.json", "musique_0.5b_n150_p02_cudnn.json",
             "musique_1.5b_n150_p02_cudnn.json", "wikimqa_1.5b_n150_p02.json",
             "wikimqa_0.5b_n150_p02.json", "wikimqa_1.5b_n150_p02_chat.json",
             "musique_1.5b_n150_p02_chat.json", "musique_0.5b_n150_p02_chat.json"]
    SWEEPS = ["agreement_sweep_1.5b.json", "agreement_sweep_wikimqa_1.5b.json",
              "agreement_sweep_wikimqa_1.5b_chat.json", "agreement_sweep_0.5b.json",
              "agreement_sweep_0.5b_wikimqa.json"]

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
        self.assertEqual(above, 7)
        self.assertEqual(len(level), 1)
        self.assertIn("CacheBlend scores above naive reuse in all eight n = 150 evaluations "
                      "below and ProphetKV in seven", self.block)
        # the exception is quoted to three decimals with a real minus sign
        name, mean = level[0]
        self.assertIn(name, "wikimqa_1.5b_n150_p02_chat.json")
        self.assertIn(f"level with it (\u2212{abs(mean):.3f})", self.block)

    def test_wikimqa_1p5b_examples_quoted(self):
        ex = json.loads((RES / "wikimqa_1.5b_n150_p02.json").read_text())["examples"]
        f = lambda m: [e["modes"][m]["f1"] for e in ex]
        cb = self.stats.summarize(self.stats.paired_diffs(f("cacheblend"), f("naive")))["mean"]
        pk = self.stats.summarize(self.stats.paired_diffs(f("prophetkv"), f("naive")))["mean"]
        self.assertIn(f"CacheBlend +{cb:.3f}, ProphetKV +{pk:.3f}", self.block)

    def test_not_resolved_at_n_150(self):
        tmax = 0.0
        for pat in ("musique_1.5b_n150_sweep_p{}.json", "wikimqa_1.5b_n150_sweep_p{}.json",
                    "wikimqa_1.5b_n150_sweep_chat_p{}.json"):
            for p in ("0.1", "0.2", "0.3", "0.5"):
                ex = json.loads((RES / pat.format(p)).read_text())["examples"]
                f = lambda m: [e["modes"][m]["f1"] for e in ex]
                c = self.stats.summarize(self.stats.paired_diffs(f("prophetkv"), f("cacheblend")))
                tmax = max(tmax, abs(c["t"]))
        self.assertIn(f"ratio pairs of the 1.5B sweeps |t| \u2264 {tmax:.2f}", self.block)
        # the MDE range is quoted for those twelve ProphetKV-CacheBlend pairs
        mdes = [r["mde"] for f in ("power_1.5b.json", "power_wikimqa_1.5b.json",
                                   "power_wikimqa_1.5b_chat.json")
                for r in json.loads((RES / f).read_text())["rows"]
                if r["pair"] == "prophetkv-cacheblend"]
        self.assertEqual(len(mdes), 12)
        self.assertIn("for those pairs the minimum detectable effect at 80 % power is "
                      f"{min(mdes):.3f}\u2013{max(mdes):.3f} F1", self.block)

    def test_f1_trend_sentence(self):
        """'Mean F1 follows in only two of the ten rule columns ... in six ...'"""
        settings = ["musique_1.5b_n150_sweep_p{}.json", "wikimqa_1.5b_n150_sweep_p{}.json",
                    "wikimqa_1.5b_n150_sweep_chat_p{}.json", "musique_0.5b_n150_sweep_p{}.json",
                    "wikimqa_0.5b_n150_sweep_p{}.json"]
        monotone, small = [], 0
        chat = None
        for pat in settings:
            runs = [json.loads((RES / pat.format(q)).read_text())["examples"]
                    for q in ("0.1", "0.2", "0.3", "0.5")]
            for m in ("cacheblend", "prophetkv"):
                f = lambda ex, m=m: [e["modes"][m]["f1"] for e in ex]
                seq = [sum(f(ex)) / len(ex) for ex in runs]
                if [round(x, 4) for x in seq] == sorted(round(x, 4) for x in seq):
                    monotone.append((pat, m))
                c = self.stats.summarize(self.stats.paired_diffs(f(runs[-1]), f(runs[0])))
                small += abs(c["mean"]) < c["se"]
                if pat == "wikimqa_1.5b_n150_sweep_chat_p{}.json" and m == "cacheblend":
                    chat = (seq, c)
        self.assertEqual(len(monotone), 2)
        self.assertEqual(small, 6)
        self.assertIn("Mean F1 follows in only two of the ten rule columns", self.block)
        self.assertIn(f"(1.5B / WikiMQA chat, CacheBlend: {chat[0][0]:.3f} \u2192 {chat[0][-1]:.3f}, "
                      f"p = {chat[1]['p']:.3f}); in six the change", self.block)
        self.assertLess(chat[1]["p"] * 10, 0.05)   # survives Bonferroni over the ten columns
        self.assertNotIn("shows no trend", self.block)

    def test_first_token_settings_count(self):
        probes = sorted(p.name for p in RES.glob("first_token_1.5b*_n150_p02*.json"))
        self.assertEqual(len(probes), 4)
        self.assertIn("in the four settings probed", self.block)


if __name__ == "__main__":
    unittest.main()
