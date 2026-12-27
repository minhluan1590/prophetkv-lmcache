"""The README result tables must equal the stored result JSON (3 decimals)."""

import json
import pathlib
import re
import unittest

ROOT = pathlib.Path(__file__).resolve().parents[1]
README = (ROOT / "README.md").read_text()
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


if __name__ == "__main__":
    unittest.main()
