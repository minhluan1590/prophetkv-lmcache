"""CPU tests for bench/first_token_probe.py: gold token ids, per-mode logit
statistics and the cross-mode summary."""

import math
import unittest
from types import SimpleNamespace

import torch

from bench.first_token_probe import (
    gold_first_token_ids,
    parse_args,
    probe_logits,
    summarize,
)


class FakeTok:
    """Character-level fake: " word" -> one token id = ord(first letter)."""

    def __call__(self, text, add_special_tokens=False):
        s = text[1:] if text.startswith(" ") else text
        return SimpleNamespace(input_ids=[ord(s[0])] if s else [])


class TestGoldFirstTokenIds(unittest.TestCase):
    def test_flat_and_nested_answers(self):
        ex = {"answers": [["hello world", "hi"], "bye"]}
        self.assertEqual(gold_first_token_ids(ex, FakeTok()), sorted({ord("h"), ord("b")}))

    def test_empty_and_whitespace_answers_ignored(self):
        ex = {"answers": [["", "  "], "ok"]}
        self.assertEqual(gold_first_token_ids(ex, FakeTok()), [ord("o")])

    def test_duplicate_first_tokens_collapse(self):
        ex = {"answers": [["hello", "help"], "hi"]}
        self.assertEqual(gold_first_token_ids(ex, FakeTok()), [ord("h")])

    def test_leading_space_follows_layout(self):
        class PrefixTok:
            def __call__(self, text, add_special_tokens=False):
                return SimpleNamespace(input_ids=[ord(text[0])])
        ex = {"answers": ["Paris"]}
        self.assertEqual(gold_first_token_ids(ex, PrefixTok()), [ord(" ")])
        self.assertEqual(gold_first_token_ids(ex, PrefixTok(), leading_space=False), [ord("P")])


class TestProbeLogits(unittest.TestCase):
    def test_top1_and_entropy_on_known_distribution(self):
        logits = torch.tensor([2.0, 1.0, 0.0, 0.0])
        rec = probe_logits(logits, gold_ids=None, k=2)
        p = torch.softmax(logits, dim=-1)
        self.assertEqual(rec["top1"], 0)
        self.assertEqual(rec["topk_ids"], [0, 1])
        self.assertAlmostEqual(rec["top1_prob"], float(p[0]), places=5)
        expected_entropy = float(-(p * torch.log(p)).sum())
        self.assertAlmostEqual(rec["entropy"], expected_entropy, places=3)
        self.assertIsNone(rec["gold_prob"])
        self.assertIsNone(rec["gold_rank"])

    def test_gold_prob_and_rank(self):
        logits = torch.tensor([2.0, 1.0, 0.0, 0.0])
        p = torch.softmax(logits, dim=-1)
        rec = probe_logits(logits, gold_ids=[1], k=3)
        self.assertAlmostEqual(rec["gold_prob"], float(p[1]), places=5)
        self.assertEqual(rec["gold_rank"], 1)  # one token strictly more probable

    def test_uniform_entropy_is_log_vocab(self):
        rec = probe_logits(torch.zeros(8), gold_ids=None, k=1)
        self.assertAlmostEqual(rec["entropy"], math.log(8), places=3)
        self.assertAlmostEqual(rec["top1_prob"], 1 / 8, places=5)


def _rec(full_top1, full_gp, pkv_top1, pkv_gp, gold_ids=(7,)):
    return {
        "gold_ids": list(gold_ids),
        "modes": {
            "full": {"top1": full_top1, "top1_prob": 0.5, "entropy": 1.0,
                     "gold_prob": full_gp, "gold_rank": 0},
            "prophetkv": {"top1": pkv_top1, "top1_prob": 0.5, "entropy": 1.0,
                          "gold_prob": pkv_gp, "gold_rank": 0},
        },
    }


class TestSummarize(unittest.TestCase):
    def test_agreement_and_gold_prob_counts(self):
        recs = [
            _rec(7, 0.5, 7, 0.4),    # agree; full higher
            _rec(3, 0.2, 7, 0.6),    # differ; pkv higher
            _rec(7, 0.3, 7, 0.3),    # agree; tie
        ]
        s = summarize(recs)
        self.assertEqual(s["n"], 3)
        pair = s["pairs"]["prophetkv vs full"]
        self.assertEqual(pair["n"], 3)
        self.assertAlmostEqual(pair["top1_agreement"], 2 / 3, places=3)
        self.assertEqual((pair["gold_prob_wins"], pair["gold_prob_losses"],
                          pair["gold_prob_ties"]), (1, 1, 1))
        self.assertAlmostEqual(pair["gold_prob_mean_diff"], (0.4 - 0.5 + 0.6 - 0.2) / 3, places=5)
        self.assertNotIn("cacheblend vs full", s["pairs"])

    def test_mode_stats(self):
        recs = [_rec(7, 0.5, 7, 0.4), _rec(3, 0.2, 7, 0.6)]
        s = summarize(recs)
        full = s["modes"]["full"]
        self.assertEqual(full["n"], 2)
        self.assertAlmostEqual(full["mean_gold_prob"], 0.35, places=3)
        self.assertAlmostEqual(full["top1_gold_hit_rate"], 0.5, places=3)
        pkv = s["modes"]["prophetkv"]
        self.assertAlmostEqual(pkv["top1_gold_hit_rate"], 1.0, places=3)
        self.assertAlmostEqual(pkv["mean_gold_prob"], 0.5, places=3)
        self.assertEqual(pkv["median_gold_rank"], 0)


class TestParseArgs(unittest.TestCase):
    def test_defaults_and_overrides(self):
        a = parse_args(["--dataset", "d.json"])
        self.assertEqual(a.model, "Qwen/Qwen2.5-1.5B-Instruct")
        self.assertEqual(a.p, 0.2)
        self.assertEqual(a.layout, "raw")
        self.assertEqual(a.topk, 5)
        b = parse_args(["--dataset", "d.json", "--p", "0.3", "--layout", "chat", "--topk", "3"])
        self.assertEqual((b.p, b.layout, b.topk), (0.3, "chat", 3))


if __name__ == "__main__":
    unittest.main()
