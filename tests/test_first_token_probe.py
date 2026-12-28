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
    """Character-level fake: one token per first letter; a leading space adds 256."""

    def __call__(self, text, add_special_tokens=False):
        if not text:
            return SimpleNamespace(input_ids=[])
        spaced = text.startswith(" ")
        body = text[1:] if spaced else text
        if not body:
            return SimpleNamespace(input_ids=[])
        return SimpleNamespace(input_ids=[(256 if spaced else 0) + ord(body[0])])


def _bare_ids(*words):
    out = set()
    for w in words:
        out.add(ord(w[0]))
        out.add(ord(w[0].swapcase()))
    return out


class TestGoldFirstTokenIds(unittest.TestCase):
    def test_raw_layout_has_bare_and_spaced_and_both_cases(self):
        ex = {"answers": ["paris"]}
        got = gold_first_token_ids(ex, FakeTok())
        self.assertEqual(got, sorted({ord("p"), ord("P"), 256 + ord("p"), 256 + ord("P")}))

    def test_chat_layout_has_bare_only(self):
        ex = {"answers": ["paris"]}
        got = gold_first_token_ids(ex, FakeTok(), raw_layout=False)
        self.assertEqual(got, sorted({ord("p"), ord("P")}))

    def test_flat_and_nested_answers(self):
        ex = {"answers": [["hello world", "hi"], "bye"]}
        got = gold_first_token_ids(ex, FakeTok(), raw_layout=False)
        self.assertEqual(got, sorted(_bare_ids("hello world", "hi", "bye")))

    def test_empty_and_whitespace_answers_ignored(self):
        ex = {"answers": [["", "  "], "ok"]}
        got = gold_first_token_ids(ex, FakeTok(), raw_layout=False)
        self.assertEqual(got, sorted(_bare_ids("ok")))

    def test_duplicate_first_tokens_collapse(self):
        ex = {"answers": [["hello", "help"], "hi"]}
        got = gold_first_token_ids(ex, FakeTok(), raw_layout=False)
        self.assertEqual(got, sorted(_bare_ids("hello", "hi")))

    def test_non_letter_first_char_has_one_case_variant(self):
        ex = {"answers": ["42 apples"]}
        got = gold_first_token_ids(ex, FakeTok(), raw_layout=False)
        self.assertEqual(got, [ord("4")])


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

    def test_gold_prob_takes_best_plausible_variant(self):
        # gold_ids = two case variants; the best one wins, the rank counts tokens above it
        logits = torch.tensor([1.0, 3.0, 2.0, 0.0])
        p = torch.softmax(logits, dim=-1)
        rec = probe_logits(logits, gold_ids=[0, 2], k=2)
        self.assertAlmostEqual(rec["gold_prob"], float(p[2]), places=5)
        self.assertEqual(rec["gold_rank"], 1)

    def test_uniform_entropy_is_log_vocab(self):
        rec = probe_logits(torch.zeros(8), gold_ids=None, k=1)
        self.assertAlmostEqual(rec["entropy"], math.log(8), places=3)
        self.assertAlmostEqual(rec["top1_prob"], 1 / 8, places=5)

    def test_ties_break_to_lowest_token_id(self):
        # greedy torch.argmax returns the first (lowest) index among equal maxima
        logits = torch.tensor([1.0, 2.0, 2.0, 0.0])
        rec = probe_logits(logits, gold_ids=None, k=3)
        self.assertEqual(rec["top1"], 1)
        self.assertEqual(rec["topk_ids"][:2], [1, 2])
        self.assertAlmostEqual(rec["top1_prob"], rec["topk_probs"][0], places=6)

    def test_negative_logits_work(self):
        logits = torch.tensor([-1.0, -2.0, -3.0])
        p = torch.softmax(logits, dim=-1)
        rec = probe_logits(logits, gold_ids=None, k=1)
        self.assertEqual(rec["top1"], 0)
        self.assertAlmostEqual(rec["top1_prob"], float(p[0]), places=5)

    def test_bfloat16_input_matches_float32(self):
        logits = torch.tensor([2.0, 1.0, 0.0], dtype=torch.bfloat16)
        rec = probe_logits(logits, gold_ids=[0], k=2)
        self.assertEqual(rec["top1"], 0)
        self.assertEqual(rec["gold_rank"], 0)

    def test_k_out_of_range_raises(self):
        with self.assertRaises(ValueError):
            probe_logits(torch.zeros(4), gold_ids=None, k=5)
        with self.assertRaises(ValueError):
            probe_logits(torch.zeros(4), gold_ids=None, k=0)

    def test_non_1d_logits_raise(self):
        with self.assertRaises(ValueError):
            probe_logits(torch.zeros(2, 3), gold_ids=None, k=1)


def _rec(full_top1, full_gp, pkv_top1, pkv_gp, gold_ids=(7,), full_rank=0, pkv_rank=0):
    return {
        "gold_ids": list(gold_ids),
        "modes": {
            "full": {"top1": full_top1, "top1_prob": 0.5, "entropy": 1.0,
                     "gold_prob": full_gp, "gold_rank": full_rank},
            "prophetkv": {"top1": pkv_top1, "top1_prob": 0.5, "entropy": 1.0,
                          "gold_prob": pkv_gp, "gold_rank": pkv_rank},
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

    def test_even_n_median_is_the_middle_average(self):
        recs = [_rec(7, 0.5, 7, 0.4, full_rank=1, pkv_rank=1),
                _rec(7, 0.5, 7, 0.4, full_rank=4, pkv_rank=4)]
        s = summarize(recs)
        self.assertEqual(s["modes"]["full"]["median_gold_rank"], 2.5)
        self.assertEqual(s["modes"]["prophetkv"]["median_gold_rank"], 2.5)


class TestParseArgs(unittest.TestCase):
    def test_defaults_and_overrides(self):
        a = parse_args(["--dataset", "d.json"])
        self.assertEqual(a.model, "Qwen/Qwen2.5-1.5B-Instruct")
        self.assertEqual(a.p, 0.2)
        self.assertEqual(a.layout, "raw")
        self.assertEqual(a.topk, 5)
        self.assertEqual(a.stage1_attention, "dense")
        b = parse_args(["--dataset", "d.json", "--p", "0.3", "--layout", "chat", "--topk", "3",
                        "--stage1-attention", "bf16"])
        self.assertEqual((b.p, b.layout, b.topk, b.stage1_attention), (0.3, "chat", 3, "bf16"))


if __name__ == "__main__":
    unittest.main()
