"""CPU tests for bench/first_token_crosscheck.py."""

import unittest
from types import SimpleNamespace

from bench.first_token_crosscheck import classify_mismatch, match_counts


class FakeTok:
    """Maps the first character of a stored text to its code point."""

    def __call__(self, text, add_special_tokens=False):
        return SimpleNamespace(input_ids=[ord(text[0])] if text else [])

    def decode(self, ids):
        return chr(ids[0])


class MergeTok(FakeTok):
    """Like FakeTok, but the two-character prefix "wi" is a single token 900."""

    def __call__(self, text, add_special_tokens=False):
        if text.startswith("wi"):
            return SimpleNamespace(input_ids=[900])
        return SimpleNamespace(input_ids=[ord(text[0])] if text else [])

    def decode(self, ids):
        if ids[0] == 900:
            return "wi"
        return chr(ids[0])


def _rec(idx, top1_full, top1_pkv, probs=(0.5, 0.4)):
    return {"index": idx, "modes": {
        "full": {"top1": top1_full, "topk_probs": list(probs)},
        "prophetkv": {"top1": top1_pkv, "topk_probs": list(probs)}}}


def _eval(idx, text_full, text_pkv):
    return {"index": idx, "modes": {"full": {"text": text_full},
                                    "prophetkv": {"text": text_pkv}}}


class TestClassifyMismatch(unittest.TestCase):
    def test_decode_boundary_when_decoded_token_is_a_prefix(self):
        rec = {"top1": ord("w"), "topk_probs": [0.3, 0.2]}
        self.assertEqual(classify_mismatch(rec, "willa kenoyer", MergeTok()), "decode_boundary")

    def test_tie_when_top_two_probabilities_are_equal(self):
        rec = {"top1": ord("a"), "topk_probs": [0.2, 0.2]}
        self.assertEqual(classify_mismatch(rec, "bbb", FakeTok()), "tie")

    def test_other_otherwise(self):
        rec = {"top1": ord("a"), "topk_probs": [0.3, 0.2]}
        self.assertEqual(classify_mismatch(rec, "bbb", FakeTok()), "other")


class TestMatchCounts(unittest.TestCase):
    def test_counts_and_classification_per_mode(self):
        probe = [_rec(0, ord("a"), ord("x")),
                 _rec(1, ord("w"), ord("b")),
                 _rec(2, ord("a"), ord("c"))]
        ev = [_eval(0, "abc", "xyz"),
              _eval(1, "willow", "bbb"),
              _eval(2, "bbb", "ccc")]
        out = match_counts(probe, ev, MergeTok())
        full = out["full"]
        self.assertEqual(full["total"], 3)
        self.assertEqual(full["matched"], 1)
        self.assertEqual(full["decode_boundary"], 1)
        self.assertEqual(full["other"], 1)
        self.assertEqual(full["tie"], 0)
        self.assertEqual([mm["index"] for mm in full["mismatches"]], [1, 2])
        self.assertEqual(full["mismatches"][0]["kind"], "decode_boundary")
        self.assertEqual(full["mismatches"][0]["top1_token"], "w")
        # prophetkv: index 0 matches? "xyz" -> 'x' == ord('x') yes; 1 "bbb" -> 'b' == 'b' yes; 2 "ccc" -> 'c' == 'c' yes
        self.assertEqual(out["prophetkv"]["matched"], 3)
        self.assertEqual(out["naive"]["total"], 0)
        self.assertIsNone(out["naive"]["rate"])

    def test_tie_counted(self):
        probe = [_rec(0, ord("a"), ord("x"), probs=(0.2, 0.2))]
        ev = [_eval(0, "bbb", "xyz")]
        out = match_counts(probe, ev, FakeTok())
        self.assertEqual(out["full"]["tie"], 1)
        self.assertEqual(out["full"]["other"], 0)

    def test_stored_first_token_id_is_preferred_over_text(self):
        probe = [_rec(0, ord("a"), ord("x"))]
        ev = [{"index": 0, "modes": {"full": {"text": "zzz", "first_token_id": ord("a")},
                                     "prophetkv": {"text": "xyz", "first_token_id": ord("x")}}}]
        out = match_counts(probe, ev, FakeTok())
        self.assertEqual(out["full"]["matched"], 1)
        self.assertEqual(out["prophetkv"]["matched"], 1)

    def test_empty_text_and_index_mismatch_are_skipped(self):
        probe = [_rec(0, ord("a"), ord("x"))]
        ev = [_eval(5, "abc", "xyz")]
        out = match_counts(probe, ev, FakeTok())
        self.assertEqual(out["full"]["total"], 0)
        probe = [_rec(0, ord("a"), ord("x"))]
        ev = [_eval(0, "", "xyz")]
        out = match_counts(probe, ev, FakeTok())
        self.assertEqual(out["full"]["total"], 0)
        self.assertEqual(out["prophetkv"]["matched"], 1)


if __name__ == "__main__":
    unittest.main()
