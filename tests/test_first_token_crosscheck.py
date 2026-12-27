"""CPU tests for bench/first_token_crosscheck.py."""

import unittest
from types import SimpleNamespace

from bench.first_token_crosscheck import match_counts


class FakeTok:
    """Maps the first character of a stored text to its code point."""

    def __call__(self, text, add_special_tokens=False):
        return SimpleNamespace(input_ids=[ord(text[0])] if text else [])


def _probe(idx, top1_full, top1_pkv):
    return {"index": idx, "modes": {"full": {"top1": top1_full},
                                    "prophetkv": {"top1": top1_pkv}}}


def _eval(idx, text_full, text_pkv):
    return {"index": idx, "modes": {"full": {"text": text_full},
                                    "prophetkv": {"text": text_pkv}}}


class TestMatchCounts(unittest.TestCase):
    def test_counts_per_mode_and_skips_missing(self):
        probe = [_probe(0, ord("a"), ord("x")), _probe(1, ord("b"), ord("y"))]
        ev = [_eval(0, "abc", "xyz"), _eval(1, "bbb", "zzz")]
        out = match_counts(probe, ev, FakeTok())
        self.assertEqual(out["full"], {"matched": 2, "total": 2, "rate": 1.0})
        self.assertEqual(out["prophetkv"], {"matched": 1, "total": 2, "rate": 0.5})
        self.assertEqual(out["naive"], {"matched": 0, "total": 0, "rate": None})

    def test_empty_text_is_not_counted(self):
        probe = [_probe(0, ord("a"), ord("x"))]
        ev = [_eval(0, "", "xyz")]
        out = match_counts(probe, ev, FakeTok())
        self.assertEqual(out["full"], {"matched": 0, "total": 0, "rate": None})
        self.assertEqual(out["prophetkv"]["matched"], 1)

    def test_index_mismatch_is_skipped(self):
        probe = [_probe(0, ord("a"), ord("x"))]
        ev = [_eval(5, "abc", "xyz")]
        out = match_counts(probe, ev, FakeTok())
        self.assertEqual(out["full"]["total"], 0)


if __name__ == "__main__":
    unittest.main()
