"""The claims in FINDINGS §4 that rest on stored artifacts stay checkable."""

import json
import pathlib
import unittest

ROOT = pathlib.Path(__file__).resolve().parents[1]
RES = ROOT / "bench" / "results"


def _load(name):
    return json.loads((RES / name).read_text())


class TestStoredEvidence(unittest.TestCase):
    def _same_count(self, n3_name):
        new = _load(n3_name)["examples"]
        old = _load("musique_0.5b_n150_p02.json")["examples"][: len(new)]
        same = total = 0
        for a, b in zip(new, old):
            for m in ("full", "naive", "cacheblend", "prophetkv"):
                total += 1
                if a["modes"][m]["text"] == b["modes"][m]["text"] and \
                        a["modes"][m]["f1"] == b["modes"][m]["f1"]:
                    same += 1
        return same, total

    def test_lmhead_change_reproduced_first3_12_of_12(self):
        same, total = self._same_count("musique_0.5b_n3_p02_lmhead.json")
        self.assertEqual((same, total), (12, 12))

    def test_cudnn_change_reproduced_first3_10_of_12(self):
        same, total = self._same_count("musique_0.5b_n3_p02_cudnn.json")
        self.assertEqual((same, total), (10, 12))

    def test_attn_microbench_summary_matches_its_rows(self):
        d = _load("attn_microbench_0.5b.json")
        rows = d["first_call_sweep"]
        s = d["first_call_summary"]
        self.assertEqual(s["n"], len(rows))
        self.assertEqual(s["first_ms_min"], min(r["first_ms"] for r in rows))
        self.assertEqual(s["first_ms_max"], max(r["first_ms"] for r in rows))
        # cuDNN faster than default on the benchmark shape; deterministic
        self.assertLess(d["backends_ms"]["cudnn"], d["backends_ms"]["default"])
        self.assertTrue(d["agreement"]["cudnn_deterministic"])
        self.assertEqual(d["agreement"]["cudnn_max_abs_diff_two_calls"], 0.0)
        self.assertLess(d["agreement"]["cudnn_vs_default_max_abs_diff"], 0.002)
        # each new shape's first call is slower than the second call
        for r in rows:
            self.assertGreater(r["first_ms"], r["second_ms"])


if __name__ == "__main__":
    unittest.main()
