"""Tests for bench/overlap.py (selection-set overlap statistics)."""

import io
import json
import sys
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from bench import overlap  # noqa: E402


def _ex(i, C, pkv, cb):
    return {"index": i, "C": C, "Q": 1, "modes": {
        "prophetkv": {"selected_indices": pkv},
        "cacheblend": {"selected_indices": cb},
    }}


class TestOverlap(unittest.TestCase):
    def test_jaccard(self):
        self.assertEqual(overlap.jaccard([1, 2, 3], [1, 2, 3]), 1.0)
        self.assertEqual(overlap.jaccard([1, 2], [3, 4]), 0.0)
        self.assertAlmostEqual(overlap.jaccard([1, 2], [2, 3]), 1 / 3)
        self.assertEqual(overlap.jaccard([], []), 0.0)

    def test_containment(self):
        self.assertEqual(overlap.containment([1, 2], [1, 2, 3, 4]), 1.0)
        self.assertAlmostEqual(overlap.containment([1, 2, 3], [1, 2, 9]), 2 / 3)
        self.assertEqual(overlap.containment([], [1]), 0.0)

    def test_summarize(self):
        ex = [_ex(0, 10, [0, 1, 2], [1, 2, 3]), _ex(1, 10, [4, 5], [4, 5])]
        s = overlap.summarize(ex)
        self.assertEqual(s["n"], 2)
        self.assertAlmostEqual(s["mean_jaccard"], 0.75)
        self.assertAlmostEqual(s["mean_containment"], (2 / 3 + 1) / 2)
        self.assertAlmostEqual(s["mean_rel_pos"]["prophetkv"], (0.1 + 0.45) / 2)
        self.assertAlmostEqual(s["mean_rel_pos"]["cacheblend"], (0.2 + 0.45) / 2)
        self.assertAlmostEqual(s["mean_size"]["prophetkv"], 2.5)

    def test_summarize_without_indices_raises(self):
        with self.assertRaises(ValueError):
            overlap.summarize([{"C": 3, "modes": {"prophetkv": {}, "cacheblend": {}}}])

    def test_main_accepts_a_plain_list(self):
        ex = [_ex(0, 10, [0, 1, 2], [1, 2, 3])]
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "r.json"
            p.write_text(json.dumps(ex))          # top-level list, no wrapper
            buf = io.StringIO()
            with redirect_stdout(buf):
                rc = overlap.main([str(p)])
        self.assertEqual(rc, 0)
        self.assertIn("mean Jaccard", buf.getvalue())

    def test_main_prints(self):
        ex = [_ex(0, 10, [0, 1, 2], [1, 2, 3])]
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "r.json"
            p.write_text(json.dumps({"model": "toy", "examples": ex}))
            buf = io.StringIO()
            with redirect_stdout(buf):
                rc = overlap.main([str(p)])
        self.assertEqual(rc, 0)
        out = buf.getvalue()
        self.assertIn("mean Jaccard", out)
        self.assertIn("prophetkv", out)


if __name__ == "__main__":
    unittest.main()
