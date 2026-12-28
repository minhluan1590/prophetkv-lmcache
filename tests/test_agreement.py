"""CPU tests for bench/agreement.py (exact-text agreement between modes)."""

import io
import json
import pathlib
import tempfile
import unittest
from contextlib import redirect_stdout

from bench.agreement import agreement, attach_reference, main, norm_text, print_markdown


def _e(full, cb=None, pkv=None, naive=None):
    modes = {"full": {"text": full}}
    if naive is not None:
        modes["naive"] = {"text": naive}
    if cb is not None:
        modes["cacheblend"] = {"text": cb}
    if pkv is not None:
        modes["prophetkv"] = {"text": pkv}
    return {"modes": modes}


class TestNorm(unittest.TestCase):
    def test_collapses_and_strips(self):
        self.assertEqual(norm_text("  charles  county, maryland."), "charles county, maryland.")
        self.assertEqual(norm_text("abc"), "abc")
        self.assertEqual(norm_text(""), "")


class TestAgreement(unittest.TestCase):
    def test_counts_and_rates(self):
        ex = [
            _e("a b", "a b", " a  b "),
            _e("a b", "c d", "a b"),
            _e("x", "x", "y"),
        ]
        r = agreement(ex)
        self.assertEqual(r["n"], 3)
        self.assertEqual(r["modes"], ["full", "cacheblend", "prophetkv"])
        self.assertEqual(r["pairs"]["full-cacheblend"], {"same": 2, "n": 3, "rate": 0.6667})
        self.assertEqual(r["pairs"]["full-prophetkv"], {"same": 2, "n": 3, "rate": 0.6667})
        self.assertEqual(r["pairs"]["cacheblend-prophetkv"], {"same": 1, "n": 3, "rate": 0.3333})

    def test_mode_missing_in_one_example_is_dropped(self):
        ex = [_e("a", "a", "a", naive="a"), _e("a", "b", "a")]
        r = agreement(ex)
        self.assertEqual(r["modes"], ["full", "cacheblend", "prophetkv"])
        self.assertFalse(any(k.startswith("naive") for k in r["pairs"]))
        self.assertEqual(r["dropped_modes"], ["naive"])

    def test_unknown_mode_names_are_recorded_as_ignored(self):
        ex = [_e("a", "a", "a"), _e("b", "b", "b")]
        for e in ex:
            e["modes"]["oracle"] = {"text": "z"}
        r = agreement(ex)
        self.assertEqual(r["ignored_modes"], ["oracle"])
        self.assertFalse(any("oracle" in k for k in r["pairs"]))
        self.assertNotIn("dropped_modes", r)

    def test_no_extra_keys_when_everything_is_clean(self):
        r = agreement([_e("a", "a", "a")])
        self.assertNotIn("dropped_modes", r)
        self.assertNotIn("ignored_modes", r)

    def test_all_equal_is_rate_one(self):
        ex = [_e("a", None, "a"), _e("b", None, " b ")]
        r = agreement(ex)
        self.assertEqual(r["pairs"]["full-prophetkv"]["rate"], 1.0)

    def test_errors(self):
        with self.assertRaises(ValueError):
            agreement([])
        with self.assertRaises(ValueError):
            agreement([_e("a")])  # only one mode

    def test_print_markdown(self):
        r = agreement([_e("a", "a", "b"), _e("c", "c", "c")])
        r = {"file": "x/foo.json", **r}
        buf = io.StringIO()
        with redirect_stdout(buf):
            print_markdown([r])
        lines = buf.getvalue().splitlines()
        self.assertEqual(lines[0], "| setting | pair | same | n | rate |")
        self.assertIn("| foo.json | full-cacheblend | 2 | 2 | 1.0000 |", lines)
        self.assertIn("| foo.json | cacheblend-prophetkv | 1 | 2 | 0.5000 |", lines)

    def test_cli_writes_json(self):
        with tempfile.TemporaryDirectory() as d:
            f = pathlib.Path(d) / "r.json"
            out = pathlib.Path(d) / "a.json"
            f.write_text(json.dumps({"examples": [_e("a", "a", "b")]}))
            with redirect_stdout(io.StringIO()):
                rc = main([str(f), "--out", str(out)])
            self.assertEqual(rc, 0)
            t = json.loads(out.read_text())
            self.assertEqual(t["files"], [str(f)])
            self.assertIsNone(t["reference"])
            self.assertIsNone(t["settings"][0]["p"])
            self.assertEqual(t["settings"][0]["pairs"]["full-prophetkv"]["same"], 0)
            self.assertEqual(t["settings"][0]["n"], 1)

    def test_cli_with_reference_attaches_full_and_keeps_p(self):
        with tempfile.TemporaryDirectory() as d:
            ref = pathlib.Path(d) / "ref.json"
            sweep = pathlib.Path(d) / "sweep.json"
            out = pathlib.Path(d) / "a.json"
            ref.write_text(json.dumps({"examples": [
                {"index": 1, "modes": {"full": {"text": "a"}}},
                {"index": 0, "modes": {"full": {"text": "b"}}}]}))
            sweep.write_text(json.dumps({"p": 0.3, "examples": [
                {"index": 0, "modes": {"cacheblend": {"text": "b"}, "prophetkv": {"text": "x"}}},
                {"index": 1, "modes": {"cacheblend": {"text": "z"}, "prophetkv": {"text": "a"}}}]}))
            with redirect_stdout(io.StringIO()):
                rc = main([str(sweep), "--reference", str(ref), "--out", str(out)])
            self.assertEqual(rc, 0)
            t = json.loads(out.read_text())
            self.assertEqual(t["reference"], str(ref))
            s = t["settings"][0]
            self.assertEqual(s["p"], 0.3)
            self.assertEqual(sorted(s["modes"]), ["cacheblend", "full", "prophetkv"])
            self.assertEqual(s["pairs"]["full-cacheblend"]["same"], 1)
            self.assertEqual(s["pairs"]["full-prophetkv"]["same"], 1)
            self.assertEqual(s["pairs"]["cacheblend-prophetkv"]["same"], 0)


    def test_cli_reference_without_overlap_is_an_error(self):
        # a reference for another dataset / start must not silently drop 'full'
        with tempfile.TemporaryDirectory() as d:
            ref = pathlib.Path(d) / "ref.json"
            sweep = pathlib.Path(d) / "sweep.json"
            ref.write_text(json.dumps({"examples": [
                {"index": 900, "modes": {"full": {"text": "a"}}}]}))
            sweep.write_text(json.dumps({"p": 0.2, "examples": [
                {"index": 0, "modes": {"cacheblend": {"text": "b"},
                                       "prophetkv": {"text": "b"}}}]}))
            with self.assertRaises(SystemExit) as cm:
                main([str(sweep), "--reference", str(ref)])
            self.assertIn("attached no 'full'", str(cm.exception))


class TestAttachReference(unittest.TestCase):
    def test_pairs_by_index_with_a_shuffled_reference(self):
        ex = [{"index": 0, "modes": {"prophetkv": {"text": "a"}}},
              {"index": 1, "modes": {"prophetkv": {"text": "b"}}}]
        ref = [{"index": 1, "modes": {"full": {"text": "B"}}},
               {"index": 0, "modes": {"full": {"text": "A"}}}]
        out = attach_reference(ex, ref)
        self.assertEqual([e["modes"]["full"]["text"] for e in out], ["A", "B"])
        # inputs are not modified
        self.assertNotIn("full", ex[0]["modes"])

    def test_pairs_by_position_when_a_side_has_no_index(self):
        ex = [{"modes": {"prophetkv": {"text": "a"}}}]
        ref = [{"index": 0, "modes": {"full": {"text": "A"}}}]
        out = attach_reference(ex, ref)
        self.assertEqual(out[0]["modes"]["full"]["text"], "A")

    def test_own_mode_is_kept(self):
        ex = [{"index": 0, "modes": {"full": {"text": "mine"}, "prophetkv": {"text": "a"}}}]
        ref = [{"index": 0, "modes": {"full": {"text": "theirs"}}}]
        out = attach_reference(ex, ref)
        self.assertEqual(out[0]["modes"]["full"]["text"], "mine")

    def test_missing_reference_record_gives_no_mode(self):
        ex = [{"index": 0, "modes": {"prophetkv": {"text": "a"}}},
              {"index": 7, "modes": {"prophetkv": {"text": "b"}}}]
        ref = [{"index": 0, "modes": {"full": {"text": "A"}}}]
        out = attach_reference(ex, ref)
        self.assertIn("full", out[0]["modes"])
        self.assertNotIn("full", out[1]["modes"])
        with self.assertRaises(ValueError):
            agreement(out)  # full is not in every example and only one mode remains

    def test_duplicate_reference_index_raises(self):
        with self.assertRaises(ValueError):
            attach_reference([{"index": 0, "modes": {}}],
                             [{"index": 0, "modes": {"full": {"text": "a"}}},
                              {"index": 0, "modes": {"full": {"text": "b"}}}])

    def test_agreement_after_attach(self):
        ex = [{"index": 0, "modes": {"cacheblend": {"text": " A "}, "prophetkv": {"text": "x"}}},
              {"index": 1, "modes": {"cacheblend": {"text": "z"}, "prophetkv": {"text": "B"}}}]
        ref = [{"index": 0, "modes": {"full": {"text": "A"}}},
               {"index": 1, "modes": {"full": {"text": "B"}}}]
        r = agreement(attach_reference(ex, ref))
        self.assertEqual(r["pairs"]["full-cacheblend"]["same"], 1)
        self.assertEqual(r["pairs"]["full-prophetkv"]["same"], 1)
        self.assertEqual(r["pairs"]["cacheblend-prophetkv"]["same"], 0)


if __name__ == "__main__":
    unittest.main()
