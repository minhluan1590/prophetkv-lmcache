"""CPU tests for bench/stage1_opcount.py: the aten op count of one Stage I
layer, and the legacy-mirror bit-exactness of the engine's op-count cut."""

import collections
import json
import pathlib
import unittest

import torch

from bench.stage1_opcount import (
    VIEW_OPS,
    _per_layer,
    _run,
    build,
    make_tiny,
    parse_args,
)
from prophetkv.hf_engine import BlendEngine

ROOT = pathlib.Path(__file__).resolve().parents[1]
RESULT = ROOT / "bench" / "results" / "stage1_opcount_0.5b_head.json"

TINY = {
    "name": "tiny",
    "vocab_size": 64,
    "hidden_size": 32,
    "intermediate_size": 48,
    "num_attention_heads": 4,
    "num_key_value_heads": 2,
    "head_dim": 8,
}
# n_rep == 1: _repeat_kv returns the tensor unchanged (a different op graph)
TINY_MHA = dict(TINY, name="tiny_mha", num_key_value_heads=4)


class TestOpcountCli(unittest.TestCase):
    def test_defaults(self):
        a = parse_args([])
        self.assertIsNone(a.out)

    def test_out_flag(self):
        a = parse_args(["--out", "x.json"])
        self.assertEqual(a.out, "x.json")


class TestPerLayer(unittest.TestCase):
    def test_even_difference_splits_per_layer_and_fixed(self):
        # c is a pure per-layer op (fixed 0, not listed in fixed)
        lo = collections.Counter({"a": 3, "b": 10, "c": 3})
        hi = collections.Counter({"a": 7, "b": 16, "c": 9})
        per, fixed = _per_layer(lo, hi, 1, 3)
        self.assertEqual(per, {"a": 2, "b": 3, "c": 3})
        self.assertEqual(fixed, {"a": 1, "b": 7})
        # hi == fixed + 3 * per, lo == fixed + 1 * per
        for name in set(lo) | set(hi):
            self.assertEqual(hi[name], fixed.get(name, 0) + 3 * per.get(name, 0))
            self.assertEqual(lo[name], fixed.get(name, 0) + per.get(name, 0))

    def test_odd_difference_raises(self):
        with self.assertRaises(ValueError):
            _per_layer(collections.Counter({"a": 1}), collections.Counter({"a": 2}), 1, 3)

    def test_negative_difference_raises(self):
        with self.assertRaises(ValueError):
            _per_layer(collections.Counter({"a": 9}), collections.Counter({"a": 5}), 1, 3)

    def test_negative_fixed_raises(self):
        with self.assertRaises(ValueError):
            _per_layer(collections.Counter({"a": 1}), collections.Counter({"a": 5}), 1, 3)


class TestLegacyMirror(unittest.TestCase):
    """The legacy mirror of query_pass is bit-identical to the engine."""

    def test_bit_exact_on_tiny_models(self):
        for geom in (TINY, TINY_MHA):
            for dtype in (torch.float32, torch.bfloat16, torch.float64):
                for sdomain in ("context", "full"):
                    for mode in ("dense", "bf16"):
                        with self.subTest(geom=geom["name"], dtype=dtype,
                                          sdomain=sdomain, mode=mode):
                            engine = BlendEngine(
                                make_tiny(2, geom, dtype),
                                softmax_domain=sdomain,
                                stage1_attention=mode,
                            )
                            _, leg = _run(engine, True)
                            _, cur = _run(engine, False)
                            self.assertTrue(torch.equal(leg["alpha"], cur["alpha"]))
                            self.assertTrue(torch.equal(leg["logits"], cur["logits"]))
                            for a, b in zip(leg["k_q"] + leg["v_q"],
                                            cur["k_q"] + cur["v_q"]):
                                self.assertTrue(torch.equal(a, b))

    def test_bit_exact_with_custom_query_positions(self):
        """Duplicated, overlapping, shifted and decreasing query positions."""
        for pos in ([3, 9, 20, 20, 30], [15, 16, 17, 18, 19], [5, 4, 3, 2, 1]):
            pos_t = torch.tensor(pos)
            for mode in ("dense", "bf16"):
                with self.subTest(pos=pos, mode=mode):
                    engine = BlendEngine(make_tiny(2, TINY, torch.float32),
                                         stage1_attention=mode)
                    _, leg = _run(engine, True, query_positions=pos_t)
                    _, cur = _run(engine, False, query_positions=pos_t)
                    self.assertTrue(torch.equal(leg["alpha"], cur["alpha"]))
                    self.assertTrue(torch.equal(leg["logits"], cur["logits"]))
                    for a, b in zip(leg["k_q"] + leg["v_q"], cur["k_q"] + cur["v_q"]):
                        self.assertTrue(torch.equal(a, b))


class TestStoredResult(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data = json.loads(RESULT.read_text())

    def test_shape_and_identity(self):
        d = self.data
        self.assertEqual(d["tool"], "stage1_opcount")
        self.assertEqual(d["dtype"], "bfloat16")
        self.assertIsInstance(d["torch"], str)
        self.assertIsInstance(d["transformers"], str)
        self.assertEqual(d["geometry"]["num_hidden_layers_counted"], [1, 3])
        self.assertEqual(d["context"]["C"], 16)
        self.assertEqual(d["context"]["Q"], 5)
        self.assertEqual(set(d["paths"]), {"dense", "bf16"})
        self.assertEqual(d["view_ops"], sorted(VIEW_OPS))

    def test_totals_are_sums_and_saved_is_difference(self):
        for mode in ("dense", "bf16"):
            for variant in ("legacy", "current"):
                p = self.data["paths"][mode][variant]
                self.assertEqual(p["per_layer_total"], sum(p["per_layer_ops"].values()), (mode, variant))
                self.assertEqual(p["per_layer_kernel"], sum(p["per_layer_kernel_ops"].values()), (mode, variant))
                self.assertEqual(p["per_layer_view"], sum(p["per_layer_view_ops"].values()), (mode, variant))
                self.assertEqual(p["per_layer_total"],
                                 p["per_layer_kernel"] + p["per_layer_view"], (mode, variant))
                self.assertEqual(set(p["per_layer_view_ops"]),
                                 set(p["per_layer_ops"]) & VIEW_OPS, (mode, variant))
                self.assertEqual(set(p["per_layer_kernel_ops"]),
                                 set(p["per_layer_ops"]) - VIEW_OPS, (mode, variant))
                self.assertEqual(p["fixed_total"], sum(p["fixed_ops"].values()), (mode, variant))
            leg, cur = self.data["paths"][mode]["legacy"], self.data["paths"][mode]["current"]
            saved = self.data["paths"][mode]["saved"]
            for name in ("total", "kernel", "view"):
                self.assertEqual(saved[name],
                                 leg[f"per_layer_{name}"] - cur[f"per_layer_{name}"], (mode, name))

    def test_counts_pinned(self):
        """The op counts quoted in FINDINGS."""
        for mode, (lt, lk, lv, ct, ck, cv) in {
            "dense": (96, 54, 42, 80, 53, 27),
            "bf16": (94, 52, 42, 78, 51, 27),
        }.items():
            leg = self.data["paths"][mode]["legacy"]
            cur = self.data["paths"][mode]["current"]
            self.assertEqual((leg["per_layer_total"], leg["per_layer_kernel"],
                              leg["per_layer_view"]), (lt, lk, lv), mode)
            self.assertEqual((cur["per_layer_total"], cur["per_layer_kernel"],
                              cur["per_layer_view"]), (ct, ck, cv), mode)
            self.assertEqual(self.data["paths"][mode]["saved"],
                             {"total": 16, "kernel": 1, "view": 15}, mode)
            self.assertEqual((leg["fixed_total"], cur["fixed_total"]), (42, 46), mode)

    def test_dense_and_bf16_differ_in_two_casts(self):
        """bf16 path: 2 fewer kernel ops per layer than dense, both variants."""
        for variant in ("legacy", "current"):
            d = self.data["paths"]["dense"][variant]
            b = self.data["paths"]["bf16"][variant]
            self.assertEqual(d["per_layer_view"], b["per_layer_view"], variant)
            self.assertEqual(d["per_layer_kernel"] - b["per_layer_kernel"], 2, variant)
            self.assertEqual(d["per_layer_kernel_ops"]["aten._to_copy.default"]
                             - b["per_layer_kernel_ops"]["aten._to_copy.default"], 2, variant)
            diff = {k: d["per_layer_ops"].get(k, 0) - b["per_layer_ops"].get(k, 0)
                    for k in set(d["per_layer_ops"]) | set(b["per_layer_ops"])}
            self.assertEqual({k: v for k, v in diff.items() if v},
                             {"aten._to_copy.default": 2}, variant)

    def test_bit_exact_and_geometry(self):
        for mode in ("dense", "bf16"):
            self.assertEqual(self.data["bit_exact_vs_legacy"][mode],
                             {"alpha": True, "logits": True, "k_q": True, "v_q": True})
            self.assertEqual(set(self.data["geometry_3b_check"][mode]), {"legacy", "current"})
            for variant in ("legacy", "current"):
                chk = self.data["geometry_3b_check"][mode][variant]
                p = self.data["paths"][mode][variant]
                self.assertTrue(chk["equal_to_0.5b_head"], (mode, variant))
                self.assertEqual((chk["per_layer_total"], chk["per_layer_kernel"],
                                  chk["per_layer_view"]),
                                 (p["per_layer_total"], p["per_layer_kernel"],
                                  p["per_layer_view"]), (mode, variant))

    def test_rebuild_matches_stored(self):
        """A fresh build (same torch and transformers) reproduces the stored JSON."""
        import transformers
        if torch.__version__ != self.data["torch"]:
            self.skipTest(f"torch {torch.__version__} differs from the stored "
                          f"{self.data['torch']}")
        if transformers.__version__ != self.data["transformers"]:
            self.skipTest(f"transformers {transformers.__version__} differs from the "
                          f"stored {self.data['transformers']}")
        self.assertEqual(build(), self.data)


if __name__ == "__main__":
    unittest.main()
