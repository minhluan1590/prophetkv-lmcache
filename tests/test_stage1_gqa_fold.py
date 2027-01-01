"""CPU tests for bench/stage1_gqa_fold.py: the GQA-fold Stage I attention
mirror (bit-exactness against the engine, aten op counts) and the stored
probe result."""

import json
import pathlib
import unittest

import torch

from bench.stage1_gqa_fold import (
    GEOMETRY,
    GEOMETRY_1P5B,
    GEOMETRY_3B,
    GEOMETRY_MHA,
    PATHS,
    _context_of,
    _results_equal,
    build,
    parse_args,
    query_pass_fold,
)
from bench.stage1_opcount import QUERY_IDS, VIEW_OPS, make_tiny
from prophetkv.hf_engine import BlendEngine

ROOT = pathlib.Path(__file__).resolve().parents[1]
RESULT = ROOT / "bench" / "results" / "stage1_gqa_fold_0.5b_head.json"

TINY = {
    "name": "tiny_gqa",
    "vocab_size": 64,
    "hidden_size": 32,
    "intermediate_size": 48,
    "num_attention_heads": 4,
    "num_key_value_heads": 2,
    "head_dim": 8,
}
TINY_MHA = dict(TINY, name="tiny_mha", num_key_value_heads=4)


class TestGqaFoldCli(unittest.TestCase):
    def test_defaults(self):
        self.assertIsNone(parse_args([]).out)

    def test_out_flag(self):
        self.assertEqual(parse_args(["--out", "x.json"]).out, "x.json")


class TestGqaFoldMirror(unittest.TestCase):
    def _pair(self, geom, dtype, sdomain, mode, query_positions=None):
        model = make_tiny(2, geom, dtype)
        ctx_k, ctx_v = _context_of(model)
        engine = BlendEngine(model, softmax_domain=sdomain, stage1_attention=mode)
        query_ids = torch.tensor(QUERY_IDS)
        with torch.no_grad():
            cur = engine.query_pass(ctx_k, ctx_v, query_ids,
                                    query_positions=query_positions)
            fold = query_pass_fold(engine, ctx_k, ctx_v, query_ids,
                                   query_positions=query_positions)
        return cur, fold

    def test_bit_exact_on_tiny_models(self):
        for geom in (TINY, TINY_MHA):
            for dtype in (torch.float32, torch.bfloat16, torch.float64):
                for sdomain in ("context", "full"):
                    for mode in PATHS:
                        with self.subTest(geom=geom["name"], dtype=dtype,
                                          sdomain=sdomain, mode=mode):
                            cur, fold = self._pair(geom, dtype, sdomain, mode)
                            eq = _results_equal(cur, fold)
                            self.assertEqual(set(eq), {"alpha", "logits", "k_q", "v_q"})
                            self.assertTrue(all(eq.values()), eq)

    def test_bit_exact_with_custom_query_positions(self):
        """Duplicated, overlapping, shifted and decreasing query positions."""
        for pos in ([3, 9, 20, 20, 30], [15, 16, 17, 18, 19], [5, 4, 3, 2, 1]):
            pos_t = torch.tensor(pos)
            for mode in PATHS:
                with self.subTest(pos=pos, mode=mode):
                    cur, fold = self._pair(TINY, torch.float32, "context", mode, pos_t)
                    self.assertTrue(all(_results_equal(cur, fold).values()))

    def test_results_equal_detects_a_difference(self):
        model = make_tiny(2, TINY)
        ctx_k, ctx_v = _context_of(model)
        engine = BlendEngine(model)
        q = torch.tensor(QUERY_IDS)
        with torch.no_grad():
            cur = engine.query_pass(ctx_k, ctx_v, q)
        changed = dict(cur)
        changed["logits"] = cur["logits"] + 1.0
        eq = _results_equal(cur, changed)
        self.assertFalse(eq["logits"])
        self.assertTrue(eq["alpha"] and eq["k_q"] and eq["v_q"])


class TestStoredResult(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data = json.loads(RESULT.read_text())

    def test_shape_and_identity(self):
        d = self.data
        self.assertEqual(d["tool"], "stage1_gqa_fold")
        self.assertEqual(d["dtype"], "bfloat16")
        self.assertIsInstance(d["torch"], str)
        self.assertIsInstance(d["transformers"], str)
        g = d["geometry"]
        self.assertEqual((g["hidden_size"], g["num_attention_heads"],
                          g["num_key_value_heads"], g["head_dim"]), (896, 14, 2, 64))
        self.assertEqual(g["num_hidden_layers_counted"], [1, 3])
        self.assertEqual((d["context"]["C"], d["context"]["Q"]), (16, 5))
        g15 = d["geometry_1p5b"]
        self.assertEqual((g15["hidden_size"], g15["num_attention_heads"],
                          g15["num_key_value_heads"], g15["head_dim"]), (1536, 12, 2, 128))
        g3 = d["geometry_3b"]
        self.assertEqual((g3["hidden_size"], g3["num_attention_heads"],
                          g3["num_key_value_heads"], g3["head_dim"]), (2048, 16, 2, 128))
        gm = d["geometry_mha"]
        self.assertEqual((gm["num_attention_heads"], gm["num_key_value_heads"]), (14, 14))
        self.assertEqual(d["view_ops"], sorted(VIEW_OPS))
        self.assertEqual(set(d["paths"]), {"dense", "bf16"})

    def test_totals_are_sums_and_saved_is_difference(self):
        for mode in PATHS:
            for variant in ("current", "fold"):
                p = self.data["paths"][mode][variant]
                self.assertEqual(p["per_layer_total"], sum(p["per_layer_ops"].values()), (mode, variant))
                self.assertEqual(p["per_layer_kernel"], sum(p["per_layer_kernel_ops"].values()), (mode, variant))
                self.assertEqual(p["per_layer_view"], sum(p["per_layer_view_ops"].values()), (mode, variant))
                self.assertEqual(p["per_layer_total"], p["per_layer_kernel"] + p["per_layer_view"], (mode, variant))
                self.assertEqual(set(p["per_layer_view_ops"]), set(p["per_layer_ops"]) & VIEW_OPS, (mode, variant))
                self.assertEqual(set(p["per_layer_kernel_ops"]), set(p["per_layer_ops"]) - VIEW_OPS, (mode, variant))
                self.assertEqual(p["fixed_total"], sum(p["fixed_ops"].values()), (mode, variant))
            cur, fold = self.data["paths"][mode]["current"], self.data["paths"][mode]["fold"]
            saved = self.data["paths"][mode]["saved"]
            for name in ("total", "kernel", "view"):
                self.assertEqual(saved[name], cur[f"per_layer_{name}"] - fold[f"per_layer_{name}"], (mode, name))
            self.assertEqual(saved["fixed"], cur["fixed_total"] - fold["fixed_total"], mode)

    def test_counts_pinned(self):
        """The op counts quoted in FINDINGS."""
        for mode, (ct, ck, cv, ft, fk, fv) in {
            "dense": (80, 53, 27, 76, 52, 24),
            "bf16": (78, 51, 27, 74, 50, 24),
        }.items():
            cur = self.data["paths"][mode]["current"]
            fold = self.data["paths"][mode]["fold"]
            self.assertEqual((cur["per_layer_total"], cur["per_layer_kernel"],
                              cur["per_layer_view"]), (ct, ck, cv), mode)
            self.assertEqual((fold["per_layer_total"], fold["per_layer_kernel"],
                              fold["per_layer_view"]), (ft, fk, fv), mode)
            self.assertEqual(self.data["paths"][mode]["saved"],
                             {"total": 4, "kernel": 1, "view": 3, "fixed": -3}, mode)
            self.assertEqual((cur["fixed_total"], fold["fixed_total"]), (46, 49), mode)
            # where the ops go: the repeat_interleave blocks out, the q reshape in
            self.assertEqual(self.data["saved_ops_per_layer"][mode],
                             {"aten._unsafe_view.default": -1, "aten.clone.default": 1,
                              "aten.expand.default": 2, "aten.unsqueeze.default": 2}, mode)
            self.assertEqual(cur["per_layer_kernel_ops"]["aten.clone.default"]
                             - fold["per_layer_kernel_ops"]["aten.clone.default"], 1, mode)

    def test_bit_exact_matrix_and_positions(self):
        d = self.data
        for mode in PATHS:
            self.assertEqual(d["bit_exact"][mode],
                             {"alpha": True, "logits": True, "k_q": True, "v_q": True})
            self.assertTrue(all(d["bit_exact_custom_positions"].values()))
        self.assertEqual(set(d["bit_exact_custom_positions"]),
                         {f"{m}:{p}" for m in PATHS
                          for p in ("3,9,20,20,30", "15,16,17,18,19", "5,4,3,2,1")})
        mat = d["bit_exact_matrix"]
        self.assertEqual(mat["n_rows"], 48)
        self.assertTrue(mat["all_equal"])
        self.assertEqual(len(mat["rows"]), 48)
        self.assertTrue(all(r["equal"] for r in mat["rows"]))
        self.assertEqual({r["geometry"] for r in mat["rows"]},
                         {"0.5b_head", "1.5b_head", "3b_head", "mha_head"})
        self.assertEqual({r["dtype"] for r in mat["rows"]}, {"float32", "bfloat16", "float64"})
        self.assertEqual({r["softmax_domain"] for r in mat["rows"]}, {"context", "full"})
        self.assertEqual({r["stage1_attention"] for r in mat["rows"]}, {"dense", "bf16"})
        self.assertEqual(len({(r["geometry"], r["dtype"], r["softmax_domain"], r["stage1_attention"])
                              for r in mat["rows"]}), 48)

    def test_geometry_and_mha_checks(self):
        d = self.data
        for geom in ("1.5b_head", "3b_head"):
            for mode in PATHS:
                for variant in ("current", "fold"):
                    chk = d["geometry_checks"][geom][mode][variant]
                    p = d["paths"][mode][variant]
                    self.assertTrue(chk["equal_to_0.5b_head"], (geom, mode, variant))
                    self.assertEqual((chk["per_layer_total"], chk["per_layer_kernel"],
                                      chk["per_layer_view"]),
                                     (p["per_layer_total"], p["per_layer_kernel"],
                                      p["per_layer_view"]), (geom, mode, variant))
        # ungrouped MHA: nothing to fold, the fold costs 3 view ops per layer more
        for mode, (ct, ck, ftt, fk) in {"dense": (72, 51, 75, 51),
                                        "bf16": (70, 49, 73, 49)}.items():
            cur, fold = d["mha_check"][mode]["current"], d["mha_check"][mode]["fold"]
            self.assertEqual((cur["per_layer_total"], cur["per_layer_kernel"]), (ct, ck), mode)
            self.assertEqual((fold["per_layer_total"], fold["per_layer_kernel"]), (ftt, fk), mode)

    def test_dense_kv_cast_elements(self):
        c = self.data["dense_kv_cast_elements"]
        self.assertEqual(c["S_real"], 6050)
        for geom, h, hkv, dd, cur, fold, ratio in (
                ("0.5b_head", 14, 2, 64, 5420800, 774400, 7),
                ("1.5b_head", 12, 2, 128, 9292800, 1548800, 6),
                ("3b_head", 16, 2, 128, 12390400, 1548800, 8)):
            self.assertEqual((c[geom]["current_elements"], c[geom]["fold_elements"], c[geom]["ratio"]),
                             (cur, fold, ratio), geom)
            self.assertEqual(c[geom]["current_elements"], h * 6050 * dd)
            self.assertEqual(c[geom]["fold_elements"], hkv * 6050 * dd)

    def test_results_equal_requires_same_layer_count(self):
        model = make_tiny(2, TINY)
        ctx_k, ctx_v = _context_of(model)
        engine = BlendEngine(model)
        q = torch.tensor(QUERY_IDS)
        with torch.no_grad():
            cur = engine.query_pass(ctx_k, ctx_v, q)
        short = dict(cur)
        short["k_q"] = cur["k_q"][:-1]
        short["v_q"] = cur["v_q"][:-1]
        self.assertEqual(_results_equal(cur, short),
                         {"alpha": True, "logits": True, "k_q": False, "v_q": False})

    def test_real_shape_check(self):
        rc = self.data["real_shape_check"]
        self.assertEqual((rc["C"], rc["Q"], rc["S"]), (6005, 45, 6050))
        self.assertEqual(rc["softmax_domain"], "context")
        self.assertFalse(rc["all_equal"])
        rows = rc["rows"]
        self.assertEqual(len(rows), 12)
        geoms = {"0.5b_head": (14, 64, 40320), "1.5b_head": (12, 128, 69120),
                 "3b_head": (16, 128, 92160)}
        seen = set()
        for r in rows:
            _, _, out_elems = geoms[r["geometry"]]
            seen.add((r["geometry"], r["dtype"], r["stage1_attention"]))
            self.assertEqual(r["out"]["elements"], out_elems)
            self.assertEqual(r["alpha"]["elements"], 6005)
            self.assertEqual(r["selection"]["0.2"], {"size": 1201, "mismatch": 0})
            self.assertEqual(r["selection"]["0.02"], {"size": 120, "mismatch": 0})
            equal_row = r["dtype"] == "bfloat16" and r["stage1_attention"] == "bf16"
            self.assertEqual(r["out"]["equal"], equal_row, r)
            self.assertEqual(r["alpha"]["equal"], equal_row, r)
            if equal_row:
                self.assertEqual((r["out"]["mismatch"], r["alpha"]["mismatch"]), (0, 0))
                self.assertEqual((r["out"]["max_abs_delta"], r["alpha"]["max_abs_delta"]), (0.0, 0.0))
        self.assertEqual(len(seen), 12)

    def test_real_shape_pinned(self):
        rows = {(r["geometry"], r["dtype"], r["stage1_attention"]): r
                for r in self.data["real_shape_check"]["rows"]}
        for geom, out_n, out_max, a_n, a_max in (
                ("0.5b_head", 9, 0.000244140625, 318, 2.9103830456733704e-11),
                ("1.5b_head", 24, 0.0001220703125, 424, 2.9103830456733704e-11),
                ("3b_head", 16, 0.0001220703125, 379, 4.3655745685100555e-11)):
            r = rows[(geom, "bfloat16", "dense")]
            self.assertEqual(r["out"]["mismatch"], out_n)
            self.assertEqual(r["out"]["max_abs_delta"], out_max)
            self.assertEqual(r["alpha"]["mismatch"], a_n)
            self.assertEqual(r["alpha"]["max_abs_delta"], a_max)
        for geom, out_n, out_max, a_n, a_max in (
                ("0.5b_head", 3151, 5.21540641784668e-08, 561, 4.3655745685100555e-11),
                ("1.5b_head", 63542, 5.21540641784668e-08, 680, 2.9103830456733704e-11),
                ("3b_head", 84710, 5.587935447692871e-08, 684, 4.3655745685100555e-11)):
            for mode in ("dense", "bf16"):
                r = rows[(geom, "float32", mode)]
                self.assertEqual(r["out"]["mismatch"], out_n, (geom, mode))
                self.assertEqual(r["out"]["max_abs_delta"], out_max, (geom, mode))
                self.assertEqual(r["alpha"]["mismatch"], a_n, (geom, mode))
                self.assertEqual(r["alpha"]["max_abs_delta"], a_max, (geom, mode))

    def test_rebuild_matches_stored(self):
        """A fresh build (same torch and transformers) reproduces the stored JSON."""
        import transformers
        if torch.__version__ != self.data["torch"]:
            self.skipTest(f"torch {torch.__version__} differs from the stored {self.data['torch']}")
        if transformers.__version__ != self.data["transformers"]:
            self.skipTest(f"transformers {transformers.__version__} differs from the "
                          f"stored {self.data['transformers']}")
        before = torch.get_num_threads()
        self.assertEqual(build(), self.data)
        self.assertEqual(torch.get_num_threads(), before)


if __name__ == "__main__":
    unittest.main()
