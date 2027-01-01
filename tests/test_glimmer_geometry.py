"""CPU tests for bench/glimmer_geometry.py: the Muse-Glimmer-1.5-30B geometry
and cost probe (production track P2) and its stored result."""

import json
import pathlib
import tempfile
import unittest

import torch

from bench.glimmer_geometry import (
    ALPHA_CONTEXT,
    CONFIG_PATH,
    CONFIG_SHA256,
    CONTEXTS,
    QUERY_LEN,
    TOP_P,
    _pattern,
    alpha_composition,
    build,
    geometry,
    kv_cache_row,
    load_config,
    parse_args,
    stage1_pair_counts,
    stage1_row,
    tiny_check,
)
from prophetkv.hf_engine import BlendEngine
from prophetkv.scoring import top_p_count

ROOT = pathlib.Path(__file__).resolve().parents[1]
RESULT = ROOT / "bench" / "results" / "glimmer_geometry.json"

FULL_LAYERS = [3, 7, 11, 15, 19, 23, 27, 31, 35, 39, 43, 47, 51]


class TestGlimmerGeometryCli(unittest.TestCase):
    def test_defaults(self):
        a = parse_args([])
        self.assertEqual(a.config, str(CONFIG_PATH))
        self.assertIsNone(a.out)

    def test_out_flag(self):
        self.assertEqual(parse_args(["--out", "x.json"]).out, "x.json")


class TestGlimmerConfig(unittest.TestCase):
    def test_load_config_checks_sha256(self):
        cfg = load_config()
        self.assertIn("text_config", cfg)
        self.assertEqual(CONFIG_SHA256, "31b40c168a3f00c9ad4c4c480733b3329a11223fdd50b95d286350b3098cb30e")
        with tempfile.TemporaryDirectory() as d:
            bad = pathlib.Path(d) / "tampered.json"
            raw = CONFIG_PATH.read_text()
            bad.write_text(raw.replace("6656", "6657", 1))
            with self.assertRaisesRegex(ValueError, "!= pinned"):
                load_config(bad)

    def test_config_facts(self):
        g = geometry(load_config())
        self.assertEqual((g["n_full"], g["n_sliding"]), (13, 39))
        self.assertEqual(g["full_layer_indices"], FULL_LAYERS)
        self.assertEqual(g["nope_layer_indices"], FULL_LAYERS)
        theta = load_config()["text_config"]["layer_rope_theta"]
        self.assertEqual(sum(1 for x in theta if x == 0), 13)
        self.assertEqual(sum(1 for x in theta if x == 500000.0), 39)
        self.assertEqual(g["rope_theta_values"], [500000.0])
        self.assertEqual(g["pattern"], "S,S,S,F x13")
        self.assertEqual((g["hidden_size"], g["num_attention_heads"],
                          g["num_key_value_heads"], g["head_dim"]), (6656, 32, 2, 128))
        self.assertEqual((g["q_dim"], g["heads_per_kv_head"]), (4096, 16))
        self.assertEqual((g["num_hidden_layers"], g["sliding_window"],
                          g["max_position_embeddings"]), (52, 2048, 1048576))
        self.assertEqual(g["dtype"], "bfloat16")
        self.assertEqual(g["kv_values_per_token_per_layer"], 512)
        self.assertEqual(g["kv_bf16_bytes_per_token_per_layer"], 1024)
        self.assertEqual(g["kv_fp8_bytes_per_token_per_layer"], 512)


class TestGlimmerCosts(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.geom = geometry(load_config())

    def test_kv_cache_rows(self):
        r = {c: kv_cache_row(c, self.geom) for c in CONTEXTS}
        self.assertEqual(r[2048]["fraction_of_all_full"], 1.0)
        self.assertEqual((r[6005]["global_values"], r[6005]["sliding_values"],
                          r[6005]["hybrid_values"]), (39969280, 40894464, 80863744))
        self.assertEqual(r[6005]["all_full_values"], 159877120)
        self.assertEqual((r[6005]["hybrid_values_per_token"], r[6005]["hybrid_bf16_bytes_per_token"],
                          r[6005]["hybrid_fp8_bytes_per_token"]), (13466.07, 26932.14, 13466.07))
        self.assertEqual(r[6005]["fraction_of_all_full"], 0.505787)
        self.assertEqual(r[6005]["all_full_values_per_token"], 26624)
        self.assertEqual(r[6005]["all_full_bf16_bytes_per_token"], 53248)
        self.assertEqual(r[1048576]["hybrid_values_per_token"], 6695.0)
        self.assertEqual(r[1048576]["fraction_of_all_full"], 0.251465)
        for c, row in r.items():
            self.assertEqual(row["hybrid_values"], row["global_values"] + row["sliding_values"], c)
            self.assertEqual(row["sliding_values"],
                             self.geom["n_sliding"] * 512 * min(c, 2048), c)

    def test_stage1_pairs_match_the_engine_mask(self):
        for c_len, q_len, window in [(10, 3, 4), (16, 5, 4), (6, 4, 8), (5, 2, 1),
                                     (7, 3, 3), (2047, 45, 2048), (6, 7, 4), (10, 7, 4)]:
            row = torch.arange(c_len, c_len + q_len)
            col = torch.arange(c_len + q_len)
            full_allow = BlendEngine._window_allow(row, col, None)
            slide_allow = BlendEngine._window_allow(row, col, window)
            full = int(full_allow.sum())
            sliding = int(slide_allow.sum())
            self.assertEqual(stage1_pair_counts(c_len, q_len, window), (full, sliding),
                             (c_len, q_len, window))

    def test_sliding_pairs_are_constant_once_the_window_fits(self):
        q, w = QUERY_LEN, self.geom["sliding_window"]
        for c in (w - 1, w, 6005, 1048576):
            full, sliding = stage1_pair_counts(c, q, w)
            self.assertEqual(sliding, q * w, c)
            self.assertEqual(full, q * c + q * (q + 1) // 2, c)
        # below the window the sliding layer sees every context column
        self.assertEqual(stage1_pair_counts(512, q, w), (24075, 24075))
        self.assertEqual(stage1_pair_counts(2048, q, w), (93195, 92160))

    def test_stage1_rows(self):
        r = {c: stage1_row(c, self.geom) for c in CONTEXTS}
        s = r[6005]
        self.assertEqual((s["full_layer_pairs"], s["sliding_layer_pairs"]), (271260, 92160))
        self.assertEqual(s["sliding_layer_fraction_of_full_layer"], 0.339748)
        self.assertEqual((s["hybrid_total_pairs"], s["hybrid_mean_per_layer"],
                          s["all_full_total_pairs"]), (7120620, 136935.0, 14105520))
        self.assertEqual(s["fraction_of_all_full"], 0.504811)
        self.assertEqual(r[2048]["fraction_of_all_full"], 0.991671)
        self.assertEqual(r[512]["sliding_layer_pairs"], r[512]["full_layer_pairs"])

    def test_geometry_validation_and_guards(self):
        import copy
        cfg = load_config()
        cases = [
            (lambda t: t.__setitem__("layer_types", t["layer_types"][:-1]),
             "layer_types does not match"),
            (lambda t: t.__setitem__("layer_types", []), "non-empty list"),
            (lambda t: t.__setitem__("layer_types", "sliding_attention"), "non-empty list"),
            (lambda t: t.__setitem__("layer_rope_theta", 500000.0),
             "layer_rope_theta does not match"),
            (lambda t: t["layer_types"].__setitem__(0, "window_attention"),
             "layer_types does not match"),
            (lambda t: t.__setitem__("layer_rope_theta", t["layer_rope_theta"][:-1]),
             "layer_rope_theta does not match"),
            (lambda t: t["layer_rope_theta"].__setitem__(0, -1), "non-negative"),
            (lambda t: t["layer_rope_theta"].__setitem__(0, True), "non-negative"),
        ]
        for mutate, msg in cases:
            with self.subTest(msg=msg):
                bad = copy.deepcopy(cfg)
                mutate(bad["text_config"])
                with self.assertRaisesRegex(ValueError, msg):
                    geometry(bad)
        with self.assertRaisesRegex(ValueError, "C must be positive"):
            kv_cache_row(0, self.geom)
        with self.assertRaisesRegex(ValueError, "must be positive"):
            alpha_composition(0, self.geom)
        with self.assertRaisesRegex(ValueError, "must be positive"):
            alpha_composition(10, self.geom, q_len=0)
        with self.assertRaisesRegex(ValueError, "must be positive"):
            stage1_pair_counts(0, 45, 2048)
        with self.assertRaisesRegex(ValueError, "must be positive"):
            stage1_pair_counts(10, 0, 2048)
        with self.assertRaisesRegex(ValueError, "must be positive"):
            stage1_pair_counts(10, 45, 0)
        with self.assertRaisesRegex(ValueError, "must be positive"):
            stage1_row(-5, self.geom)
        # _pattern keeps an unknown layer type's full name (never a KeyError)
        self.assertEqual(_pattern(["window_attention", "full_attention"]),
                         "window_attention,F")
        self.assertEqual(_pattern(["sliding_attention"] * 3 + ["full_attention"]),
                         "S,S,S,F")
        self.assertEqual(_pattern(["sliding_attention"] * 3 + ["full_attention"] + ["sliding_attention"] * 3 + ["full_attention"]),
                         "S,S,S,F x2")

    def test_alpha_composition(self):
        a = alpha_composition(ALPHA_CONTEXT, self.geom)
        self.assertEqual(ALPHA_CONTEXT, 6005)
        self.assertEqual((a["old_columns"], a["in_window_columns"]), (3958, 2047))
        self.assertEqual(a["in_window_fraction_of_context"], 0.340883)
        self.assertEqual(a["per_row_old_columns"], {"row0": 3958, "row44": 4002})
        self.assertEqual(a["layer_votes"], {"old_columns": 13, "in_window_columns": 52})
        self.assertEqual(a["weight_fraction_on_old_columns"], 0.25)
        self.assertEqual(a["layer_weight_fraction"],
                         {"old_columns": {"global": 0.25, "sliding": 0.0},
                          "in_window_columns": {"global": 0.25, "sliding": 0.75}})
        sizes = [t["size"] for t in a["top_p"]]
        self.assertEqual(sizes, [120, 300, 600, 1201, 3002, 6005])
        self.assertEqual(sizes, [top_p_count(6005, p) for p in TOP_P])
        self.assertEqual([t["min_old_columns"] for t in a["top_p"]],
                         [0, 0, 0, 0, 955, 3958])
        self.assertEqual([t["fits_in_window"] for t in a["top_p"]],
                         [True, True, True, True, False, False])
        for t in a["top_p"]:
            self.assertEqual(t["min_old_columns"], max(0, t["size"] - 2047))
        by = {r["C"]: r for r in a["by_context"]}
        self.assertEqual((by[2048]["old_columns"], by[2048]["in_window_columns"]), (1, 2047))
        self.assertEqual(by[1048576]["old_columns"], 1046529)

    def test_tiny_check(self):
        t = tiny_check()
        self.assertEqual((t["window"], t["C"], t["Q"]), (4, 16, 5))
        self.assertEqual((t["old_columns"], t["in_window_columns"]), (13, 3))
        self.assertEqual(t["sliding_alpha_old_abs_max"], 0.0)
        self.assertTrue(t["fused_old_equals_full_over_4"])
        self.assertTrue(t["fused_old_equals_zeroed_sliding"])
        self.assertGreater(t["full_alpha_old_min"], 0.0)
        self.assertGreater(t["sliding_alpha_in_window_min"], 0.0)
        self.assertGreater(t["in_window_hybrid_excess_min"], 0.0)


class TestStoredResult(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data = json.loads(RESULT.read_text())

    def test_shape_and_identity(self):
        d = self.data
        self.assertEqual(d["tool"], "glimmer_geometry")
        self.assertEqual(d["model"], "meta-models/Muse-Glimmer-1.5-30B")
        self.assertEqual(d["fetched"], "1 Jan 2027")
        self.assertEqual(d["config_file"], "bench/results/glimmer_1_5_config.json")
        self.assertEqual(d["config_sha256"], CONFIG_SHA256)
        self.assertTrue(d["source_url"].startswith("https://huggingface.co/"))
        self.assertEqual([r["C"] for r in d["kv_cache"]["rows"]], CONTEXTS)
        self.assertEqual([r["C"] for r in d["stage1_pairs"]["rows"]], CONTEXTS)
        self.assertEqual(d["kv_cache"]["sliding_cache_tokens"], "min(C, W)")

    def test_rebuild_equals_stored(self):
        # exact rebuild; the tiny_check float statistics are rounded to 6
        # decimals and compared with a tolerance (they come from a
        # random-weight CPU forward that may differ in the last bits across
        # torch builds); the torch.equal booleans must be exact
        def same(a, b, path=""):
            if isinstance(a, dict):
                self.assertEqual(sorted(a), sorted(b), path)
                for k in a:
                    same(a[k], b[k], f"{path}.{k}")
            elif isinstance(a, list):
                self.assertEqual(len(a), len(b), path)
                for i, (x, y) in enumerate(zip(a, b)):
                    same(x, y, f"{path}[{i}]")
            elif path.startswith(".tiny_check.") and isinstance(a, float) and isinstance(b, float):
                self.assertAlmostEqual(a, b, delta=1e-6, msg=path)
            else:
                # every other value is pinned exactly, type included
                self.assertEqual(type(a), type(b), path)
                self.assertEqual(a, b, path)

        same(json.loads(json.dumps(build(), indent=1)), self.data)
        tc = self.data["tiny_check"]
        for k in ("sliding_alpha_old_abs_max", "full_alpha_old_min",
                  "sliding_alpha_in_window_min", "in_window_hybrid_excess_min"):
            self.assertEqual(tc[k], round(tc[k], 6), k)
        self.assertEqual(self.data["stage1_pairs"]["query_end_beyond_max_pos"], [1048576])


class TestFindingsSection(unittest.TestCase):
    """The FINDINGS §7 table and sentences rebuilt from the stored JSON."""

    @classmethod
    def setUpClass(cls):
        cls.d = json.loads(RESULT.read_text())
        cls.text = " ".join((ROOT / "docs" / "FINDINGS.md").read_text().split())

    @staticmethod
    def _num(x):
        return f"{int(x):,}" if float(x) == int(x) else f"{x:,.2f}"

    @staticmethod
    def _pct(f):
        return f"{100 * f:.1f} %"

    def test_heading_and_config_facts(self):
        d, text = self.d, self.text
        g = d["config"]
        self.assertIn("## 7. Production track P2: Muse-Glimmer-1.5-30B geometry and cost "
                      "(CPU probe, 1 Jan 2027)", text)
        self.assertIn("**Muse-Glimmer-1.5-30B geometry and cost (P2, CPU probe)**.", text)
        self.assertIn(
            f"public `config.json` of `meta-models/Muse-Glimmer-1.5-30B` (fetched 1 Jan 2027, "
            f"{d['config_bytes']:,} bytes, sha256 `{d['config_sha256']}`), stored as "
            f"`bench/results/glimmer_1_5_config.json`; `bench/glimmer_geometry.py --out "
            f"bench/results/glimmer_geometry.json`", text)
        self.assertEqual(d["config_bytes"], 5179)
        self.assertEqual(
            g["full_layer_indices"],
            [3, 7, 11, 15, 19, 23, 27, 31, 35, 39, 43, 47, 51])
        self.assertIn(
            f"{g['n_sliding']} sliding-window layers (window `W = {g['sliding_window']}`, the "
            f"engine's mask `col > row - W`) and {g['n_full']} global layers (indices 3, 7, 11, "
            f"…, 51); {g['num_attention_heads']} query heads, {g['num_key_value_heads']} KV "
            f"heads, head_dim {g['head_dim']} (q_dim {g['q_dim']} inside a "
            f"{g['hidden_size']:,}-wide hidden state), {g['dtype']}, max_position_embeddings "
            f"{g['max_position_embeddings']:,}.", text)
        self.assertIn("The 13 global layers are also the NoPE layers (`layer_rope_theta` 0 "
                      "there, 500000 on the 39 sliding layers); the engine and the tiny "
                      "replica model this per-layer RoPE flag (round 77, P1c: a zero entry "
                      "is a NoPE layer, a nonzero entry must equal the shared rotary table's "
                      "theta).", text)
        self.assertEqual(g["nope_layer_indices"], g["full_layer_indices"])
        self.assertIn(
            f"2 x {g['num_key_value_heads']} x {g['head_dim']} = "
            f"{g['kv_values_per_token_per_layer']} values "
            f"({g['kv_bf16_bytes_per_token_per_layer']:,} bytes in bfloat16, "
            f"{g['kv_fp8_bytes_per_token_per_layer']} in fp8)", text)
        k2048 = d["kv_cache"]["rows"][1]
        self.assertIn(
            f"{k2048['all_full_values_per_token']:,} values "
            f"({k2048['all_full_bf16_bytes_per_token']:,} bytes) per token", text)
        s6 = d["stage1_pairs"]["rows"][3]
        self.assertIn(f"`Q*W` = {s6['sliding_layer_pairs']:,} pairs", text)
        s1 = d["stage1_pairs"]
        c = s1["query_end_beyond_max_pos"][0]
        self.assertIn(
            f"The Stage I row at C = {c:,} places the {s1['query_len']} query rows at positions "
            f"up to {c + s1['query_len'] - 1:,}, past the config's max_position_embeddings "
            f"({g['max_position_embeddings']:,}); the context-only KV row is unaffected.", text)
        self.assertIn("integer counts and rounded float ratios", text)
        self.assertIn("no pretrained weights, no GPU", text)

    def test_table_rebuilt_from_json(self):
        self.assertIn("| C | hybrid KV values per token | bfloat16 bytes per token | "
                      "% of all-full | Stage I pairs, % of all-full |", self.text)
        for r, s in zip(self.d["kv_cache"]["rows"], self.d["stage1_pairs"]["rows"]):
            row = (f"| {r['C']:,} | {self._num(r['hybrid_values_per_token'])} | "
                   f"{self._num(r['hybrid_bf16_bytes_per_token'])} | "
                   f"{self._pct(r['fraction_of_all_full'])} | "
                   f"{self._pct(s['fraction_of_all_full'])} |")
            self.assertIn(row, self.text, r["C"])

    def test_kv_and_stage1_sentences(self):
        k = {r["C"]: r for r in self.d["kv_cache"]["rows"]}[6005]
        s = {r["C"]: r for r in self.d["stage1_pairs"]["rows"]}[6005]
        self.assertIn(
            f"At C = 6,005 the hybrid cache is {k['hybrid_values']:,} values (13 global layers "
            f"{k['global_values']:,} + 39 sliding layers {k['sliding_values']:,}) against "
            f"{k['all_full_values']:,} all-full.", self.text)
        self.assertIn(
            f"The Stage I totals at C = 6,005 are {s['full_layer_pairs']:,} pairs in a full "
            f"layer and {s['sliding_layer_pairs']:,} "
            f"({self._pct(s['sliding_layer_fraction_of_full_layer'])} of a full layer) in a "
            f"sliding layer — {s['hybrid_total_pairs']:,} pairs over the 52 layers (mean "
            f"{int(s['hybrid_mean_per_layer']):,} per layer) against "
            f"{s['all_full_total_pairs']:,} all-full.", self.text)

    def test_alpha_composition_sentences(self):
        a = self.d["alpha_composition"]
        w = a["layer_weight_fraction"]
        self.assertIn(
            f"the {a['old_columns']:,} old columns (`t < C - 2,047`) receive votes from the "
            f"{a['layer_votes']['old_columns']} global layers only — layer weight "
            f"{w['old_columns']['global']} with sliding {w['old_columns']['sliding']} — while "
            f"the {a['in_window_columns']:,} in-window columns "
            f"({self._pct(a['in_window_fraction_of_context'])} of the context) can receive all "
            f"{a['layer_votes']['in_window_columns']} layer votes (global "
            f"{w['in_window_columns']['global']}, sliding {w['in_window_columns']['sliding']}).",
            self.text)
        self.assertIn(
            f"The per-row old-column count runs from {a['per_row_old_columns']['row0']:,} "
            f"(row 0) to {a['per_row_old_columns']['row44']:,} (row 44).", self.text)
        sizes = " / ".join(f"{t['size']:,}" for t in a["top_p"])
        ps = " / ".join(str(t["p"]) for t in a["top_p"])
        self.assertIn(f"{sizes} at p = {ps}.", self.text)
        by_p = {t["p"]: t for t in a["top_p"]}
        self.assertIn(
            f"Only the {a['in_window_columns']:,} in-window columns can receive sliding-layer "
            f"votes, so for p <= 0.2 the set can fit inside the window "
            f"({by_p[0.2]['min_old_columns']} old columns required), whereas at p = 0.5 at "
            f"least {by_p[0.5]['min_old_columns']:,} of the {by_p[0.5]['size']:,} tokens are old "
            f"columns whatever alpha is ({by_p[1.0]['min_old_columns']:,} at p = 1.0).", self.text)
        g = self.d["config"]
        self.assertIn(
            f"With the {g['n_sliding']} sliding layers zeroed the fused alpha equals the hybrid "
            f"one on the {a['old_columns']:,} old columns and is smaller on the "
            f"{a['in_window_columns']:,} in-window columns: adding the sliding layers back can "
            f"only raise in-window columns.", self.text)

    def test_tiny_and_meaning_sentences(self):
        t = self.d["tiny_check"]
        self.assertIn(
            f"sliding-layer alpha on the {t['old_columns']} old columns is at most "
            f"{t['sliding_alpha_old_abs_max']} (exactly zero), the fused alpha there equals "
            f"`alpha_full / 4` bit for bit (`torch.equal`, and equals the fused score with the "
            f"sliding layers zeroed), and the in-window excess over the zeroed score is "
            f"positive on every in-window column (min {t['in_window_hybrid_excess_min']:.4f}).",
            self.text)
        s = {r["C"]: r for r in self.d["stage1_pairs"]["rows"]}
        share6 = 13 * s[6005]["full_layer_pairs"] / s[6005]["hybrid_total_pairs"]
        share32 = 13 * s[32768]["full_layer_pairs"] / s[32768]["hybrid_total_pairs"]
        self.assertIn(
            f"their pair share is {100 * share6:.1f} % at C = 6,005 and {100 * share32:.1f} % "
            f"at 32,768", self.text)
        a = self.d["alpha_composition"]
        by = {r["C"]: r for r in a["by_context"]}
        self.assertIn(
            f"{100 * (1 - a['in_window_fraction_of_context']):.1f} % of the context at "
            f"C = 6,005, {100 * (1 - by[1048576]['in_window_fraction_of_context']):.1f} % at "
            f"1,048,576", self.text)

    def test_readme_sentence(self):
        readme = " ".join((ROOT / "README.md").read_text().split())
        k = {r["C"]: r for r in self.d["kv_cache"]["rows"]}[6005]
        s = {r["C"]: r for r in self.d["stage1_pairs"]["rows"]}[6005]
        a = self.d["alpha_composition"]
        self.assertIn(
            f"at C = 6,005 the hybrid KV cache is {self._num(k['hybrid_values_per_token'])} "
            f"values per token ({self._pct(k['fraction_of_all_full'])} of the same 52 layers "
            f"all full-attention) and the Stage I query pass (Q = 45) touches "
            f"{s['hybrid_total_pairs']:,} pairs ({self._pct(s['fraction_of_all_full'])} of "
            f"all-full); by the engine's window mask, sliding-layer alpha is exactly zero on "
            f"the {a['old_columns']:,} old columns outside the window, so the 13 global "
            f"layers alone vote there.", readme)


if __name__ == "__main__":
    unittest.main()
