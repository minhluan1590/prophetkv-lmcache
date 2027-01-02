"""CPU tests for integration/lmcache/prophetkv_vllm_patch.py: the P3d
attention / model patch sketch for ProphetKV on the vendored vLLM
Muse-Glimmer forward (anchors against ref/vllm, the Stage I sliding-window
bounds, the Stage II row-subset rows as chunked-prefill runs)."""

import json
import pathlib
import random
import tempfile
import unittest

from integration.lmcache.prophetkv_connector_trace import stage2_rows
from integration.lmcache.prophetkv_vllm_patch import (
    ANCHORS,
    CONNECTOR_NEEDS,
    MODEL_PY,
    STAGE1_HOOK_SKETCH,
    STAGE1_INSERT,
    Anchor,
    Stage2Run,
    chunked_prefill_keys,
    connector_needs,
    slot_of,
    stage1_window_bounds,
    stage2_metadata,
    stage2_runs,
    verify_anchors,
)

ROOT = pathlib.Path(__file__).resolve().parents[1]
REF_VLLM = ROOT.parent / "ref" / "vllm"  # vendored vLLM main 145e89d (not in git)
CONFIG = ROOT / "bench" / "results" / "glimmer_1_5_config.json"
HAVE_REF = (REF_VLLM / MODEL_PY).is_file()


class TestAnchors(unittest.TestCase):
    def test_anchor_table(self):
        self.assertEqual(len({a.name for a in ANCHORS}), len(ANCHORS))
        self.assertEqual({a.stage for a in ANCHORS}, {"stage1", "stage2"})
        for a in ANCHORS:
            self.assertIsInstance(a, Anchor)
            self.assertTrue(a.text and a.text == a.text.strip(), a.name)
            self.assertTrue(a.role, a.name)
            self.assertGreaterEqual(a.line, 1, a.name)
            self.assertTrue(a.file.startswith("vllm/") and a.file.endswith(".py"), a.name)
        names = {a.name for a in ANCHORS}
        for required in ("model-capture", "model-rope", "attn-sliding-window-attr",
                         "kvtransfer-wait", "cam-class", "runner-prepare-pos",
                         "flash-window-rule", "fwdctx-additional-kwargs"):
            self.assertIn(required, names)
        n1 = sum(1 for a in ANCHORS if a.stage == "stage1")
        self.assertEqual((n1, len(ANCHORS) - n1), (22, 9))

    def test_verify_anchors_on_a_fake_tree(self):
        with tempfile.TemporaryDirectory() as td:
            root = pathlib.Path(td)
            (root / "vllm").mkdir()
            (root / "vllm" / "x.py").write_text("a = 1\nb = 2\nc = 3\n")
            good = [Anchor("ok", "stage1", "vllm/x.py", 2, "b = 2", "r")]
            self.assertEqual(verify_anchors(root, good), [])
            wrong = [Anchor("w", "stage1", "vllm/x.py", 1, "b = 2", "r")]
            probs = verify_anchors(root, wrong)
            self.assertTrue(any("is 'a = 1'" in p for p in probs), probs)
            missing = [Anchor("m", "stage1", "vllm/y.py", 1, "b = 2", "r")]
            probs = verify_anchors(root, missing)
            self.assertTrue(any("missing file" in p for p in probs), probs)
            past = [Anchor("p", "stage1", "vllm/x.py", 9, "b = 2", "r")]
            probs = verify_anchors(root, past)
            self.assertTrue(any("past the end" in p for p in probs), probs)
            (root / "vllm" / "dup.py").write_text("b = 2\nb = 2\n")
            dup = [Anchor("d", "stage1", "vllm/dup.py", 1, "b = 2", "r")]
            probs = verify_anchors(root, dup)
            self.assertTrue(any("occurs 2 times" in p for p in probs), probs)

    @unittest.skipUnless(HAVE_REF, "vendored vLLM tree not present (ref/ is not in git)")
    def test_anchors_match_the_vendored_tree(self):
        self.assertEqual(verify_anchors(REF_VLLM), [])

    @unittest.skipUnless(HAVE_REF, "vendored vLLM tree not present (ref/ is not in git)")
    def test_capture_sits_inside_the_muse_glimmer_attention_class(self):
        lines = (REF_VLLM / MODEL_PY).read_text().splitlines()
        start = next(i for i, ln in enumerate(lines)
                     if ln.startswith("class MuseGlimmerAttention("))
        end = next(i for i, ln in enumerate(lines)
                   if ln.startswith("class MuseGlimmerDecoderLayer("))
        cap = next(i for i, ln in enumerate(lines)
                   if ln.strip() == "attn_output = self.attn(q, k, v)")
        self.assertTrue(start < cap < end)
        index = {ln.strip(): i for i, ln in enumerate(lines)}
        order = [
            "self.layer_idx = extract_layer_index(prefix)",
            "self.scaling = self.head_dim**-0.5",
            "self.use_rope = bool(config.layer_rope_theta[self.layer_idx])",
            "self.qk_norm = RMSNorm(self.head_dim, eps=config.rms_norm_eps, has_weight=False)",
            "self.scale_query_by = config.qk_scale_factor",
            "is_sliding = config.layer_types[self.layer_idx] == \"sliding_attention\"",
            "sliding_window = config.sliding_window if is_sliding else None",
            "per_layer_sliding_window=sliding_window,",
            "q, k = fused_weightless_qk_norm_rope(",
            "q = self.qk_norm(q).reshape(-1, self.q_size) * self.scale_query_by",
            "q, k = self.rotary_emb(positions, q, k)",
            "attn_output = self.attn(q, k, v)",
            "output, _ = self.o_proj(attn_output)",
        ]
        pos = [index[k] for k in order]
        self.assertEqual(pos, sorted(pos))
        for p in pos:
            self.assertTrue(start < p < end)

    def test_hook_sketch_text(self):
        self.assertEqual(STAGE1_INSERT,
                         "prophetkv_capture(self.layer_idx, self.attn, q, positions)")
        for needle in (
            "def prophetkv_capture(", "is_forward_context_available()",
            "additional_kwargs.get(\"prophetkv\")",
            "self.selector.update(q, self.old_k[layer_idx]",
            "window=attn.sliding_window", "query_positions=positions",
            "self.T = self.selector.finalize()",
            "layer_idx == self.num_layers - 1",
        ):
            self.assertIn(needle, STAGE1_HOOK_SKETCH)


class TestStage1WindowBounds(unittest.TestCase):
    def test_glimmer_6005(self):
        b = stage1_window_bounds(6005, 45, 2048)
        self.assertEqual(b["first_row"], (3958, 6004))
        self.assertEqual(b["first_row_count"], 2047)
        self.assertEqual(b["last_row"], (4002, 6004))
        self.assertEqual(b["last_row_count"], 2003)
        self.assertEqual(b["union"], (3958, 6004))
        self.assertEqual(b["union_count"], 2047)
        self.assertEqual(b["old_columns"], 3958)
        self.assertEqual(b["per_row_counts"], tuple(range(2047, 2002, -1)))
        # FINDINGS §7: the per-row old-column count runs 3,958 (row 0) to 4,002 (row 44)
        self.assertEqual(6005 - b["per_row_counts"][0], 3958)
        self.assertEqual(6005 - b["per_row_counts"][-1], 4002)

    def test_tiny_replica(self):
        # tests/glimmer_tiny.py: window 4, C = 16, Q = 5 -> 13 old columns
        b = stage1_window_bounds(16, 5, 4)
        self.assertEqual(b["first_row"], (13, 15))
        self.assertEqual(b["first_row_count"], 3)
        self.assertEqual(b["last_row_count"], 0)
        self.assertEqual(b["union"], (13, 15))
        self.assertEqual(b["old_columns"], 13)
        self.assertEqual(b["per_row_counts"], (3, 2, 1, 0, 0))

    def test_matches_the_rule_row_by_row(self):
        cases = [(6005, 45, 2048), (16, 5, 4), (10, 5, 2), (64, 7, None),
                 (100, 3, 1), (5, 9, 2048), (0, 4, 8), (3, 2, 1), (2048, 45, 2048)]
        for c, q, w in cases:
            b = stage1_window_bounds(c, q, w)
            rows = []
            for i in range(q):
                p = c + i
                cols = [t for t in range(c) if t <= p and (w is None or t > p - w)]
                rows.append(cols)
                self.assertEqual(b["per_row_counts"][i], len(cols), (c, q, w, i))
            union = set()
            for cols in rows:
                union |= set(cols)
            self.assertEqual(b["union_count"], len(union), (c, q, w))
            self.assertEqual(b["first_row_count"], len(rows[0]))
            self.assertEqual(b["last_row_count"], len(rows[-1]))
            if union:
                # contiguous range, and the rows' windows nest inside row 0's
                self.assertEqual(len(union), max(union) - min(union) + 1)
                self.assertEqual(b["union"], (min(union), max(union)))
                self.assertEqual(b["first_row"], (rows[0][0], rows[0][-1]))
                self.assertTrue(all(set(cols) <= set(rows[0]) for cols in rows))
                self.assertEqual(b["old_columns"], c - len(union))
                if rows[-1]:
                    self.assertEqual(b["last_row"], (rows[-1][0], rows[-1][-1]))
            else:
                self.assertEqual(b["old_columns"], c)

    def test_bad_arguments(self):
        for args in [(-1, 5, 8), (10, 0, 8), (10, -1, None), (10, 5, 0),
                     (10, 5, -4), (True, 5, 8), (10, True, 8), (10, 5, True),
                     (1.5, 5, 8), (10, 5, 2.0)]:
            with self.assertRaises(ValueError, msg=repr(args)):
                stage1_window_bounds(*args)


class TestStage2Runs(unittest.TestCase):
    def test_example(self):
        runs = stage2_runs([1, 2, 3, 7, 12], 16, 5)
        self.assertEqual(runs, (Stage2Run(0, 3, 1, 3), Stage2Run(3, 4, 7, 7),
                                Stage2Run(4, 5, 12, 12), Stage2Run(5, 10, 16, 20)))
        self.assertEqual([r.q_len for r in runs], [3, 1, 1, 5])
        self.assertEqual([r.seq_len for r in runs], [4, 8, 13, 21])
        self.assertEqual([r.pos_start for r in runs], [1, 7, 12, 16])

    def test_empty_and_full_selection(self):
        self.assertEqual(stage2_runs([], 16, 5), (Stage2Run(0, 5, 16, 20),))
        self.assertEqual(stage2_runs([], 16, 5)[0].seq_len, 21)
        full = list(range(16))
        self.assertEqual(stage2_runs(full, 16, 5), (Stage2Run(0, 21, 0, 20),))
        self.assertEqual(stage2_runs(full, 16, 5)[0].q_len, 21)  # p = 1: a full prefill

    def test_touching_the_query_block_merges(self):
        self.assertEqual(stage2_runs([13, 14, 15], 16, 5), (Stage2Run(0, 8, 13, 20),))

    def test_zero_context(self):
        self.assertEqual(stage2_runs([], 0, 5), (Stage2Run(0, 5, 0, 4),))

    def test_runs_cover_the_rows_with_gaps_between_them(self):
        for seed in range(20):
            rng = random.Random(seed)
            c, q = rng.choice([(16, 5), (120, 7), (64, 3)])
            sel = sorted(rng.sample(range(c), rng.randrange(0, c + 1)))
            runs = stage2_runs(sel, c, q)
            flat = []
            for i, r in enumerate(runs):
                self.assertEqual(r.row_end - r.row_start, r.pos_end - r.pos_start + 1)
                self.assertEqual(r.row_start, 0 if i == 0 else runs[i - 1].row_end)
                if i:
                    self.assertGreater(r.pos_start, runs[i - 1].pos_end + 1)
                flat.extend(range(r.pos_start, r.pos_end + 1))
            self.assertEqual(flat, stage2_rows(sel, c, q)["rows"])

    def test_bad_arguments(self):
        for sel, c, q in [([-1], 16, 5), ([16], 16, 5), ([1, 1], 16, 5),
                          ([3, 2], 16, 5), ([True], 16, 5), ([1.0], 16, 5),
                          ("ab", 16, 5), (5, 16, 5), ({1, 2, 3}, 16, 5),
                          ({1: 0, 2: 0}, 16, 5), (b"ab", 16, 5)]:
            with self.assertRaises(ValueError, msg=repr((sel, c, q))):
                stage2_runs(sel, c, q)
        for c, q in [(-1, 5), (16, 0), (16, -1), (True, 5), (16, True)]:
            with self.assertRaises(ValueError, msg=repr((c, q))):
                stage2_runs([], c, q)

    def test_generator_input_is_consumed_once(self):
        self.assertEqual(stage2_runs((x for x in [1, 2, 3, 7, 12]), 16, 5),
                         stage2_runs([1, 2, 3, 7, 12], 16, 5))
        self.assertEqual(stage2_runs((x for x in range(4)), 16, 5),
                         stage2_runs(range(4), 16, 5))


class TestChunkedPrefillKeys(unittest.TestCase):
    def test_small_example(self):
        run = Stage2Run(0, 3, 1, 3)
        self.assertEqual(chunked_prefill_keys(run), ((0, 1), (0, 2), (0, 3)))
        self.assertEqual(chunked_prefill_keys(run, 2), ((0, 1), (1, 2), (2, 3)))
        self.assertEqual(chunked_prefill_keys(run, 1), ((1, 1), (2, 2), (3, 3)))

    def test_bad_window_or_run(self):
        run = Stage2Run(0, 3, 1, 3)
        for w in (0, -1, True, 1.5, "4"):
            with self.assertRaises(ValueError, msg=repr(w)):
                chunked_prefill_keys(run, w)
        for bad in (Stage2Run(0, 3, 1, 5),      # pos_end does not match q_len
                    Stage2Run(0, 0, 1, 0),      # q_len 0
                    Stage2Run(0, 3, -1, 1),     # negative pos_start
                    (0, 3, 1, 3), "run", None):
            with self.assertRaises(ValueError, msg=repr(bad)):
                chunked_prefill_keys(bad)

    def test_rule_matches_the_reference_mask(self):
        for seed in range(12):
            rng = random.Random(100 + seed)
            c, q = rng.choice([(16, 5), (120, 7), (64, 3), (40, 10)])
            sel = sorted(rng.sample(range(c), rng.randrange(0, c + 1)))
            runs = stage2_runs(sel, c, q)
            for w in (None, 4, 8, 2048):
                for run in runs:
                    keys = chunked_prefill_keys(run, w)
                    self.assertEqual(len(keys), run.q_len)
                    for i, (lo, hi) in enumerate(keys):
                        pos = run.pos_start + i
                        self.assertEqual(hi, pos)
                        self.assertEqual(hi, run.seq_len - run.q_len + i)
                        allowed = [t for t in range(c + q)
                                   if t <= pos and (w is None or t > pos - w)]
                        self.assertEqual(list(range(lo, hi + 1)), allowed)


class TestStage2Metadata(unittest.TestCase):
    def test_example_fields(self):
        tbl = list(range(10, 20))
        m = stage2_metadata([1, 2, 3, 7, 12], 16, 5, tbl, 16)
        self.assertEqual(m["positions"], [1, 2, 3, 7, 12, 16, 17, 18, 19, 20])
        self.assertEqual(m["rows"], m["positions"])
        self.assertEqual(m["seq_lens"], [4, 8, 13, 21])
        self.assertEqual(m["query_start_loc"], [0, 3, 4, 5, 10])
        self.assertEqual(m["num_computed_tokens"], [1, 7, 12, 16])
        self.assertEqual(m["slot_mapping"],
                         [161, 162, 163, 167, 172, 176, 177, 178, 179, 180])
        self.assertEqual(m["block_table_rows"], [tuple(tbl)] * 4)
        self.assertEqual(m["max_query_len"], 5)
        self.assertEqual(m["max_seq_len"], 21)
        self.assertEqual(m["num_tokens"], 10)
        self.assertEqual(m["num_reqs"], 4)
        self.assertEqual(m["logits_row"], 9)

    def test_query_start_loc_and_lengths_agree(self):
        rng = random.Random(7)
        for _ in range(30):
            c, q = rng.choice([(16, 5), (64, 9), (100, 4)])
            sel = sorted(rng.sample(range(c), rng.randrange(0, c + 1)))
            tbl = list(range(3, 3 + (c + q + 15) // 16))
            m = stage2_metadata(sel, c, q, tbl, 16)
            self.assertEqual(m["query_start_loc"][0], 0)
            self.assertEqual(m["query_start_loc"][-1], m["num_tokens"])
            self.assertEqual(m["num_tokens"], len(sel) + q)
            self.assertEqual(m["num_reqs"], len(m["runs"]))
            self.assertLessEqual(m["num_reqs"], len(sel) + 1)
            self.assertEqual(len(m["seq_lens"]), m["num_reqs"])
            for i, run in enumerate(m["runs"]):
                self.assertEqual(m["query_start_loc"][i + 1] - m["query_start_loc"][i],
                                 run.q_len)
                self.assertEqual(m["seq_lens"][i], run.pos_end + 1)
                self.assertEqual(m["num_computed_tokens"][i], run.pos_start)
            self.assertEqual(m["seq_lens"][-1], c + q)
            self.assertEqual(m["positions"][-1], c + q - 1)
            self.assertEqual(m["logits_row"], m["num_tokens"] - 1)
            self.assertEqual(len(set(m["slot_mapping"])), m["num_tokens"])
            self.assertEqual(max(m["seq_lens"]), m["max_seq_len"])
            self.assertEqual(m["max_query_len"], max(r.q_len for r in m["runs"]))

    def test_glimmer_worst_case_runs(self):
        # C = 5,120, Q = 45, p = 0.2 -> |T_p| = 1,024 isolated indices: one
        # request per selected row + the query run = |T_p| + 1 = 1,025 runs.
        c, q = 5120, 45
        k = int(0.2 * c)
        sel = list(range(0, 2 * k, 2))
        self.assertEqual(len(sel), 1024)
        m = stage2_metadata(sel, c, q, list(range(1000, 1400)), 16)
        self.assertEqual(m["num_tokens"], 1069)
        self.assertEqual(m["num_reqs"], 1025)
        self.assertEqual(m["max_query_len"], 45)
        self.assertEqual(m["seq_lens"][-1], 5165)
        self.assertEqual(m["query_start_loc"][-1], 1069)
        self.assertTrue(all(r.q_len == 1 for r in m["runs"][:-1]))
        self.assertEqual(m["runs"][-1], Stage2Run(1024, 1069, 5120, 5164))

    def test_generator_selected_and_block_table(self):
        tbl = list(range(10, 20))
        expected = stage2_metadata([1, 2, 3, 7, 12], 16, 5, tbl, 16)
        got = stage2_metadata((x for x in [1, 2, 3, 7, 12]), 16, 5, iter(tbl), 16)
        self.assertEqual(got, expected)
        self.assertEqual(got["rows"], [1, 2, 3, 7, 12, 16, 17, 18, 19, 20])
        self.assertEqual(got["num_tokens"], 10)
        self.assertEqual(got["query_start_loc"][-1], 10)
        self.assertEqual(got["logits_row"], 9)
        for bad in (None, "abc", b"ab", {1: 0}, {1, 2}):
            with self.assertRaises(ValueError, msg=repr(bad)):
                stage2_metadata([], 16, 5, bad, 16)
            with self.assertRaises(ValueError, msg=repr(bad)):
                slot_of(0, bad, 16)

    def test_slot_of(self):
        self.assertEqual(slot_of(0, [5], 16), 80)
        self.assertEqual(slot_of(15, [5], 16), 95)
        self.assertEqual(slot_of(16, [5, 9], 16), 144)
        for args in [(32, [5, 9], 16), (-1, [5], 16), (True, [5], 16),
                     (0, [-1], 16), (0, [True], 16), (0, [5], 0), (0, [5], True),
                     (0, [5], 2.0), (1.0, [5], 16)]:
            with self.assertRaises(ValueError, msg=repr(args)):
                slot_of(*args)

    def test_metadata_block_table_too_short_or_bad(self):
        with self.assertRaises(ValueError):
            stage2_metadata([], 16, 5, list(range(1)), 16)  # 16 slots < 21
        with self.assertRaises(ValueError):
            stage2_metadata([], 16, 5, [0, -3], 16)
        with self.assertRaises(ValueError):
            stage2_metadata([], 16, 5, [0, True], 16)


class TestConnectorNeeds(unittest.TestCase):
    def test_contract(self):
        self.assertEqual({n.stage for n in CONNECTOR_NEEDS}, {"stage1", "stage2"})
        self.assertEqual(len({n.name for n in CONNECTOR_NEEDS}), len(CONNECTOR_NEEDS))
        self.assertEqual((len(connector_needs("stage1")), len(connector_needs("stage2"))),
                         (5, 5))
        names = {n.name for n in CONNECTOR_NEEDS}
        self.assertIn("sliding-window KV retention", names)
        for n in CONNECTOR_NEEDS:
            self.assertTrue(n.name and n.shape and n.note, n.name)
        self.assertEqual(connector_needs(), CONNECTOR_NEEDS)
        self.assertEqual(connector_needs("stage1"),
                         tuple(n for n in CONNECTOR_NEEDS if n.stage == "stage1"))
        self.assertTrue(all(n.stage == "stage2" for n in connector_needs("stage2")))
        with self.assertRaises(ValueError):
            connector_needs("stage3")
        text = " ".join(n.name + " " + n.shape + " " + n.note for n in CONNECTOR_NEEDS)
        for needle in ("old_k", "NoPE", "finalize", "slot_mapping",
                       "num_computed_tokens = C+Q", "wait_for_layer_load",
                       "SlidingWindowManager", "max_num_seqs", "null block"):
            self.assertIn(needle, text)

    def test_glimmer_config_fits_the_contract(self):
        cfg = json.loads(CONFIG.read_text())
        t = cfg.get("text_config", cfg)
        lt, th = t["layer_types"], t["layer_rope_theta"]
        self.assertEqual(len(lt), 52)
        self.assertEqual(sum(1 for x in lt if x == "sliding_attention"), 39)
        self.assertEqual(sum(1 for x in lt if x == "full_attention"), 13)
        # iRoPE: theta 0 <=> the global (full_attention) layer = NoPE
        for i, (kind, theta) in enumerate(zip(lt, th)):
            self.assertEqual(theta == 0, kind == "full_attention", i)
        self.assertEqual(
            (t["num_attention_heads"], t["num_key_value_heads"], t["head_dim"],
             t["sliding_window"]), (32, 2, 128, 2048))
        b = stage1_window_bounds(6005, 45, t["sliding_window"])
        self.assertEqual((b["first_row_count"], b["last_row_count"], b["old_columns"]),
                         (2047, 2003, 3958))


if __name__ == "__main__":
    unittest.main()
