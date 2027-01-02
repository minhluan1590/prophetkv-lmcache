"""CPU tests for integration/lmcache/prophetkv_hybrid_blocks.py: the Stage II
row-subset batch under a hybrid KV cache -- one block table and slot-mapping
row per KV-cache group (P3g)."""

import pathlib
import random
import subprocess
import sys
import unittest

from integration.lmcache.prophetkv_hybrid_blocks import (
    num_null_blocks,
    stage2_group_fields,
)
from integration.lmcache.prophetkv_runner_step import stage2_step_fields
from integration.lmcache.prophetkv_vllm_patch import chunked_prefill_keys

# the tiny Glimmer replica numbers (tests/test_engine_glimmer.py): window 4
C, Q = 16, 5
WINDOW = 4
REACH = WINDOW - 1
BLOCK = 4
SLIDING_TABLE = [3, 1, 4, 0, 5, 2]       # 6 blocks x 4 = 24 slots
FULL_TABLE = [9, 8, 10, 7, 11, 6]
T = [3, 13, 14, 15]                      # T_p of the tiny Glimmer join (p = 0.3)


def attended_blocks(run, window, block_size):
    """The block indices any row of ``run`` may attend (chunked-prefill rule)."""
    out = set()
    for lo, hi in chunked_prefill_keys(run, window):
        out.update(range(lo // block_size, hi // block_size + 1))
    return out


class TestNumNullBlocks(unittest.TestCase):
    def test_tiny_and_glimmer(self):
        # tiny replica: first positions 3 and 13, reach 3, block 4
        self.assertEqual(num_null_blocks(3, REACH, BLOCK), 0)
        self.assertEqual(num_null_blocks(13, REACH, BLOCK), 2)
        # the runner's request state holds C = 16 at the Stage II trigger
        # point (set when the request is added) and C + Q = 21 only after
        # sampling; either shared value nulls more than the per-run row does
        self.assertEqual(num_null_blocks(C, REACH, BLOCK), 3)
        self.assertEqual(num_null_blocks(C + Q, REACH, BLOCK), 4)
        # Glimmer scale: reach 2047 (window 2048), block 16
        self.assertEqual(num_null_blocks(2046, 2047, 16), 0)
        self.assertEqual(num_null_blocks(5120, 2047, 16), 192)
        self.assertEqual(num_null_blocks(5165, 2047, 16), 194)
        # a full-attention group (reach 0) never nulls
        self.assertEqual(num_null_blocks(5120, 0, 16), 0)

    def test_nulled_blocks_lie_wholly_below_the_window(self):
        rng = random.Random(5)
        for _ in range(200):
            reach = rng.randrange(1, 40)
            bs = rng.choice([1, 2, 4, 8, 16])
            first = rng.randrange(0, 200)
            n = num_null_blocks(first, reach, bs)
            self.assertEqual(n, max(first - reach, 0) // bs)
            if n:
                # the last token of block n - 1 is < first - reach: no row of
                # the run (its first row is at `first`) attends it
                self.assertLessEqual(n * bs, first - reach)
                self.assertGreater((n + 1) * bs, first - reach)
                self.assertLessEqual(n * bs - 1, first - reach - 1)

    def test_bad_arguments(self):
        for args in [(-1, 3, 4), (3, -1, 4), (3, 3, 0), (3, 3, -4), (True, 3, 4),
                     (3, True, 4), (3, 3, True), (1.0, 3, 4), ("3", 3, 4)]:
            with self.assertRaises(ValueError, msg=repr(args)):
                num_null_blocks(*args)


class TestStage2GroupFields(unittest.TestCase):
    def test_single_group_equals_stage2_step_fields(self):
        rng = random.Random(8)
        for _ in range(25):
            c, q = rng.choice([(16, 5), (64, 9), (40, 3)])
            sel = sorted(rng.sample(range(c), rng.randrange(0, c + 1)))
            bs = rng.choice([4, 8, 16])
            tbl = list(range(3, 3 + (c + q + bs - 1) // bs))
            f = stage2_step_fields(sel, c, q, tbl, bs)
            g = stage2_group_fields(sel, c, q, [tbl], [bs])
            for k in ("rows", "positions", "num_tokens", "num_reqs", "runs",
                      "query_start_loc", "seq_lens", "num_computed_tokens",
                      "num_scheduled_tokens", "logits_indices"):
                self.assertEqual(g[k], f[k], k)
            grp = g["groups"][0]
            self.assertEqual(grp["block_size"], bs)
            self.assertEqual(grp["block_table_row"], tuple(tbl))
            self.assertEqual(grp["block_table_rows"], f["block_table_rows"])
            self.assertEqual(grp["slot_mapping"], f["slot_mapping"])
            self.assertEqual(grp["sliding_window_reach"], 0)
            self.assertEqual(grp["null_below"], [0] * f["num_reqs"])

    def test_two_groups_tiny_glimmer(self):
        g = stage2_group_fields(T, C, Q, [SLIDING_TABLE, FULL_TABLE],
                                [BLOCK, BLOCK], [REACH, 0])
        self.assertEqual(g["rows"], [3, 13, 14, 15, 16, 17, 18, 19, 20])
        self.assertEqual((g["num_tokens"], g["num_reqs"]), (9, 2))
        self.assertEqual(g["query_start_loc"], [0, 1, 9])
        self.assertEqual(g["num_computed_tokens"], [3, 13])
        self.assertEqual(g["logits_indices"], [8])
        sliding, full = g["groups"]
        self.assertEqual(sliding["block_table_rows"], [tuple(SLIDING_TABLE)] * 2)
        self.assertEqual(sliding["slot_mapping"], [15, 1, 2, 3, 20, 21, 22, 23, 8])
        self.assertEqual(sliding["sliding_window_reach"], REACH)
        self.assertEqual(sliding["null_below"], [0, 2])
        self.assertEqual(full["block_table_rows"], [tuple(FULL_TABLE)] * 2)
        self.assertEqual(full["slot_mapping"], [39, 29, 30, 31, 44, 45, 46, 47, 24])
        self.assertEqual(full["sliding_window_reach"], 0)
        self.assertEqual(full["null_below"], [0, 0])

    def test_four_groups_default_tiny_grouping(self):
        # the tiny replica's [S, S, S, F] layers under vLLM's default
        # grouping: the sliding bucket (3 layers) splits at group_size =
        # min_num_layers = 1 into three one-layer sliding groups (reach 3),
        # plus one full group (reach 0) -- stage2_group_fields is generic
        # over the four tables
        g = stage2_group_fields(T, C, Q,
                                [SLIDING_TABLE, SLIDING_TABLE, SLIDING_TABLE,
                                 FULL_TABLE],
                                [BLOCK] * 4, [REACH, REACH, REACH, 0])
        self.assertEqual(len(g["groups"]), 4)
        sliding_slots = [15, 1, 2, 3, 20, 21, 22, 23, 8]
        for grp in g["groups"][:3]:
            self.assertEqual(grp["slot_mapping"], sliding_slots)
            self.assertEqual(grp["sliding_window_reach"], REACH)
            self.assertEqual(grp["null_below"], [0, 2])
        full = g["groups"][3]
        self.assertEqual(full["slot_mapping"],
                         [39, 29, 30, 31, 44, 45, 46, 47, 24])
        self.assertEqual(full["sliding_window_reach"], 0)
        self.assertEqual(full["null_below"], [0, 0])
        self.assertEqual(g["num_computed_tokens"], [3, 13])

    def test_different_block_sizes(self):
        # the full group with its own block size: 3 blocks x 8 = 24 slots
        full = [4, 1, 3]
        g = stage2_group_fields(T, C, Q, [SLIDING_TABLE, full], [4, 8], [REACH, 0])
        sliding, fullg = g["groups"]
        self.assertEqual(sliding["slot_mapping"], [15, 1, 2, 3, 20, 21, 22, 23, 8])
        self.assertEqual(fullg["block_size"], 8)
        self.assertEqual(fullg["slot_mapping"], [35, 13, 14, 15, 24, 25, 26, 27, 28])
        self.assertEqual(fullg["null_below"], [0, 0])
        self.assertNotEqual(sliding["slot_mapping"], fullg["slot_mapping"])

    def test_nulled_blocks_are_never_attended(self):
        g = stage2_group_fields(T, C, Q, [SLIDING_TABLE, FULL_TABLE],
                                [BLOCK, BLOCK], [REACH, 0])
        windows = [WINDOW, None]        # the sliding group, the full group
        for grp, window in zip(g["groups"], windows):
            bs = grp["block_size"]
            for run, null in zip(g["runs"], grp["null_below"]):
                attended = attended_blocks(run, window, bs)
                self.assertTrue(set(range(null)).isdisjoint(attended),
                                (window, run, null, attended))
                if null:
                    # the nulled blocks lie wholly below the window
                    self.assertLessEqual(
                        null * bs - 1, run.pos_start - grp["sliding_window_reach"] - 1)
                # every attended block is inside the table
                self.assertTrue(all(b < len(grp["block_table_row"]) for b in attended))

    def test_glimmer_scale(self):
        c, q, w = 5120, 45, 2048
        sel = list(range(0, w, 2))            # 1,024 isolated indices
        nblocks = (c + q + 15) // 16
        self.assertEqual(nblocks, 323)
        sliding = list(range(1000, 1000 + nblocks))
        full = list(range(2000, 2000 + nblocks))
        g = stage2_group_fields(sel, c, q, [sliding, full], [16, 16], [w - 1, 0])
        self.assertEqual((g["num_tokens"], g["num_reqs"]), (1069, 1025))
        sl, fu = g["groups"]
        self.assertEqual(sl["null_below"], [0] * 1024 + [192])
        self.assertEqual(fu["null_below"], [0] * 1025)
        self.assertEqual(sl["slot_mapping"][0], 16000)     # pos 0 -> block 0 -> 1000*16
        self.assertEqual(sl["slot_mapping"][1024], 21120)  # pos 5120 -> block 320 -> 1320*16
        self.assertEqual(sl["slot_mapping"][-1], 21164)    # pos 5164 -> block 322 -> 1322*16+12
        self.assertEqual(fu["slot_mapping"][0], 32000)     # pos 0 -> block 0 -> 2000*16
        self.assertEqual(fu["slot_mapping"][-1], 37164)    # pos 5164 -> block 322 -> 2322*16+12
        self.assertEqual(max(sl["slot_mapping"]), 21164)
        # the highest block index used is 5164 // 16 = 322 < 323 blocks
        self.assertEqual(5164 // 16, 322)
        self.assertLess(322, nblocks)
        # the query run (positions 5120..5164) attends blocks 192..322: its
        # per-run null-below is exactly the first attended block
        query_run = g["runs"][-1]
        self.assertEqual((query_run.pos_start, query_run.pos_end), (5120, 5164))
        attended = attended_blocks(query_run, w, 16)
        self.assertEqual(min(attended), 192)
        self.assertEqual(min(attended), sl["null_below"][-1])
        self.assertEqual(max(attended), 322)
        self.assertTrue(set(range(sl["null_below"][-1])).isdisjoint(attended))

    def test_shared_request_state_first_pos_would_null_attended_blocks(self):
        # The runner's request state carries one num_computed_tokens value for
        # every run of the row-subset batch: C = 16 at the Stage II trigger
        # point (set when the request is added) and C + Q = 21 only after
        # sampling.  Either shared value nulls blocks that the runs do attend;
        # the per-run pos_start never does.
        g = stage2_group_fields(T, C, Q, [SLIDING_TABLE, FULL_TABLE],
                                [BLOCK, BLOCK], [REACH, 0])
        sliding = g["groups"][0]
        merged, query_run = g["runs"][1], g["runs"][-1]
        # shared C = 16 -> 3 nulls blocks 0-2; block 2 (columns 8..11) is
        # attended by row 13 of the merged run (window columns 10..13)
        shared_c = num_null_blocks(C, REACH, BLOCK)
        self.assertEqual(shared_c, 3)
        self.assertTrue(attended_blocks(merged, WINDOW, BLOCK)
                        & set(range(shared_c)))
        # shared C + Q = 21 -> 4 also nulls block 3 (columns 12..15),
        # attended by row 16 (window columns 13..16)
        shared_cq = num_null_blocks(C + Q, REACH, BLOCK)
        self.assertEqual(shared_cq, 4)
        self.assertTrue(attended_blocks(query_run, WINDOW, BLOCK)
                        & set(range(shared_cq)))
        # each shared value over-nulls at least one run; the per-run value
        # never does
        for shared in (shared_c, shared_cq):
            over = [run for run in g["runs"]
                    if attended_blocks(run, WINDOW, BLOCK) & set(range(shared))]
            self.assertTrue(over, shared)
        for run, per_run in zip(g["runs"], sliding["null_below"]):
            attended = attended_blocks(run, WINDOW, BLOCK)
            self.assertTrue(set(range(per_run)).isdisjoint(attended))
        # Glimmer scale: shared C = 5,120 -> 192 also nulls block 0 for a
        # single-row run at position 0 (it attends column 0); shared C + Q =
        # 5,165 -> 194 also nulls block 192 (columns 3072..3087), attended by
        # the query run (row 5120: columns 3073..5120)
        self.assertEqual(num_null_blocks(5120, 2047, 16), 192)
        self.assertEqual(num_null_blocks(5120 + 45, 2047, 16), 194)
        runs = g_runs_at_glimmer_scale()
        self.assertEqual((runs[0].pos_start, runs[0].q_len), (0, 1))
        self.assertIn(0, attended_blocks(runs[0], 2048, 16))
        self.assertIn(192, attended_blocks(runs[-1], 2048, 16))

    def test_generators_and_validation(self):
        g = stage2_group_fields((x for x in T), C, Q,
                                (t for t in [SLIDING_TABLE, FULL_TABLE]),
                                (x for x in [BLOCK, BLOCK]),
                                (x for x in [REACH, 0]))
        self.assertEqual(g["groups"][0]["null_below"], [0, 2])
        tbl = SLIDING_TABLE
        with self.assertRaises(ValueError):
            stage2_group_fields(T, C, Q, [], [])
        with self.assertRaises(ValueError):
            stage2_group_fields(T, C, Q, [tbl], [4, 4])
        with self.assertRaises(ValueError):
            stage2_group_fields(T, C, Q, [tbl, FULL_TABLE], [4])
        for bad in (0, -4, True, 1.5, "4"):
            with self.assertRaises(ValueError, msg=repr(bad)):
                stage2_group_fields(T, C, Q, [tbl], [bad])
        for bad in (-1, True, 1.5, "3"):
            with self.assertRaises(ValueError, msg=repr(bad)):
                stage2_group_fields(T, C, Q, [tbl], [4], [bad])
        for bad in ("abc", 7, None):
            with self.assertRaises(ValueError, msg=repr(bad)):
                stage2_group_fields(T, C, Q, bad, [4])
        for bad in ([[3, -1, 4, 0, 5, 2]], [[3, 1, True, 0, 5, 2]], [None],
                    ["abcd"], [{0: 1}]):
            with self.assertRaises(ValueError, msg=repr(bad)):
                stage2_group_fields(T, C, Q, bad, [4])
        with self.assertRaises(ValueError):
            stage2_group_fields(T, C, Q, [[3, 1]], [4])      # too short: block 5 needed


def g_runs_at_glimmer_scale():
    """The Glimmer-scale runs used by the shared-first-position check."""
    return list(stage2_group_fields(list(range(0, 2048, 2)), 5120, 45,
                                    [list(range(1000, 1323))], [16],
                                    [2047])["runs"])


class TestStandalone(unittest.TestCase):
    def test_pure_python_standalone_import(self):
        here = pathlib.Path(__file__).resolve().parents[1] / "integration" / "lmcache"
        code = (
            "import sys\n"
            f"sys.path.insert(0, r'{here}')\n"
            "import prophetkv_hybrid_blocks as h\n"
            "g = h.stage2_group_fields([3, 13, 14, 15], 16, 5, "
            "[[3, 1, 4, 0, 5, 2], [9, 8, 10, 7, 11, 6]], [4, 4], [3, 0])\n"
            "print(g['groups'][0]['slot_mapping'])\n"
            "print(g['groups'][0]['null_below'], g['groups'][1]['null_below'])\n"
        )
        r = subprocess.run([sys.executable, "-I", "-c", code], cwd="/",
                           capture_output=True, text=True)
        self.assertEqual(r.returncode, 0, r.stderr[-800:])
        lines = r.stdout.strip().splitlines()
        self.assertEqual(lines[0], str([15, 1, 2, 3, 20, 21, 22, 23, 8]))
        self.assertEqual(lines[1], "[0, 2] [0, 0]")


if __name__ == "__main__":
    unittest.main()
