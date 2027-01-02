"""CPU tests for integration/lmcache/prophetkv_blend_layout.py: the hybrid
Glimmer layout as LMCache's MP blend path sees it (P3b)."""

import unittest

from integration.lmcache.prophetkv_blend_layout import (
    FULL_ATTENTION_WINDOW_CHUNKS,
    attention_object_groups,
    blend_prefetch_windows,
    check_scatter_fits,
    engine_kv_cache_groups,
    min_scatter_slots,
    prefix_lock_windows,
    segmented_prefix_allowed,
    window_chunks,
)

GLIMMER = (["sliding_attention"] * 3 + ["full_attention"]) * 13
SLIDING_LAYERS = [i for i in range(52) if i % 4 != 3]
FULL_LAYERS = [i for i in range(52) if i % 4 == 3]


class TestWindowChunks(unittest.TestCase):
    def test_window_chunks(self):
        self.assertEqual(window_chunks(2048, 256), 8)
        self.assertEqual(window_chunks(2048, 512), 4)
        self.assertEqual(window_chunks(2048, 2048), 1)
        self.assertEqual(window_chunks(2048, 4096), 1)   # ceil -> at least 1 chunk
        self.assertEqual(window_chunks(1, 256), 1)
        self.assertEqual(window_chunks(2048, 256), (2048 + 256 - 1) // 256)
        self.assertEqual(window_chunks(FULL_ATTENTION_WINDOW_CHUNKS, 256), -1)
        self.assertEqual(FULL_ATTENTION_WINDOW_CHUNKS, -1)
        for bad in (0, -5):
            with self.assertRaisesRegex(ValueError, "chunk_tokens must be a positive integer"):
                window_chunks(2048, bad)
        for bad in (0, True, 2.5):
            with self.assertRaisesRegex(ValueError, "sw_size_tokens must be"):
                window_chunks(bad, 256)


class TestObjectGroups(unittest.TestCase):
    def test_glimmer_object_groups(self):
        g = attention_object_groups(GLIMMER, 2048, 256)
        self.assertEqual(len(g), 2)
        self.assertEqual(g[0], {
            "gid": 0, "kind": "attention", "num_chunks_in_sw": 8,
            "sw_size_tokens": [2048], "layer_ids": SLIDING_LAYERS, "n_layers": 39,
        })
        self.assertEqual(g[1], {
            "gid": 1, "kind": "attention", "num_chunks_in_sw": -1,
            "sw_size_tokens": [-1], "layer_ids": FULL_LAYERS, "n_layers": 13,
        })
        # the window in chunks follows the chunk size
        self.assertEqual([x["num_chunks_in_sw"] for x in attention_object_groups(GLIMMER, 2048, 512)],
                         [4, -1])
        self.assertEqual([x["num_chunks_in_sw"] for x in attention_object_groups(GLIMMER, 2048, 2048)],
                         [1, -1])
        self.assertEqual([x["num_chunks_in_sw"] for x in attention_object_groups(GLIMMER, 2048, 4096)],
                         [1, -1])

    def test_all_full_model_has_one_group(self):
        g = attention_object_groups(["full_attention"] * 28, None, 256)
        self.assertEqual(len(g), 1)
        self.assertEqual((g[0]["gid"], g[0]["num_chunks_in_sw"], g[0]["n_layers"],
                          g[0]["sw_size_tokens"]), (0, -1, 28, [-1]))

    def test_object_group_validation(self):
        with self.assertRaisesRegex(ValueError, "non-empty list of strings"):
            attention_object_groups([], 2048, 256)
        with self.assertRaisesRegex(ValueError, "positive integer window is required"):
            attention_object_groups(GLIMMER, None, 256)
        with self.assertRaisesRegex(ValueError, "positive integer window is required"):
            attention_object_groups(GLIMMER, 0, 256)
        with self.assertRaisesRegex(ValueError, "full_attention and sliding_attention"):
            attention_object_groups(["sliding_attention", "window_attention"], 4, 256)

    def test_group_order_and_pure_python(self):
        # order is by first layer index: a full layer at index 0 makes the
        # full group gid 0; a non-multiple window rounds up (ceil)
        g = attention_object_groups(
            ["full_attention", "sliding_attention", "sliding_attention"], 4, 256)
        self.assertEqual([(x["gid"], x["num_chunks_in_sw"], x["layer_ids"]) for x in g],
                         [(0, -1, [0]), (1, 1, [1, 2])])
        self.assertEqual(window_chunks(2049, 256), 9)
        self.assertEqual(window_chunks(2048, 255), 9)
        # the module is pure Python: it imports from a bare interpreter
        import pathlib
        import subprocess
        import sys

        path = pathlib.Path(__file__).resolve().parents[1] / "integration" / "lmcache" / "prophetkv_blend_layout.py"
        code = (
            "import importlib.util as u\n"
            f"s = u.spec_from_file_location('pkvl', r'{path}')\n"
            "m = u.module_from_spec(s); s.loader.exec_module(m)\n"
            "g = m.attention_object_groups(['sliding_attention'] * 3 + ['full_attention'], 2048, 256)\n"
            "print(m.window_chunks(2048, 256), g[0]['num_chunks_in_sw'], g[1]['num_chunks_in_sw'],\n"
            "      m.prefix_lock_windows(g, 20))\n"
        )
        r = subprocess.run([sys.executable, "-I", "-c", code], cwd="/",
                           capture_output=True, text=True)
        self.assertEqual(r.returncode, 0, r.stderr[-500:])
        self.assertEqual(r.stdout.strip(), "8 8 -1 [(12, 20), (0, 20)]")


class TestBlendRules(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.groups = attention_object_groups(GLIMMER, 2048, 256)

    def test_prefix_lock_windows(self):
        # chunk 256, sliding group window = 8 chunks
        self.assertEqual(prefix_lock_windows(self.groups, 20), [(12, 20), (0, 20)])
        self.assertEqual(prefix_lock_windows(self.groups, 12), [(4, 12), (0, 12)])
        self.assertEqual(prefix_lock_windows(self.groups, 8), [(0, 8), (0, 8)])
        self.assertEqual(prefix_lock_windows(self.groups, 9), [(1, 9), (0, 9)])
        self.assertEqual(prefix_lock_windows(self.groups, 3), [(0, 3), (0, 3)])
        self.assertEqual(prefix_lock_windows(self.groups, 0), [None, None])
        full_only = attention_object_groups(["full_attention"] * 4, None, 256)
        self.assertEqual(prefix_lock_windows(full_only, 20), [(0, 20)])
        with self.assertRaisesRegex(ValueError, "end_chunk is required"):
            prefix_lock_windows(self.groups, -1)
        for bad in (True, 2.5, "3"):
            with self.assertRaisesRegex(ValueError, "hit_chunks must be an integer"):
                prefix_lock_windows(self.groups, bad)

    def test_prefix_lock_windows_key_range(self):
        # lookup.py:208-209, 227-229: both bounds are clamped to the key's
        # own chunk range [start_chunk, end_chunk)
        self.assertEqual(prefix_lock_windows(self.groups, 20, start_chunk=15),
                         [(15, 20), (15, 20)])
        self.assertEqual(prefix_lock_windows(self.groups, 20, 15, 18),
                         [(15, 18), (15, 18)])
        self.assertEqual(prefix_lock_windows(self.groups, 20, 0, 18),
                         [(12, 18), (0, 18)])
        # the windowed range starts past the key's end -> nothing locked
        self.assertEqual(prefix_lock_windows(self.groups, 20, 0, 10),
                         [None, (0, 10)])
        # an empty key range locks nothing
        self.assertEqual(prefix_lock_windows(self.groups, 20, 15, 15), [None, None])
        # hit_chunks < 0 (the server's no-boundary branch, lookup.py:220-223):
        # full groups lock the whole key range, windowed groups are skipped
        self.assertEqual(prefix_lock_windows(self.groups, -1, 10, 14),
                         [None, (10, 14)])
        self.assertEqual(prefix_lock_windows(self.groups, -5, 0, 5),
                         [None, (0, 5)])
        with self.assertRaisesRegex(ValueError, "start_chunk must be a non-negative"):
            prefix_lock_windows(self.groups, 20, -1)
        with self.assertRaisesRegex(ValueError, "start_chunk must be a non-negative"):
            prefix_lock_windows(self.groups, 20, True)
        with self.assertRaisesRegex(ValueError, "end_chunk must be an integer"):
            prefix_lock_windows(self.groups, 20, 5, 4)
        with self.assertRaisesRegex(ValueError, "end_chunk must be an integer"):
            prefix_lock_windows(self.groups, -1, 0, 2.5)

    def test_blend_prefetch_forced_full_window(self):
        self.assertEqual(blend_prefetch_windows(self.groups), [-1, -1])
        self.assertEqual(blend_prefetch_windows(self.groups),
                         [FULL_ATTENTION_WINDOW_CHUNKS] * len(self.groups))

    def test_segmented_prefix_allowed(self):
        self.assertFalse(segmented_prefix_allowed(self.groups))
        full_only = attention_object_groups(["full_attention"] * 4, None, 256)
        self.assertTrue(segmented_prefix_allowed(full_only))

    def test_min_scatter_slots_and_bound(self):
        # HMA: the sliding group's table is the smaller one
        tables = [(10, 16), (4, 16)]
        self.assertEqual(min_scatter_slots(tables), 64)
        self.assertEqual(check_scatter_fits([(0, 32), (0, 64)], tables), 64)
        with self.assertRaisesRegex(RuntimeError, "exceeds 64 slots"):
            check_scatter_fits([(0, 32), (0, 65)], tables)
        # full allocation: both groups sized to the whole context
        self.assertEqual(min_scatter_slots([(100, 16), (100, 16)]), 1600)
        self.assertEqual(check_scatter_fits([(0, 1600)], [(100, 16), (100, 16)]), 1600)
        # an empty allocation has zero slots: no non-empty match fits
        self.assertEqual(min_scatter_slots([(0, 16)]), 0)
        self.assertEqual(check_scatter_fits([], [(0, 16)]), 0)
        with self.assertRaisesRegex(RuntimeError, "exceeds 0 slots"):
            check_scatter_fits([(0, 1)], [(0, 16)])
        for bad in ([], [(1, 0)], [(-1, 16)], [(1, True)], [(True, 16)]):
            with self.subTest(bad=bad):
                with self.assertRaises(ValueError):
                    min_scatter_slots(bad)


class TestEngineKvCacheGroups(unittest.TestCase):
    def test_glimmer_four_groups(self):
        g = engine_kv_cache_groups(GLIMMER, 2048)
        self.assertEqual(len(g), 4)
        for i in range(3):
            self.assertEqual(g[i], {
                "gid": i, "kind": "sliding", "sliding_window_reach": 2047,
                "block_size": 16, "layer_ids": tuple(SLIDING_LAYERS[i::3]),
                "num_layers": 13,
            })
        self.assertEqual(g[3], {
            "gid": 3, "kind": "full", "sliding_window_reach": 0,
            "block_size": 16, "layer_ids": tuple(FULL_LAYERS), "num_layers": 13,
        })
        # every layer in exactly one group
        covered = sorted(x for grp in g for x in grp["layer_ids"])
        self.assertEqual(covered, list(range(52)))
        # the block size is the engine's, the same for every group
        self.assertEqual([x["block_size"] for x in engine_kv_cache_groups(GLIMMER, 2048, 32)],
                         [32, 32, 32, 32])

    def test_tiny_replica_four_groups(self):
        # [S, S, S, F] window 4: the sliding bucket (3 layers) splits at
        # group_size = min_num_layers = 1 into three one-layer groups
        tiny = ["sliding_attention"] * 3 + ["full_attention"]
        g = engine_kv_cache_groups(tiny, 4, block_size=4)
        self.assertEqual([(x["kind"], x["layer_ids"], x["sliding_window_reach"],
                           x["block_size"]) for x in g],
                         [("sliding", (0,), 3, 4), ("sliding", (1,), 3, 4),
                          ("sliding", (2,), 3, 4), ("full", (3,), 0, 4)])

    def test_group_size_heuristics(self):
        # 46 sliding + 16 full (a 3:1 pattern with a remainder): the sliding
        # bucket splits into 3 groups of 16, 15, 15; the full bucket stays one
        pattern = ["full_attention" if i % 4 == 1 else "sliding_attention"
                   for i in range(62)]
        g = engine_kv_cache_groups(pattern, 128)
        self.assertEqual([x["kind"] for x in g], ["sliding", "sliding", "sliding", "full"])
        self.assertEqual([x["num_layers"] for x in g], [16, 15, 15, 16])
        self.assertEqual([x["gid"] for x in g], [0, 1, 2, 3])
        # 12 sliding + 13 full: the largest is under 1.5x the smallest, so
        # group_size is the largest and both buckets are one group
        mix = ["sliding_attention"] * 12 + ["full_attention"] * 13
        g = engine_kv_cache_groups(mix, 64)
        self.assertEqual([(x["kind"], x["num_layers"]) for x in g],
                         [("sliding", 12), ("full", 13)])
        # one kind only: a single group
        self.assertEqual([(x["kind"], x["num_layers"], x["sliding_window_reach"])
                          for x in engine_kv_cache_groups(["full_attention"] * 5, None)],
                         [("full", 5, 0)])
        self.assertEqual([(x["kind"], x["num_layers"], x["sliding_window_reach"])
                          for x in engine_kv_cache_groups(["sliding_attention"] * 4, 8)],
                         [("sliding", 4, 7)])
        # bucket order is the order of each kind's first layer
        g = engine_kv_cache_groups(["full_attention", "sliding_attention"], 8)
        self.assertEqual([(x["gid"], x["kind"], x["layer_ids"]) for x in g],
                         [(0, "full", (0,)), (1, "sliding", (1,))])

    def test_validation(self):
        with self.assertRaisesRegex(ValueError, "non-empty list of strings"):
            engine_kv_cache_groups([], 2048)
        with self.assertRaisesRegex(ValueError, "positive integer window is required"):
            engine_kv_cache_groups(GLIMMER, None)
        with self.assertRaisesRegex(ValueError, "positive integer window is required"):
            engine_kv_cache_groups(GLIMMER, 0)
        with self.assertRaisesRegex(ValueError, "full_attention and sliding_attention"):
            engine_kv_cache_groups(["sliding_attention", "window_attention"], 4)
        for bad in (0, -4, True, 1.5, "16"):
            with self.assertRaisesRegex(ValueError, "block_size must be a positive integer"):
                engine_kv_cache_groups(GLIMMER, 2048, bad)


if __name__ == "__main__":
    unittest.main()
