"""CPU tests for integration/lmcache/prophetkv_blend_layout.py: the hybrid
Glimmer layout as LMCache's MP blend path sees it (P3b)."""

import unittest

from integration.lmcache.prophetkv_blend_layout import (
    FULL_ATTENTION_WINDOW_CHUNKS,
    attention_object_groups,
    blend_prefetch_windows,
    check_scatter_fits,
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
        with self.assertRaisesRegex(ValueError, "non-negative integer"):
            prefix_lock_windows(self.groups, -1)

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


if __name__ == "__main__":
    unittest.main()
