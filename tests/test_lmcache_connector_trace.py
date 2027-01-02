"""CPU tests for integration/lmcache/prophetkv_connector_trace.py: the
connector call-sequence trace over a fake LMCache MP blend server (P3c)."""

import pathlib
import subprocess
import sys
import unittest

from integration.lmcache.prophetkv_blend_layout import (
    attention_object_groups,
    engine_kv_cache_groups,
    min_scatter_slots,
)
from integration.lmcache.prophetkv_connector_trace import (
    ALREADY_APPLIED,
    MATCHES_BEYOND_ALLOC,
    MATCHES_STRADDLE_ALLOC,
    OK,
    ConnectorTrace,
    FakeBlendServer,
    Key,
    LookupResult,
    Match,
    RetrieveReply,
    covered_context_len,
    stage2_rows,
)

GLIMMER = (["sliding_attention"] * 3 + ["full_attention"]) * 13
GROUPS = attention_object_groups(GLIMMER, 2048, 256)   # gid 0 sliding, gid 1 full
# the engine's kv_cache_groups under vLLM's default grouping: three sliding
# groups (13 layers each, reach 2,047) and one full group (reach 0)
ENGINE_GROUPS = engine_kv_cache_groups(GLIMMER, 2048, block_size=16)
GROUP_TO_CACHE = [0, 0, 0, -1]      # the 3 sliding groups use cache 0; full is NoPE
C = 5120            # context tokens: 20 chunks of 256
Q = 45              # query tokens
PROMPT = C + Q      # 5165
PREFIX = 3840       # 15 chunks of contiguous prefix coverage
# two non-prefix matched ranges beyond the prefix (shifted matches)
M1 = Match(4096, 4608, 2048, 2560)   # 2 chunks
M2 = Match(4864, 5120, 1024, 1280)   # 1 chunk
MATCHES = (M1, M2)


def ids(start, n):
    return list(range(start, start + n))


def four(sliding, full):
    """One block table per engine group: the three sliding tables, then the
    full table (fresh lists)."""
    return [list(sliding), list(sliding), list(sliding), list(full)]


def make_trace(instance_id=7, polls=1, **kw):
    server = FakeBlendServer(GROUPS, 256, tokens_per_block=16, polls_before_result=polls,
                             engine_groups=ENGINE_GROUPS)
    server.seed_request("r1", PREFIX, MATCHES)
    conn = ConnectorTrace(server, instance_id=instance_id, group_to_cache=GROUP_TO_CACHE, **kw)
    return server, conn


class TestCallSequence(unittest.TestCase):
    def test_register_lookup_retrieve_sequence(self):
        server, conn = make_trace()
        conn.register()
        # the rope registration covers all four engine groups; the full group
        # is NoPE (-1), the three sliding groups use the one registered cache
        rope = [p for name, p in server.calls if name == "CB_REGISTER_ROPE"][0]
        self.assertEqual(rope["group_to_cache"], [0, 0, 0, -1])
        self.assertEqual(len(ENGINE_GROUPS), 4)
        self.assertEqual([g["sliding_window_reach"] for g in ENGINE_GROUPS],
                         [2047, 2047, 2047, 0])
        self.assertEqual(rope["num_caches"], 1)

        self.assertEqual(conn.get_num_new_matched_tokens("r1", PROMPT), (PREFIX, True))
        # a second scheduler query reuses the stored lookup: no new RPC
        self.assertEqual(conn.get_num_new_matched_tokens("r1", PROMPT), (PREFIX, True))

        # round 1: sliding 60 blocks (960 tokens) < full 100 (1600) -> the
        # smallest table bounds the scatter; both matches start beyond it
        t1 = four(ids(0, 60), ids(1000, 100))
        self.assertEqual(min_scatter_slots([(60, 16), (60, 16), (60, 16), (100, 16)]), 960)
        conn.update_state_after_alloc("r1", t1, PREFIX)
        r1 = conn.start_load_kv("r1")
        self.assertEqual((r1.reason, r1.scatter_ran, r1.applied),
                         (MATCHES_BEYOND_ALLOC, True, ()))

        # round 2: still beyond
        t2 = four(ids(0, 80), ids(1000, 120))      # 1280 / 1920 tokens
        conn.update_state_after_alloc("r1", t2, PREFIX)
        r2 = conn.start_load_kv("r1")
        self.assertEqual((r2.reason, r2.scatter_ran), (MATCHES_BEYOND_ALLOC, True))

        # round 3: sliding 320 blocks (5120) and full 330 (5280): every match
        # fits under the 5120-token bound -> scattered
        t3 = four(ids(0, 320), ids(1000, 330))
        self.assertEqual(min_scatter_slots([(320, 16), (320, 16), (320, 16), (330, 16)]), 5120)
        conn.update_state_after_alloc("r1", t3, PREFIX)
        r3 = conn.start_load_kv("r1")
        self.assertEqual((r3.reason, r3.scatter_ran), (OK, True))
        self.assertEqual(r3.applied, ((4096, 4608), (4864, 5120)))
        st = conn.requests["r1"]
        self.assertTrue(st.done)
        self.assertFalse(st.degraded)
        self.assertEqual(len(st.applied), 2)

        # a further round sends nothing (the request is done)
        self.assertIsNone(conn.start_load_kv("r1"))

        self.assertEqual(server.call_names(), [
            "REGISTER_KV_CACHE", "CB_REGISTER_ROPE",
            "CB_UNIFIED_LOOKUP", "CB_UNIFIED_LOOKUP",
            "CB_RETRIEVE_PRE_COMPUTED", "CB_RETRIEVE_PRE_COMPUTED",
            "CB_RETRIEVE_PRE_COMPUTED",
        ])
        last = server.calls[-1][1]
        self.assertEqual(last["request_id"], "r1")
        self.assertEqual(last["matches"], ((4096, 4608), (4864, 5120)))
        self.assertEqual(last["block_ids"], tuple(tuple(x) for x in t3))
        self.assertEqual(last["instance_id"], 7)
        self.assertEqual([x.reason for x in server.replies],
                         [MATCHES_BEYOND_ALLOC, MATCHES_BEYOND_ALLOC, OK])

    def test_partial_allocation_degrades_never_raises(self):
        # sliding table (4800 tokens) covers M1 (4096..4608) but not M2
        # (4864..5120): the allocation covers part of the match set
        server, conn = make_trace()
        conn.register()
        conn.get_num_new_matched_tokens("r1", PROMPT)
        conn.update_state_after_alloc("r1", four(ids(0, 300), ids(1000, 330)), PREFIX)
        reply = conn.start_load_kv("r1")
        self.assertIsInstance(reply, RetrieveReply)
        self.assertEqual((reply.reason, reply.scatter_ran, reply.applied),
                         (MATCHES_STRADDLE_ALLOC, False, ()))
        st = conn.requests["r1"]
        self.assertTrue(st.degraded)
        self.assertFalse(st.done)
        self.assertEqual(st.applied, ())
        # a degraded request is not retried
        n_calls = len(server.calls)
        self.assertIsNone(conn.start_load_kv("r1"))
        self.assertEqual(len(server.calls), n_calls)

    def test_single_match_straddling_the_bound_fails(self):
        server = FakeBlendServer(GROUPS, 256, tokens_per_block=16, polls_before_result=0,
                                 engine_groups=ENGINE_GROUPS)
        server.seed_request("r1", 0, [Match(4700, 4900)])
        conn = ConnectorTrace(server, instance_id=0, group_to_cache=GROUP_TO_CACHE)
        conn.register()
        conn.get_num_new_matched_tokens("r1", PROMPT)
        # 4800-token bound: cur_st 4700 < 4800 < cur_ed 4900
        conn.update_state_after_alloc("r1", four(ids(0, 300), ids(1000, 300)), 0)
        reply = conn.start_load_kv("r1")
        self.assertEqual((reply.reason, reply.scatter_ran),
                         (MATCHES_STRADDLE_ALLOC, False))
        self.assertTrue(conn.requests["r1"].degraded)

    def test_repeat_retrieve_is_already_applied_until_destination_changes(self):
        server, conn = make_trace()
        conn.register()
        conn.get_num_new_matched_tokens("r1", PROMPT)
        t3 = four(ids(0, 320), ids(1000, 330))
        conn.update_state_after_alloc("r1", t3, PREFIX)
        self.assertEqual(conn.start_load_kv("r1").reason, OK)
        key = Key("r1", "muse-glimmer", 1, 0, PROMPT)
        # the same destination blocks: nothing to do
        again = server.cb_retrieve_pre_computed(key, MATCHES, t3, 7)
        self.assertEqual((again.reason, again.scatter_ran), (ALREADY_APPLIED, True))
        # a grown table that keeps the destination blocks: still applied
        grown = four(ids(0, 320) + ids(5000, 10), ids(1000, 330) + ids(6000, 10))
        self.assertEqual(server.cb_retrieve_pre_computed(key, MATCHES, grown, 7).reason,
                         ALREADY_APPLIED)
        # a reassigned block inside a matched range re-scatters that range
        moved = four(ids(0, 320), ids(1000, 330))
        moved[0][256] = 9999   # block 256 holds tokens 4096..4111 (in M1)
        redo = server.cb_retrieve_pre_computed(key, MATCHES, moved, 7)
        self.assertEqual((redo.reason, redo.applied), (OK, ((4096, 4608),)))

    def test_polling_until_the_lookup_is_resident(self):
        server, conn = make_trace(polls=2)
        conn.register()
        self.assertEqual(conn.get_num_new_matched_tokens("r1", PROMPT), (PREFIX, True))
        names = server.call_names()
        self.assertEqual(names.count("CB_UNIFIED_LOOKUP"), 3)   # None, None, result
        self.assertEqual(names[:2], ["REGISTER_KV_CACHE", "CB_REGISTER_ROPE"])
        # nothing matched for an unseeded request: (0, False), one RPC round
        self.assertEqual(conn.get_num_new_matched_tokens("r2", PROMPT), (0, False))


class TestLargestPrefixContract(unittest.TestCase):
    def test_largest_prefix_only(self):
        server, conn = make_trace()
        conn.register()
        # external tokens are the contiguous prefix beyond what is computed
        self.assertEqual(conn.get_num_new_matched_tokens("r1", PROMPT, 0), (PREFIX, True))
        self.assertEqual(conn.get_num_new_matched_tokens("r1", PROMPT, 1000),
                         (PREFIX - 1000, True))
        self.assertEqual(conn.get_num_new_matched_tokens("r1", PROMPT, PREFIX),
                         (0, False))
        self.assertEqual(conn.get_num_new_matched_tokens("r1", PROMPT, PREFIX + 10),
                         (0, False))
        # get_num_new_matched_tokens alone never sends a retrieve
        self.assertNotIn("CB_RETRIEVE_PRE_COMPUTED", server.call_names())

    def test_non_prefix_matches_are_invisible_to_the_scheduler(self):
        # prefix 0, one non-prefix match of 256 tokens: vLLM's contract only
        # counts the largest prefix, so the scheduler sees nothing (FINDINGS
        # §6.2) -- the non-prefix blend is a connector extension on top.
        server = FakeBlendServer(GROUPS, 256, tokens_per_block=16, polls_before_result=0,
                                 engine_groups=ENGINE_GROUPS)
        server.seed_request("r1", 0, [Match(256, 512)])
        conn = ConnectorTrace(server, instance_id=0, group_to_cache=GROUP_TO_CACHE)
        conn.register()
        self.assertEqual(conn.get_num_new_matched_tokens("r1", PROMPT), (0, False))
        self.assertNotIn("CB_RETRIEVE_PRE_COMPUTED", server.call_names())
        # the trace's worker step can still scatter that match into the
        # request's blocks when they are allocated
        conn.update_state_after_alloc("r1", four(ids(0, 40), ids(1000, 40)), 0)   # 640 tokens
        reply = conn.start_load_kv("r1")
        self.assertEqual((reply.reason, reply.applied), (OK, ((256, 512),)))

    def test_prefix_only_request_has_nothing_to_retrieve(self):
        server = FakeBlendServer(GROUPS, 256, tokens_per_block=16, polls_before_result=0,
                                 engine_groups=ENGINE_GROUPS)
        server.seed_request("r1", PREFIX)          # prefix only, no segments
        conn = ConnectorTrace(server, instance_id=0, group_to_cache=GROUP_TO_CACHE)
        conn.register()
        self.assertEqual(conn.get_num_new_matched_tokens("r1", PROMPT), (PREFIX, True))
        conn.update_state_after_alloc("r1", four(ids(0, 320), ids(1000, 330)), PREFIX)
        self.assertIsNone(conn.start_load_kv("r1"))
        self.assertTrue(conn.requests["r1"].done)
        self.assertEqual(server.call_names(),
                         ["REGISTER_KV_CACHE", "CB_REGISTER_ROPE", "CB_UNIFIED_LOOKUP"])


class TestServerPreconditions(unittest.TestCase):
    def test_registration_order_and_validation(self):
        server = FakeBlendServer(GROUPS, 256, engine_groups=ENGINE_GROUPS)
        with self.assertRaisesRegex(ValueError, "send REGISTER_KV_CACHE before CB_REGISTER_ROPE"):
            server.cb_register_rope(0)
        server.register_kv_cache(0)
        # a retrieve before the rope registration is refused
        with self.assertRaisesRegex(ValueError, "send CB_REGISTER_ROPE before CB_RETRIEVE_PRE_COMPUTED"):
            server.cb_retrieve_pre_computed(Key("r", "m", 1, 0, 64), [Match(0, 16)],
                                            four(ids(0, 4), ids(0, 4)), 0)
        # group_to_cache must cover all four engine groups
        with self.assertRaisesRegex(ValueError, "group_to_cache covers 1 engine group"):
            server.cb_register_rope(0, cos_sin_caches_ipc=[None], group_to_cache=[0])
        with self.assertRaisesRegex(ValueError, "group_to_cache covers 3 engine group"):
            server.cb_register_rope(0, cos_sin_caches_ipc=[None], group_to_cache=[0, 0, 0])
        with self.assertRaisesRegex(ValueError, "outside \\[-1, 1\\)"):
            server.cb_register_rope(0, cos_sin_caches_ipc=[None], group_to_cache=[0, 1])
        with self.assertRaisesRegex(ValueError, "kv_quant"):
            server.cb_register_rope(0, cos_sin_caches_ipc=[None], group_to_cache=[0, 0, 0, -1],
                                    kv_quant="int8")
        # idempotent; empty group_to_cache means every group uses cache 0
        server.cb_register_rope(0, cos_sin_caches_ipc=[None], group_to_cache=[0, 0, 0, -1])
        server.cb_register_rope(0)
        rope_calls = [c for c in server.calls if c[0] == "CB_REGISTER_ROPE"]
        self.assertEqual(len(rope_calls), 2)   # the two accepted calls
        # retrieve needs one block table per engine group and a known instance
        with self.assertRaisesRegex(ValueError, "only 1 block table\\(s\\) were provided"):
            server.cb_retrieve_pre_computed(Key("r", "m", 1, 0, 64), [Match(0, 16)],
                                            [ids(0, 4)], 0)
        with self.assertRaisesRegex(ValueError, "only 2 block table\\(s\\) were provided"):
            server.cb_retrieve_pre_computed(Key("r", "m", 1, 0, 64), [Match(0, 16)],
                                            [ids(0, 4), ids(0, 4)], 0)
        with self.assertRaisesRegex(ValueError, "not registered for paged KV cache"):
            server.cb_retrieve_pre_computed(Key("r", "m", 1, 0, 64), [Match(0, 16)],
                                            four(ids(0, 4), ids(0, 4)), 3)
        # an empty match list scatters nothing and reports scatter_ran True
        empty = server.cb_retrieve_pre_computed(Key("r", "m", 1, 0, 64), [],
                                                four(ids(0, 4), ids(0, 4)), 0)
        self.assertEqual((empty.scatter_ran, empty.reason), (True, "empty"))

    def test_segmented_prefix_seed_refused_for_a_windowed_layout(self):
        server = FakeBlendServer(GROUPS, 256, engine_groups=ENGINE_GROUPS)
        with self.assertRaisesRegex(ValueError, "segmented-prefix leg is forced off"):
            server.seed_request("r1", PREFIX, (), [Match(3584, 3840)])
        full = attention_object_groups(["full_attention"] * 4, None, 256)
        server_full = FakeBlendServer(full, 256, polls_before_result=0)
        server_full.seed_request("r1", PREFIX, (), [Match(3584, 3840)])
        res = server_full.cb_unified_lookup(Key("r1", "m", 1, 0, PROMPT))
        self.assertEqual(res.segmented_prefix_segments, (Match(3584, 3840),))

    def test_engine_groups_validation(self):
        # engine_groups are the engine's kv_cache_groups (engine_kv_cache_groups):
        # a non-list, a wrong gid or a group without kind / reach is refused
        with self.assertRaisesRegex(ValueError, "engine_groups must be a non-empty list"):
            FakeBlendServer(GROUPS, 256, engine_groups=[])
        with self.assertRaisesRegex(ValueError, "engine group dict with gid 0"):
            FakeBlendServer(GROUPS, 256, engine_groups=[dict(ENGINE_GROUPS[1])])
        bad = [dict(g) for g in ENGINE_GROUPS]
        bad[2] = {"gid": 2, "kind": "windowed", "sliding_window_reach": 3}
        with self.assertRaisesRegex(ValueError, "needs kind 'sliding' or 'full'"):
            FakeBlendServer(GROUPS, 256, engine_groups=bad)
        bad2 = [dict(g) for g in ENGINE_GROUPS]
        bad2[3] = {"gid": 3, "kind": "full", "sliding_window_reach": -1}
        with self.assertRaisesRegex(ValueError, "needs kind 'sliding' or 'full'"):
            FakeBlendServer(GROUPS, 256, engine_groups=bad2)
        # without engine_groups the object groups stand in (two groups);
        # with them the four engine groups of the default Glimmer grouping
        self.assertEqual(FakeBlendServer(GROUPS, 256).num_engine_groups, 2)
        self.assertEqual(FakeBlendServer(GROUPS, 256, engine_groups=ENGINE_GROUPS)
                         .num_engine_groups, 4)

    def test_dataclass_validation(self):
        for bad in (dict(start=-1, end=4), dict(start=5, end=4), dict(start=0, end=True)):
            with self.subTest(bad=bad):
                with self.assertRaises(ValueError):
                    Key("r", "m", 1, **bad)
        for bad in ((5, 5), (5, 4), (-1, 3), (0, True)):
            with self.subTest(bad=bad):
                with self.assertRaises(ValueError):
                    Match(*bad)
        with self.assertRaisesRegex(ValueError, "differ in length"):
            Match(0, 10, 0, 8)
        m = Match(100, 200, 10, 110)
        self.assertEqual((m.old_st, m.old_ed), (10, 110))
        self.assertEqual((Match(100, 200).old_st, Match(100, 200).old_ed), (100, 200))
        with self.assertRaises(ValueError):
            LookupResult(-1)
        with self.assertRaises(ValueError):
            LookupResult(0, [("not", "a match")])


class TestStage2Rows(unittest.TestCase):
    def test_stage2_rows(self):
        plan = stage2_rows([3, 7, 9], 10, 4)
        self.assertEqual(plan["rows"], [3, 7, 9, 10, 11, 12, 13])
        self.assertEqual((plan["n_rows"], plan["selected"], plan["cached_rows"]),
                         (7, 3, 7))
        self.assertEqual(plan["query_rows"], [10, 11, 12, 13])
        # no selected context row: only the query rows are recomputed
        self.assertEqual(stage2_rows([], 10, 2)["rows"], [10, 11])
        self.assertEqual(stage2_rows([], 10, 2)["cached_rows"], 10)
        # Glimmer-scale: C = 5120, Q = 45, p = 0.2 -> |T| = 1024
        sel = list(range(0, 1024))
        plan = stage2_rows(sel, C, Q)
        self.assertEqual((plan["n_rows"], plan["cached_rows"]), (1024 + 45, 5120 - 1024))
        self.assertEqual(plan["rows"][-1], C + Q - 1)

    def test_stage2_rows_validation(self):
        for bad in ([10], [-1], [5, 3], [3, 3], [True]):
            with self.subTest(sel=bad):
                with self.assertRaises(ValueError):
                    stage2_rows(bad, 10, 2)
        with self.assertRaises(ValueError):
            stage2_rows([], -1, 2)
        with self.assertRaises(ValueError):
            stage2_rows([], 10, 0)
        with self.assertRaises(ValueError):
            stage2_rows([], 10, True)


class TestCoveredContextLen(unittest.TestCase):
    def test_contiguous_coverage(self):
        self.assertEqual(covered_context_len(0), 0)
        self.assertEqual(covered_context_len(8), 8)
        self.assertEqual(covered_context_len(0, ((0, 16),)), 16)
        # the tiny join scenario: prefix 8 + matches [8, 12) and [12, 16)
        self.assertEqual(covered_context_len(8, ((8, 12), (12, 16))), 16)
        # unsorted, overlapping ranges are fine
        self.assertEqual(covered_context_len(8, ((10, 14), (8, 12))), 14)
        # a gap ends the context: the big trace scenario keeps its prefix
        self.assertEqual(covered_context_len(PREFIX, ((4096, 4608), (4864, 5120))),
                         PREFIX)
        self.assertEqual(covered_context_len(8, ((12, 16),)), 8)

    def test_validation(self):
        for bad in (-1, True, 1.0, "8", None):
            with self.assertRaises(ValueError, msg=repr(bad)):
                covered_context_len(bad)
        for bad in (((5, 5),), ((6, 4),), ((-1, 3),), ((0, True),), ((1, 2, 3),),
                    (5, 8), "ab", 7, {(0, 4): 1}):
            with self.assertRaises(ValueError, msg=repr(bad)):
                covered_context_len(0, bad)


class TestStandalone(unittest.TestCase):
    def test_pure_python_standalone_import(self):
        here = pathlib.Path(__file__).resolve().parents[1] / "integration" / "lmcache"
        code = (
            "import sys\n"
            f"sys.path.insert(0, r'{here}')\n"
            "import prophetkv_connector_trace as t\n"
            "lt = ['sliding_attention'] * 3 + ['full_attention']\n"
            "g = t._layout.attention_object_groups(lt, 2048, 256)\n"
            "eg = t._layout.engine_kv_cache_groups(lt, 2048)\n"
            "s = t.FakeBlendServer(g, 256, polls_before_result=0, engine_groups=eg)\n"
            "s.seed_request('r', 256, [t.Match(256, 512)])\n"
            "c = t.ConnectorTrace(s, 0, group_to_cache=[0, 0, 0, -1])\n"
            "c.register()\n"
            "print(c.get_num_new_matched_tokens('r', 600))\n"
            "c.update_state_after_alloc('r', [list(range(40)) for _ in range(4)], 256)\n"
            "print(c.start_load_kv('r').reason)\n"
            "print(s.call_names())\n"
        )
        r = subprocess.run([sys.executable, "-I", "-c", code], cwd="/",
                           capture_output=True, text=True)
        self.assertEqual(r.returncode, 0, r.stderr[-800:])
        lines = r.stdout.strip().splitlines()
        self.assertEqual(lines[0], "(256, True)")
        self.assertEqual(lines[1], "ok")
        self.assertEqual(lines[2], str(["REGISTER_KV_CACHE", "CB_REGISTER_ROPE",
                                        "CB_UNIFIED_LOOKUP", "CB_RETRIEVE_PRE_COMPUTED"]))


if __name__ == "__main__":
    unittest.main()
