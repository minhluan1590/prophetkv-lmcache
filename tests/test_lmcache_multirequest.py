"""Two requests through the P3 chain (P3h): the connector trace interleaved
over a fake MP blend server, and two concurrent requests in one Stage I step
of the tiny Glimmer join.

The single-request tests (``tests/test_lmcache_connector_trace.py``,
``tests/test_lmcache_e2e_join.py``) run one request at a time.  Here two
requests share one fake server and one Stage I step:

* the connector trace: lookup, allocation and retrieve calls of two requests
  interleave, and each request's state (applied ranges, done/degraded flags,
  scheduler-visible tokens) stays its own;
* the Stage I step: request r2 owns rows ``0..q2-1`` and request r1 (the tiny
  join's request) owns the next Q rows; ``stage2_step_plan`` gives each its
  own row-subset batch, and the two replacements touch only the two last
  query rows of the step.
"""

import unittest

import torch

from integration.lmcache.prophetkv_blend_layout import (
    attention_object_groups,
    engine_kv_cache_groups,
)
from integration.lmcache.prophetkv_connector_trace import (
    MATCHES_BEYOND_ALLOC,
    OK,
    ConnectorTrace,
    FakeBlendServer,
    Match,
    covered_context_len,
    stage2_rows,
)
from integration.lmcache.prophetkv_runner_step import (
    apply_replacement,
    select_sample_hidden_states,
    stage2_step_plan,
)
from integration.lmcache.prophetkv_selection import ProphetKVSelector
from prophetkv.hf_engine import BlendEngine
from tests.test_engine_glimmer import C, Q, make_glimmer
from tests.test_lmcache_connector_trace import (
    ENGINE_GROUPS,
    GROUP_TO_CACHE,
    GROUPS,
    MATCHES as BIG_MATCHES,
    PREFIX as BIG_PREFIX,
    PROMPT as BIG_PROMPT,
    four,
    ids,
)

CHUNK = 8                                  # context chunks: 2 x 8 = 16 tokens
BLOCK = 4                                  # KV block size
P = 0.3                                    # re-read fraction: |T_p| = 4
PREFIX = 8                                 # prefix coverage: 1 chunk
MATCHES = (Match(8, 12, 0, 4), Match(12, 16, 4, 8))   # r1: two shifted ranges
R2_MATCHES = (Match(8, 16, 0, 8),)          # r2: one shifted range
SLIDING_TABLE = [3, 1, 4, 0, 5, 2]         # 6 blocks x 4 = 24 slots >= C + Q
FULL_TABLE = [9, 8, 10, 7, 11, 6]
TABLES = [SLIDING_TABLE, SLIDING_TABLE, SLIDING_TABLE, FULL_TABLE]   # the 4 engine groups
Q2 = 3                                     # the second request's query length


class TestInterleavedConnectorTrace(unittest.TestCase):
    def test_two_requests_interleave(self):
        """One fake server, two requests: their lookups, allocations and
        retrieves interleave; state stays per request."""
        server = FakeBlendServer(GROUPS, 256, tokens_per_block=16, polls_before_result=0,
                                 engine_groups=ENGINE_GROUPS)
        server.seed_request("r1", BIG_PREFIX, BIG_MATCHES)
        server.seed_request("r2", 0, [Match(256, 512)])
        conn = ConnectorTrace(server, instance_id=0, group_to_cache=GROUP_TO_CACHE)
        conn.register()
        # the scheduler sees r1's prefix; r2's non-prefix match is invisible
        self.assertEqual(conn.get_num_new_matched_tokens("r1", BIG_PROMPT),
                         (BIG_PREFIX, True))
        self.assertEqual(conn.get_num_new_matched_tokens("r2", BIG_PROMPT), (0, False))
        self.assertEqual(conn.requests["r2"].external_tokens, 0)
        # r1's first allocation is too small for its matches -> deferred
        conn.update_state_after_alloc("r1", four(ids(0, 60), ids(1000, 100)), BIG_PREFIX)
        self.assertEqual(conn.start_load_kv("r1").reason, MATCHES_BEYOND_ALLOC)
        # r2's 40-block tables (640 tokens) cover its match: scattered now,
        # while r1 is still waiting for blocks
        conn.update_state_after_alloc("r2", four(ids(5000, 40), ids(6000, 40)), 0)
        reply2 = conn.start_load_kv("r2")
        self.assertEqual((reply2.reason, reply2.applied), (OK, ((256, 512),)))
        # r1 gets a larger allocation and scatters its own two matches
        conn.update_state_after_alloc("r1", four(ids(0, 320), ids(1000, 330)), BIG_PREFIX)
        reply1 = conn.start_load_kv("r1")
        self.assertEqual((reply1.reason, reply1.applied),
                         (OK, ((4096, 4608), (4864, 5120))))
        st1, st2 = conn.requests["r1"], conn.requests["r2"]
        self.assertTrue(st1.done and st2.done)
        self.assertFalse(st1.degraded or st2.degraded)
        # per-request state stayed apart
        self.assertEqual(st1.applied, ((4096, 4608), (4864, 5120)))
        self.assertEqual(st2.applied, ((256, 512),))
        self.assertEqual(st1.external_tokens, BIG_PREFIX)
        self.assertEqual(st2.external_tokens, 0)
        # the big trace scenario leaves a gap after the prefix (3840..4096),
        # so the covered run ends at the prefix; r2's match starts at 256
        # after an uncovered prefix -> no covered run at all
        self.assertEqual(covered_context_len(BIG_PREFIX, st1.applied), BIG_PREFIX)
        self.assertEqual(covered_context_len(0, st2.applied), 0)
        self.assertEqual(server.call_names(), [
            "REGISTER_KV_CACHE", "CB_REGISTER_ROPE",
            "CB_UNIFIED_LOOKUP", "CB_UNIFIED_LOOKUP",
            "CB_RETRIEVE_PRE_COMPUTED",     # r1: deferred
            "CB_RETRIEVE_PRE_COMPUTED",     # r2: ok
            "CB_RETRIEVE_PRE_COMPUTED",     # r1: ok
        ])
        self.assertEqual(
            [(c[1]["request_id"], c[1]["matches"]) for c in server.calls
             if c[0] == "CB_RETRIEVE_PRE_COMPUTED"],
            [("r1", ((4096, 4608), (4864, 5120))),
             ("r2", ((256, 512),)),
             ("r1", ((4096, 4608), (4864, 5120)))])
        self.assertEqual([r.reason for r in server.replies],
                         [MATCHES_BEYOND_ALLOC, OK, OK])
        # both requests are finished: further calls send nothing
        self.assertIsNone(conn.start_load_kv("r1"))
        self.assertIsNone(conn.start_load_kv("r2"))
        self.assertEqual(len(server.calls), 7)


def _trace(engine):
    groups = attention_object_groups(engine.config.layer_types,
                                     engine.config.sliding_window, CHUNK)
    engine_groups = engine_kv_cache_groups(engine.config.layer_types,
                                           engine.config.sliding_window, BLOCK)
    server = FakeBlendServer(groups, CHUNK, tokens_per_block=BLOCK, polls_before_result=0,
                             engine_groups=engine_groups)
    server.seed_request("r1", PREFIX, MATCHES)
    server.seed_request("r2", PREFIX, R2_MATCHES)
    conn = ConnectorTrace(server, instance_id=0, head_size=engine.head_dim,
                          group_to_cache=[0, 0, 0, -1])
    return server, conn


def _selector(engine, ctx_k, ctx_v, query_ids):
    """The connector's Stage I loop for one request (the loop of
    ``tests/test_lmcache_e2e_join.py::_stage1_selector``)."""
    c = int(ctx_k[0].shape[1])
    q_len = int(query_ids.numel())
    qpos = torch.arange(c, c + q_len)
    col_pos = torch.cat([torch.arange(c), qpos])
    allow_by_window = {w: engine._window_allow(qpos, col_pos, w)
                       for w in set(engine.layer_windows)}
    sel = ProphetKVSelector(P, engine.num_heads, engine.num_kv_heads,
                            engine.head_dim, scaling=engine.scaling)
    h = engine.embed(query_ids)
    cos, sin = engine.rope_tables(qpos)
    for l, layer in enumerate(engine.layers):
        x = layer.input_layernorm(h)
        q, k, v = engine._qkv(layer, x)
        q = engine._apply_layer_rope(l, q, cos[None], sin[None])
        k = engine._apply_layer_rope(l, k, cos[None], sin[None])
        w = engine.layer_windows[l]
        k_full = torch.cat([ctx_k[l], k], dim=1)
        v_full = torch.cat([ctx_v[l], v], dim=1)
        allow = allow_by_window[w]
        out, _ = engine._stage1_attention(q, k_full, v_full, allow, c,
                                          neg_mask=~allow.unsqueeze(0))
        sel.update(q.transpose(0, 1), ctx_k[l].transpose(0, 1), window=w)
        h = engine._block_update(layer, h, engine._o_proj(layer, out, x))
    return sel


def _request(engine, ctx_ids, query_ids):
    states = [engine.chunk_kv(ctx_ids[:CHUNK]), engine.chunk_kv(ctx_ids[CHUNK:])]
    ctx_k, ctx_v = engine.assemble_context(states)
    T = _selector(engine, ctx_k, ctx_v, query_ids).finalize().tolist()
    return {"ctx_ids": ctx_ids, "query_ids": query_ids, "q": int(query_ids.numel()),
            "ctx_k": ctx_k, "ctx_v": ctx_v, "T": T}


class TestTwoRequestsInOneStep(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.model = make_glimmer(rope_theta=500000.0,
                                 layer_rope_theta=[500000.0, 500000.0, 500000.0, 0.0])
        cls.engine = BlendEngine(cls.model)
        cls.r1 = _request(cls.engine, torch.arange(1, 1 + C),
                          torch.arange(20, 20 + Q))
        cls.r2 = _request(cls.engine, torch.arange(33, 33 + C),
                          torch.arange(50, 50 + Q2))

    def test_each_request_has_its_own_T_p(self):
        e = self.engine
        out1 = e.prophetkv(self.r1["ctx_k"], self.r1["ctx_v"], self.r1["ctx_ids"],
                           self.r1["query_ids"], p=P)
        out2 = e.prophetkv(self.r2["ctx_k"], self.r2["ctx_v"], self.r2["ctx_ids"],
                           self.r2["query_ids"], p=P)
        self.assertEqual(self.r1["T"], out1["selected"].tolist())
        self.assertEqual(self.r2["T"], out2["selected"].tolist())
        self.assertEqual(self.r1["T"], [3, 13, 14, 15])
        self.assertEqual(self.r2["T"], [7, 13, 14, 15])
        self.assertEqual(stage2_rows(self.r2["T"], C, Q2)["rows"],
                         [7, 13, 14, 15, 16, 17, 18])

    def test_two_requests_trace_plan_and_replacement(self):
        groups = attention_object_groups(self.model.config.layer_types,
                                         self.model.config.sliding_window, CHUNK)
        self.assertEqual([g["gid"] for g in groups], [0, 1])
        # the engine's kv_cache_groups: the tiny [S, S, S, F] layout under
        # vLLM's default grouping is four groups (3 sliding, reach 3; 1 full)
        eg = engine_kv_cache_groups(self.model.config.layer_types,
                                    self.model.config.sliding_window, BLOCK)
        self.assertEqual([(g["kind"], g["sliding_window_reach"]) for g in eg],
                         [("sliding", 3), ("sliding", 3), ("sliding", 3), ("full", 0)])
        server, conn = _trace(self.engine)
        conn.register()
        self.assertEqual(conn.get_num_new_matched_tokens("r1", C + Q), (PREFIX, True))
        self.assertEqual(conn.get_num_new_matched_tokens("r2", C + Q2), (PREFIX, True))
        conn.update_state_after_alloc("r1", TABLES, PREFIX)
        conn.update_state_after_alloc("r2", TABLES, PREFIX)
        self.assertEqual(conn.start_load_kv("r1").applied, ((8, 12), (12, 16)))
        self.assertEqual(conn.start_load_kv("r2").applied, ((8, 16),))
        for rid in ("r1", "r2"):
            self.assertEqual(
                covered_context_len(PREFIX, conn.requests[rid].applied), C)

        # Stage I step: r2 owns rows 0..2, r1 owns rows 3..7
        qsl = [0, Q2, Q2 + Q]
        T1, T2 = self.r1["T"], self.r2["T"]
        plan_r2 = stage2_step_plan(qsl, 0, T2, C, Q2, SLIDING_TABLE, BLOCK)
        plan_r1 = stage2_step_plan(qsl, 1, T1, C, Q, SLIDING_TABLE, BLOCK)
        self.assertEqual(plan_r2["stage1_rows"], (0, Q2 - 1))
        self.assertEqual(plan_r1["stage1_rows"], (Q2, Q2 + Q - 1))
        self.assertEqual(plan_r2["stage1_logits_row"], Q2 - 1)
        self.assertEqual(plan_r1["stage1_logits_row"], Q2 + Q - 1)
        # r2's batch: rows [7, 13, 14, 15, 16, 17, 18], runs [7] and [13..18]
        f2 = plan_r2["stage2"]
        self.assertEqual(f2["num_tokens"], 7)
        self.assertEqual(f2["num_reqs"], 2)
        self.assertEqual(f2["num_scheduled_tokens"], [1, 6])
        self.assertEqual(f2["query_start_loc"], [0, 1, 7])
        self.assertEqual(f2["seq_lens"], [8, 19])
        self.assertEqual(plan_r2["stage2_row"], 6)
        self.assertEqual(plan_r2["replacement"], (Q2 - 1, 6))
        self.assertEqual(f2["slot_mapping"], [7, 1, 2, 3, 20, 21, 22])
        # r1's replacement row is its own last query row (7) and its own
        # Stage II row (8), the same numbers as the single-request join
        self.assertEqual(plan_r1["replacement"], (Q2 + Q - 1, 8))

        step_rows = ["h%d" % i for i in range(qsl[-1])]
        hid2 = ["a%d" % i for i in range(f2["num_tokens"])]
        hid1 = ["b%d" % i for i in range(plan_r1["stage2"]["num_tokens"])]
        out = apply_replacement(step_rows, plan_r2, hid2)
        out = apply_replacement(out, plan_r1, hid1)
        sampled = select_sample_hidden_states(
            out, [plan_r2["stage1_logits_row"], plan_r1["stage1_logits_row"]])
        self.assertEqual(sampled, [hid2[plan_r2["stage2_row"]],
                                   hid1[plan_r1["stage2_row"]]])
        # exactly the two requests' last query rows changed
        changed = [i for i in range(len(out)) if out[i] != step_rows[i]]
        self.assertEqual(changed, [Q2 - 1, Q2 + Q - 1])


if __name__ == "__main__":
    unittest.main()
