"""The end-to-end join of the P3 modules on the tiny Muse-Glimmer replica (P3f).

Each module so far was tested on its own: the connector call sequence over a
fake MP blend server (``prophetkv_connector_trace.py``), the Stage I
selector against the reference engine (``prophetkv_selection.py``), the
attention / model patch points (``prophetkv_vllm_patch.py``) and the
runner-side step (``prophetkv_runner_step.py``).  This file checks each
stage of the chain on one request (one test per stage, on the same
constants) on ``tests/glimmer_tiny.py`` -- the tiny Muse-Glimmer replica
([sliding, sliding, sliding, full], window 4, a NoPE full layer, C = 16,
Q = 5, 8-token chunks, 4-token blocks):

1. **Connector.**  ``register`` -> ``get_num_new_matched_tokens`` polls
   ``CB_UNIFIED_LOOKUP`` and returns the prefix 8 (the largest prompt
   prefix only) -> ``update_state_after_alloc`` stores one block table per
   engine group (four: three sliding, one full) -> ``start_load_kv`` sends
   ``CB_RETRIEVE_PRE_COMPUTED`` and scatters the two non-prefix matched
   ranges [8, 12) and [12, 16).  Prefix coverage plus the applied ranges
   cover [0, 16): ``covered_context_len`` gives C = 16.
2. **Stage I.**  The connector's loop over the engine's 4 layers (the
   layer's own query forward, the cached context K, the layer's window:
   4 for layers 0-2, None for the NoPE full layer 3) feeds
   ``ProphetKVSelector``; ``finalize()`` gives T_p = [3, 13, 14, 15] at
   p = 0.3, the engine's own ``prophetkv(...)["selected"]``.
3. **Stage II rows.**  ``stage2_rows(T_p, C, Q)`` = T_p + the query rows
   16..20 (R = 9); ``stage2_step_plan`` locates the request in a
   two-request Stage I step (``query_start_loc`` = [0, 2, 7], batch index
   1): runs [3] and [13..20], the runner's batch fields
   (``stage2_step_fields``), the stock slot rule on the sliding group's
   block table, the step's logits row 6 and the Stage II row 8.  The plan's
   allow sets (``chunked_prefill_keys`` per run, per window) equal the
   engine's ``_window_allow`` masks that ``_partial_forward`` builds for the
   same rows.
4. **Replacement.**  ``apply_replacement`` copies Stage II hidden row 8
   over the step's row 6; ``select_sample_hidden_states`` at the step's
   logits indices [1, 6] returns the Stage II row for this request and the
   untouched row of the other request.

A degraded allocation (one that straddles the match set) is the full
recompute fallback; the last test builds the plan that fallback uses
(selected = every context row): one run over positions 0..C+Q-1 (p = 1).
"""

import unittest

import torch

from integration.lmcache.prophetkv_blend_layout import (
    attention_object_groups,
    engine_kv_cache_groups,
)
from integration.lmcache.prophetkv_connector_trace import (
    MATCHES_STRADDLE_ALLOC,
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
    stage1_logits_row,
    stage2_step_plan,
    stock_slot,
)
from integration.lmcache.prophetkv_selection import ProphetKVSelector
from integration.lmcache.prophetkv_vllm_patch import chunked_prefill_keys, stage2_runs
from prophetkv.hf_engine import BlendEngine
from tests.test_engine_glimmer import C, Q, make_glimmer

CHUNK = 8                                  # context chunks: 2 x 8 = 16 tokens
BLOCK = 4                                  # KV block size
P = 0.3                                    # re-read fraction: |T_p| = 4
PREFIX = 8                                 # prefix coverage: 1 chunk
MATCHES = (Match(8, 12, 0, 4), Match(12, 16, 4, 8))   # non-prefix, shifted
SLIDING_TABLE = [3, 1, 4, 0, 5, 2]         # 6 blocks x 4 = 24 slots >= C + Q
FULL_TABLE = [9, 8, 10, 7, 11, 6]
TABLES = [SLIDING_TABLE, SLIDING_TABLE, SLIDING_TABLE, FULL_TABLE]   # the 4 engine groups
STEP_QSL = [0, 2, 2 + Q]                   # Stage I step: 2 rows + this Q
BATCH = 1


def _trace(engine, polls=1):
    """A fresh fake MP blend server and connector trace for the replica."""
    groups = attention_object_groups(engine.config.layer_types,
                                     engine.config.sliding_window, CHUNK)
    engine_groups = engine_kv_cache_groups(engine.config.layer_types,
                                           engine.config.sliding_window, BLOCK)
    server = FakeBlendServer(groups, CHUNK, tokens_per_block=BLOCK,
                             polls_before_result=polls, engine_groups=engine_groups)
    server.seed_request("r1", PREFIX, MATCHES)
    conn = ConnectorTrace(server, instance_id=0, head_size=engine.head_dim,
                          group_to_cache=[0, 0, 0, -1])
    return server, conn


class TestEndToEndJoin(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        # the tiny Glimmer replica with iRoPE: the full layer is NoPE
        cls.model = make_glimmer(rope_theta=500000.0,
                                 layer_rope_theta=[500000.0, 500000.0, 500000.0, 0.0])
        cls.engine = BlendEngine(cls.model)
        cls.ctx_ids = torch.arange(1, C + 1)
        cls.query_ids = torch.arange(20, 20 + Q)
        states = [cls.engine.chunk_kv(torch.arange(1, 1 + CHUNK)),
                  cls.engine.chunk_kv(torch.arange(1 + CHUNK, 1 + C))]
        cls.ctx_k, cls.ctx_v = cls.engine.assemble_context(states)

    def _stage1_selector(self):
        """The connector's Stage I loop: per layer, its own query forward
        (norms, QKV, QK-norm, query scale, RoPE or NoPE), the cached context
        K (post-RoPE) and the layer's window -> ``ProphetKVSelector.update``;
        the engine's Stage I attention output feeds the next layer (the same
        loop as ``tests/test_lmcache_selection.py::_connector_loop``)."""
        engine = self.engine
        qpos = torch.arange(C, C + Q)
        col_pos = torch.cat([torch.arange(C), qpos])
        allow_by_window = {w: engine._window_allow(qpos, col_pos, w)
                           for w in set(engine.layer_windows)}
        sel = ProphetKVSelector(P, engine.num_heads, engine.num_kv_heads,
                                engine.head_dim, scaling=engine.scaling)
        h = engine.embed(self.query_ids)
        cos, sin = engine.rope_tables(qpos)
        for l, layer in enumerate(engine.layers):
            x = layer.input_layernorm(h)
            q, k, v = engine._qkv(layer, x)
            q = engine._apply_layer_rope(l, q, cos[None], sin[None])
            k = engine._apply_layer_rope(l, k, cos[None], sin[None])
            w = engine.layer_windows[l]
            k_full = torch.cat([self.ctx_k[l], k], dim=1)
            v_full = torch.cat([self.ctx_v[l], v], dim=1)
            allow = allow_by_window[w]
            out, _ = engine._stage1_attention(q, k_full, v_full, allow, C,
                                              neg_mask=~allow.unsqueeze(0))
            sel.update(q.transpose(0, 1), self.ctx_k[l].transpose(0, 1), window=w)
            h = engine._block_update(layer, h, engine._o_proj(layer, out, x))
        return sel

    def _T(self):
        return self._stage1_selector().finalize().tolist()

    def test_1_connector_trace_gives_the_context(self):
        engine = self.engine
        self.assertEqual(engine.layer_windows, [4, 4, 4, None])
        server, conn = _trace(engine)
        conn.register()
        # polls CB_UNIFIED_LOOKUP until the result is resident; the scheduler
        # sees only the largest prompt prefix
        self.assertEqual(conn.get_num_new_matched_tokens("r1", C + Q), (PREFIX, True))
        conn.update_state_after_alloc("r1", TABLES, PREFIX)
        reply = conn.start_load_kv("r1")
        self.assertEqual((reply.reason, reply.scatter_ran), (OK, True))
        self.assertEqual(reply.applied, ((8, 12), (12, 16)))
        st = conn.requests["r1"]
        self.assertTrue(st.done)
        self.assertFalse(st.degraded)
        # prefix [0, 8) + applied [8, 12) and [12, 16) cover [0, 16) -> C
        self.assertEqual(covered_context_len(PREFIX, st.applied), C)
        self.assertEqual(C, 16)
        self.assertEqual(server.call_names(), [
            "REGISTER_KV_CACHE", "CB_REGISTER_ROPE", "CB_UNIFIED_LOOKUP",
            "CB_UNIFIED_LOOKUP", "CB_RETRIEVE_PRE_COMPUTED"])

    def test_2_stage1_selector_gives_the_engine_T_p(self):
        sel = self._stage1_selector()
        out = self.engine.prophetkv(self.ctx_k, self.ctx_v, self.ctx_ids,
                                    self.query_ids, p=P)
        self.assertEqual(sel.finalize().tolist(), [3, 13, 14, 15])
        self.assertEqual(sel.finalize().tolist(), out["selected"].tolist())
        self.assertTrue(torch.allclose(sel.fused(), out["fused"]))

    def test_3_stage2_rows_and_step_plan(self):
        T = self._T()
        rows = stage2_rows(T, C, Q)
        self.assertEqual(rows["rows"], [3, 13, 14, 15, 16, 17, 18, 19, 20])
        self.assertEqual((rows["n_rows"], rows["cached_rows"]), (9, 12))
        plan = stage2_step_plan(STEP_QSL, BATCH, T, C, Q, SLIDING_TABLE, BLOCK)
        self.assertEqual(plan["stage1_rows"], (2, 6))
        self.assertEqual(plan["stage1_logits_row"], 6)
        self.assertEqual(plan["stage2_row"], 8)
        self.assertEqual(plan["sampled_position"], C + Q - 1)
        self.assertEqual(plan["replacement"], (6, 8))
        f = plan["stage2"]
        self.assertEqual(f["positions"], rows["rows"])
        self.assertEqual(f["num_tokens"], rows["n_rows"])
        self.assertEqual(f["num_reqs"], 2)
        self.assertEqual(f["runs"], stage2_runs(T, C, Q))
        self.assertEqual([(r.pos_start, r.pos_end) for r in f["runs"]],
                         [(3, 3), (13, 20)])
        self.assertEqual(f["num_scheduled_tokens"], [1, 8])
        self.assertEqual(f["query_start_loc"], [0, 1, 9])
        self.assertEqual(f["query_start_loc_np"], [0, 1, 9])
        self.assertEqual(f["seq_lens"], [4, 21])
        self.assertEqual(f["num_computed_tokens"], [3, 13])
        self.assertEqual(f["logits_indices"], [8])
        self.assertEqual(f["logits_row"], 8)
        self.assertEqual(f["block_table_rows"], [tuple(SLIDING_TABLE)] * 2)
        # the stock slot rule on the sliding group's block table: 24 slots
        self.assertEqual(f["slot_mapping"],
                         [stock_slot(p, SLIDING_TABLE, BLOCK) for p in rows["rows"]])
        self.assertEqual(f["slot_mapping"], [15, 1, 2, 3, 20, 21, 22, 23, 8])
        self.assertLess(max(f["slot_mapping"]), len(SLIDING_TABLE) * BLOCK)

    def test_4_replacement_feeds_the_stage2_row_to_the_sampler(self):
        T = self._T()
        plan = stage2_step_plan(STEP_QSL, BATCH, T, C, Q, SLIDING_TABLE, BLOCK)
        step_rows = ["h%d" % i for i in range(STEP_QSL[-1])]          # 7 rows
        stage2_hidden = ["s%d" % i for i in range(plan["stage2"]["num_tokens"])]
        out = apply_replacement(step_rows, plan, stage2_hidden)
        self.assertEqual(out[6], "s8")                  # the request's logits row
        self.assertEqual(out[:6] + out[7:], step_rows[:6] + step_rows[7:])
        self.assertEqual(step_rows[6], "h6")            # input not mutated
        # the step's logits indices: one per request (the last row of its block)
        logits_indices = [stage1_logits_row(STEP_QSL, 0, 2),
                          stage1_logits_row(STEP_QSL, 1, Q)]
        self.assertEqual(logits_indices, [1, 6])
        sampled = select_sample_hidden_states(out, logits_indices)
        self.assertEqual(sampled, ["h1", "s8"])

    def test_5_plan_masks_equal_the_engine_masks(self):
        T = self._T()
        rows = stage2_rows(T, C, Q)["rows"]
        runs = stage2_runs(T, C, Q)
        row_pos = torch.tensor(rows)
        col_pos = torch.cat([torch.arange(C), torch.arange(C, C + Q)])
        # the two windows of the replica: 4 (layers 0-2) and None (layer 3)
        self.assertEqual(set(self.engine.layer_windows), {4, None})
        for w in set(self.engine.layer_windows):
            engine_allow = self.engine._window_allow(row_pos, col_pos, w)
            plan_allow = torch.zeros(len(rows), C + Q, dtype=torch.bool)
            for run in runs:
                keys = chunked_prefill_keys(run, w)
                for i, (lo, hi) in enumerate(keys):
                    plan_allow[run.row_start + i, lo:hi + 1] = True
            self.assertTrue(torch.equal(plan_allow, engine_allow), w)

    def test_6_degraded_allocation_plans_the_full_recompute(self):
        server, conn = _trace(self.engine)
        conn.register()
        conn.get_num_new_matched_tokens("r1", C + Q)
        # 3 blocks x 4 = 12 slots: [8, 12) fits, [12, 16) starts at the bound ->
        # the match set straddles the allocation; the server scatters nothing
        short = SLIDING_TABLE[:3]
        conn.update_state_after_alloc("r1", [short, short, short, FULL_TABLE], PREFIX)
        reply = conn.start_load_kv("r1")
        self.assertEqual((reply.reason, reply.scatter_ran),
                         (MATCHES_STRADDLE_ALLOC, False))
        st = conn.requests["r1"]
        self.assertTrue(st.degraded)
        self.assertFalse(st.done)
        self.assertEqual(st.applied, ())
        self.assertIsNone(conn.start_load_kv("r1"))     # nothing more is sent
        # the fallback is a full recompute: selected = every context row
        # (= the p = 1 plan), one run over positions 0..C+Q-1
        plan = stage2_step_plan(STEP_QSL, BATCH, list(range(C)), C, Q,
                                FULL_TABLE, BLOCK)
        f = plan["stage2"]
        self.assertEqual(f["positions"], list(range(C + Q)))
        self.assertEqual(f["num_reqs"], 1)
        self.assertEqual(f["num_scheduled_tokens"], [C + Q])
        self.assertEqual(f["seq_lens"], [C + Q])
        self.assertEqual(f["num_computed_tokens"], [0])
        self.assertEqual(f["query_start_loc"], [0, C + Q])
        self.assertEqual(f["logits_indices"], [C + Q - 1])
        self.assertEqual(plan["stage2_row"], C + Q - 1)
        self.assertEqual(plan["replacement"], (6, C + Q - 1))


if __name__ == "__main__":
    unittest.main()
