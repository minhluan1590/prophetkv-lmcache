"""Simulation of the legacy LMCache in-process blender's ``process_qkv`` call
pattern with fake metadata (no LMCache install needed).

Tensor layouts follow LMCache v0.5.0 ``lmcache/v1/compute/models/base.py``:
``q`` is ``[rows, num_heads * head_size]`` and ``k`` / ``v`` are
``[rows, num_kv_heads * head_size]`` flattened projections; ``old_k`` /
``old_v`` come from the gpu connector as the cached KV of the whole prompt
(``[tokens, num_kv_heads * head_size]``) and are updated in place by the
blender.

The legacy block is a faithful copy of LMCache v0.5.0
``LMCBlender.process_qkv`` (HKVD on K, ``topk = max(int(total_len * ratio), 1)``
over all rows passed in); the ProphetKV variant uses
``ProphetKVSelector`` for the selection and keeps the same row-restriction and
``update_from_top_indices`` machinery the blender already uses.
"""

import unittest

import torch

from integration.lmcache.prophetkv_selection import ProphetKVSelector

L, H, HKV, D = 3, 4, 2, 8
C, Q = 16, 4
RATIO = 0.25
CHECK_LAYER = 1


class FakeAttnMetadata:
    """Records the calls the blender makes on the attention metadata."""

    def __init__(self):
        self.calls = []

    def update_from_top_indices(self, top_indices):
        self.calls.append(top_indices.clone())


class FakeGpuConnector:
    """Returns the cached KV of one layer: (old_k, old_v), updated in place."""

    def __init__(self, kv):
        self.kv = kv

    def get_kv(self, layer_id):
        return self.kv[layer_id]


def make_kv(seed=0):
    """Cached KV of the whole prompt (C context + Q query rows), per layer."""
    g = torch.Generator().manual_seed(seed)
    kv = []
    for _ in range(L):
        kv.append(
            (torch.randn(C + Q, HKV * D, generator=g), torch.randn(C + Q, HKV * D, generator=g))
        )
    return kv


class LegacyBlenderSim:
    """LMCache v0.5.0 LMCBlender.process_qkv, without rotary_emb/logging."""

    def __init__(self, gpu, check_layer, ratio):
        self.gpu = gpu
        self.check_layers = {check_layer}
        self.ratio = ratio
        self.imp_indices = None

    def process_qkv(self, q, k, v, residual, layer_id, attn_output, attn_metadata):
        old_k, old_v = self.gpu.get_kv(layer_id)
        if layer_id in self.check_layers:
            diff_k = torch.sum((k.float() - old_k.float()) ** 2, dim=[1])
            total_len = diff_k.shape[0]
            topk_num = max(int(total_len * self.ratio), 1)
            top_indices = torch.topk(diff_k, k=topk_num).indices
            top_indices, _ = torch.sort(top_indices)
            k, v = k[top_indices], v[top_indices]
            q = q[top_indices]
            residual = residual[top_indices]
            self.imp_indices = top_indices
            attn_metadata.update_from_top_indices(top_indices)
        if self.imp_indices is not None:
            old_k[self.imp_indices] = k
            old_v[self.imp_indices] = v
            return q, old_k, old_v, residual, attn_metadata
        return q, k, v, residual, attn_metadata


class ProphetKVBlenderSim:
    """The same process_qkv contract with ProphetKV's selection.

    Stage I (query-only pass) feeds ``selector.update(q_query, old_k)`` once
    per layer; at the check layer ``finalize()`` gives ``T_p`` and the rows
    become ``T_p ∪ query_rows`` (sorted), after which the existing
    ``old_k[imp_indices] = k`` scatter applies.
    """

    def __init__(self, gpu, selector, check_layer, query_rows):
        self.gpu = gpu
        self.selector = selector
        self.check_layer = check_layer
        self.query_rows = query_rows
        self.imp_indices = None
        self.rows = None

    def stage1_update(self, layer_id, q_query, old_k):
        return self.selector.update(q_query, old_k)

    def process_qkv(self, q, k, v, residual, layer_id, attn_output, attn_metadata):
        old_k, old_v = self.gpu.get_kv(layer_id)
        if layer_id == self.check_layer:
            T = self.selector.finalize()
            rows = torch.cat([T, self.query_rows]).sort().values
            self.imp_indices = rows
            self.rows = rows
            q, k, v, residual = q[rows], k[rows], v[rows], residual[rows]
            attn_metadata.update_from_top_indices(rows)
        if self.imp_indices is not None:
            old_k[self.imp_indices] = k
            old_v[self.imp_indices] = v
            return q, old_k, old_v, residual, attn_metadata
        return q, k, v, residual, attn_metadata


def full_prompt_tensors(seed=1):
    g = torch.Generator().manual_seed(seed)
    q = torch.randn(C + Q, H * D, generator=g)
    k = torch.randn(C + Q, HKV * D, generator=g)
    v = torch.randn(C + Q, HKV * D, generator=g)
    residual = torch.randn(C + Q, H * D, generator=g)
    return q, k, v, residual


class BlenderSimTest(unittest.TestCase):
    def test_legacy_hkvd_call_pattern(self):
        gpu = FakeGpuConnector(make_kv())
        orig_k1 = gpu.kv[1][0].clone()
        blender = LegacyBlenderSim(gpu, CHECK_LAYER, RATIO)
        attn = FakeAttnMetadata()
        q, k, v, residual = full_prompt_tensors()

        # layer 0 (before the check layer): rows untouched, nothing recorded
        q0, k0, v0, r0, _ = blender.process_qkv(q, k, v, residual, 0, None, attn)
        self.assertEqual(q0.shape[0], C + Q)
        self.assertEqual(attn.calls, [])
        self.assertIsNone(blender.imp_indices)

        # layer 1 (check layer): top-k over ALL rows passed in (the v0.5.0
        # code scores the whole sequence, suffix included)
        q1, k1, v1, r1, _ = blender.process_qkv(q, k, v, residual, 1, None, attn)
        topk = max(int((C + Q) * RATIO), 1)  # 5
        self.assertEqual(q1.shape[0], topk)
        self.assertEqual(len(attn.calls), 1)
        idx = attn.calls[0]
        self.assertEqual(idx.tolist(), sorted(idx.tolist()))
        self.assertEqual(idx.numel(), topk)
        diff = ((k.float() - orig_k1.float()) ** 2).sum(1)
        self.assertEqual(set(idx.tolist()), set(torch.topk(diff, topk).indices.tolist()))
        # the cached layer-1 rows were replaced by the fresh k
        self.assertTrue(torch.equal(k1[idx], k[idx]))
        # layer 2: the layerwise engine feeds only the restricted rows onward
        # (hidden states after o_proj/mlp are topk rows), so k/v are topk rows
        k_next = torch.randn(topk, HKV * D)
        v_next = torch.randn(topk, HKV * D)
        q2, k2, v2, r2, _ = blender.process_qkv(q1, k_next, v_next, r1, 2, None, attn)
        self.assertEqual(q2.shape[0], topk)
        self.assertEqual(len(attn.calls), 1)
        self.assertTrue(torch.equal(gpu.kv[2][0][idx], k_next))
        self.assertTrue(torch.equal(gpu.kv[2][1][idx], v_next))

    def test_prophetkv_call_pattern(self):
        gpu = FakeGpuConnector(make_kv())
        selector = ProphetKVSelector(RATIO, H, HKV, D)
        query_rows = torch.arange(C, C + Q)
        blender = ProphetKVBlenderSim(gpu, selector, CHECK_LAYER, query_rows)
        attn = FakeAttnMetadata()
        q, k, v, residual = full_prompt_tensors()
        g = torch.Generator().manual_seed(5)
        # Stage I: query rows only, one update per layer, LMCache flat layout
        for layer_id in range(L):
            qq = torch.randn(Q, H * D, generator=g)
            blender.stage1_update(layer_id, qq, gpu.get_kv(layer_id)[0][:C].clone())
        # layers below the check layer: full rows, no selection yet
        q0, _, _, _, _ = blender.process_qkv(q, k, v, residual, 0, None, attn)
        self.assertEqual(q0.shape[0], C + Q)
        self.assertEqual(attn.calls, [])
        # check layer: T_p (4 of 16) + query rows (4) = 8 sorted rows
        q1, k1, v1, r1, _ = blender.process_qkv(q, k, v, residual, 1, None, attn)
        self.assertEqual(q1.shape[0], 4 + Q)
        self.assertEqual(len(attn.calls), 1)
        rows = attn.calls[0]
        self.assertEqual(rows.tolist(), sorted(rows.tolist()))
        T = selector.finalize()
        expect = torch.cat([T, query_rows]).sort().values
        self.assertEqual(rows.tolist(), expect.tolist())
        # the scatter wrote fresh k only where the rows are context tokens
        ctx_rows = rows[rows < C]
        self.assertTrue(torch.equal(k1[ctx_rows], k[rows][rows < C]))
        # above the check layer: the engine passes only the restricted rows
        k_next = torch.randn(4 + Q, HKV * D)
        v_next = torch.randn(4 + Q, HKV * D)
        q2, k2, _, _, _ = blender.process_qkv(q1, k_next, v_next, r1, 2, None, attn)
        self.assertEqual(q2.shape[0], 4 + Q)
        self.assertEqual(len(attn.calls), 1)
        self.assertTrue(torch.equal(gpu.kv[2][0][rows], k_next))

    def test_selector_accepts_lmccache_flat_layout(self):
        # q [Q, H*D] and old_k [C, Hkv*D] flattened -> the update call the
        # blender's query pass would make
        q = torch.randn(Q, H * D)
        old_k = torch.randn(C, HKV * D)
        sel = ProphetKVSelector(RATIO, H, HKV, D)
        alpha = sel.update(q, old_k)
        self.assertEqual(tuple(alpha.shape), (C,))


if __name__ == "__main__":
    unittest.main()
