"""Input validation of the reference engine's public entry points.

Every invalid call must raise ``ValueError`` with a message naming the
offending layer / field, before any tensor arithmetic runs.
"""

import unittest

import torch

from prophetkv.hf_engine import BlendEngine
from tests.test_engine_small import make_model


class EngineValidationTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.model = make_model()
        cls.engine = BlendEngine(cls.model)
        cls.ctx_ids = torch.arange(1, 17)
        cls.query_ids = torch.arange(20, 25)
        states = [
            cls.engine.chunk_kv(c)
            for c in (torch.arange(1, 9), torch.arange(9, 17))
        ]
        cls.ctx_k, cls.ctx_v = cls.engine.assemble_context(states)

    def _prophetkv(self, **over):
        kw = dict(
            ctx_k=self.ctx_k,
            ctx_v=self.ctx_v,
            ctx_ids=self.ctx_ids,
            query_ids=self.query_ids,
        )
        kw.update(over)
        return self.engine.prophetkv(**kw)

    def _cacheblend(self, **over):
        kw = dict(
            ctx_k=self.ctx_k,
            ctx_v=self.ctx_v,
            ctx_ids=self.ctx_ids,
            query_ids=self.query_ids,
        )
        kw.update(over)
        return self.engine.cacheblend(**kw)

    # ------------------------------------------------------------ layer list
    def test_layer_count_mismatch_raises(self):
        with self.assertRaisesRegex(ValueError, "layers of context KV"):
            self._prophetkv(ctx_k=self.ctx_k[:-1])
        with self.assertRaisesRegex(ValueError, "layers of context KV"):
            self._prophetkv(ctx_v=self.ctx_v[:-1])
        with self.assertRaisesRegex(ValueError, "layers of context KV"):
            self._prophetkv(ctx_k=self.ctx_k + [self.ctx_k[-1]])
        with self.assertRaisesRegex(ValueError, "layers of context KV"):
            self.engine.naive(self.ctx_k[:-1], self.ctx_v, self.query_ids)

    def test_layer_shape_mismatch_raises(self):
        short = list(self.ctx_k)
        short[1] = short[1][:, :8]
        with self.assertRaisesRegex(ValueError, "layer 1 k has shape"):
            self._prophetkv(ctx_k=short)

        wide = list(self.ctx_v)
        wide[2] = torch.cat([wide[2], wide[2]], dim=0)  # 4 kv heads instead of 2
        with self.assertRaisesRegex(ValueError, "layer 2 v has shape"):
            self._prophetkv(ctx_v=wide)

        narrow = list(self.ctx_k)
        narrow[0] = narrow[0][..., :8]  # head_dim 8 instead of 16
        with self.assertRaisesRegex(ValueError, "layer 0 k has shape"):
            self._prophetkv(ctx_k=narrow)

        flat = list(self.ctx_k)
        flat[0] = flat[0][0]  # 2-D tensor
        with self.assertRaisesRegex(ValueError, "expected a 3-D"):
            self._prophetkv(ctx_k=flat)

    def test_empty_context_raises(self):
        empty = [k[:, :0] for k in self.ctx_k]
        with self.assertRaisesRegex(ValueError, "empty"):
            self._prophetkv(ctx_k=empty)

    def test_dtype_mismatch_raises(self):
        wrong = list(self.ctx_k)
        wrong[1] = wrong[1].double()
        with self.assertRaisesRegex(ValueError, "layer 1 k dtype"):
            self._prophetkv(ctx_k=wrong)
        wrong_v = list(self.ctx_v)
        wrong_v[0] = wrong_v[0].half()
        with self.assertRaisesRegex(ValueError, "layer 0 v dtype"):
            self._prophetkv(ctx_v=wrong_v)
        with self.assertRaisesRegex(ValueError, "dtype"):
            self._cacheblend(ctx_k=wrong)

    def test_device_mismatch_raises(self):
        # "meta" tensors carry shape/dtype without storage, so the device
        # check is reachable on a CPU-only machine.
        wrong = list(self.ctx_k)
        wrong[2] = wrong[2].to("meta")
        with self.assertRaisesRegex(ValueError, "is on meta"):
            self._prophetkv(ctx_k=wrong)
        with self.assertRaisesRegex(ValueError, "is on meta"):
            self._cacheblend(ctx_k=wrong)

    # ------------------------------------------------------------ query ids
    def test_query_ids_validation(self):
        with self.assertRaisesRegex(ValueError, "non-empty 1-D"):
            self._prophetkv(query_ids=self.query_ids.unsqueeze(0))
        with self.assertRaisesRegex(ValueError, "non-empty 1-D"):
            self._prophetkv(query_ids=torch.tensor([], dtype=torch.long))
        with self.assertRaisesRegex(ValueError, "integer"):
            self._prophetkv(query_ids=self.query_ids.float())
        with self.assertRaisesRegex(ValueError, "query_ids is on meta"):
            self._prophetkv(query_ids=self.query_ids.to("meta"))
        with self.assertRaisesRegex(ValueError, "query_ids is on meta"):
            self._cacheblend(query_ids=self.query_ids.to("meta"))

    def test_query_positions_validation(self):
        pos = torch.arange(16, 21)
        with self.assertRaisesRegex(ValueError, "query_positions must be a 1-D tensor of length 5"):
            self._prophetkv(query_positions=torch.arange(16, 20))
        with self.assertRaisesRegex(ValueError, "query_positions must be a 1-D tensor of length 5"):
            self._prophetkv(query_positions=pos.unsqueeze(0))
        with self.assertRaisesRegex(ValueError, "query_positions must be an integer"):
            self._prophetkv(query_positions=pos.float())
        with self.assertRaisesRegex(ValueError, "query_positions is on meta"):
            self._prophetkv(query_positions=pos.to("meta"))
        # a negative position sees no key (context columns are at 0..C-1) and
        # would give an all-NaN Stage I alpha
        with self.assertRaisesRegex(ValueError, "query_positions must be non-negative, got min -5"):
            self._prophetkv(query_positions=torch.arange(-5, 0))
        with self.assertRaisesRegex(ValueError, "query_positions must be non-negative, got min -1"):
            self.engine.naive(self.ctx_k, self.ctx_v, self.query_ids,
                              query_positions=torch.tensor([16, 17, 18, 19, -1]))
        # a valid non-default offset still works
        out = self._prophetkv(query_positions=torch.arange(100, 105), p=0.25)
        self.assertEqual(out["selected"].numel(), 4)

    # -------------------------------------------------------------- ctx_ids
    def test_ctx_ids_length_mismatch_raises(self):
        for bad in (torch.arange(1, 16), torch.arange(1, 18), self.ctx_ids.view(2, 8)):
            with self.assertRaisesRegex(ValueError, "ctx_ids must be a 1-D tensor of length 16"):
                self._prophetkv(ctx_ids=bad)
            with self.assertRaisesRegex(ValueError, "ctx_ids must be a 1-D tensor of length 16"):
                self._cacheblend(ctx_ids=bad)
        with self.assertRaisesRegex(ValueError, "ctx_ids is on meta"):
            self._prophetkv(ctx_ids=self.ctx_ids.to("meta"))
        with self.assertRaisesRegex(ValueError, "ctx_ids is on meta"):
            self._cacheblend(ctx_ids=self.ctx_ids.to("meta"))

    def test_ctx_ids_must_be_integer(self):
        float_ids = self.ctx_ids.float()
        with self.assertRaisesRegex(ValueError, "ctx_ids must be an integer tensor"):
            self._prophetkv(ctx_ids=float_ids)
        with self.assertRaisesRegex(ValueError, "ctx_ids must be an integer tensor"):
            self._cacheblend(ctx_ids=float_ids)

    def test_full_validates_ids(self):
        with self.assertRaisesRegex(ValueError, "ctx_ids must be a non-empty 1-D"):
            self.engine.full(self.ctx_ids.view(2, 8), self.query_ids)
        with self.assertRaisesRegex(ValueError, "query_ids must be a non-empty 1-D"):
            self.engine.full(self.ctx_ids, torch.tensor([], dtype=torch.long))
        with self.assertRaisesRegex(ValueError, "query_ids must be an integer tensor"):
            self.engine.full(self.ctx_ids, self.query_ids.float())
        with self.assertRaisesRegex(ValueError, "ctx_ids is on meta"):
            self.engine.full(self.ctx_ids.to("meta"), self.query_ids)
        # the valid call still works and returns next-token logits
        out = self.engine.full(self.ctx_ids, self.query_ids)
        self.assertEqual(tuple(out["logits"].shape), (256,))

    # ------------------------------------------------------------ parameters
    def test_p_out_of_range_raises(self):
        for bad in (-0.1, 1.01, float("nan"), float("inf")):
            with self.assertRaisesRegex(ValueError, r"p must be in \[0, 1\]"):
                self._prophetkv(p=bad)
        self.assertEqual(self._prophetkv(p=0.0)["selected"].numel(), 0)
        self.assertEqual(self._prophetkv(p=1.0)["selected"].numel(), 16)

    def test_recomp_ratio_out_of_range_raises(self):
        for bad in (-0.1, 1.5, float("nan"), float("-inf")):
            with self.assertRaisesRegex(ValueError, r"recomp_ratio must be in \[0, 1\]"):
                self._cacheblend(recomp_ratio=bad)
        self.assertEqual(self._cacheblend(recomp_ratio=0.0)["selected"].numel(), 0)
        self.assertEqual(self._cacheblend(recomp_ratio=1.0)["selected"].numel(), 16)

    def test_check_layer_must_be_an_integer_in_range(self):
        # 1.0 used to pass the range check and then fail in range(1.0) with
        # a TypeError; bool is not a layer index either.
        for bad in (1.0, 0.0, True, False, None, "1"):
            with self.assertRaisesRegex(ValueError, "check_layer must be an integer"):
                self._cacheblend(check_layer=bad)
        for bad in (-1, self.engine.num_layers):
            with self.assertRaisesRegex(ValueError, "check_layer must be an integer"):
                self._cacheblend(check_layer=bad)
        self.assertEqual(self._cacheblend(check_layer=0, recomp_ratio=0.0)["selected"].numel(), 0)
        self.assertEqual(self._cacheblend(check_layer=self.engine.num_layers - 1,
                                          recomp_ratio=0.25)["selected"].numel(), 4)

    # ------------------------------------------------------------ chunk_kv
    def test_chunk_kv_validation(self):
        with self.assertRaisesRegex(ValueError, "non-empty 1-D"):
            self.engine.chunk_kv(torch.arange(1, 9).unsqueeze(0))
        with self.assertRaisesRegex(ValueError, "non-empty 1-D"):
            self.engine.chunk_kv(torch.tensor([], dtype=torch.long))
        with self.assertRaisesRegex(ValueError, "integer"):
            self.engine.chunk_kv(torch.arange(1, 9).float())
        with self.assertRaisesRegex(ValueError, "ids is on meta"):
            self.engine.chunk_kv(torch.arange(1, 9).to("meta"))

    def test_assemble_context_empty_raises(self):
        with self.assertRaisesRegex(ValueError, "at least one chunk"):
            self.engine.assemble_context([])

    def test_cache_from_kv_length_mismatch_raises(self):
        with self.assertRaisesRegex(ValueError, "2 K layers and 3 V layers"):
            self.engine.cache_from_kv(self.ctx_k[:2], self.ctx_v)
        with self.assertRaisesRegex(ValueError, "3 K layers and 2 V layers"):
            self.engine.cache_from_kv(self.ctx_k, self.ctx_v[:2])
        with self.assertRaisesRegex(ValueError, "expected 3 KV layers, got 2"):
            self.engine.cache_from_kv(self.ctx_k[:2], self.ctx_v[:2])


if __name__ == "__main__":
    unittest.main()
