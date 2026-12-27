"""Unit tests for the masked_attention option of BlendEngine (CPU).

The cuDNN branches are exercised with a patched ``_cudnn_masked_usable``
(the only device-dependent part is ``q.is_cuda``) and a fake ``sdpa_kernel``
context manager, so the success path, the RuntimeError fallback and the
"do not retry after a rejection" latch are all covered on CPU.
"""

import contextlib
import unittest
from unittest import mock

import torch

from prophetkv import hf_engine
from prophetkv.hf_engine import BlendEngine
from tests.test_engine_small import make_model


def _fake_usable(self, q):
    """``_cudnn_masked_usable`` without the ``q.is_cuda`` check."""
    return (
        self.masked_attention == "auto"
        and hf_engine.sdpa_kernel is not None
        and hf_engine._CUDNN_ATTENTION is not None
        and self._cudnn_masked is not False
    )


class TestMaskedAttentionOption(unittest.TestCase):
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

    def _inputs(self):
        h, r, s, d = 4, 6, 10, 16
        torch.manual_seed(0)
        q = torch.randn(h, r, d)
        k = torch.randn(h, s, d)
        v = torch.randn(h, s, d)
        allow = torch.ones(r, s, dtype=torch.bool).tril_()
        return q, k, v, allow

    def test_invalid_value_raises(self):
        for bad in ("cudnn", "efficient", ""):
            with self.assertRaisesRegex(ValueError, "masked_attention"):
                BlendEngine(self.model, masked_attention=bad)

    def test_default_option_runs_and_matches_auto(self):
        self.assertEqual(self.engine.masked_attention, "auto")
        eng_default = BlendEngine(self.model, masked_attention="default")
        self.assertEqual(eng_default.masked_attention, "default")
        a = self.engine.prophetkv(
            self.ctx_k, self.ctx_v, self.ctx_ids, self.query_ids, p=0.25
        )
        b = eng_default.prophetkv(
            self.ctx_k, self.ctx_v, self.ctx_ids, self.query_ids, p=0.25
        )
        self.assertTrue(torch.allclose(a["logits"], b["logits"], atol=1e-6))
        self.assertEqual(a["selected"].tolist(), b["selected"].tolist())

    def test_masked_attention_helper_on_cpu(self):
        # On CPU the helper must take the default kernel path and return
        # [H, R, d] attention output.
        h, r, s, d = 4, 5, 9, 16
        q = torch.randn(h, r, d)
        k = torch.randn(h, s, d)
        v = torch.randn(h, s, d)
        allow = torch.ones(r, s, dtype=torch.bool).tril_()
        out = self.engine._masked_attention(q, k, v, allow)
        self.assertEqual(tuple(out.shape), (h, r, d))
        self.assertIsNone(self.engine._cudnn_masked)  # not tried on CPU

    @unittest.skipIf(hf_engine._CUDNN_ATTENTION is None, "torch without CUDNN_ATTENTION")
    def test_cudnn_path_success(self):
        eng = BlendEngine(self.model)
        q, k, v, allow = self._inputs()
        seen = []

        @contextlib.contextmanager
        def fake_kernel(backends):
            seen.append(list(backends))
            yield

        with mock.patch.object(BlendEngine, "_cudnn_masked_usable", _fake_usable), \
                mock.patch.object(hf_engine, "sdpa_kernel", fake_kernel):
            out = eng._masked_attention(q, k, v, allow)
        self.assertEqual(seen, [[hf_engine._CUDNN_ATTENTION]])
        self.assertIs(eng._cudnn_masked, True)
        ref = BlendEngine(self.model)._masked_attention(q, k, v, allow)
        self.assertTrue(torch.allclose(out, ref, atol=1e-6))

    @unittest.skipIf(hf_engine._CUDNN_ATTENTION is None, "torch without CUDNN_ATTENTION")
    def test_cudnn_runtime_error_falls_back_and_latches(self):
        eng = BlendEngine(self.model)
        q, k, v, allow = self._inputs()
        calls = []

        @contextlib.contextmanager
        def failing_kernel(backends):
            calls.append(list(backends))
            raise RuntimeError("No available kernel")
            yield  # pragma: no cover

        with mock.patch.object(BlendEngine, "_cudnn_masked_usable", _fake_usable), \
                mock.patch.object(hf_engine, "sdpa_kernel", failing_kernel):
            out = eng._masked_attention(q, k, v, allow)
            out2 = eng._masked_attention(q, k, v, allow)
        self.assertEqual(len(calls), 1)  # the second call did not retry cuDNN
        self.assertIs(eng._cudnn_masked, False)
        ref = BlendEngine(self.model, masked_attention="default")._masked_attention(
            q, k, v, allow
        )
        self.assertTrue(torch.allclose(out, ref, atol=1e-6))
        self.assertTrue(torch.allclose(out2, ref, atol=1e-6))

    @unittest.skipIf(hf_engine._CUDNN_ATTENTION is None, "torch without CUDNN_ATTENTION")
    def test_default_option_never_tries_cudnn(self):
        eng = BlendEngine(self.model, masked_attention="default")
        q, k, v, allow = self._inputs()
        calls = []

        @contextlib.contextmanager
        def fake_kernel(backends):
            calls.append(1)
            yield

        with mock.patch.object(BlendEngine, "_cudnn_masked_usable", _fake_usable), \
                mock.patch.object(hf_engine, "sdpa_kernel", fake_kernel):
            eng._masked_attention(q, k, v, allow)
        self.assertEqual(calls, [])
        self.assertIsNone(eng._cudnn_masked)


if __name__ == "__main__":
    unittest.main()
