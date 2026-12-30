"""bench/timing.py run() on CPU through a stubbed torch.cuda (no GPU).

The stub's max_memory_allocated counts the bytes of every live tensor
storage, so a tensor timing.run keeps alive between examples shows up in
the next example's chunk-peak reading (round-56 audit: examples after the
first carried the previous example's context KV in chunks_peak_mb).
"""

import contextlib
import gc
import io
import json
import pathlib
import tempfile
import unittest
import warnings
from types import SimpleNamespace
from unittest import mock

import torch

from bench import timing as T
from tests.test_engine_small import make_model


def _live_tensor_bytes():
    seen, total = set(), 0
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")  # gc scan touches torch's deprecated aliases
        for o in gc.get_objects():
            if isinstance(o, torch.Tensor):
                try:
                    st = o.untyped_storage()
                    p = st.data_ptr()
                except Exception:
                    continue
                if p and p not in seen:
                    seen.add(p)
                    total += st.nbytes()
    return total


class _FakeEvent:
    def __init__(self, enable_timing=True):
        pass

    def record(self):
        pass

    def elapsed_time(self, other):
        return 1.25


class _FakeCuda:
    Event = _FakeEvent
    is_available = staticmethod(lambda: True)
    synchronize = staticmethod(lambda device=None: None)
    reset_peak_memory_stats = staticmethod(lambda device=None: None)
    max_memory_allocated = staticmethod(lambda device=None: _live_tensor_bytes())
    empty_cache = staticmethod(lambda: None)
    get_device_name = staticmethod(lambda device=None: "FAKE GPU")


class _TorchProxy:
    __version__ = "stub"
    bfloat16 = torch.bfloat16
    long = torch.long
    cuda = _FakeCuda
    device = staticmethod(lambda s: torch.device("cpu"))

    def __getattr__(self, name):
        return getattr(torch, name)


class _FakeTok:
    def __call__(self, text, add_special_tokens=False):
        return SimpleNamespace(input_ids=[ord(c) % 256 for c in text])


class TestTimingRunPeakMemory(unittest.TestCase):
    EX = [
        {"question": "What is X?", "answers": ["x"],
         "ctxs": [{"title": "T1", "text": "lorem ipsum dolor sit amet " * 20 + " a"}]},
        {"question": "What is Y?", "answers": ["y"],
         "ctxs": [{"title": "T2", "text": "lorem ipsum dolor sit amet " * 20 + " bb"}]},
    ]

    def _run(self, argv):
        with tempfile.TemporaryDirectory() as td:
            ds = pathlib.Path(td) / "ds.json"
            ds.write_text(json.dumps(self.EX))
            model = make_model()
            with mock.patch.object(T, "torch", _TorchProxy()), \
                    mock.patch.object(T, "AutoTokenizer", SimpleNamespace(
                        from_pretrained=lambda *a, **k: _FakeTok())), \
                    mock.patch.object(T, "AutoModelForCausalLM", SimpleNamespace(
                        from_pretrained=lambda *a, **k: model)):
                with contextlib.redirect_stdout(io.StringIO()):
                    return T.run(T.parse_args(["--dataset", str(ds), *argv]))

    def test_start_past_end_exits_before_loading_the_model(self):
        # the only bad window that survives parse_args (--start < 0 and
        # --n < 1 are refused there; tests/test_timing_cli.py)
        boom = mock.Mock(side_effect=AssertionError("model must not be loaded"))
        with tempfile.TemporaryDirectory() as td:
            ds = pathlib.Path(td) / "ds.json"
            ds.write_text(json.dumps(self.EX[:1]))
            with mock.patch.object(T, "torch", _TorchProxy()), \
                    mock.patch.object(T, "AutoTokenizer", boom), \
                    mock.patch.object(T, "AutoModelForCausalLM", boom):
                with self.assertRaises(SystemExit) as cm:
                    T.run(T.parse_args(["--dataset", str(ds), "--start", "5", "--n", "1"]))
        self.assertIn("--start 5 is past the end of the dataset (1 examples)",
                      str(cm.exception))

    def test_chunks_peak_does_not_carry_the_previous_example_context(self):
        res = self._run(["--n", "2", "--warmups", "1", "--repeats", "1", "--modes", "full"])
        ex0, ex1 = res["examples"]
        self.assertEqual((ex0["index"], ex1["index"]), (0, 1))
        # MiB of the tiny model's context KV: K and V, 3 layers, 2 kv heads,
        # 16 head_dim, float32
        ctx_kv_mb = lambda c: 2 * 3 * 2 * c * 16 * 4 / (1024 * 1024)
        self.assertGreater(ctx_kv_mb(ex0["C"]), 0.3)
        # example 1 run alone (fresh process state) gives the same chunk peak;
        # with the leak it was higher by example 0's context KV (~1.3 MiB)
        alone = self._run(["--start", "1", "--n", "1", "--warmups", "1",
                           "--repeats", "1", "--modes", "full"])["examples"][0]
        self.assertEqual(ex1["chunks_peak_mb"], alone["chunks_peak_mb"])
        self.assertLess(ex1["chunks_peak_mb"] - ex0["chunks_peak_mb"], 0.5 * ctx_kv_mb(ex0["C"]))

    def test_run_records_stage1_attention(self):
        # the engine option is recorded in the JSON (old files predate the key)
        res = self._run(["--n", "1", "--warmups", "0", "--repeats", "1", "--modes", "full"])
        self.assertEqual(res["stage1_attention"], "dense")
        res = self._run(["--n", "1", "--warmups", "0", "--repeats", "1", "--modes", "full",
                         "--stage1-attention", "bf16"])
        self.assertEqual(res["stage1_attention"], "bf16")


if __name__ == "__main__":
    unittest.main()
