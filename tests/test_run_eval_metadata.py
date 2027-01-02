"""What bench/run_eval.py records about a run: dtype, the git state at the start
(commit + dirty flag) and the engine's masked-attention kernel state."""

import json
import pathlib
import shutil
import subprocess
import sys
import tempfile
import unittest
from types import SimpleNamespace
from unittest import mock

import torch

import bench.run_eval as re_mod
from bench.run_eval import ROOT, _git_state, _run_fields


def _cp(stdout="", returncode=0):
    return subprocess.CompletedProcess(args=["git"], returncode=returncode, stdout=stdout, stderr="")


class TestGitState(unittest.TestCase):
    def _state(self, side_effect):
        with mock.patch.object(re_mod.subprocess, "run", side_effect=side_effect) as run:
            return _git_state(), run

    def test_clean_tree(self):
        (commit, dirty), run = self._state([_cp("abc123\n"), _cp("")])
        self.assertEqual((commit, dirty), ("abc123", False))
        self.assertEqual(run.call_args_list[0].args[0], ["git", "rev-parse", "HEAD"])
        self.assertEqual(run.call_args_list[1].args[0],
                         ["git", "status", "--porcelain", "--untracked-files=no"])
        self.assertEqual(run.call_args_list[0].kwargs["cwd"], ROOT)

    def test_dirty_tree(self):
        (commit, dirty), _ = self._state([_cp("abc123\n"), _cp(" M bench/run_eval.py\n")])
        self.assertEqual((commit, dirty), ("abc123", True))

    def test_untracked_files_do_not_count(self):
        # --untracked-files=no is asked for, so a new untracked file is not "dirty"
        _, run = self._state([_cp("abc123\n"), _cp("")])
        self.assertIn("--untracked-files=no", run.call_args_list[1].args[0])

    def test_rev_parse_failure_is_unknown(self):
        (commit, dirty), run = self._state([_cp("", returncode=128), _cp("")])
        self.assertEqual((commit, dirty), (None, None))
        self.assertEqual(run.call_count, 1)

    def test_empty_rev_parse_output_is_unknown(self):
        self.assertEqual(self._state([_cp("\n"), _cp("")])[0], (None, None))

    def test_status_failure_keeps_commit(self):
        self.assertEqual(self._state([_cp("abc123\n"), _cp("", returncode=128)])[0], ("abc123", None))

    def test_missing_git_is_unknown(self):
        (commit, dirty), _ = self._state(OSError("no git"))
        self.assertEqual((commit, dirty), (None, None))

    def test_real_repository(self):
        if not (ROOT / ".git").exists() or shutil.which("git") is None:
            self.skipTest("not a git checkout or git not installed")
        commit, dirty = _git_state()
        self.assertRegex(commit or "", r"^[0-9a-f]{40}$")
        self.assertIsInstance(dirty, bool)


class TestRunFields(unittest.TestCase):
    def test_bf16_default_auto_kernel_not_tried(self):
        eng = SimpleNamespace(masked_attention="auto", _cudnn_masked=None)
        self.assertEqual(_run_fields(eng, torch.bfloat16),
                         {"dtype": "bfloat16", "masked_attention": "auto", "cudnn_masked": None})

    def test_float32_cudnn_in_use_and_rejected(self):
        for state in (True, False):
            eng = SimpleNamespace(masked_attention="cudnn", _cudnn_masked=state)
            self.assertEqual(_run_fields(eng, torch.float32),
                             {"dtype": "float32", "masked_attention": "cudnn", "cudnn_masked": state})


class TestMainRecordsStartState(unittest.TestCase):
    def test_git_state_is_read_once_before_the_model_is_loaded(self):
        events = []

        def git_state():
            events.append("git")
            return "c" * 40, True

        def tokenizer(*a, **k):
            events.append("tokenizer")
            raise AssertionError("stop here: the git state must already be read")

        fake_tok = mock.Mock()
        fake_tok.from_pretrained.side_effect = tokenizer
        fake_model = mock.Mock()
        fake_model.from_pretrained.side_effect = AssertionError("model must not be loaded")
        with tempfile.TemporaryDirectory() as td:
            ds = pathlib.Path(td) / "d.json"
            ds.write_text(json.dumps([{"question": "q", "answers": ["a"], "ctxs": []}]))
            with mock.patch.object(sys, "argv", ["run_eval.py", "--dataset", str(ds), "--n", "1"]), \
                    mock.patch.object(re_mod, "_git_state", side_effect=git_state), \
                    mock.patch.object(re_mod, "AutoTokenizer", fake_tok), \
                    mock.patch.object(re_mod, "AutoModelForCausalLM", fake_model):
                with self.assertRaises(AssertionError):
                    re_mod.main()
        self.assertEqual(events, ["git", "tokenizer"])
        self.assertEqual(fake_model.from_pretrained.call_count, 0)


if __name__ == "__main__":
    unittest.main()
