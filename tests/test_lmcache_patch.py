"""The LMCache patch sketch applies cleanly to the v0.5.0 process_qkv fixture
and replaces the HKVD scoring block with the ProphetKV selector."""

import ast
import pathlib
import shutil
import subprocess
import tempfile
import unittest

ROOT = pathlib.Path(__file__).resolve().parents[1]
FIXTURE = ROOT / "tests" / "fixtures" / "lmcache_v050_blender.py"
PATCH = ROOT / "integration" / "lmcache" / "patches" / "process_qkv_prophetkv.patch"
TARGET = pathlib.Path("lmcache/v1/compute/blend/blender.py")


class TestLmcachePatch(unittest.TestCase):
    def test_patch_header_and_target(self):
        text = PATCH.read_text()
        self.assertTrue(text.startswith("--- a/lmcache/v1/compute/blend/blender.py\n"))
        self.assertIn("+++ b/lmcache/v1/compute/blend/blender.py\n", text)

    def test_patch_applies_and_swaps_hkvd_for_the_selector(self):
        with tempfile.TemporaryDirectory() as td:
            dst = pathlib.Path(td) / TARGET
            dst.parent.mkdir(parents=True)
            shutil.copy(FIXTURE, dst)
            dry = subprocess.run(["patch", "-p1", "--dry-run", "-i", str(PATCH)],
                                 cwd=td, capture_output=True, text=True)
            self.assertEqual(dry.returncode, 0, dry.stdout + dry.stderr)
            run = subprocess.run(["patch", "-p1", "-i", str(PATCH)],
                                 cwd=td, capture_output=True, text=True)
            self.assertEqual(run.returncode, 0, run.stdout + run.stderr)
            out = dst.read_text()
            self.assertIn("ProphetKVSelector", out)
            self.assertIn("prophetkv_selector.finalize()", out)
            self.assertIn("prophetkv_query_pass", out)
            self.assertNotIn("diff_k", out)
            self.assertNotIn("old_k.float()", out)
            # still valid Python
            ast.parse(out)
            # the scatter / metadata machinery is untouched
            self.assertIn("old_k[self.metadata.imp_indices] = k", out)
            self.assertIn("attn_metadata.update_from_top_indices(top_indices)", out)

    def test_fixture_is_unmodified_apache_source(self):
        text = FIXTURE.read_text()
        self.assertIn("SPDX-License-Identifier: Apache-2.0", text)
        self.assertIn("class LMCBlender:", text)


if __name__ == "__main__":
    unittest.main()
