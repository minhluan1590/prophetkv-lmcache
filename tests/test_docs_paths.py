"""Every repo path cited in README/docs must exist (guards against renames)."""

import pathlib
import re
import unittest

ROOT = pathlib.Path(__file__).resolve().parents[1]
DOC_FILES = [ROOT / "README.md", *sorted((ROOT / "docs").glob("*.md")),
             ROOT / "integration" / "lmcache" / "DESIGN.md"]
PAT = re.compile(
    r"(?<![\w/])((?:bench|tests|docs|integration|prophetkv)/[A-Za-z0-9_./-]+\.(?:json|py|md))"
)
# example output names printed in the walkthrough commands, not files in git
EXAMPLE_OUTPUTS = {"bench/results/smoke.json"}


class TestDocsPaths(unittest.TestCase):
    def test_cited_repo_paths_exist(self):
        missing = []
        for f in DOC_FILES:
            for m in PAT.finditer(f.read_text()):
                path = m.group(1)
                if path in EXAMPLE_OUTPUTS:
                    continue
                if not (ROOT / path).exists():
                    missing.append(f"{f.name}: {path}")
        self.assertEqual(missing, [], "paths cited in docs do not exist: %s" % missing)

    def test_doc_files_exist(self):
        for f in DOC_FILES:
            self.assertTrue(f.is_file(), f)


if __name__ == "__main__":
    unittest.main()
