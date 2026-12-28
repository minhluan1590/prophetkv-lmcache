"""CHANGELOG.md is a snapshot of the commit history: check its format and its claim.

The header says the file is "a snapshot of the commits on `main`, one line each
(newest first; dates are commit dates)", refreshed periodically.  These tests
hold the file to that: every bullet is well formed, hashes are unique, dates
never go backwards, and — when the repo is available — each listed hash is a
real commit with the same subject and committer date, and the listed commits
form one unbroken parent chain from the root of HEAD to the newest listed
commit.  A later commit simply is not listed yet; the chain stays contiguous.
"""

import pathlib
import re
import shutil
import subprocess
import unittest

ROOT = pathlib.Path(__file__).resolve().parents[1]
CHANGELOG = ROOT / "CHANGELOG.md"
BULLET = re.compile(r"^- `([0-9a-f]{7,40})` (.+)$")
DATE = re.compile(r"^## (\d{4}-\d{2}-\d{2})$")


def parse_entries(text):
    """Return (entries, problems): entries are (date, sha, subject) in file order."""
    entries, problems = [], []
    cur_date = None
    for n, line in enumerate(text.splitlines(), 1):
        if line.startswith("## "):
            m = DATE.match(line)
            if not m:
                problems.append(f"line {n}: bad date header {line!r}")
                cur_date = None  # a bad heading must not let bullets inherit the previous date
            else:
                cur_date = m.group(1)
        elif line.startswith("- "):
            m = BULLET.match(line)
            if not m:
                problems.append(f"line {n}: bad bullet {line!r}")
                continue
            if cur_date is None:
                problems.append(f"line {n}: bullet before any date header")
                continue
            entries.append((cur_date, m.group(1), m.group(2)))
    return entries, problems


def _git(*args):
    return subprocess.run(
        ["git", "-C", str(ROOT), *args],
        check=True, capture_output=True, text=True,
    ).stdout


def have_git_repo():
    return shutil.which("git") is not None and (ROOT / ".git").exists()


class TestChangelogFormat(unittest.TestCase):
    def setUp(self):
        self.entries, self.problems = parse_entries(CHANGELOG.read_text(encoding="utf-8"))

    def test_every_bullet_is_well_formed_and_dated(self):
        self.assertEqual(self.problems, [])
        self.assertGreater(len(self.entries), 100)

    def test_hashes_are_unique(self):
        shas = [sha for _, sha, _ in self.entries]
        dupes = sorted({s for s in shas if shas.count(s) > 1})
        self.assertEqual(dupes, [])

    def test_dates_never_go_backwards_in_file_order(self):
        dates = [d for d, _, _ in self.entries]
        self.assertEqual(dates, sorted(dates, reverse=True))
        # every date group must be contiguous (a heading may not reappear later)
        seen, prev = set(), None
        for d in dates:
            if d != prev:
                self.assertNotIn(d, seen, f"date heading {d} appears in two groups")
                seen.add(d)
                prev = d


class TestParseEntries(unittest.TestCase):
    GOOD = (
        "# Changelog\n\n## 2026-12-28\n\n"
        "- `abc1234` docs: one\n"
        "- `def5678` tests: two\n\n"
        "## 2026-12-27\n\n"
        "- `0123456` first\n"
    )

    def test_good_text_parses(self):
        entries, problems = parse_entries(self.GOOD)
        self.assertEqual(problems, [])
        self.assertEqual(entries, [
            ("2026-12-28", "abc1234", "docs: one"),
            ("2026-12-28", "def5678", "tests: two"),
            ("2026-12-27", "0123456", "first"),
        ])

    def test_bad_date_header_is_reported_and_clears_the_date(self):
        entries, problems = parse_entries(
            "## 2026-12-28\n- `aaa1111` ok\n## December 28\n- `abc1234` x\n")
        self.assertEqual(len(problems), 2)
        self.assertIn("bad date header", problems[0])
        self.assertIn("before any date header", problems[1])
        # the bullet after the bad header must not inherit the previous date
        self.assertEqual(entries, [("2026-12-28", "aaa1111", "ok")])

    def test_misformatted_bullet_is_reported_and_skipped(self):
        entries, problems = parse_entries(
            "## 2026-12-28\n- abc1234 no backticks\n- `abc1234` ok\n")
        self.assertEqual(len(problems), 1)
        self.assertIn("bad bullet", problems[0])
        self.assertEqual(entries, [("2026-12-28", "abc1234", "ok")])

    def test_bullet_before_any_date_is_reported(self):
        entries, problems = parse_entries("- `abc1234` orphan\n")
        self.assertEqual(len(problems), 1)
        self.assertIn("before any date header", problems[0])
        self.assertEqual(entries, [])

    def test_short_or_non_hex_hash_is_rejected(self):
        _, problems = parse_entries(
            "## 2026-12-28\n- `abc123` six chars\n- `xyz9876` not hex\n")
        self.assertEqual(len(problems), 2)


@unittest.skipUnless(have_git_repo(), "git history not available")
class TestChangelogMatchesHistory(unittest.TestCase):
    def setUp(self):
        self.entries, problems = parse_entries(CHANGELOG.read_text(encoding="utf-8"))
        self.assertEqual(problems, [])
        self.history = {}  # sha -> (parents, subject, date)
        for line in _git("log", "--all", "--format=%H%x09%P%x09%cd%x09%s", "--date=short").splitlines():
            sha, parents, date, subject = line.split("\t", 3)
            self.history[sha] = (parents.split(), subject, date)
        # a depth-1 / shallow clone has almost no history: nothing to compare against
        if len(self.history) < len(self.entries):
            self.skipTest(f"shallow clone: {len(self.history)} commits in history, "
                          f"CHANGELOG lists {len(self.entries)}")

    def _full(self, prefix):
        hits = [s for s in self.history if s.startswith(prefix)]
        self.assertEqual(len(hits), 1, f"{prefix} matches {len(hits)} commits")
        return hits[0]

    def test_every_hash_is_a_real_commit_with_the_same_subject(self):
        for date, prefix, subject in self.entries:
            sha = self._full(prefix)
            self.assertEqual(self.history[sha][1], subject, f"subject mismatch for {prefix}")

    def test_dates_are_commit_dates(self):
        for date, prefix, _ in self.entries:
            self.assertEqual(self.history[self._full(prefix)][2], date, f"date mismatch for {prefix}")

    def test_listed_commits_form_one_chain_down_to_the_root(self):
        shas = [self._full(p) for _, p, _ in self.entries]
        for newer, older in zip(shas, shas[1:]):
            self.assertEqual(
                self.history[newer][0], [older],
                f"{newer[:7]} is not a single-parent child of {older[:7]} in the snapshot",
            )
        # the root of HEAD's own history (other refs in --all may have their own roots)
        roots = _git("rev-list", "--max-parents=0", "HEAD").split()
        self.assertEqual(len(roots), 1, "HEAD's history should have exactly one root commit")
        self.assertEqual(shas[-1], roots[0], "the oldest CHANGELOG entry must be the root commit")

    def test_snapshot_has_no_commit_that_is_not_an_ancestor_of_head(self):
        head = self.history[_git("rev-parse", "HEAD").strip()]
        ancestors = set(_git("rev-list", "HEAD").split())
        for _, prefix, _ in self.entries:
            self.assertIn(self._full(prefix), ancestors)


if __name__ == "__main__":
    unittest.main()
