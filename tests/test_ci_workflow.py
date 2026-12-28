"""Checks on the GitHub Actions workflow (.github/workflows/tests.yml)."""

import pathlib
import re
import unittest

import yaml

ROOT = pathlib.Path(__file__).resolve().parents[1]
WF = ROOT / ".github" / "workflows" / "tests.yml"


class TestCiWorkflow(unittest.TestCase):
    def setUp(self):
        self.wf = yaml.safe_load(WF.read_text())

    def test_triggers_on_push_main_and_pull_request(self):
        # PyYAML (YAML 1.1) reads the bare key `on` as boolean True
        trig = self.wf.get("on", self.wf.get(True))
        self.assertIn("push", trig)
        self.assertIn("pull_request", trig)
        self.assertEqual(trig["push"]["branches"], ["main"])

    def test_single_ubuntu_job_runs_offline_unit_suite_on_cpu(self):
        jobs = self.wf["jobs"]
        self.assertEqual(len(jobs), 1)
        job = next(iter(jobs.values()))
        self.assertEqual(job["runs-on"], "ubuntu-latest")
        cmds = "\n".join(s.get("run", "") for s in job["steps"])
        self.assertIn("python -m unittest discover -s tests", cmds)
        self.assertIn("https://download.pytorch.org/whl/cpu", cmds)
        self.assertIn('transformers>=4.57,<5', cmds)
        self.assertNotIn("cuda", cmds.lower())

    def test_checkout_gets_full_history_for_the_changelog_tests(self):
        # the default depth-1 clone has no history; test_changelog needs it
        step = next(s for s in self.wf["jobs"]["unit"]["steps"]
                    if s.get("uses", "").startswith("actions/checkout"))
        self.assertEqual(step.get("with", {}).get("fetch-depth"), 0)

    def test_workflow_python_satisfies_pyproject(self):
        proj = (ROOT / "pyproject.toml").read_text()
        m = re.search(r'requires-python\s*=\s*"([^"]+)"', proj)
        self.assertIsNotNone(m)
        need = re.search(r">=\s*(\d+)\.(\d+)", m.group(1))
        self.assertIsNotNone(need)
        step = next(s for s in self.wf["jobs"]["unit"]["steps"]
                    if s.get("uses", "").startswith("actions/setup-python"))
        ver = str(step["with"]["python-version"])
        vm = re.fullmatch(r"(\d+)\.(\d+)", ver)
        self.assertIsNotNone(vm, f"unexpected python-version {ver!r}")
        self.assertGreaterEqual((int(vm.group(1)), int(vm.group(2))),
                                (int(need.group(1)), int(need.group(2))))


if __name__ == "__main__":
    unittest.main()
