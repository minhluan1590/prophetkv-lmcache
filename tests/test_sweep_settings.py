"""The sweep registry (bench/sweep_settings.py) agrees with the stored files."""

import io
import json
import pathlib
import unittest
from contextlib import redirect_stdout

from bench import sweep_settings
from bench.sweep_settings import PS, RESULTS, SETTINGS, files_of, main, missing


class TestRegistry(unittest.TestCase):
    def test_keys_and_labels_are_unique(self):
        self.assertEqual(len({s.key for s in SETTINGS}), len(SETTINGS))
        self.assertEqual(len({s.label for s in SETTINGS}), len(SETTINGS))

    def test_every_setting_is_complete_on_disk(self):
        for s in SETTINGS:
            self.assertEqual(missing(s), [], s.key)

    def test_sweep_files_follow_the_ratio_order(self):
        s = SETTINGS[0]
        self.assertEqual(PS, ("0.1", "0.2", "0.3", "0.5", "1.0"))
        self.assertEqual([pathlib.Path(f).name for f in s.sweep_files()],
                         [s.sweep.format(p) for p in PS])
        self.assertEqual(len(files_of(s)), 5 + 5)

    def test_model_names(self):
        self.assertEqual(SETTINGS[0].model_name, "Qwen/Qwen2.5-1.5B-Instruct")
        self.assertEqual(sweep_settings.BY_KEY["musique_0.5b"].model_name,
                         "Qwen/Qwen2.5-0.5B-Instruct")


class TestRegistryMatchesStoredFiles(unittest.TestCase):
    def test_sweep_result_metadata(self):
        for s in SETTINGS:
            for p, name in zip(PS, s.sweep_files()):
                d = json.loads((RESULTS / name).read_text())
                self.assertEqual(d["model"], s.model_name, name)
                self.assertIn(s.dataset, d["dataset"], name)
                self.assertEqual(d["layout"], s.layout, name)
                self.assertEqual(float(d["p"]), float(p), name)
                self.assertEqual(d["n"], 150, name)
                modes = d["modes"]
                self.assertEqual(modes, ["prophetkv"] if p == "1.0"
                                 else ["cacheblend", "prophetkv"], name)

    def test_reference_is_a_four_mode_run_of_the_same_setting(self):
        for s in SETTINGS:
            d = json.loads((RESULTS / s.reference).read_text())
            self.assertEqual(d["model"], s.model_name, s.reference)
            self.assertIn(s.dataset, d["dataset"], s.reference)
            # results written before the --layout option exist have no key: raw
            self.assertEqual(d.get("layout", "raw"), s.layout, s.reference)
            self.assertEqual(d["modes"], ["full", "naive", "cacheblend", "prophetkv"],
                             s.reference)
            self.assertEqual(d["n"], 150, s.reference)

    def test_table_lists_the_sweep_files_and_the_reference(self):
        for s in SETTINGS:
            t = json.loads((RESULTS / s.table).read_text())
            self.assertEqual([pathlib.Path(f).name for f in t["files"]], s.sweep_files(),
                             s.table)
            self.assertEqual(pathlib.Path(t["reference"]).name, s.reference, s.table)

    def test_agreement_file_names_the_same_reference(self):
        for s in SETTINGS:
            a = json.loads((RESULTS / s.agreement).read_text())
            self.assertEqual([pathlib.Path(f).name for f in a["files"]], s.sweep_files(),
                             s.agreement)
            self.assertEqual(pathlib.Path(a["reference"]).name, s.reference, s.agreement)

    def test_power_file_comes_from_the_table(self):
        for s in SETTINGS:
            p = json.loads((RESULTS / s.power).read_text())
            self.assertEqual(pathlib.Path(p["table"]).name, s.table, s.power)

    def test_holm_file_holds_the_table_as_one_family(self):
        for s in SETTINGS:
            h = json.loads((RESULTS / s.holm).read_text())
            tables = [pathlib.Path(x["table"]).name for x in h["settings"]]
            self.assertIn(s.table, tables, s.holm)

    def test_main_lists_every_setting_as_complete(self):
        buf = io.StringIO()
        with redirect_stdout(buf):
            rc = main()
        self.assertEqual(rc, 0)
        lines = buf.getvalue().splitlines()
        self.assertEqual(len(lines), len(SETTINGS))
        for line, s in zip(lines, SETTINGS):
            self.assertTrue(line.startswith(s.key), line)
            self.assertIn(s.label, line)
            self.assertTrue(line.endswith("complete"), line)


if __name__ == "__main__":
    unittest.main()
