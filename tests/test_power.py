"""CPU tests for bench/power.py (MDE, required n, power rows)."""

import io
import json
import math
import os
import pathlib
import tempfile
import unittest
from contextlib import redirect_stdout
from statistics import NormalDist

from bench.power import (
    main,
    mde_factor,
    min_detectable_effect,
    power_rows,
    print_markdown,
    required_n,
)


class TestMde(unittest.TestCase):
    def test_mde_factor_is_the_normal_sum(self):
        z = NormalDist()
        want = z.inv_cdf(0.975) + z.inv_cdf(0.8)  # 1.95996 + 0.84162
        self.assertAlmostEqual(mde_factor(), want, places=10)
        self.assertAlmostEqual(mde_factor(), 2.801585, places=5)

    def test_mde_factor_moves_with_alpha_and_power(self):
        self.assertGreater(mde_factor(0.01, 0.8), mde_factor(0.05, 0.8))
        self.assertGreater(mde_factor(0.05, 0.95), mde_factor(0.05, 0.8))

    def test_mde_factor_rejects_bad_levels(self):
        for a, p in [(0, 0.8), (1, 0.8), (0.05, 0), (0.05, 1), (-0.1, 0.8)]:
            with self.assertRaises(ValueError):
                mde_factor(a, p)

    def test_min_detectable_effect(self):
        self.assertAlmostEqual(min_detectable_effect(0.02), 0.0560317, places=6)
        self.assertIsNone(min_detectable_effect(None))
        self.assertEqual(min_detectable_effect(0.0), 0.0)  # from the formula; _row treats SE 0 as degenerate

    def test_negative_se_raises(self):
        with self.assertRaises(ValueError):
            min_detectable_effect(-0.01)


class TestRequiredN(unittest.TestCase):
    def test_known_value(self):
        # 150 * (2.801585 * 0.02 / 0.04)^2 = 294.33 -> 295
        self.assertEqual(required_n(0.02, 150, 0.04), 295)

    def test_matches_the_formula_computed_independently(self):
        z = NormalDist()
        factor = z.inv_cdf(0.975) + z.inv_cdf(0.8)
        for se, n, target in [(0.02, 150, 0.05), (0.0333, 150, 0.04), (0.01, 80, 0.03)]:
            want = math.ceil(n * (factor * se / target) ** 2)
            self.assertEqual(required_n(se, n, target), want, (se, n, target))

    def test_pinned_values(self):
        self.assertEqual(required_n(0.02, 150, 0.05), 189)
        self.assertEqual(required_n(0.02, 150, 0.04), 295)

    def test_larger_target_needs_fewer_examples(self):
        a = required_n(0.02, 150, 0.03)
        b = required_n(0.02, 150, 0.06)
        self.assertLess(b, a)

    def test_none_when_not_computable(self):
        self.assertIsNone(required_n(None, 150, 0.04))
        self.assertIsNone(required_n(0.0, 150, 0.04))
        self.assertIsNone(required_n(0.02, 150, 0.0))
        self.assertIsNone(required_n(0.02, 150, None))
        self.assertIsNone(required_n(0.02, 1, 0.04))


def _ex(f1_cb, f1_pkv, idx=None):
    e = {"modes": {"cacheblend": {"f1": f1_cb, "em": 0.0},
                   "prophetkv": {"f1": f1_pkv, "em": 0.0}}}
    if idx is not None:
        e["index"] = idx
    return e


class TestPowerRows(unittest.TestCase):
    def setUp(self):
        self.table = {"rows": [
            {"p": 0.2, "mode": "cacheblend", "n": 4, "vs_full_df1": 0.02,
             "vs_full_se": 0.02, "vs_full_t": 1.0},
            {"p": 0.2, "mode": "prophetkv", "n": 4, "vs_full_df1": 0.04,
             "vs_full_se": 0.01, "vs_full_t": 4.0},
            {"p": 1.0, "mode": "prophetkv", "n": 4, "vs_full_df1": 0.0,
             "vs_full_se": 0.0, "vs_full_t": None},
        ]}
        self.files = [
            {"p": 0.2, "examples": [
                _ex(0.4, 0.6), _ex(0.2, 0.4), _ex(0.5, 0.5), _ex(0.1, 0.3)]},
            {"p": 1.0, "examples": [
                {"modes": {"prophetkv": {"f1": 0.5, "em": 1.0}}}]},
        ]

    def test_pair_set_sorted_by_p_then_pair(self):
        rows = power_rows(self.table, self.files)
        self.assertEqual([(r["p"], r["pair"]) for r in rows], [
            (0.2, "cacheblend-full"), (0.2, "prophetkv-full"),
            (0.2, "prophetkv-cacheblend"), (1.0, "prophetkv-full")])

    def test_vs_full_rows_carry_the_table_se(self):
        rows = power_rows(self.table, self.files)
        cb = rows[0]
        self.assertAlmostEqual(cb["mean"], 0.02)
        self.assertAlmostEqual(cb["se"], 0.02)
        self.assertAlmostEqual(cb["mde"], round(mde_factor() * 0.02, 4))
        self.assertEqual(cb["n_req_obs"], required_n(0.02, 4, 0.02))

    def test_prophetkv_cacheblend_pair_is_paired_from_the_sweep_file(self):
        rows = power_rows(self.table, self.files)
        pc = rows[2]
        self.assertEqual(pc["n"], 4)
        # diffs: +0.2, +0.2, 0.0, +0.2 -> mean 0.15; sd = sqrt(0.03/3) = 0.1;
        # SE = 0.1/2 = 0.05; MDE = 2.801585 * 0.05 = 0.1401;
        # n = 4 * (2.801585 * 0.05 / 0.15)^2 = 3.49 -> 4
        self.assertEqual(pc["mean"], 0.15)
        self.assertEqual(pc["se"], 0.05)
        self.assertEqual(pc["mde"], 0.1401)
        self.assertEqual(pc["n_req_obs"], 4)

    def test_vs_full_rows_use_the_paired_n(self):
        # n in a vs-full row is n - vs_full_unpaired (the SE was computed on
        # the paired examples only)
        table = {"rows": [{"p": 0.2, "mode": "prophetkv", "n": 4,
                           "vs_full_df1": 0.03, "vs_full_se": 0.02,
                           "vs_full_t": 1.5, "vs_full_unpaired": 2}]}
        rows = power_rows(table, [])
        self.assertEqual(rows[0]["n"], 2)
        self.assertEqual(rows[0]["n_req_obs"], required_n(0.02, 2, 0.03))

    def test_each_row_is_reproducible_from_its_own_fields(self):
        for r in power_rows(self.table, self.files):
            if r["mde"] is not None:
                self.assertEqual(r["mde"], round(min_detectable_effect(r["se"]), 4))
            if r["n_req_obs"] is not None:
                self.assertEqual(r["n_req_obs"], required_n(r["se"], r["n"], abs(r["mean"])))

    def test_identity_row_is_degenerate(self):
        rows = power_rows(self.table, self.files)
        last = rows[-1]
        self.assertEqual(last["mean"], 0.0)
        self.assertIsNone(last["mde"])
        self.assertIsNone(last["n_req_obs"])

    def test_zero_mean_gives_no_required_n(self):
        table = {"rows": [{"p": 0.2, "mode": "prophetkv", "n": 4,
                           "vs_full_df1": 0.0, "vs_full_se": 0.02,
                           "vs_full_t": 0.0}]}
        rows = power_rows(table, [])
        self.assertIsNotNone(rows[0]["mde"])
        self.assertIsNone(rows[0]["n_req_obs"])


class TestPrintAndCli(unittest.TestCase):
    def test_print_markdown_rows_and_dashes(self):
        rows = [{"pair": "prophetkv-full", "p": 0.2, "n": 150, "mean": 0.0123,
                 "se": 0.02, "mde": 0.056, "n_req_obs": 400},
                {"pair": "prophetkv-full", "p": 1.0, "n": 150, "mean": 0.0,
                 "se": 0.0, "mde": None, "n_req_obs": None}]
        buf = io.StringIO()
        with redirect_stdout(buf):
            print_markdown(rows)
        lines = buf.getvalue().splitlines()
        self.assertIn("MDE (80 % power)", lines[0])
        self.assertEqual(lines[2], "| 0.2 | prophetkv-full | 150 | +0.0123 | 0.0200 | 0.0560 | 400 |")
        self.assertEqual(lines[3], "| 1.0 | prophetkv-full | 150 | +0.0000 | 0.0000 | - | - |")

    def test_cli_writes_rows_json(self):
        with tempfile.TemporaryDirectory() as d:
            sweep = pathlib.Path(d) / "s.json"
            table = pathlib.Path(d) / "t.json"
            out = pathlib.Path(d) / "p.json"
            sweep.write_text(json.dumps({"p": 0.2, "examples": [
                _ex(0.4, 0.6), _ex(0.2, 0.4)]}))
            table.write_text(json.dumps({
                "files": [str(sweep)],
                "rows": [{"p": 0.2, "mode": "prophetkv", "n": 2,
                          "vs_full_df1": 0.05, "vs_full_se": 0.03,
                          "vs_full_t": 1.7}],
            }))
            with redirect_stdout(io.StringIO()):
                rc = main([str(table), "--out", str(out)])
            self.assertEqual(rc, 0)
            t = json.loads(out.read_text())
            self.assertEqual(t["alpha"], 0.05)
            self.assertEqual(t["power"], 0.8)
            self.assertEqual(len(t["rows"]), 2)
            self.assertEqual(t["rows"][1]["pair"], "prophetkv-cacheblend")

    def test_cli_resolves_a_repo_relative_table_from_another_cwd(self):
        old = os.getcwd()
        with tempfile.TemporaryDirectory() as d:
            os.chdir(d)
            try:
                buf = io.StringIO()
                with redirect_stdout(buf):
                    rc = main(["bench/results/sweep_1.5b_table.json"])
            finally:
                os.chdir(old)
        self.assertEqual(rc, 0)
        self.assertIn("| 0.1 | cacheblend-full | 150 |", buf.getvalue())


if __name__ == "__main__":
    unittest.main()
