"""CPU tests for bench/mask_position.py (selection position statistics)."""

import contextlib
import io
import unittest


class TestMaskPositionCli(unittest.TestCase):
    def test_defaults(self):
        from bench.mask_position import parse_args as mparse
        a = mparse([])
        self.assertEqual(a.models, "Qwen/Qwen2.5-0.5B-Instruct,"
                                   "Qwen/Qwen2.5-1.5B-Instruct,"
                                   "Qwen/Qwen2.5-3B-Instruct")
        self.assertEqual((a.dataset, a.n, a.start, a.p, a.layouts, a.check_layer, a.out),
                         ("", 10, 0, "0.02,0.2", "raw,chat", 1, ""))

    def test_overrides(self):
        from bench.mask_position import parse_args as mparse
        a = mparse(["--models", "Qwen/Qwen2.5-0.5B-Instruct", "--dataset", "d.json",
                    "--n", "3", "--start", "5", "--p", "0.1", "--layouts", "raw",
                    "--check-layer", "2", "--out", "o.json"])
        self.assertEqual((a.models, a.dataset, a.n, a.start, a.p, a.layouts, a.check_layer, a.out),
                         ("Qwen/Qwen2.5-0.5B-Instruct", "d.json", 3, 5, "0.1", "raw", 2, "o.json"))

    def test_invalid_arguments_exit(self):
        from bench.mask_position import parse_args as mparse
        for bad in (["--n", "0"], ["--start", "-1"], ["--check-layer", "-1"],
                    ["--p", "0"], ["--p", "1.5"], ["--p", "x"], ["--p", ""],
                    ["--layouts", "raw,fancy"], ["--models", ""], ["--models", ", ,"],
                    ["--layouts", "raw,raw"], ["--p", "0.5,0.5"],
                    ["--p", "0.12345678,0.12345679"],
                    # --models entries must not share model_tag: the tag keys the results
                    ["--models", "Qwen/Qwen2.5-0.5B-Instruct,Qwen/Qwen2.5-0.5B"],
                    ["--models", "Qwen/Qwen2.5-3B-Instruct,Qwen/Qwen2.5-3B-Instruct"]):
            with contextlib.redirect_stderr(io.StringIO()):
                with self.assertRaises(SystemExit) as cm:
                    mparse(bad)
            self.assertEqual(cm.exception.code, 2, bad)


class TestSelectionStats(unittest.TestCase):
    def test_query_rows_allowed(self):
        from bench.mask_position import query_rows_allowed
        # Q rows at positions C..C+Q-1 see C+1 .. C+Q columns
        self.assertEqual(query_rows_allowed(10, 3), 11 + 12 + 13)
        self.assertEqual(query_rows_allowed(0, 1), 1)
        self.assertEqual(query_rows_allowed(5, 0), 0)

    def test_uniform_expectations(self):
        from bench.mask_position import selection_stats
        C, Q = 10, 2
        s = selection_stats(C, Q, [0, 1, 2, 3, 4])
        self.assertEqual(s["uniform_rel_pos"], round((C - 1) / (2 * C), 6))
        self.assertEqual(s["uniform_upper_half"], 0.5)  # indices 5..9: 5 of 10
        # uniform-spread T of size 5: mean (t+1) = 5.5 -> 27.5 pairs; query rows 11 + 12 = 23
        self.assertEqual(s["uniform_allow_frac"], round((27.5 + 23) / (7 * 12), 6))
        # odd C: upper half has floor(C/2) indices
        s2 = selection_stats(11, 0, [0])
        self.assertEqual(s2["uniform_upper_half"], round(5 / 11, 6))

    def test_stats_of_a_known_set(self):
        from bench.mask_position import selection_stats
        C, Q = 20, 4
        T = [2, 9, 15, 19]
        s = selection_stats(C, Q, T)
        self.assertEqual(s["selected"], 4)
        self.assertEqual(s["mean_pos"], 11.2)  # 45 / 4 = 11.25 -> 11.2 (banker's rounding of 11.25)
        self.assertEqual(s["rel_pos"], round(45 / (4 * 20), 6))
        # upper half: indices >= 10 -> 15 and 19
        self.assertEqual(s["upper_half"], 0.5)
        # allow_frac: sum(t+1) = 3+10+16+20 = 49; query rows 21+22+23+24 = 90
        self.assertEqual(s["allow_frac"], round((49 + 90) / (8 * 24), 6))
        self.assertEqual((s["uniform_rel_pos"], s["uniform_upper_half"]),
                         (round(19 / 40, 6), 0.5))

    def test_allow_frac_equals_stage2_mask_mean(self):
        import torch
        from bench.mask_position import selection_stats
        from bench.masked_attn_scaling import stage2_mask
        for C, Q, T in ((37, 5, [0, 5, 30, 36]), (37, 5, [10, 11, 12]),
                        (37, 5, list(range(0, 37, 4))), (9, 2, [0, 1, 2, 3, 4, 5, 7]),
                        (10, 2, [0, 1, 2, 3, 4])):
            tt = torch.tensor(T)
            allow = stage2_mask(C, Q, tt)
            exact = int(allow.sum().item()) / allow.numel()  # exact count, not a float32 mean
            s = selection_stats(C, Q, T)
            self.assertEqual(s["allow_frac"], round(exact, 6), T)
        self.assertEqual(selection_stats(9, 2, [0, 1, 2, 3, 4, 5, 7])["allow_frac"], 0.505051)

    def test_empty_set(self):
        from bench.mask_position import selection_stats
        s = selection_stats(10, 2, [])
        self.assertEqual(s["selected"], 0)
        self.assertIsNone(s["mean_pos"])
        self.assertIsNone(s["rel_pos"])
        self.assertIsNone(s["upper_half"])
        self.assertEqual(s["allow_frac"], round(query_rows_allowed_ref(10, 2) / (2 * 12), 6))

    def test_summarize_means_per_example_values(self):
        from bench.mask_position import selection_stats, summarize
        C, Q = 20, 4
        per = [
            {"index": 0, "layout": "raw", "C": C, "Q": Q,
             "picks": {"prophetkv": {"0.02": selection_stats(C, Q, [10, 19]),
                                     "0.2": selection_stats(C, Q, [1, 2, 3])},
                       "cacheblend": {"0.02": selection_stats(C, Q, [0, 1]),
                                      "0.2": selection_stats(C, Q, [5, 6, 7])}}},
            {"index": 1, "layout": "raw", "C": 2 * C, "Q": Q,
             "picks": {"prophetkv": {"0.02": selection_stats(2 * C, Q, [30]),
                                     "0.2": selection_stats(2 * C, Q, [1, 2, 3])},
                       "cacheblend": {"0.02": selection_stats(2 * C, Q, [2, 3]),
                                      "0.2": selection_stats(2 * C, Q, [5, 6, 7])}}},
            {"index": 0, "layout": "chat", "C": C, "Q": Q,
             "picks": {"prophetkv": {"0.02": selection_stats(C, Q, [1]),
                                     "0.2": selection_stats(C, Q, [1])},
                       "cacheblend": {"0.02": selection_stats(C, Q, [1]),
                                      "0.2": selection_stats(C, Q, [1])}}},
        ]
        s = summarize(per, ["raw", "chat"], [0.02, 0.2])
        self.assertEqual(sorted(s), ["chat", "raw"])
        raw = s["raw"]["prophetkv"]["0.02"]
        self.assertEqual(raw["n"], 2)
        self.assertEqual(raw["mean_C"], 30.0)
        self.assertEqual(raw["mean_selected"], 1.5)
        vals = [r["picks"]["prophetkv"]["0.02"] for r in per[:2]]
        self.assertEqual(raw["rel_pos"], round((vals[0]["rel_pos"] + vals[1]["rel_pos"]) / 2, 4))
        self.assertEqual(raw["upper_half"], round((vals[0]["upper_half"] + vals[1]["upper_half"]) / 2, 4))
        self.assertEqual(s["chat"]["cacheblend"]["0.2"]["n"], 1)
        self.assertEqual(s["chat"]["cacheblend"]["0.2"]["rel_pos"],
                         per[2]["picks"]["cacheblend"]["0.2"]["rel_pos"])

    def test_cell_tests_sign_counts_and_ci(self):
        from bench.mask_position import cell_tests, selection_stats
        from bench.stats import sign_test
        C, Q = 20, 4
        # rel_pos 0.725 (above uniform 0.475), 0.025 (below), 0.475 (exact tie);
        # allow_frac: T = [10, 19] and [0, 1] sit above / below the uniform
        # expectation 111/144, T = [9, 10] equals it (111/144).
        sets = [[10, 19], [0, 1], [9, 10]]
        per = [{"index": i, "layout": "raw", "C": C, "Q": Q,
                "picks": {"prophetkv": {"0.2": selection_stats(C, Q, T)},
                          "cacheblend": {"0.2": selection_stats(C, Q, T)}}}
               for i, T in enumerate(sets)]
        out = cell_tests(per, ["raw"], [0.2], n_boot=200)
        self.assertEqual(out, cell_tests(per, ["raw"], [0.2], n_boot=200))  # seed fixed
        c = out["raw"]["prophetkv"]["0.2"]
        self.assertEqual(c["n"], 3)
        r = c["rel_pos"]
        self.assertAlmostEqual(r["mean"], (0.725 + 0.025 + 0.475) / 3, places=12)  # plain mean
        self.assertEqual((r["above"], r["below"], r["ties"]), (1, 1, 1))
        self.assertEqual(r["sign_p"], sign_test(1, 1))
        self.assertLessEqual(r["ci_low"], r["mean"])
        self.assertGreaterEqual(r["ci_high"], r["mean"])
        a = c["allow_frac"]
        self.assertEqual((a["above"], a["below"], a["ties"], a["sign_p"]), (1, 1, 1, 1.0))
        # six all-above examples: exact two-sided sign p = 2 / 2^6
        per6 = [per[0]] * 6
        r6 = cell_tests(per6, ["raw"], [0.2], n_boot=50)["raw"]["prophetkv"]["0.2"]["rel_pos"]
        self.assertEqual((r6["above"], r6["below"], r6["ties"]), (6, 0, 0))
        self.assertEqual((r6["sign_p"], sign_test(6, 0)), (2 / 64, 2 / 64))


def query_rows_allowed_ref(C, Q):
    return Q * (C + 1) + Q * (Q - 1) // 2


if __name__ == "__main__":
    unittest.main()
