"""bench/engine_invariants.py: CLI, comparison on a tiny CPU model, stored GPU check."""

import json
import pathlib
import unittest
from types import SimpleNamespace

import torch

from bench.engine_invariants import (compare_pair, compare_procedures, parse_args,
                                     select_example)
from prophetkv.hf_engine import BlendEngine
from tests.test_engine_small import make_model

ROOT = pathlib.Path(__file__).resolve().parents[1]
RES = ROOT / "bench" / "results"


class _Tok:
    """Deterministic stand-in tokenizer: 12 ids per piece from the text length."""

    def __call__(self, text, add_special_tokens=False):
        return SimpleNamespace(input_ids=[1 + (i % 40) for i in range(min(len(text), 12))])


class TestEngineInvariants(unittest.TestCase):
    EX = {"question": "Who?", "answers": ["x"],
          "ctxs": [{"title": "a", "text": "alpha beta"},
                   {"title": "b", "text": "gamma delta"}]}

    def test_cli_defaults(self):
        a = parse_args(["--dataset", "d.json"])
        self.assertEqual(a.index, 0)
        self.assertFalse(a.kernel_check)
        self.assertIn("Qwen/Qwen2.5-0.5B-Instruct", a.models)
        self.assertTrue(parse_args(["--dataset", "d.json", "--kernel-check"]).kernel_check)

    def test_select_example_refuses_out_of_range_index(self):
        data = [{"i": 0}, {"i": 1}]
        self.assertIs(select_example(data, 1), data[1])
        for bad in (-1, 2, 100):
            with self.assertRaises(SystemExit) as cm:
                select_example(data, bad)
            self.assertIn(f"--index {bad} is out of range for a dataset of 2 examples",
                          str(cm.exception))

    def test_compare_pair_reports_logit_kv_and_selection_differences(self):
        base = {
            "logits": torch.tensor([1.0, 2.0, 0.5]),
            "k": [torch.zeros(2, 3)],
            "v": [torch.zeros(2, 3)],
            "selected": torch.tensor([0, 2]),
        }
        same = compare_pair(base, base)
        self.assertTrue(same["logits_equal_bitwise"])
        self.assertEqual(same["logits_max_abs_diff"], 0.0)
        self.assertTrue(same["kv_equal_bitwise"])
        self.assertTrue(same["top1_equal"])
        self.assertEqual((same["selected_a"], same["selected_b"]), (2, 2))

        other = {
            "logits": torch.tensor([1.0, 2.5, 0.5]),   # same top-1 (index 1), logit +0.5
            "k": [torch.full((2, 3), 0.25)],
            "v": [torch.zeros(2, 3)],
            "selected": None,
        }
        diff = compare_pair(base, other)
        self.assertFalse(diff["logits_equal_bitwise"])
        self.assertAlmostEqual(diff["logits_max_abs_diff"], 0.5)
        self.assertFalse(diff["kv_equal_bitwise"])
        self.assertAlmostEqual(diff["k_max_abs_diff"], 0.25)
        self.assertAlmostEqual(diff["v_max_abs_diff"], 0.0)
        self.assertTrue(diff["top1_equal"])
        self.assertEqual((diff["top1_a"], diff["top1_b"]), (1, 1))
        self.assertEqual((diff["selected_a"], diff["selected_b"]), (2, None))

        flipped = dict(other, logits=torch.tensor([3.0, 1.0, 0.5]))
        self.assertFalse(compare_pair(base, flipped)["top1_equal"])

        # dtype, shape and layer-count mismatches are refused (or not bitwise),
        # never silently compared through zip / torch.equal's value semantics
        bf16 = dict(base, logits=base["logits"].to(torch.bfloat16),
                    k=[base["k"][0].to(torch.bfloat16)], v=[base["v"][0].to(torch.bfloat16)])
        mixed = compare_pair(base, bf16)
        self.assertFalse(mixed["logits_equal_bitwise"])
        self.assertFalse(mixed["kv_equal_bitwise"])
        with self.assertRaisesRegex(ValueError, "KV layer counts differ"):
            compare_pair(base, dict(base, k=[torch.zeros(2, 3)] * 2))
        with self.assertRaisesRegex(ValueError, "KV layer counts differ"):
            compare_pair(base, dict(base, v=[]))          # v shorter than k
        with self.assertRaisesRegex(ValueError, "KV layer counts differ"):
            compare_pair(dict(base, k=[]), base)          # v longer than k
        # within one side, with the cross-side lengths equal: the old code
        # zipped the shorter list and reported kv_equal_bitwise True
        k_longer = dict(base, k=[base["k"][0], base["k"][0]], v=[base["v"][0]])
        with self.assertRaisesRegex(ValueError, "KV layer counts differ"):
            compare_pair(k_longer, k_longer)
        v_longer = dict(base, k=[base["k"][0]], v=[base["v"][0], base["v"][0]])
        with self.assertRaisesRegex(ValueError, "KV layer counts differ"):
            compare_pair(v_longer, v_longer)
        with self.assertRaisesRegex(ValueError, "layer 0: KV shapes differ"):
            compare_pair(base, dict(base, k=[torch.zeros(2, 4)]))
        with self.assertRaisesRegex(ValueError, "logits shapes differ"):
            compare_pair(base, dict(base, logits=torch.zeros(4)))

    def test_compare_on_tiny_model(self):
        m = make_model(seed=3)
        rec = compare_procedures(BlendEngine(m), _Tok(), self.EX, 0)
        pairs = rec["pairs"]
        self.assertEqual(list(pairs),
                         ["prophetkv_p1_vs_full", "prophetkv_p0_vs_naive",
                          "cacheblend_r1_vs_full", "full_vs_plain"])
        self.assertEqual((rec["C"], rec["Q"], rec["n_layers"], rec["dtype"]),
                         (36, 12, 3, "torch.float32"))
        # p=1 and cacheblend(ratio=1) are bitwise the full prefill on the tiny
        # float32 model; p=0 equals naive to float32 rounding (the dense
        # float32-score Stage I path vs the masked SDPA path, 1.2e-7 here)
        for name, sel in (("prophetkv_p1_vs_full", 36), ("cacheblend_r1_vs_full", 36)):
            c = pairs[name]
            self.assertTrue(c["logits_equal_bitwise"], name)
            self.assertTrue(c["kv_equal_bitwise"], name)
            self.assertEqual(c["selected_a"], sel, name)
            self.assertTrue(c["selected_a_is_all_context"], name)
        self.assertTrue(pairs["full_vs_plain"]["logits_equal_bitwise"])
        self.assertTrue(pairs["full_vs_plain"]["kv_equal_bitwise"])
        c = pairs["prophetkv_p0_vs_naive"]
        self.assertEqual(c["selected_a"], 0)
        # float32 rounding (the FINDINGS quote: 1.2e-7 on the dev machine);
        # a bound rather than an exact ulp, since CI installs an unpinned
        # CPU torch whose SDPA build may round differently
        self.assertLessEqual(c["logits_max_abs_diff"], 1e-6)
        self.assertLess(max(c["k_max_abs_diff"], c["v_max_abs_diff"]), 1e-5)
        self.assertTrue(c["top1_equal"])

    def test_stored_gpu_check(self):
        d = json.loads((RES / "engine_invariants_example0.json").read_text())
        self.assertEqual(d["device"], "cuda")
        self.assertEqual(d["gpu"], "NVIDIA GeForce RTX 5080 Laptop GPU")
        self.assertRegex(d["timestamp"], r"^\d{4}-\d\d-\d\dT\d\d:\d\d:\d\d[+-]\d\d:\d\d$")
        self.assertEqual(len(d["loadavg"]), 3)
        self.assertTrue(all(isinstance(x, float) for x in d["loadavg"]))
        self.assertEqual([r["model"] for r in d["runs"]],
                         ["Qwen/Qwen2.5-0.5B-Instruct", "Qwen/Qwen2.5-1.5B-Instruct",
                          "Qwen/Qwen2.5-3B-Instruct"])
        for r in d["runs"]:
            self.assertEqual((r["C"], r["Q"], r["dtype"], r["attn_implementation"], r["index"]),
                             (6005, 45, "torch.bfloat16", "sdpa", 0), r["model"])
            self.assertEqual(r["n_layers"], {"Qwen/Qwen2.5-0.5B-Instruct": 24,
                                             "Qwen/Qwen2.5-1.5B-Instruct": 28,
                                             "Qwen/Qwen2.5-3B-Instruct": 36}[r["model"]])
            self.assertEqual((r["stage1_attention"], r["masked_attention"],
                              r["cudnn_masked_after"]), ("dense", "auto", True))
            p = r["pairs"]
            # p = 1 (every context token recomputed) and full vs a plain HF
            # forward are bit-identical at bfloat16 on the GPU (logits and KV)
            for name in ("prophetkv_p1_vs_full", "full_vs_plain"):
                self.assertTrue(p[name]["logits_equal_bitwise"], (r["model"], name))
                self.assertTrue(p[name]["kv_equal_bitwise"], (r["model"], name))
            self.assertTrue(p["prophetkv_p1_vs_full"]["selected_a_is_all_context"])
            self.assertTrue(p["cacheblend_r1_vs_full"]["selected_a_is_all_context"])
            self.assertEqual(p["prophetkv_p1_vs_full"]["selected_a"], 6005)
            self.assertEqual(p["prophetkv_p0_vs_naive"]["selected_a"], 0)
            self.assertEqual(p["cacheblend_r1_vs_full"]["selected_a"], 6005)
            # the two pairs that do not share one attention op with their
            # reference agree only to bf16 kernel rounding (top-1 checked below)
            self.assertFalse(p["prophetkv_p0_vs_naive"]["logits_equal_bitwise"])
            self.assertFalse(p["cacheblend_r1_vs_full"]["logits_equal_bitwise"])
            self.assertEqual(p["cacheblend_r1_vs_full"]["top1_equal"], True)
            self.assertEqual(sorted(r["kernel_check"]), ["cudnn", "default"])
        p0 = {r["model"]: r["pairs"]["prophetkv_p0_vs_naive"] for r in d["runs"]}
        # top-1: equal (1374 both) on 1.5B and 3B, different on 0.5B
        for m in ("Qwen/Qwen2.5-1.5B-Instruct", "Qwen/Qwen2.5-3B-Instruct"):
            self.assertTrue(p0[m]["top1_equal"], m)
            self.assertEqual((p0[m]["top1_a"], p0[m]["top1_b"]), (1374, 1374), m)
        self.assertFalse(p0["Qwen/Qwen2.5-0.5B-Instruct"]["top1_equal"])
        self.assertEqual((p0["Qwen/Qwen2.5-0.5B-Instruct"]["top1_a"],
                          p0["Qwen/Qwen2.5-0.5B-Instruct"]["top1_b"]), (27729, 279))

    def test_stored_gpu_check_matches_findings(self):
        d = json.loads((RES / "engine_invariants_example0.json").read_text())
        text = " ".join((ROOT / "docs" / "FINDINGS.md").read_text().split())
        order = ["Qwen/Qwen2.5-0.5B-Instruct", "Qwen/Qwen2.5-1.5B-Instruct",
                 "Qwen/Qwen2.5-3B-Instruct"]
        runs = {r["model"]: r for r in d["runs"]}

        def f(x):
            # up to 4 decimals, keeping one decimal for whole values (1.0, 0.0)
            out = f"{x:.4f}".rstrip("0")
            return out + "0" if out.endswith(".") else out

        # session provenance and model facts quoted from the JSON
        r0 = runs[order[0]]
        self.assertIn(
            f"{d['gpu']}, torch {d['torch']}, transformers {d['transformers']}, `timestamp` "
            f"{d['timestamp']}, loadavg {d['loadavg']}, `stage1_attention` "
            f"{r0['stage1_attention']}):", text)
        self.assertIn("bit-identical on all three too (`full_vs_plain` in the same JSON; "
                      "the `bench/full_vs_hf.py` result)", text)
        self.assertIn("6,005 rows selected (the selection is exactly 0..6,004)", text)
        for m in order:
            self.assertTrue(runs[m]["pairs"]["prophetkv_p1_vs_full"]["selected_a_is_all_context"])
            self.assertTrue(runs[m]["pairs"]["full_vs_plain"]["kv_equal_bitwise"])

        # every quoted number is rebuilt from the JSON
        p0 = [runs[m]["pairs"]["prophetkv_p0_vs_naive"] for m in order]
        cb = [runs[m]["pairs"]["cacheblend_r1_vs_full"] for m in order]
        self.assertIn(
            "max |\u0394logits| " + " / ".join(f(c["logits_max_abs_diff"]) for c in p0)
            + " and max |\u0394K| / |\u0394V| "
            + f"{f(p0[0]['k_max_abs_diff'])} / {f(p0[0]['v_max_abs_diff'])} (0.5B), "
            + f"{f(p0[1]['k_max_abs_diff'])} / {f(p0[1]['v_max_abs_diff'])} (1.5B), "
            + f"{f(p0[2]['k_max_abs_diff'])} / {f(p0[2]['v_max_abs_diff'])} (3B)", text)
        self.assertTrue(p0[1]["top1_equal"] and p0[1]["top1_b"] == p0[1]["top1_a"])
        self.assertTrue(p0[2]["top1_equal"] and p0[2]["top1_b"] == p0[2]["top1_a"] == 1374)
        self.assertFalse(p0[0]["top1_equal"])
        self.assertIn(
            f"top-1 equal on 1.5B and 3B ({p0[1]['top1_a']}) and different on 0.5B "
            f"(prophetkv(p=0) {p0[0]['top1_a']}, naive {p0[0]['top1_b']})", text)
        self.assertIn(
            "max |\u0394logits| " + " / ".join(f(c["logits_max_abs_diff"]) for c in cb)
            + "; max |\u0394K| " + " / ".join(f(c["k_max_abs_diff"]) for c in cb)
            + " and max |\u0394V| " + " / ".join(f(c["v_max_abs_diff"]) for c in cb)
            + "; top-1 equal on all three ("
            + " / ".join(str(c["top1_a"]) for c in cb) + ")", text)

        # the auto run equals the kernel the row-adaptive rule selects for its
        # 45 rows (0.5B default; 1.5B / 3B cuDNN) and cuDNN at the 6,050-row
        # check layer; the forced runs are quoted per model
        for i, m in enumerate(order):
            kc = runs[m]["kernel_check"]
            p0_auto = p0[i]["logits_max_abs_diff"]
            cb_auto = cb[i]["logits_max_abs_diff"]
            self.assertTrue(runs[m]["cudnn_masked_after"])
            self.assertIsNone(kc["default"]["cudnn_masked"])
            self.assertTrue(kc["cudnn"]["cudnn_masked"])
            self.assertEqual(p0_auto, kc["default"]["prophetkv_p0_vs_naive"]["logits_max_abs_diff"]
                             if i == 0 else kc["cudnn"]["prophetkv_p0_vs_naive"]["logits_max_abs_diff"])
            self.assertEqual(cb_auto, kc["cudnn"]["cacheblend_r1_vs_full"]["logits_max_abs_diff"])
        self.assertIn(
            "`default` 0.5869 (top-1 still different), `cudnn` 0.5 (top-1 both 279) at 0.5B; "
            "1.5B 0.3125 / 0.2949; 3B 0.3125 / 0.3984", text)
        self.assertIn(
            "0.5B default 0.6875, cudnn 0.8281; 1.5B 0.3125 / 0.2812; 3B 0.4375 / 0.375", text)
        kc05 = runs[order[0]]["kernel_check"]
        kd = kc05["default"]["prophetkv_p0_vs_naive"]
        self.assertEqual((kd["top1_equal"], kd["top1_a"], kd["top1_b"]), (False, 27729, 279))
        self.assertEqual(f(kc05["default"]["prophetkv_p0_vs_naive"]["logits_max_abs_diff"]), "0.5869")
        self.assertEqual(f(kc05["cudnn"]["prophetkv_p0_vs_naive"]["logits_max_abs_diff"]), "0.5")
        self.assertEqual(kc05["cudnn"]["prophetkv_p0_vs_naive"]["top1_a"], 279)
        self.assertEqual(kc05["cudnn"]["prophetkv_p0_vs_naive"]["top1_b"], 279)
        self.assertEqual(
            [f(runs[m]["kernel_check"][o]["prophetkv_p0_vs_naive"]["logits_max_abs_diff"])
             for m in order[1:] for o in ("default", "cudnn")],
            ["0.3125", "0.2949", "0.3125", "0.3984"])
        self.assertEqual(
            [f(runs[m]["kernel_check"][o]["cacheblend_r1_vs_full"]["logits_max_abs_diff"])
             for m in order for o in ("default", "cudnn")],
            ["0.6875", "0.8281", "0.3125", "0.2812", "0.4375", "0.375"])


if __name__ == "__main__":
    unittest.main()
