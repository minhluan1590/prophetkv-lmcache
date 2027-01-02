"""CPU tests for integration/lmcache/prophetkv_runner_step.py: the P3e
runner-side sketch for the ProphetKV Stage II row-subset step (anchors
against ref/vllm, the stock slot rule, the row-subset step fields, the
sampler-row replacement)."""

import pathlib
import random
import tempfile
import unittest

from integration.lmcache import prophetkv_vllm_patch as patch
from integration.lmcache.prophetkv_runner_step import (
    ANCHORS,
    MODEL_RUNNER_PY,
    RunnerAnchor,
    apply_replacement,
    select_sample_hidden_states,
    stage1_logits_row,
    stage2_step_fields,
    stage2_step_plan,
    stock_slot,
    verify_anchors,
)

ROOT = pathlib.Path(__file__).resolve().parents[1]
REF_VLLM = ROOT.parent / "ref" / "vllm"  # vendored vLLM main 145e89d (not in git)
HAVE_REF = (REF_VLLM / MODEL_RUNNER_PY).is_file()


class TestAnchors(unittest.TestCase):
    def test_anchor_table(self):
        self.assertEqual(len(ANCHORS), 25)
        self.assertEqual(len({a.name for a in ANCHORS}), len(ANCHORS))
        self.assertEqual(len({a.file for a in ANCHORS}), 6)
        # per-file counts (README / DESIGN §12: 25 anchors in 6 files)
        per_file = {}
        for a in ANCHORS:
            per_file[a.file] = per_file.get(a.file, 0) + 1
        self.assertEqual(per_file, {
            "vllm/v1/core/sched/scheduler.py": 2,
            "vllm/v1/worker/gpu/model_runner.py": 14,
            "vllm/v1/worker/gpu/input_batch.py": 2,
            "vllm/v1/worker/gpu/block_table.py": 4,
            "vllm/v1/worker/gpu/attn_utils.py": 2,
            "vllm/v1/worker/gpu/model_states/interface.py": 1,
        })
        for a in ANCHORS:
            self.assertIsInstance(a, RunnerAnchor)
            self.assertTrue(a.text and a.text == a.text.strip(), a.name)
            self.assertTrue(a.role, a.name)
            self.assertGreaterEqual(a.line, 1, a.name)
            self.assertTrue(a.file.startswith("vllm/") and a.file.endswith(".py"), a.name)
        names = {a.name for a in ANCHORS}
        for required in ("sched-matched-prefix", "sched-advance-computed",
                         "runner-execute-model", "runner-logits-indices",
                         "ibatch-logits-start", "bt-slot-kernel-slot",
                         "runner-finish-forward", "runner-execute-state",
                         "runner-select-hidden", "states-select-hidden"):
            self.assertIn(required, names)
        # the two modules' anchors share no name
        self.assertFalse(names & {a.name for a in patch.ANCHORS})

    def test_verify_anchors_on_a_fake_tree(self):
        with tempfile.TemporaryDirectory() as td:
            root = pathlib.Path(td)
            (root / "vllm").mkdir()
            (root / "vllm" / "x.py").write_text("a = 1\nb = 2\nc = 3\n")
            good = [RunnerAnchor("ok", "vllm/x.py", 2, "b = 2", "r")]
            self.assertEqual(verify_anchors(root, good), [])
            wrong = [RunnerAnchor("w", "vllm/x.py", 1, "b = 2", "r")]
            self.assertTrue(any("is 'a = 1'" in p for p in verify_anchors(root, wrong)))
            missing = [RunnerAnchor("m", "vllm/y.py", 1, "b = 2", "r")]
            self.assertTrue(any("missing file" in p for p in verify_anchors(root, missing)))

    @unittest.skipUnless(HAVE_REF, "vendored vLLM tree not present (ref/ is not in git)")
    def test_anchors_match_the_vendored_tree(self):
        self.assertEqual(verify_anchors(REF_VLLM), [])

    @unittest.skipUnless(HAVE_REF, "vendored vLLM tree not present (ref/ is not in git)")
    def test_call_order_in_the_runner(self):
        # the sketch's order: execute_model -> prepare_inputs -> prepare_attn ->
        # model_state.prepare_attn -> set_forward_context -> model call ->
        # finish_forward -> ExecuteModelState -> sample_tokens
        by_name = {a.name: a for a in ANCHORS}
        lines = (REF_VLLM / MODEL_RUNNER_PY).read_text().splitlines()
        order = ["runner-execute-model", "runner-prepare-inputs-call",
                 "runner-prepare-attn-call", "runner-model-state-attn",
                 "runner-set-forward-context", "runner-model-call",
                 "runner-finish-forward", "runner-execute-state",
                 "runner-sample-tokens"]
        positions = [by_name[n].line for n in order]
        self.assertEqual(positions, sorted(set(positions)))  # strictly increasing
        for n in order:
            a = by_name[n]
            self.assertEqual(lines[a.line - 1].strip(), a.text)
        # sample_tokens' body calls self.sample( (runner-sample, the def line)
        tok_idx = by_name["runner-sample-tokens"].line - 1
        end = next(k for k in range(tok_idx + 1, len(lines))
                   if lines[k].startswith("    def ") or lines[k].startswith("    async def "))
        self.assertTrue(any("self.sample(" in ln for ln in lines[tok_idx:end]))
        # the sampled row comes from hidden_states[input_batch.logits_indices]
        st = next(a for a in ANCHORS if a.name == "states-select-hidden")
        self.assertIn("hidden_states[input_batch.logits_indices]", st.text)


class TestStockSlot(unittest.TestCase):
    def test_known_values(self):
        self.assertEqual(stock_slot(0, [5], 16), 80)
        self.assertEqual(stock_slot(15, [5], 16), 95)
        self.assertEqual(stock_slot(16, [5, 9], 16), 144)
        self.assertEqual(stock_slot(20, list(range(10, 20)), 16), 180)

    def test_matches_slot_of(self):
        rng = random.Random(3)
        for _ in range(50):
            bs = rng.choice([4, 16, 64])
            tbl = rng.sample(range(1, 500), 12)
            for p in range(bs * 12):
                self.assertEqual(stock_slot(p, tbl, bs), patch.slot_of(p, tbl, bs))

    def test_bad_arguments(self):
        for args in [(-1, [5], 16), (True, [5], 16), (0, None, 16), (0, "ab", 16),
                     (0, [5], 0), (0, [5], True), (32, [5, 9], 16), (0, [-1], 16)]:
            with self.assertRaises(ValueError, msg=repr(args)):
                stock_slot(*args)


class TestStage2StepFields(unittest.TestCase):
    TBL = list(range(10, 20))

    def test_example(self):
        f = stage2_step_fields([1, 2, 3, 7, 12], 16, 5, self.TBL, 16)
        self.assertEqual(f["num_reqs"], 4)
        self.assertEqual(f["num_tokens"], 10)
        self.assertEqual(f["query_start_loc"], [0, 3, 4, 5, 10])
        self.assertEqual(f["query_start_loc_np"], [0, 3, 4, 5, 10])
        self.assertEqual(f["seq_lens"], [4, 8, 13, 21])
        self.assertEqual(f["num_scheduled_tokens"], [3, 1, 1, 5])
        self.assertEqual(f["positions"], [1, 2, 3, 7, 12, 16, 17, 18, 19, 20])
        self.assertEqual(f["slot_mapping"],
                         [161, 162, 163, 167, 172, 176, 177, 178, 179, 180])
        self.assertEqual(f["logits_indices"], [9])
        self.assertEqual(f["block_table_rows"], [tuple(self.TBL)] * 4)

    def test_consistent_with_stage2_metadata(self):
        rng = random.Random(11)
        for _ in range(20):
            c, q = rng.choice([(16, 5), (64, 9), (100, 4)])
            sel = sorted(rng.sample(range(c), rng.randrange(0, c + 1)))
            tbl = list(range(3, 3 + (c + q + 15) // 16))
            m = patch.stage2_metadata(sel, c, q, tbl, 16)
            f = stage2_step_fields(sel, c, q, tbl, 16)
            # every stage2_metadata key is kept (num_computed_tokens included)
            for k in m:
                self.assertEqual(f[k], m[k], k)
            self.assertEqual(f["positions"], m["positions"])
            self.assertEqual(f["slot_mapping"], m["slot_mapping"])
            self.assertEqual(f["seq_lens"], m["seq_lens"])
            self.assertEqual(f["query_start_loc"], m["query_start_loc"])
            self.assertEqual(f["num_reqs"], m["num_reqs"])
            self.assertEqual(f["num_tokens"], m["num_tokens"])
            self.assertEqual(f["num_scheduled_tokens"], [r.q_len for r in m["runs"]])
            self.assertEqual(f["logits_indices"], [m["logits_row"]])
            self.assertEqual(sum(f["num_scheduled_tokens"]), f["num_tokens"])
            self.assertEqual(f["query_start_loc"][-1], f["num_tokens"])
            self.assertEqual(f["logits_indices"][0], f["num_tokens"] - 1)

    def test_generator_selected(self):
        f = stage2_step_fields((x for x in [1, 2, 3, 7, 12]), 16, 5, self.TBL, 16)
        self.assertEqual(f["num_tokens"], 10)
        self.assertEqual(f["logits_indices"], [9])

    def test_generator_block_table(self):
        # block_table is listed once here (it is not consumed twice)
        f = stage2_step_fields([1, 2, 3, 7, 12], 16, 5,
                               (x for x in self.TBL), 16)
        self.assertEqual(f["num_tokens"], 10)
        self.assertEqual(f["slot_mapping"][0], 161)
        self.assertEqual(f["block_table_rows"], [tuple(self.TBL)] * 4)

    def test_glimmer_sizes(self):
        c, q = 5120, 45
        sel = list(range(0, 2048, 2))  # 1,024 isolated indices
        f = stage2_step_fields(sel, c, q, list(range(1000, 1400)), 16)
        self.assertEqual(f["num_reqs"], 1025)
        self.assertEqual(f["num_tokens"], 1069)
        self.assertEqual(f["logits_indices"], [1068])
        self.assertEqual(f["positions"][1068], 5164)
        self.assertEqual(f["query_start_loc"][-1], 1069)
        self.assertEqual(max(f["num_scheduled_tokens"]), 45)


class TestStage1LogitsRow(unittest.TestCase):
    def test_three_requests(self):
        qsl = [0, 5, 10, 12]
        self.assertEqual(stage1_logits_row(qsl, 0, 5), 4)
        self.assertEqual(stage1_logits_row(qsl, 1, 5), 9)
        self.assertEqual(stage1_logits_row(qsl, 2, 2), 11)

    def test_bad_arguments(self):
        with self.assertRaises(ValueError):
            stage1_logits_row([0, 5, 10], 0, 4)      # request owns 5 rows, not 4
        with self.assertRaises(ValueError):
            stage1_logits_row([0], 0, 5)              # fewer than two offsets
        with self.assertRaises(ValueError):
            stage1_logits_row([0, 5, 4], 0, 5)        # decreasing
        with self.assertRaises(ValueError):
            stage1_logits_row([0, -1], 0, 1)          # negative
        for bad_index in (-1, 3, True, 1.0, "1"):
            with self.assertRaises(ValueError, msg=repr(bad_index)):
                stage1_logits_row([0, 5, 10, 12], bad_index, 5)
        for bad_len in (0, -1, True, 1.5):
            with self.assertRaises(ValueError, msg=repr(bad_len)):
                stage1_logits_row([0, 5], 0, bad_len)


class TestSelectAndReplace(unittest.TestCase):
    def test_select_sample_hidden_states(self):
        hidden = list("abcdefghijkl")
        self.assertEqual(select_sample_hidden_states(hidden, [4, 9, 11]),
                         ["e", "j", "l"])
        for bad in (-1, 12, True, 1.5):
            with self.assertRaises(ValueError, msg=repr(bad)):
                select_sample_hidden_states(hidden, [bad])

    def test_apply_replacement(self):
        hidden = list("abcdefghijkl")
        plan = stage2_step_plan([0, 5, 10, 12], 1, [1, 2, 3, 7, 12], 16, 5,
                                list(range(10, 20)), 16)
        stage2_hidden = ["g%d" % i for i in range(plan["stage2"]["num_tokens"])]
        out = apply_replacement(hidden, plan, stage2_hidden)
        self.assertEqual(out[9], "g9")          # the replaced row
        self.assertEqual(out[:9] + out[10:], hidden[:9] + hidden[10:])
        self.assertEqual(hidden[9], "j")        # input not mutated
        self.assertEqual(select_sample_hidden_states(out, [4, 9, 11]),
                         ["e", "g9", "l"])
        # the request's other rows stay the Stage I hidden states
        self.assertEqual(out[5:9], list("fghi"))

    def test_bad_ranges(self):
        plan = {"replacement": (12, 0)}
        with self.assertRaises(ValueError):
            apply_replacement(list("abc"), plan, ["x"])
        plan = {"replacement": (0, 5)}
        with self.assertRaises(ValueError):
            apply_replacement(list("abc"), plan, ["x"])
        for bad in ((True, 0), (0, True), (0, 0.0), (False, 0)):
            with self.assertRaises(ValueError, msg=repr(bad)):
                apply_replacement(list("abc"), {"replacement": bad}, ["x"])


class TestStage2StepPlan(unittest.TestCase):
    TBL = list(range(10, 20))

    def test_example(self):
        plan = stage2_step_plan([0, 5, 10, 12], 1, [1, 2, 3, 7, 12], 16, 5,
                                self.TBL, 16)
        self.assertEqual(plan["stage1_rows"], (5, 9))
        self.assertEqual(plan["stage1_logits_row"], 9)
        self.assertEqual(plan["stage2_row"], 9)
        self.assertEqual(plan["sampled_position"], 20)
        self.assertEqual(plan["replacement"], (9, 9))
        self.assertEqual(plan["stage2"]["logits_indices"], [9])
        self.assertEqual(plan["stage2"]["positions"][9], 20)

    def test_random_requests_in_a_mixed_step(self):
        rng = random.Random(5)
        for _ in range(25):
            c, q = rng.choice([(16, 5), (64, 9), (40, 3)])
            # the flagged request owns Q rows; other requests in the step any length
            other = [rng.choice([1, 2, 3, 7]) for _ in range(rng.randrange(0, 3))]
            b = rng.randrange(len(other) + 1)
            lens = other[:b] + [q] + other[b:]
            qsl = [0]
            for n in lens:
                qsl.append(qsl[-1] + n)
            sel = sorted(rng.sample(range(c), rng.randrange(0, c + 1)))
            tbl = list(range(3, 3 + (c + q + 15) // 16))
            plan = stage2_step_plan(qsl, b, sel, c, q, tbl, 16)
            f = plan["stage2"]
            self.assertEqual(plan["stage1_logits_row"], qsl[b + 1] - 1)
            self.assertEqual(plan["stage1_rows"], (qsl[b], qsl[b + 1] - 1))
            self.assertEqual(f["logits_indices"], [f["num_tokens"] - 1])
            self.assertEqual(plan["stage2_row"], f["num_tokens"] - 1)
            self.assertEqual(f["positions"][plan["stage2_row"]], c + q - 1)
            self.assertEqual(plan["sampled_position"], c + q - 1)
            self.assertEqual(plan["replacement"],
                             (plan["stage1_logits_row"], plan["stage2_row"]))

    def test_request_split_across_chunks_is_refused(self):
        # the request owns only 3 rows in this step but Q = 5: not all its query
        # rows are in one chunk -> stage1_logits_row raises
        with self.assertRaises(ValueError):
            stage2_step_plan([0, 3], 0, [1, 2], 16, 5, self.TBL, 16)

    def test_glimmer_full_step(self):
        c, q = 5120, 45
        sel = list(range(0, 2048, 2))
        plan = stage2_step_plan([0, 45], 0, sel, c, q, list(range(1000, 1400)), 16)
        self.assertEqual(plan["stage1_logits_row"], 44)
        self.assertEqual(plan["stage2_row"], 1068)
        self.assertEqual(plan["sampled_position"], 5164)
        self.assertEqual(plan["stage2"]["num_tokens"], 1069)
        self.assertEqual(plan["stage2"]["num_reqs"], 1025)


if __name__ == "__main__":
    unittest.main()
