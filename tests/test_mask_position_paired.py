"""CPU tests for bench/mask_position_paired.py (paired p-curve steps)."""

import contextlib
import io
import json
import pathlib
import tempfile
import unittest

MODELS = ["Qwen/Qwen2.5-0.5B-Instruct", "Qwen/Qwen2.5-1.5B-Instruct"]


def _values(tag, layout, rule, pk, i):
    step = {"0.02": 0.0, "0.05": 0.01 * ((i % 4) + 1), "0.1": 0.02 * ((i % 4) + 1),
            "0.2": 0.03 * ((i % 3) + 1)}[pk]
    base = (0.5 + 0.001 * i + (0.01 if tag == "1.5B" else 0.0)
            + (0.005 if layout == "chat" else 0.0) + (0.002 if rule == "cacheblend" else 0.0))
    return round(base + step, 6)


def _doc(start, n, values=_values, **kw):
    from bench.masked_attn_scaling import model_tag
    p = kw.get("p", (0.02, 0.05, 0.2))
    layouts = kw.get("layouts", ("raw", "chat"))
    rules = kw.get("rules", ("prophetkv", "cacheblend"))
    models = kw.get("models", tuple(MODELS))
    doc = {"tool": "bench/mask_position.py", "torch": kw.get("torch", "2.12.1+cu130"),
           "gpu": kw.get("gpu", "NVIDIA GeForce RTX 5080 Laptop GPU"),
           "dataset": kw.get("dataset", "../ref/cacheblend-ref/inputs/musique_s.json"),
           "n": n, "start": start, "p": list(p), "layouts": list(layouts),
           "check_layer": 1, "rules": list(rules), "models": {}}
    for m in models:
        tag = model_tag(m)
        exs = []
        for layout in layouts:
            for i in range(start, start + n):
                picks = {rule: {f"{pk:g}": {"rel_pos": values(tag, layout, rule, f"{pk:g}", i)}
                                for pk in p} for rule in rules}
                exs.append({"index": i, "layout": layout, "C": 100, "Q": 4, "picks": picks})
        doc["models"][tag] = {"model": m, "num_layers": 24, "examples": exs, "summary": {}}
    return doc


class TestMaskPositionPairedCli(unittest.TestCase):
    def test_defaults(self):
        from bench.mask_position_paired import parse_args
        a = parse_args(["--samples", "Musique=a.json,b.json"])
        self.assertEqual(a.models, "Qwen/Qwen2.5-0.5B-Instruct,"
                                   "Qwen/Qwen2.5-1.5B-Instruct,"
                                   "Qwen/Qwen2.5-3B-Instruct")
        self.assertEqual((a.pairs, a.n_boot, a.seed, a.out),
                         ("0.02>0.05,0.05>0.1,0.1>0.2", 2000, 0, ""))

    def test_overrides(self):
        from bench.mask_position_paired import parse_args
        a = parse_args(["--models", "Qwen/Qwen2.5-0.5B-Instruct", "--samples", "A=x.json",
                        "B=y.json,z.json", "--pairs", "0.02>0.2", "--n-boot", "50",
                        "--seed", "3", "--out", "o.json"])
        self.assertEqual((a.models, a.samples, a.pairs, a.n_boot, a.seed, a.out),
                         ("Qwen/Qwen2.5-0.5B-Instruct", ["A=x.json", "B=y.json,z.json"],
                          "0.02>0.2", 50, 3, "o.json"))

    def test_invalid_arguments_exit(self):
        from bench.mask_position_paired import parse_args
        for bad in ([], ["--samples", "noequals"], ["--samples", "=a.json"],
                    ["--samples", "A="], ["--samples", "A= , "],
                    ["--samples", "A=a.json", "A=b.json"],
                    ["--samples", "A=a.json", "--pairs", "0.05>0.02"],
                    ["--samples", "A=a.json", "--pairs", "0.02>0.02"],
                    ["--samples", "A=a.json", "--pairs", "0.02-0.05"],
                    ["--samples", "A=a.json", "--pairs", "x>0.05"],
                    ["--samples", "A=a.json", "--pairs", "1>2"],
                    ["--samples", "A=a.json", "--pairs", "0.02>0.05,0.02>0.05"],
                    ["--samples", "A=a.json", "--pairs", ""],
                    ["--samples", "A=a.json", "--models", ""],
                    ["--samples", "A=a.json", "--models", ", ,"],
                    ["--samples", "A=a.json",
                     "--models", "Qwen/Qwen2.5-0.5B-Instruct,Qwen/Qwen2.5-0.5B"],
                    ["--samples", "A=a.json", "--n-boot", "0"]):
            with contextlib.redirect_stderr(io.StringIO()):
                with self.assertRaises(SystemExit) as cm:
                    parse_args(bad)
            self.assertEqual(cm.exception.code, 2, bad)


class TestMergeAndPairedStep(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.dir = pathlib.Path(self.tmp.name)

    def tearDown(self):
        self.tmp.cleanup()

    def _write(self, name, doc):
        p = self.dir / name
        p.write_text(json.dumps(doc))
        return str(p)

    def test_merge_files_and_paired_step(self):
        from bench.stats import compare
        from bench.mask_position_paired import merge_files, paired_step
        pa = self._write("a.json", _doc(0, 2))
        pb = self._write("b.json", _doc(2, 2))
        ds = merge_files([pa, pb], MODELS, [("0.02", "0.05")])
        self.assertEqual((ds["n"], ds["start"], ds["layouts"], ds["rules"]), (4, 0, ["raw", "chat"], ["prophetkv", "cacheblend"]))
        self.assertEqual([(f["n"], f["start"], f["indices"]) for f in ds["files"]],
                         [(2, 0, [0, 1]), (2, 2, [2, 3])])
        recs = ds["examples"]["0.5B"]
        self.assertEqual([(r["layout"], r["index"], r["file"]) for r in recs],
                         [("raw", 0, 0), ("raw", 1, 0), ("raw", 2, 1), ("raw", 3, 1),
                          ("chat", 0, 0), ("chat", 1, 0), ("chat", 2, 1), ("chat", 3, 1)])
        self.assertEqual((recs[0]["C"], recs[0]["Q"]), (100, 4))
        self.assertEqual(recs[0]["picks"]["prophetkv"]["0.02"]["rel_pos"], _values("0.5B", "raw", "prophetkv", "0.02", 0))
        raw = [r for r in recs if r["layout"] == "raw"]
        a = [r["picks"]["prophetkv"]["0.02"]["rel_pos"] for r in raw]
        b = [r["picks"]["prophetkv"]["0.05"]["rel_pos"] for r in raw]
        got = paired_step(raw, "prophetkv", "0.02", "0.05", n_boot=100)
        self.assertEqual(got, compare(b, a, n_boot=100))
        self.assertGreater(got["mean"], 0)  # later p minus earlier p

    def test_merge_files_rejects_bad_input(self):
        from bench.mask_position_paired import merge_files
        pa = self._write("a.json", _doc(0, 2))
        cases = [
            ([pa, self._write("ov.json", _doc(1, 2))], [("0.02", "0.05")], "share"),
            ([pa, self._write("gap.json", _doc(3, 2))], [("0.02", "0.05")], "contiguous"),
            ([pa, self._write("p.json", _doc(2, 2, p=(0.02, 0.1, 0.2)))], [("0.02", "0.05")], "disagree on 'p'"),
            ([pa, self._write("torch.json", _doc(2, 2, torch="2.11"))], [("0.02", "0.05")], "disagree on 'torch'"),
            ([pa, self._write("ds.json", _doc(2, 2, dataset="../ref/x_s.json"))], [("0.02", "0.05")], "disagree on 'dataset'"),
            ([pa, self._write("m.json", _doc(2, 2, models=("Qwen/Qwen2.5-0.5B-Instruct",)))], [("0.02", "0.05")], "models"),
            ([pa], [("0.02", "0.1")], "not in the files"),
        ]
        for paths, pairs, msg in cases:
            with self.assertRaises(ValueError) as cm:
                merge_files(paths, MODELS, pairs)
            self.assertIn(msg, str(cm.exception))
        # a model name that does not match its tag
        bad_model = _doc(0, 2)
        bad_model["models"]["0.5B"]["model"] = "Qwen/Qwen2.5-7B-Instruct"
        pb = self._write("bm.json", bad_model)
        with self.assertRaises(ValueError) as cm:
            merge_files([pb], MODELS, [("0.02", "0.05")])
        self.assertIn("model for 0.5B", str(cm.exception))
        # C/Q disagree across models for the same example
        bad_c = _doc(0, 2)
        for e in bad_c["models"]["1.5B"]["examples"]:
            if e["layout"] == "raw" and e["index"] == 1:
                e["C"] = 101
        pc = self._write("bc.json", bad_c)
        with self.assertRaises(ValueError) as cm:
            merge_files([pc], MODELS, [("0.02", "0.05")])
        self.assertIn("C/Q", str(cm.exception))
        # duplicate example index in one file
        dup = _doc(0, 2)
        dup["models"]["0.5B"]["examples"].append(dict(dup["models"]["0.5B"]["examples"][0]))
        pd = self._write("dup.json", dup)
        with self.assertRaises(ValueError) as cm:
            merge_files([pd], MODELS, [("0.02", "0.05")])
        self.assertIn("not every (layout, index)", str(cm.exception))
        # n does not match the distinct indices
        bad_n = _doc(0, 2)
        bad_n["n"] = 3
        pn = self._write("bn.json", bad_n)
        with self.assertRaises(ValueError) as cm:
            merge_files([pn], MODELS, [("0.02", "0.05")])
        self.assertIn("distinct example indices", str(cm.exception))


class TestAnalyze(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.dir = pathlib.Path(self.tmp.name)

    def tearDown(self):
        self.tmp.cleanup()

    def _write(self, name, doc):
        p = self.dir / name
        p.write_text(json.dumps(doc))
        return str(p)

    def test_analyze_structure_and_holm(self):
        from bench.stats import holm
        from bench.mask_position_paired import analyze
        pa = self._write("a.json", _doc(0, 2))
        pb = self._write("b.json", _doc(2, 2))
        pairs = [("0.02", "0.05"), ("0.05", "0.2")]
        res = analyze([("Musique", [pa, pb]), ("WikiMQA", [pa, pb])], MODELS, pairs, n_boot=100, seed=0)
        self.assertEqual(res["tool"], "bench/mask_position_paired.py")
        self.assertEqual(res["pairs"], ["0.02>0.05", "0.05>0.2"])
        self.assertEqual(res["models"], {"0.5B": MODELS[0], "1.5B": MODELS[1]})
        self.assertEqual(sorted(res["datasets"]), ["Musique", "WikiMQA"])
        for label in ("Musique", "WikiMQA"):
            ds = res["datasets"][label]
            self.assertEqual((ds["n"], ds["start"], ds["layouts"], ds["rules"]),
                             (4, 0, ["raw", "chat"], ["prophetkv", "cacheblend"]))
            self.assertEqual([f["indices"] for f in ds["files"]], [[0, 1], [2, 3]])
            for tag in ("0.5B", "1.5B"):
                for ly in ("raw", "chat"):
                    for rule in ("prophetkv", "cacheblend"):
                        for pk in ("0.02>0.05", "0.05>0.2"):
                            cell = ds["cells"][tag][ly][rule][pk]
                            pooled = cell["pooled"]
                            self.assertEqual(pooled["n"], 4)
                            self.assertEqual(pooled["wins"] + pooled["losses"] + pooled["ties"], 4)
                            self.assertEqual([b["path"] for b in cell["by_file"]], [pa, pb])
                            self.assertEqual([b["n"] for b in cell["by_file"]], [2, 2])
                            self.assertEqual([b["indices"] for b in cell["by_file"]], [[0, 1], [2, 3]])
        # Holm over the 8 cells of each (rule, step) family: both datasets x 2 models x 2 layouts
        for rule in ("prophetkv", "cacheblend"):
            for pk in ("0.02>0.05", "0.05>0.2"):
                keys = [(label, tag, ly) for label in ("Musique", "WikiMQA")
                        for tag in ("0.5B", "1.5B") for ly in ("raw", "chat")]
                ps = [res["datasets"][l]["cells"][t][ly][rule][pk]["pooled"]["p"] for l, t, ly in keys]
                adj = holm(ps)
                got = [res["datasets"][l]["cells"][t][ly][rule][pk]["pooled"]["holm_p"] for l, t, ly in keys]
                self.assertEqual(got, adj)

    def test_main_writes_json_and_summary(self):
        from bench.mask_position_paired import main
        pa = self._write("a.json", _doc(0, 2))
        pb = self._write("b.json", _doc(2, 2))
        out = str(self.dir / "sub" / "out.json")
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            rc = main(["--models", ",".join(MODELS), "--samples", f"Musique={pa},{pb}",
                       "--pairs", "0.02>0.05", "--n-boot", "50", "--out", out])
        self.assertEqual(rc, 0)
        txt = buf.getvalue()
        self.assertIn("== Musique: n = 4 (indices 0..3), 2 files", txt)
        self.assertIn("wrote", txt)
        self.assertIn("0.02>0.05: p < 0.05 in", txt)
        self.assertIn("prophetkv", txt)
        saved = json.loads(pathlib.Path(out).read_text())
        self.assertEqual(saved["pairs"], ["0.02>0.05"])
        self.assertEqual(saved["n_boot"], 50)
        from bench.stats import holm
        cells = saved["datasets"]["Musique"]["cells"]
        keys = [(t, ly) for t in ("0.5B", "1.5B") for ly in ("raw", "chat")]
        ps = [cells[t][ly]["prophetkv"]["0.02>0.05"]["pooled"]["p"] for t, ly in keys]
        got = [cells[t][ly]["prophetkv"]["0.02>0.05"]["pooled"]["holm_p"] for t, ly in keys]
        self.assertEqual(got, holm(ps))


if __name__ == "__main__":
    unittest.main()
