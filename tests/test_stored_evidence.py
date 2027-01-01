"""The claims in FINDINGS §4 that rest on stored artifacts stay checkable."""

import json
import math
import pathlib
import unittest

ROOT = pathlib.Path(__file__).resolve().parents[1]
RES = ROOT / "bench" / "results"


def _load(name):
    return json.loads((RES / name).read_text())


class TestStoredEvidence(unittest.TestCase):
    def _same_count(self, n3_name):
        new = _load(n3_name)["examples"]
        old = _load("musique_0.5b_n150_p02.json")["examples"][: len(new)]
        same = total = 0
        for a, b in zip(new, old):
            for m in ("full", "naive", "cacheblend", "prophetkv"):
                total += 1
                if a["modes"][m]["text"] == b["modes"][m]["text"] and \
                        a["modes"][m]["f1"] == b["modes"][m]["f1"]:
                    same += 1
        return same, total

    def test_lmhead_change_reproduced_first3_12_of_12(self):
        same, total = self._same_count("musique_0.5b_n3_p02_lmhead.json")
        self.assertEqual((same, total), (12, 12))

    def test_cudnn_change_reproduced_first3_10_of_12(self):
        same, total = self._same_count("musique_0.5b_n3_p02_cudnn.json")
        self.assertEqual((same, total), (10, 12))

    def test_attn_microbench_summary_matches_its_rows(self):
        d = _load("attn_microbench_0.5b.json")
        rows = d["first_call_sweep"]
        s = d["first_call_summary"]
        self.assertEqual(s["n"], len(rows))
        self.assertEqual(s["first_ms_min"], min(r["first_ms"] for r in rows))
        self.assertEqual(s["first_ms_max"], max(r["first_ms"] for r in rows))
        # cuDNN faster than default on the benchmark shape; deterministic
        self.assertLess(d["backends_ms"]["cudnn"], d["backends_ms"]["default"])
        self.assertTrue(d["agreement"]["cudnn_deterministic"])
        self.assertEqual(d["agreement"]["cudnn_max_abs_diff_two_calls"], 0.0)
        self.assertLess(d["agreement"]["cudnn_vs_default_max_abs_diff"], 0.002)
        # each new shape's first call is slower than the second call
        for r in rows:
            self.assertGreater(r["first_ms"], r["second_ms"])

    def test_first_token_probe_summary_matches_records(self):
        from bench.first_token_probe import summarize
        d = _load("first_token_1.5b_n150_p02.json")
        self.assertEqual(d["n"], len(d["examples"]))
        self.assertEqual(summarize(d["examples"]), d["summary"])
        for r in d["examples"]:
            for rec in r["modes"].values():
                self.assertEqual(rec["top1"], rec["topk_ids"][0])
                self.assertEqual(rec["top1_prob"], rec["topk_probs"][0])

    def test_first_token_crosscheck_counts(self):
        d = _load("first_token_1.5b_crosscheck.json")
        self.assertEqual({m: v["matched"] for m, v in d["modes"].items()},
                         {"full": 149, "naive": 150, "cacheblend": 140, "prophetkv": 145})
        for v in d["modes"].values():
            self.assertEqual(v["total"], 150)
        cls = {m: (v["decode_boundary"], v["tie"], v["other"]) for m, v in d["modes"].items()}
        self.assertEqual(cls, {"full": (1, 0, 0), "naive": (0, 0, 0),
                               "cacheblend": (3, 3, 4), "prophetkv": (2, 0, 3)})
        # same-engine crosscheck: 150/150 for every mode
        c = _load("first_token_1.5b_crosscheck_cudnn.json")
        self.assertEqual({m: v["matched"] for m, v in c["modes"].items()},
                         {"full": 150, "naive": 150, "cacheblend": 150, "prophetkv": 150})

    def test_first_token_probe_chat_summary_and_crosscheck(self):
        from bench.first_token_probe import summarize
        d = _load("first_token_1.5b_n150_p02_chat.json")
        self.assertEqual(d["layout"], "chat")
        self.assertEqual(d["n"], 150)
        self.assertEqual(summarize(d["examples"]), d["summary"])
        c = _load("first_token_1.5b_crosscheck_chat.json")
        self.assertEqual({m: v["matched"] for m, v in c["modes"].items()},
                         {"full": 145, "naive": 144, "cacheblend": 141, "prophetkv": 143})
        for v in c["modes"].values():
            self.assertEqual(v["total"], 150)
            self.assertEqual(v["other"], 0)
            self.assertEqual(v["tie"], 0)

    def test_first_token_probe_05b_summary_and_crosschecks(self):
        from bench.first_token_probe import summarize
        d = _load("first_token_0.5b_n150_p02.json")
        self.assertEqual(d["n"], 150)
        self.assertEqual(summarize(d["examples"]), d["summary"])
        c = _load("first_token_0.5b_crosscheck.json")
        self.assertEqual({m: v["matched"] for m, v in c["modes"].items()},
                         {"full": 145, "naive": 147, "cacheblend": 135, "prophetkv": 141})
        cls = {m: (v["decode_boundary"], v["tie"], v["other"]) for m, v in c["modes"].items()}
        self.assertEqual(cls, {"full": (5, 0, 0), "naive": (3, 0, 0),
                               "cacheblend": (7, 2, 6), "prophetkv": (4, 1, 4)})
        cc = _load("first_token_0.5b_crosscheck_cudnn.json")
        self.assertEqual({m: v["matched"] for m, v in cc["modes"].items()},
                         {"full": 150, "naive": 150, "cacheblend": 150, "prophetkv": 150})
        a = _load("musique_0.5b_n150_p02.json")["examples"]
        b = _load("musique_0.5b_n150_p02_cudnn.json")["examples"]
        same = {m: sum(1 for x, y in zip(a, b)
                       if x["modes"][m]["text"] == y["modes"][m]["text"])
                for m in ("full", "naive", "cacheblend", "prophetkv")}
        self.assertEqual(same, {"full": 150, "naive": 150, "cacheblend": 112, "prophetkv": 118})

    def test_first_token_probe_wikimqa_summary_and_crosscheck(self):
        from bench.first_token_probe import summarize
        d = _load("first_token_1.5b_wikimqa_n150_p02.json")
        self.assertEqual(d["n"], 150)
        self.assertEqual(summarize(d["examples"]), d["summary"])
        c = _load("first_token_1.5b_wikimqa_crosscheck.json")
        self.assertEqual({m: v["matched"] for m, v in c["modes"].items()},
                         {"full": 149, "naive": 149, "cacheblend": 149, "prophetkv": 149})
        for v in c["modes"].values():
            self.assertEqual(v["total"], 150)
            self.assertEqual(v["other"], 0)
            self.assertEqual(v["tie"], 0)

    def test_first_token_probe_05b_chat_summary_and_crosscheck(self):
        from bench.first_token_probe import summarize
        d = _load("first_token_0.5b_n150_p02_chat.json")
        self.assertEqual(d["layout"], "chat")
        self.assertEqual(d["n"], 150)
        self.assertEqual(summarize(d["examples"]), d["summary"])
        c = _load("first_token_0.5b_crosscheck_chat.json")
        self.assertEqual({m: v["matched"] for m, v in c["modes"].items()},
                         {"full": 150, "naive": 150, "cacheblend": 150, "prophetkv": 150})

    def test_first_token_links_recompute_from_sources(self):
        from bench.first_token_links import table
        for name in ("1.5b_raw", "1.5b_chat", "0.5b_raw", "1.5b_wikimqa_raw", "0.5b_chat", "0.5b_wikimqa_raw", "1.5b_wikimqa_chat", "3b_raw", "3b_wikimqa_raw"):
            d = _load(f"first_token_links_{name}.json")
            probe = _load(d["probe"].split("bench/results/")[1])
            ev = _load(d["eval"].split("bench/results/")[1])
            self.assertEqual(table(probe["examples"], ev["examples"]), d["pairs"], name)

    def test_first_token_links_findings_table_and_reading(self):
        names = ["1.5b_raw", "1.5b_chat", "0.5b_raw", "1.5b_wikimqa_raw", "0.5b_chat",
                 "0.5b_wikimqa_raw", "1.5b_wikimqa_chat", "3b_raw", "3b_wikimqa_raw"]
        labels = ["1.5B Musique raw", "1.5B Musique chat", "0.5B Musique raw",
                  "1.5B WikiMQA raw", "0.5B Musique chat", "0.5B WikiMQA raw",
                  "1.5B WikiMQA chat", "3B Musique raw", "3B WikiMQA raw"]
        pairs = ["prophetkv vs full", "cacheblend vs full", "prophetkv vs cacheblend"]
        text = (ROOT / "docs" / "FINDINGS.md").read_text()
        norm = " ".join(text.split())
        rs = []
        for name, lab in zip(names, labels):
            d = _load(f"first_token_links_{name}.json")
            for pr in pairs:
                v = d["pairs"][pr]
                rs.append(v["pearson_dF1_dgold"])
                row = (f"| {lab} | {pr} | {v['pearson_dF1_dgold']:.3f} | "
                       f"{v['spearman_dF1_dgold']:.3f} | {v['mean_dF1_top1_agree']:+.4f} "
                       f"({v['n_agree']}) | {v['mean_dF1_top1_differ']:+.4f} ({v['n_differ']}) |")
                self.assertEqual(text.count(row + "\n"), 1, (name, pr))
        self.assertEqual(len(rs), 27)
        self.assertIn(f"Pearson r ranges {min(rs):.2f}\u2013{max(rs):.2f}", norm)
        self.assertIn(f"The lowest single cell of the table is {min(rs):.3f}", norm)
        self.assertIn("In all 27 cells the correlation is positive", norm)
        self.assertIn("explain at most about 35 % of the per-example F1 variance", norm)
        self.assertLessEqual(max(rs) ** 2, 0.36)
        r3 = [v["pearson_dF1_dgold"] for v in _load("first_token_links_3b_raw.json")["pairs"].values()]
        self.assertEqual(f"{min(r3):.2f}\u2013{max(r3):.2f}", "0.42\u20130.53")
        self.assertIn("the 3B Musique raw cells are 0.42\u20130.53", norm)
        r3w = [v["pearson_dF1_dgold"] for v in _load("first_token_links_3b_wikimqa_raw.json")["pairs"].values()]
        self.assertEqual(f"{min(r3w):.2f}\u2013{max(r3w):.2f}", "0.40\u20130.50")
        self.assertIn("3B WikiMQA 0.40\u20130.50", norm)

    def test_first_token_probe_05b_wikimqa_summary_and_crosscheck(self):
        from bench.first_token_probe import summarize
        d = _load("first_token_0.5b_wikimqa_n150_p02.json")
        self.assertEqual(d["n"], 150)
        self.assertEqual(summarize(d["examples"]), d["summary"])
        c = _load("first_token_0.5b_wikimqa_crosscheck.json")
        self.assertEqual({m: v["matched"] for m, v in c["modes"].items()},
                         {"full": 150, "naive": 150, "cacheblend": 150, "prophetkv": 150})

    def test_first_token_probe_15b_wikimqa_chat_summary_and_crosscheck(self):
        from bench.first_token_probe import summarize
        d = _load("first_token_1.5b_wikimqa_n150_p02_chat.json")
        self.assertEqual(d["layout"], "chat")
        self.assertEqual(d["n"], 150)
        self.assertEqual(summarize(d["examples"]), d["summary"])
        c = _load("first_token_1.5b_wikimqa_crosscheck_chat.json")
        self.assertEqual({m: v["matched"] for m, v in c["modes"].items()},
                         {"full": 150, "naive": 150, "cacheblend": 150, "prophetkv": 150})

    def test_first_token_probe_3b_summary_and_crosscheck(self):
        from bench.first_token_probe import summarize
        d = _load("first_token_3b_n150_p02.json")
        self.assertEqual(d["n"], 150)
        self.assertEqual(d["model"], "Qwen/Qwen2.5-3B-Instruct")
        self.assertEqual(summarize(d["examples"]), d["summary"])
        c = _load("first_token_3b_crosscheck.json")
        self.assertEqual({m: v["matched"] for m, v in c["modes"].items()},
                         {"full": 150, "naive": 150, "cacheblend": 150, "prophetkv": 150})
        for v in c["modes"].values():
            self.assertEqual(v["total"], 150)
            self.assertEqual((v["decode_boundary"], v["tie"], v["other"]), (0, 0, 0))

    def test_findings_first_token_paired_tables_match_stored_probes(self):
        """Every one of the nine paired rows per probe in FINDINGS equals the
        row recomputed from the stored probe JSON (4 dp, rounded once)."""
        from bench.first_token_analyze import findings_rows
        text = (ROOT / "docs" / "FINDINGS.md").read_text()
        probes = ["first_token_1.5b_n150_p02.json",
                  "first_token_1.5b_n150_p02_chat.json",
                  "first_token_0.5b_n150_p02.json",
                  "first_token_1.5b_wikimqa_n150_p02.json",
                  "first_token_0.5b_wikimqa_n150_p02.json",
                  "first_token_1.5b_wikimqa_n150_p02_chat.json",
                  "first_token_0.5b_n150_p02_chat.json",
                  "first_token_3b_n150_p02.json",
                  "first_token_3b_wikimqa_n150_p02.json"]
        for name in probes:
            rows = findings_rows(_load(name)["examples"])
            self.assertEqual(len(rows), 9, name)
            for row in rows:
                self.assertEqual(text.count(row + "\n"), 1, (name, row))

    def test_sweep_1p5b_table_recomputes_and_identity(self):
        from bench.sweep_table import build_table
        names = ["0.1", "0.2", "0.3", "0.5", "1.0"]
        files = [_load(f"musique_1.5b_n150_sweep_p{n}.json") for n in names]
        ref = _load("musique_1.5b_n150_p02_cudnn.json")
        t = _load("sweep_1.5b_table.json")
        self.assertEqual(build_table(files, ref), t["rows"])
        a = ref["examples"]
        b = _load("musique_1.5b_n150_sweep_p1.0.json")["examples"]
        same = sum(1 for x, y in zip(a, b)
                   if x["modes"]["full"]["text"] == y["modes"]["prophetkv"]["text"])
        self.assertEqual(same, 150)

    def test_sweep_wikimqa_1p5b_table_recomputes_and_identity(self):
        from bench.sweep_table import build_table
        names = ["0.1", "0.2", "0.3", "0.5", "1.0"]
        files = [_load(f"wikimqa_1.5b_n150_sweep_p{n}.json") for n in names]
        ref = _load("wikimqa_1.5b_n150_p02.json")
        t = _load("sweep_wikimqa_1.5b_table.json")
        self.assertEqual(build_table(files, ref), t["rows"])
        a = ref["examples"]
        b = _load("wikimqa_1.5b_n150_sweep_p1.0.json")["examples"]
        same = sum(1 for x, y in zip(a, b)
                   if x["modes"]["full"]["text"] == y["modes"]["prophetkv"]["text"])
        self.assertEqual(same, 150)

    def test_findings_sweep_tables_match_the_json_rows(self):
        """Every sweep row in FINDINGS (all seven cells) equals the stored table JSON."""
        from bench.sweep_table import _int_half_up

        def norm(x):
            return x.replace("\u2212", "-")

        def expected(r):
            mode = {"cacheblend": "CacheBlend", "prophetkv": "ProphetKV"}[r["mode"]]
            if r.get("vs_full_t") is not None:
                ps = f"{r['vs_full_p']:.3f}" if r["vs_full_p"] >= 0.001 else "<0.001"
                vs = f"{r['vs_full_df1']:+.4f} ({r['vs_full_t']:.2f}, {ps})"
            elif r["p"] == 1.0:
                vs = "0.0000 (identical)"
            else:
                vs = f"{r['vs_full_df1']:+.4f} (-, -)"
            ci = "[%+.4f, %+.4f]" % (r["vs_full_ci_low"], r["vs_full_ci_high"])
            return [str(r["p"]), mode, f"{_int_half_up(r['selected']):,}",
                    f"{r['f1']:.4f}", f"{r['em']:.4f}", vs, ci]

        text = (ROOT / "docs" / "FINDINGS.md").read_text()
        for name in ("sweep_1.5b_table.json", "sweep_wikimqa_1.5b_table.json",
                     "sweep_wikimqa_1.5b_chat_table.json", "sweep_0.5b_table.json",
                     "sweep_wikimqa_0.5b_table.json", "sweep_musique_1.5b_chat_table.json",
                     "sweep_musique_0.5b_chat_table.json",
                     "sweep_wikimqa_0.5b_chat_table.json",
                     "sweep_musique_3b_table.json"):
            rows = _load(name)["rows"]
            block = text[text.index(name):].splitlines()
            hdr = next(k for k, l in enumerate(block) if l.startswith("| p | mode |"))
            self.assertEqual(block[hdr].split("|")[1:-1][-1].strip(), "95% CI")
            data = []
            for line in block[hdr + 2:]:
                if not line.startswith("|"):
                    break
                data.append([c.strip() for c in line.strip().strip("|").split("|")])
            self.assertEqual(len(data), len(rows), f"{name}: row count")
            for cells, r in zip(data, rows):
                self.assertEqual([norm(c) for c in cells], expected(r),
                                 f"{name} p={r['p']} {r['mode']}")

    def test_sweep_wikimqa_1p5b_chat_table_recomputes_and_identity(self):
        from bench.sweep_table import build_table
        names = ["0.1", "0.2", "0.3", "0.5", "1.0"]
        files = [_load(f"wikimqa_1.5b_n150_sweep_chat_p{n}.json") for n in names]
        ref = _load("wikimqa_1.5b_n150_p02_chat.json")
        t = _load("sweep_wikimqa_1.5b_chat_table.json")
        self.assertEqual(build_table(files, ref), t["rows"])
        a = ref["examples"]
        b = _load("wikimqa_1.5b_n150_sweep_chat_p1.0.json")["examples"]
        same = sum(1 for x, y in zip(a, b)
                   if x["modes"]["full"]["text"] == y["modes"]["prophetkv"]["text"])
        self.assertEqual(same, 150)
        # the p=0.2 sweep file reproduces the reference chat eval for both reuse modes
        c = _load("wikimqa_1.5b_n150_sweep_chat_p0.2.json")["examples"]
        for m in ("cacheblend", "prophetkv"):
            self.assertEqual(sum(1 for x, y in zip(a, c)
                                 if x["modes"][m]["text"] == y["modes"][m]["text"]
                                 and x["modes"][m]["f1"] == y["modes"][m]["f1"]), 150)

    def test_power_tables_recompute_from_sweep_tables(self):
        from bench import sweep_settings as reg
        from bench.power import power_rows
        for st in reg.SETTINGS:
            p = _load(st.power)
            tb = _load(st.table)
            files = [_load(pathlib.Path(x).name) for x in tb["files"]]
            self.assertEqual(power_rows(tb, files, alpha=p["alpha"], power=p["power"]),
                             p["rows"], st.power)

    def test_findings_power_table_matches_json(self):
        import statistics
        from bench import sweep_settings as reg
        from bench.power import required_n
        text = (ROOT / "docs" / "FINDINGS.md").read_text()
        i = text.index("Statistical power of the nine sweep settings")
        block = text[i:].splitlines()
        hdr = next(k for k, l in enumerate(block) if l.startswith("| setting |"))
        got = {}
        for line in block[hdr + 2:]:
            if not line.startswith("|"):
                break
            cells = [c.strip() for c in line.strip().strip("|").split("|")]
            got[cells[0]] = cells[1:]
        self.assertEqual(len(got), len(reg.SETTINGS))
        tag = {"prophetkv-full": "PKV\u2212full", "cacheblend-full": "CB\u2212full",
               "prophetkv-cacheblend": "PKV\u2212CB"}
        for st in reg.SETTINGS:
            rows = [r for r in _load(st.power)["rows"] if r["mde"] is not None]
            ses = [r["se"] for r in rows]
            mdes = [r["mde"] for r in rows]
            big = max(rows, key=lambda r: abs(r["mean"]))
            med = statistics.median(ses)
            want = [
                f"{min(ses):.4f}\u2013{max(ses):.4f}",
                f"{min(mdes):.4f}\u2013{max(mdes):.4f}",
                f"{big['mean']:+.4f}".replace("-", "\u2212") + f" ({tag[big['pair']]} p {big['p']})",
                str(big["n_req_obs"]),
                str(required_n(med, 150, 0.04)),
                str(required_n(med, 150, 0.03)),
            ]
            self.assertEqual(got.get(st.label), want, st.label)

    def test_findings_power_prose_claims(self):
        from bench import sweep_settings as reg
        from bench.power import required_n
        text = (ROOT / "docs" / "FINDINGS.md").read_text()
        i = text.index("Statistical power of the nine sweep settings")
        prose = " ".join(text[i:text.index("**How often does reuse change the answer?", i)].split())
        allrows = []
        for st in reg.SETTINGS:
            rows = [r for r in _load(st.power)["rows"] if r["mde"] is not None]
            self.assertEqual(len(rows), 12, st.key)
            allrows += rows
        self.assertEqual(len(allrows), 108)
        ses = [r["se"] for r in allrows]
        self.assertIn(f"{min(ses):.3f}\u2013{max(ses):.3f}", prose)
        # "in 106 of the 108 comparisons |mean| is below its own MDE"
        over = [(st.label, r) for st in reg.SETTINGS for r in _load(st.power)["rows"]
                if r["mde"] is not None and abs(r["mean"]) >= r["mde"]]
        self.assertEqual(len(over), 2)
        self.assertEqual([(lab, r["p"], r["pair"]) for lab, r in over],
                         [("Musique chat 0.5B", 0.1, "prophetkv-full"),
                          ("WikiMQA chat 0.5B", 0.1, "prophetkv-full")])
        self.assertIn("In 106 of the 108 comparisons |mean| is below its own MDE", prose)
        for lab, r in over:
            self.assertIn(f"{r['mean']:+.4f}".replace("-", "\u2212") + " against", prose, lab)
            self.assertIn(f"{r['mde']:.4f}", prose, lab)
        v04 = [required_n(r["se"], 150, 0.04) for r in allrows]
        v03 = [required_n(r["se"], 150, 0.03) for r in allrows]
        self.assertIn(f"0.04 \u2192 {min(v04)}\u2013{max(v04):,}", prose)
        self.assertIn(f"0.03 \u2192 {min(v03)}\u2013{max(v03):,}", prose)
        meds = []
        import statistics
        for st in reg.SETTINGS:
            ses_s = [r["se"] for r in _load(st.power)["rows"] if r["mde"] is not None]
            meds.append(required_n(statistics.median(ses_s), 150, 0.04))
        self.assertIn(f"median-SE figures {min(meds)}\u2013{max(meds)} across the nine settings", prose)

    def test_agreement_1p5b_recomputes_and_findings_table_matches(self):
        from bench.agreement import agreement
        d = _load("agreement_1.5b.json")
        self.assertEqual(len(d["settings"]), 4)
        text = (ROOT / "docs" / "FINDINGS.md").read_text()
        i = text.index("How often does reuse change the answer?")
        block = text[i:].splitlines()
        hdr = next(k for k, l in enumerate(block) if l.startswith("| setting |"))
        got = {}
        for line in block[hdr + 2:]:
            if not line.startswith("|"):
                break
            cells = [c.strip() for c in line.strip().strip("|").split("|")]
            got[cells[0]] = cells[1:]
        labels = {"musique_1.5b_n150_p02_cudnn.json": "Musique raw",
                  "musique_1.5b_n150_p02_chat.json": "Musique chat",
                  "wikimqa_1.5b_n150_p02.json": "WikiMQA raw",
                  "wikimqa_1.5b_n150_p02_chat.json": "WikiMQA chat"}
        for s in d["settings"]:
            name = pathlib.Path(s["file"]).name
            self.assertEqual(agreement(_load(name)["examples"]),
                             {k: s[k] for k in ("n", "modes", "pairs")}, name)
            pr = s["pairs"]
            want = [str(pr["full-naive"]["same"]), str(pr["full-cacheblend"]["same"]),
                    str(pr["full-prophetkv"]["same"]), str(pr["cacheblend-prophetkv"]["same"])]
            self.assertEqual(got.get(labels[name]), want, name)

    def test_agreement_prose_changed_counts(self):
        d = _load("agreement_1.5b.json")
        text = (ROOT / "docs" / "FINDINGS.md").read_text()
        i = text.index("How often does reuse change the answer?")
        prose = " ".join(text[i:text.index("**Softmax domain switch", i)].split())
        by = {pathlib.Path(s["file"]).name: s["pairs"] for s in d["settings"]}
        m = by["musique_1.5b_n150_p02_cudnn.json"]
        w = by["wikimqa_1.5b_n150_p02.json"]
        self.assertIn(f"{150 - m['full-cacheblend']['same']} and {150 - m['full-prophetkv']['same']}",
                      prose)  # 141 and 112
        self.assertIn(f"{150 - w['full-cacheblend']['same']} and {150 - w['full-prophetkv']['same']}",
                      prose)  # 116 and 95
        mc = by["musique_1.5b_n150_p02_chat.json"]
        wc = by["wikimqa_1.5b_n150_p02_chat.json"]
        # "only WikiMQA chat has a majority of answers unchanged"
        self.assertLess(mc["full-cacheblend"]["same"], 75)
        self.assertLess(mc["full-prophetkv"]["same"], 75)
        self.assertGreater(wc["full-cacheblend"]["same"], 75)
        self.assertGreater(wc["full-prophetkv"]["same"], 75)

    def test_holm_sweeps_recompute_and_findings_table_matches(self):
        from bench import sweep_settings as reg
        from bench.multiplicity import adjust_rows
        text = (ROOT / "docs" / "FINDINGS.md").read_text()
        i = text.index("Multiplicity across the sweep comparisons")
        block = text[i:].splitlines()
        hdr = next(k for k, l in enumerate(block) if l.startswith("| sweep table |"))
        got = {}
        for line in block[hdr + 2:]:
            if not line.startswith("|"):
                break
            cells = [c.strip() for c in line.strip().strip("|").split("|")]
            got[cells[0]] = cells[1:]
        self.assertEqual(len(got), len(reg.SETTINGS))
        total, sig = 0, []
        for st in reg.SETTINGS:
            fam = next(x for x in _load(st.holm)["settings"]
                       if pathlib.Path(x["table"]).name == st.table)
            table = _load(st.table)
            self.assertEqual(adjust_rows(table["rows"]), fam["rows"], st.key)
            real = [r for r in fam["rows"] if r["holm_p"] is not None]
            self.assertEqual(len(real), 8, st.key)
            total += len(real)
            smallest = min(real, key=lambda r: r["vs_full_p"])
            mode = {"cacheblend": "CacheBlend", "prophetkv": "ProphetKV"}[smallest["mode"]]
            any_sig = "yes" if any(r["holm_p"] < 0.05 for r in real) else "no"
            self.assertEqual(got.get(st.label),
                             [f"{smallest['vs_full_p']:.3f} ({mode} p {smallest['p']})",
                              f"{smallest['holm_p']:.3f}", any_sig], st.label)
            by_row = {(t["p"], t["mode"]): t for t in table["rows"]}
            sig += [(st.label, r["mode"], r["p"], r["vs_full_p"], r["holm_p"],
                     by_row[(r["p"], r["mode"])]["vs_full_df1"])
                    for r in real if r["holm_p"] < 0.05]
        self.assertEqual(total, 72)
        # "3 remain significant ... all in the 0.5B chat-layout sweeps, all at p = 0.1, and all negative"
        self.assertEqual(len(sig), 3)
        self.assertEqual(sorted((x[0], x[1], x[2]) for x in sig),
                         [("Musique chat 0.5B", "cacheblend", 0.1),
                          ("Musique chat 0.5B", "prophetkv", 0.1),
                          ("WikiMQA chat 0.5B", "prophetkv", 0.1)])
        self.assertTrue(all(x[5] < 0 for x in sig))
        prose = " ".join(text[i:text.index("**Softmax domain switch", i)].split())
        self.assertIn("of the 72 vs-full sweep comparisons, 3 remain significant", prose)
        for lab, mode, p, raw, holm, _ in sig:
            self.assertIn(f"{raw:.3f} \u2192 {holm:.3f}", prose, (lab, mode))
        self.assertIn("the 0.5B WikiMQA raw and 1.5B Musique chat sweeps have none "
                      "(smallest raw p 0.277 and 0.146)", prose)
        b3 = [r for r in next(x for x in _load(reg.BY_KEY["musique_3b"].holm)["settings"])["rows"]
              if r["vs_full_p"] is not None and r["vs_full_p"] < 0.05]
        self.assertEqual([(r["mode"], r["p"]) for r in b3], [("prophetkv", 0.2), ("cacheblend", 0.5)])
        self.assertIn(f"The 3B Musique sweep's two nominal hits \u2014 ProphetKV at p = 0.2 "
                      f"(raw p {b3[0]['vs_full_p']:.3f}) and CacheBlend at p = 0.5 "
                      f"({b3[1]['vs_full_p']:.3f}) \u2014 become {b3[0]['holm_p']:.3f} and "
                      f"{b3[1]['holm_p']:.3f}", prose)

    def test_agreement_sweeps_recompute_and_rise_with_p(self):
        from bench import sweep_settings as reg
        from bench.agreement import agreement, attach_reference
        text = (ROOT / "docs" / "FINDINGS.md").read_text()
        i = text.index("Agreement with full prefill across recompute ratios")
        block = text[i:].splitlines()
        hdr = next(k for k, l in enumerate(block) if l.startswith("| setting | p |"))
        got = {}
        for line in block[hdr + 2:]:
            if not line.startswith("|"):
                break
            c = [x.strip() for x in line.strip().strip("|").split("|")]
            got[(c[0], float(c[1]))] = c[2:]
        self.assertEqual(len(got), 5 * len(reg.SETTINGS))
        dash = "\u2013"
        window = " ".join(text[i:text.index("**Multiplicity across", i)].split())
        mutual_monotone = {"Musique raw", "WikiMQA raw", "WikiMQA chat"}
        for st in reg.SETTINGS:
            d = _load(st.agreement)
            ref = _load(st.reference)["examples"]
            self.assertEqual([x["p"] for x in d["settings"]], [0.1, 0.2, 0.3, 0.5, 1.0], st.key)
            prev = {}
            for x in d["settings"]:
                data = _load(pathlib.Path(x["file"]).name)
                self.assertEqual(x["p"], data["p"])
                ex = attach_reference(data["examples"], ref)
                self.assertEqual(agreement(ex),
                                 {k: x[k] for k in ("n", "modes", "pairs")}, x["file"])
                self.assertEqual(x["n"], 150)
                pr = x["pairs"]
                for key, v in pr.items():
                    # monotone for agreement with full everywhere; for the two
                    # rules' mutual agreement only in three 1.5B settings
                    if key in prev and (key.startswith("full-")
                                        or st.label in mutual_monotone):
                        self.assertGreaterEqual(v["same"], prev[key],
                                                (st.label, key, x["p"]))
                    prev[key] = v["same"]
                want = [str(pr["full-cacheblend"]["same"]) if "full-cacheblend" in pr else dash,
                        str(pr["full-prophetkv"]["same"]),
                        str(pr["cacheblend-prophetkv"]["same"]) if "cacheblend-prophetkv" in pr else dash]
                self.assertEqual(got.get((st.label, x["p"])), want, (st.label, x["p"]))
                if "full-cacheblend" in pr:
                    a, b = pr["full-prophetkv"]["same"], pr["full-cacheblend"]["same"]
                    if st.label == "WikiMQA chat" and x["p"] == 0.1:
                        self.assertEqual((a, b), (71, 75))
                        self.assertIn("ProphetKV 71 vs CacheBlend 75", window)
                    else:
                        self.assertGreater(a, b, (st.label, x["p"]))
            self.assertEqual(prev["full-prophetkv"], 150)  # p = 1.0 identity
            # "rise by several times their sampling error" from p = 0.1 to p = 0.5
            first, last = d["settings"][0]["pairs"], d["settings"][3]["pairs"]
            for key in ("full-cacheblend", "full-prophetkv"):
                p1, p2 = first[key]["same"] / 150, last[key]["same"] / 150
                se = ((p1 * (1 - p1) + p2 * (1 - p2)) / 150) ** 0.5
                self.assertGreaterEqual((p2 - p1) / se, 2, (st.label, key))
            seq = [x["pairs"]["cacheblend-prophetkv"]["same"] for x in d["settings"][:4]]
            arrow = " \u2192 "
            if st.label in mutual_monotone:
                self.assertEqual(seq, sorted(seq), st.label)
                self.assertIn(f"{st.label} {seq[0]}{arrow}{seq[-1]}", window, st.label)
            else:
                self.assertNotEqual(seq, sorted(seq), st.label)
                named = {"Musique chat": "1.5B Musique chat",
                         "Musique raw 0.5B": "0.5B Musique raw",
                         "WikiMQA raw 0.5B": "0.5B WikiMQA raw",
                         "Musique chat 0.5B": "0.5B Musique chat",
                         "WikiMQA chat 0.5B": "0.5B WikiMQA chat",
                         "Musique raw 3B": "3B Musique raw"}[st.label]
                self.assertIn(f"{named} {arrow.join(map(str, seq))}", window, st.label)

    def test_sweep_0p5b_table_recomputes_identity_and_reading(self):
        from bench.stats import compare
        from bench.sweep_table import build_table
        names = ["0.1", "0.2", "0.3", "0.5", "1.0"]
        files = [_load(f"musique_0.5b_n150_sweep_p{n}.json") for n in names]
        ref = _load("musique_0.5b_n150_p02_cudnn.json")
        t = _load("sweep_0.5b_table.json")
        self.assertEqual(build_table(files, ref), t["rows"])
        a = ref["examples"]
        ref_full = round(sum(e["modes"]["full"]["f1"] for e in a) / len(a), 4)
        self.assertEqual(ref_full, 0.129)
        self.assertEqual(sum(1 for x, y in zip(a, files[-1]["examples"])
                             if x["modes"]["full"]["text"] == y["modes"]["prophetkv"]["text"]), 150)
        # the p = 0.2 sweep file reproduces the reference run for both reuse modes
        for m in ("cacheblend", "prophetkv"):
            self.assertEqual(sum(1 for x, y in zip(a, files[1]["examples"])
                                 if x["modes"][m]["text"] == y["modes"][m]["text"]
                                 and x["modes"][m]["f1"] == y["modes"][m]["f1"]), 150, m)
        text = (ROOT / "docs" / "FINDINGS.md").read_text()
        i = text.index("Recompute-ratio sweep, Qwen2.5-0.5B-Instruct, Musique n=150")
        prose = " ".join(text[i:text.index("**Statistical power", i)].split())
        # paired ProphetKV - CacheBlend win/loss/tie counts quoted in the prose
        for f, wlt in zip(files[:4], ("17/10/123", "15/16/119", "19/16/115", "15/19/116")):
            c = compare([e["modes"]["prophetkv"]["f1"] for e in f["examples"]],
                        [e["modes"]["cacheblend"]["f1"] for e in f["examples"]])
            self.assertEqual(f"{c['wins']}/{c['losses']}/{c['ties']}", wlt)
            self.assertIn(wlt, prose)
        # "ProphetKV - CacheBlend is not significant at any p (|t| <= 1.03) and its
        # sign is not consistent"
        pairs = [compare([e["modes"]["prophetkv"]["f1"] for e in f["examples"]],
                         [e["modes"]["cacheblend"]["f1"] for e in f["examples"]])
                 for f in files[:4]]
        self.assertTrue(all(c["p"] >= 0.05 for c in pairs))
        self.assertIn(f"|t| \u2264 {max(abs(c['t']) for c in pairs):.2f}", prose)
        self.assertEqual(len({c["mean"] > 0 for c in pairs}), 2)
        # "against 71 and 34 at 1.5B"
        b15 = {x["p"]: x["pairs"] for x in _load("agreement_sweep_1.5b.json")["settings"]}
        self.assertIn(f"against {b15[0.5]['full-prophetkv']['same']} and "
                      f"{b15[0.5]['full-cacheblend']['same']} at 1.5B", prose)
        # the two nominal vs-full hits, both at p = 0.3, and their Holm-adjusted values
        real = [r for r in t["rows"] if r.get("vs_full_t") is not None]
        nominal = [r for r in real if r["vs_full_p"] < 0.05]
        self.assertEqual([(r["p"], r["mode"]) for r in nominal],
                         [(0.3, "cacheblend"), (0.3, "prophetkv")])
        h = {(r["p"], r["mode"]): r["holm_p"]
             for r in _load("holm_0.5b.json")["settings"][0]["rows"] if r["holm_p"] is not None}
        self.assertIn(f"adjusted p {h[(0.3, 'cacheblend')]:.3f} and "
                      f"{h[(0.3, 'prophetkv')]:.3f}", prose)
        # power: quoted SE and MDE ranges of the vs-full rows; every |mean| below its MDE
        pw = _load("power_0.5b.json")["rows"]
        self.assertEqual(len(pw), 13)
        self.assertTrue(all(abs(r["mean"]) < r["mde"] for r in pw if r["mde"] is not None))
        vs = [r for r in pw if r["pair"].endswith("-full") and r["mde"] is not None]
        self.assertIn(f"paired SE {min(r['se'] for r in vs):.3f}\u2013{max(r['se'] for r in vs):.3f}", prose)
        self.assertIn(f"{min(r['mde'] for r in vs):.3f}\u2013{max(r['mde'] for r in vs):.3f}", prose)
        self.assertIn("12 rows |mean| is below its own MDE", prose)
        self.assertEqual(len([r for r in pw if r["mde"] is not None]), 12)
        # "every point estimate lies above full 0.129, from +0.0148 to +0.0456"
        self.assertTrue(all(r["vs_full_df1"] > 0 for r in real))
        self.assertIn(f"full {ref_full:.3f}, from {min(r['vs_full_df1'] for r in real):+.4f} "
                      f"to {max(r['vs_full_df1'] for r in real):+.4f}", prose)
        # "F1 peaks at p = 0.3 for both rules"
        for mode in ("cacheblend", "prophetkv"):
            peak = max((r for r in t["rows"] if r["mode"] == mode and r["p"] < 1.0),
                       key=lambda r: r["f1"])
            self.assertEqual(peak["p"], 0.3, mode)
        self.assertIn("(0.1658, 0.1745)", prose)
        # agreement counts at p = 0.5 quoted in the prose
        ag = {x["p"]: x["pairs"] for x in _load("agreement_sweep_0.5b.json")["settings"]}
        self.assertIn(f"{ag[0.5]['full-prophetkv']['same']}/150 (ProphetKV) and "
                      f"{ag[0.5]['full-cacheblend']['same']}/150 (CacheBlend) at p = 0.5", prose)

    def test_sweep_0p5b_wikimqa_table_recomputes_identity_and_reading(self):
        from bench.stats import compare
        from bench.sweep_table import build_table
        names = ["0.1", "0.2", "0.3", "0.5", "1.0"]
        files = [_load(f"wikimqa_0.5b_n150_sweep_p{n}.json") for n in names]
        ref = _load("wikimqa_0.5b_n150_p02.json")
        t = _load("sweep_wikimqa_0.5b_table.json")
        self.assertEqual(build_table(files, ref), t["rows"])
        a = ref["examples"]
        ref_full = round(sum(e["modes"]["full"]["f1"] for e in a) / len(a), 4)
        self.assertEqual(ref_full, 0.1633)
        self.assertEqual(sum(1 for x, y in zip(a, files[-1]["examples"])
                             if x["modes"]["full"]["text"] == y["modes"]["prophetkv"]["text"]), 150)
        for m in ("cacheblend", "prophetkv"):
            self.assertEqual(sum(1 for x, y in zip(a, files[1]["examples"])
                                 if x["modes"][m]["text"] == y["modes"][m]["text"]
                                 and x["modes"][m]["f1"] == y["modes"][m]["f1"]), 150, m)
        text = (ROOT / "docs" / "FINDINGS.md").read_text()
        i = text.index("Recompute-ratio sweep, Qwen2.5-0.5B-Instruct, WikiMQA n=150")
        prose = " ".join(text[i:text.index("**Statistical power", i)].split())
        pairs = [compare([e["modes"]["prophetkv"]["f1"] for e in f["examples"]],
                         [e["modes"]["cacheblend"]["f1"] for e in f["examples"]])
                 for f in files[:4]]
        for c, wlt in zip(pairs, ("11/11/128", "12/15/123", "10/13/127", "8/11/131")):
            self.assertEqual(f"{c['wins']}/{c['losses']}/{c['ties']}", wlt)
            self.assertIn(wlt, prose)
            self.assertGreaterEqual(c["p"], 0.05)
        self.assertIn(f"|t| \u2264 {max(abs(c['t']) for c in pairs):.2f}", prose)
        self.assertEqual(len({c["mean"] > 0 for c in pairs}), 2)
        # "no vs-full comparison is significant": smallest raw p and Holm value
        real = [r for r in t["rows"] if r.get("vs_full_t") is not None]
        self.assertTrue(all(r["vs_full_p"] >= 0.05 for r in real))
        self.assertIn(f"the smallest raw p is {min(r['vs_full_p'] for r in real):.3f}", prose)
        span = (f"from {min(r['vs_full_df1'] for r in real):+.4f} to "
                f"{max(r['vs_full_df1'] for r in real):+.4f} around full {ref_full:.4f}")
        self.assertIn(span.replace("-", "\u2212"), prose)
        hw = [r["holm_p"] for r in _load("holm_wikimqa_0.5b.json")["settings"][0]["rows"]
              if r["holm_p"] is not None]
        self.assertEqual(len(hw), 8)
        self.assertEqual((min(hw), max(hw)), (1.0, 1.0))
        self.assertIn("after the Holm adjustment every p is 1.000", prose)
        # power: quoted ranges; every |mean| below its MDE
        pw = [r for r in _load("power_wikimqa_0.5b.json")["rows"] if r["mde"] is not None]
        self.assertEqual(len(pw), 12)
        self.assertTrue(all(abs(r["mean"]) < r["mde"] for r in pw))
        self.assertIn(f"paired SE {min(r['se'] for r in pw):.3f}\u2013{max(r['se'] for r in pw):.3f}", prose)
        self.assertIn(f"{min(r['mde'] for r in pw):.3f}\u2013{max(r['mde'] for r in pw):.3f}", prose)
        self.assertIn("12 non-degenerate rows", prose)
        # agreement counts at p = 0.5 quoted in the prose, with the 1.5B comparison
        ag = {x["p"]: x["pairs"] for x in _load("agreement_sweep_0.5b_wikimqa.json")["settings"]}
        b = {x["p"]: x["pairs"] for x in _load("agreement_sweep_wikimqa_1.5b.json")["settings"]}
        self.assertIn(f"{ag[0.5]['full-prophetkv']['same']}/150 (ProphetKV) and "
                      f"{ag[0.5]['full-cacheblend']['same']}/150 (CacheBlend) at p = 0.5, against "
                      f"{b[0.5]['full-prophetkv']['same']} and "
                      f"{b[0.5]['full-cacheblend']['same']} at 1.5B", prose)

    def test_sweep_3b_table_recomputes_identity_and_reading(self):
        """3B Musique sweep: table, identity, reproduction and every number
        quoted in its reading bullets match the stored files."""
        from bench.stats import compare
        from bench.sweep_table import build_table
        names = ["0.1", "0.2", "0.3", "0.5", "1.0"]
        files = [_load(f"musique_3b_n150_sweep_p{n}.json") for n in names]
        ref = _load("musique_3b_n150_p02_cudnn.json")
        t = _load("sweep_musique_3b_table.json")
        self.assertEqual(build_table(files, ref), t["rows"])
        a = ref["examples"]
        ref_full = round(sum(e["modes"]["full"]["f1"] for e in a) / len(a), 4)
        self.assertEqual(ref_full, 0.2509)
        self.assertEqual(sum(1 for x, y in zip(a, files[-1]["examples"])
                             if x["modes"]["full"]["text"] == y["modes"]["prophetkv"]["text"]), 150)
        for m in ("cacheblend", "prophetkv"):
            self.assertEqual(sum(1 for x, y in zip(a, files[1]["examples"])
                                 if x["modes"][m]["text"] == y["modes"][m]["text"]
                                 and x["modes"][m]["f1"] == y["modes"][m]["f1"]), 150, m)
        text = (ROOT / "docs" / "FINDINGS.md").read_text()
        i = text.index("Recompute-ratio sweep, Qwen2.5-3B-Instruct, Musique n=150")
        prose = " ".join(text[i:text.index("**Statistical power", i)].split())
        real = [r for r in t["rows"] if r.get("vs_full_t") is not None]
        self.assertEqual(len(real), 8)
        # every vs-full estimate is positive, from +0.0113 to +0.0641
        self.assertTrue(all(r["vs_full_df1"] > 0 for r in real))
        self.assertIn(f"from {min(r['vs_full_df1'] for r in real):+.4f} to "
                      f"{max(r['vs_full_df1'] for r in real):+.4f}", prose)
        nominal = [(r["mode"], r["p"]) for r in real if r["vs_full_p"] < 0.05]
        self.assertEqual(nominal, [("prophetkv", 0.2), ("cacheblend", 0.5)])
        fam = {(r["p"], r["mode"]): r["holm_p"]
               for r in _load("holm_musique_3b.json")["settings"][0]["rows"]
               if r["holm_p"] is not None}
        self.assertEqual(len(fam), 8)
        self.assertIn(f"({fam[(0.2, 'prophetkv')]:.3f} and {fam[(0.5, 'cacheblend')]:.3f};", prose)
        # ProphetKV - CacheBlend flips sign across the ratio
        pairs = [compare([e["modes"]["prophetkv"]["f1"] for e in f["examples"]],
                         [e["modes"]["cacheblend"]["f1"] for e in f["examples"]])
                 for f in files[:4]]
        for c, wlt in zip(pairs, ("19/10/121", "18/12/120", "12/16/122", "8/19/123")):
            self.assertEqual(f"{c['wins']}/{c['losses']}/{c['ties']}", wlt)
            self.assertIn(wlt, prose)
        self.assertEqual([c["mean"] > 0 for c in pairs], [True, True, False, False])
        self.assertEqual([f"{c['mean']:+.4f}".replace("-", "\u2212") for c in pairs],
                         ["+0.0453", "+0.0168", "\u22120.0165", "\u22120.0234"])
        self.assertIn("one nominal hit does not survive a Bonferroni-style 0.05/4 = 0.0125 "
                      "threshold", prose)
        self.assertEqual(sum(1 for c in pairs if c["p"] < 0.05 / 4), 0)
        # the paired line quotes mean, t, p (3 dp), W/L/T at each p
        for c, (mt, tp, pp) in zip(pairs, (("+0.0453", "2.11", "0.035"),
                                           ("+0.0168", "0.79", "0.428"),
                                           ("\u22120.0165", "\u22120.77", "0.440"),
                                           ("\u22120.0234", "\u22121.28", "0.200"))):
            self.assertEqual(f"{c['mean']:+.4f}".replace("-", "\u2212"), mt)
            self.assertEqual(f"{c['t']:.2f}".replace("-", "\u2212"), tp)
            self.assertEqual(f"{c['p']:.3f}", pp)
            self.assertIn(f"(t {tp}, p {pp};", prose)
        # the p = 0.2 sweep file reproduces the reference run for both reuse modes
        for m, want in (("cacheblend", "0.2982"), ("prophetkv", "0.3150")):
            mean = sum(e["modes"][m]["f1"] for e in files[1]["examples"]) / 150
            self.assertEqual(f"{mean:.4f}", want)
            self.assertIn(f"{'CacheBlend' if m == 'cacheblend' else 'ProphetKV'} {want}", prose)
        # neither rule's F1 is monotone in p; the p = 0.1 -> 0.5 gains are quoted
        gains = {}
        for m, seq in (("cacheblend", "0.2622 \u2192 0.2982 \u2192 0.2932 \u2192 0.2988"),
                       ("prophetkv", "0.3075 \u2192 0.3150 \u2192 0.2767 \u2192 0.2754")):
            vals = [sum(e["modes"][m]["f1"] for e in f["examples"]) / 150 for f in files[:4]]
            self.assertEqual(" \u2192 ".join(f"{v:.4f}" for v in vals), seq)
            self.assertIn(seq, prose)
            gains[m] = compare([e["modes"][m]["f1"] for e in files[3]["examples"]],
                               [e["modes"][m]["f1"] for e in files[0]["examples"]])
        def sg(x):
            return f"{x:+.4f}".replace("-", "\u2212")
        def td(x):
            return f"{x:.2f}".replace("-", "\u2212")
        gcb, gpv = gains["cacheblend"], gains["prophetkv"]
        self.assertIn(f"({sg(gcb['mean'])} from p = 0.1 to 0.5, t {td(gcb['t'])}, "
                      f"p {gcb['p']:.3f})", prose)
        self.assertIn(f"({sg(gpv['mean'])}, t {td(gpv['t'])}, p {gpv['p']:.3f})", prose)
        # power: quoted SE and MDE ranges; every |mean| below its MDE
        pw = [r for r in _load("power_musique_3b.json")["rows"] if r["mde"] is not None]
        self.assertEqual(len(pw), 12)
        self.assertTrue(all(abs(r["mean"]) < r["mde"] for r in pw))
        self.assertIn(f"SE {min(r['se'] for r in pw):.3f}\u2013{max(r['se'] for r in pw):.3f}, "
                      f"MDE {min(r['mde'] for r in pw):.3f}\u2013{max(r['mde'] for r in pw):.3f}",
                      prose)
        self.assertIn("In all 12 non-degenerate rows |mean| is below its own MDE", prose)

    def test_f1_trend_claims(self):
        """Mean F1 across the recompute ratio in all eighteen rule columns."""
        from bench import sweep_settings as reg
        from bench.stats import compare
        gains, monotone = {}, []
        for st in reg.SETTINGS:
            runs = [_load(f)["examples"] for f in st.sweep_files()[:4]]
            for m in ("cacheblend", "prophetkv"):
                seq = [sum(e["modes"][m]["f1"] for e in ex) / len(ex) for ex in runs]
                if [round(x, 4) for x in seq] == sorted(round(x, 4) for x in seq):
                    monotone.append((st.label, m))
                f = lambda ex, m=m: [e["modes"][m]["f1"] for e in ex]  # noqa: E731
                gains[(st.label, m)] = compare(f(runs[3]), f(runs[0]))
        self.assertEqual(monotone, [("WikiMQA raw", "prophetkv"),
                                    ("WikiMQA chat", "cacheblend"),
                                    ("Musique chat 0.5B", "cacheblend"),
                                    ("Musique chat 0.5B", "prophetkv"),
                                    ("WikiMQA chat 0.5B", "cacheblend"),
                                    ("WikiMQA chat 0.5B", "prophetkv")])
        self.assertEqual(sum(1 for c in gains.values() if abs(c["mean"]) < c["se"]), 8)
        big = sorted(k for k, c in gains.items() if abs(c["mean"]) / c["se"] > 3)
        self.assertEqual(big, [("Musique chat 0.5B", "prophetkv"),
                               ("WikiMQA chat", "cacheblend")])
        text = (ROOT / "docs" / "FINDINGS.md").read_text()
        k = text.index("Agreement with full prefill across recompute ratios")
        window = " ".join(text[k:text.index("**Multiplicity across", k)].split())
        self.assertIn("rise monotonically in six of the eighteen columns", window)
        mcb = gains[("Musique chat 0.5B", "cacheblend")]
        mpv = gains[("Musique chat 0.5B", "prophetkv")]
        wcb = gains[("WikiMQA chat 0.5B", "cacheblend")]
        wpv = gains[("WikiMQA chat 0.5B", "prophetkv")]
        self.assertIn(f"CacheBlend 0.087 \u2192 0.131, +{mcb['mean']:.3f}, t {mcb['t']:.2f}, "
                      f"p {mcb['p']:.3f}; ProphetKV 0.084 \u2192 0.141, +{mpv['mean']:.3f}, "
                      f"t {mpv['t']:.2f}, p {mpv['p']:.3f}", window)
        self.assertIn(f"CacheBlend 0.163 \u2192 0.185, +{wcb['mean']:.3f}, t {wcb['t']:.2f}; "
                      f"ProphetKV 0.151 \u2192 0.187, +{wpv['mean']:.3f}, t {wpv['t']:.2f}, "
                      f"p {wpv['p']:.3f}", window)
        self.assertIn("in eight columns the gain from p = 0.1 to 0.5 is smaller than one paired "
                      "standard error", window)
        self.assertNotIn("shows no trend", text[k:text.index("**Multiplicity across", k)])
        # the two columns whose gain exceeds three paired SEs are named in their sections
        self.assertIn("one of two columns in the eighteen whose gain exceeds three paired standard "
                      "errors (the other is ProphetKV in the 0.5B Musique chat sweep: +0.058, "
                      "t 3.14, p 0.002)", " ".join(text.split()))
        w1 = " ".join(text[text.index("**Recompute-ratio sweep, Qwen2.5-1.5B-Instruct, WikiMQA n=150**"):
                           text.index("**Recompute-ratio sweep, Qwen2.5-1.5B-Instruct, WikiMQA n=150, chat layout**")].split())
        wiki = gains[("WikiMQA raw", "prophetkv")]
        self.assertIn(f"ratio (+{wiki['mean']:.3f} from p = 0.1 to 0.5, t {wiki['t']:.2f}, "
                      f"p {wiki['p']:.3f}) \u2014 not significant", w1)

    def test_1p5b_cudnn_rerun_identity_counts(self):
        a = _load("musique_1.5b_n150_p02.json")["examples"]
        b = _load("musique_1.5b_n150_p02_cudnn.json")["examples"]
        same = {m: sum(1 for x, y in zip(a, b)
                       if x["modes"][m]["text"] == y["modes"][m]["text"])
                for m in ("full", "naive", "cacheblend", "prophetkv")}
        self.assertEqual(same, {"full": 150, "naive": 150, "cacheblend": 121, "prophetkv": 129})

    def test_3b_current_engine_run_matches_findings_and_readme(self):
        """The 3B n=150 table in FINDINGS (and README) equals the
        current-engine run, and the pre-fix agreement counts hold."""
        from bench.stats import compare
        new = _load("musique_3b_n150_p02_cudnn.json")
        old = _load("musique_3b_n150_p02.json")
        self.assertEqual(new["model"], "Qwen/Qwen2.5-3B-Instruct")
        self.assertEqual(new["n"], 150)
        def norm(s):
            return " ".join(str(s).split())
        same = {m: sum(1 for x, y in zip(old["examples"], new["examples"])
                       if norm(x["modes"][m]["text"]) == norm(y["modes"][m]["text"]))
                for m in ("full", "naive", "cacheblend", "prophetkv")}
        self.assertEqual(same, {"full": 150, "naive": 105, "cacheblend": 90, "prophetkv": 96})
        f = lambda m: [e["modes"][m]["f1"] for e in new["examples"]]
        r = compare(f("prophetkv"), f("full"))
        self.assertAlmostEqual(r["mean"], 0.064112, places=5)
        self.assertEqual((r["wins"], r["losses"], r["ties"]), (32, 11, 107))
        r2 = compare(f("cacheblend"), f("full"))
        self.assertAlmostEqual(r2["mean"], 0.047292, places=5)
        self.assertEqual((r2["wins"], r2["losses"], r2["ties"]), (31, 15, 104))
        text = (ROOT / "docs" / "FINDINGS.md").read_text()
        for cell in ("| full prefill | 0.251 | 0.133 |", "| naive reuse | 0.168 | 0.027 |",
                     "| CacheBlend HKVD | 0.298 | 0.153 |", "| ProphetKV | 0.315 | 0.180 |",
                     "| ProphetKV \u2212 full | +0.064 | 0.027 | 2.38 | 0.017 |",
                     "| CacheBlend \u2212 full | +0.047 | 0.029 | 1.66 | 0.097 |"):
            self.assertIn(cell, text)
        self.assertNotIn("3B n = 150 result has not been re-run", text)
        self.assertNotIn("stored n = 150 results were produced with the default kernel", text)
        self.assertIn("bench/results/full_vs_hf_example0.json", text)
        # order and context-length splits quoted in the 3B interpretation
        ex = new["examples"]
        first50 = sum(e["modes"]["full"]["f1"] for e in ex[:50]) / 50
        last100 = {m: sum(e["modes"][m]["f1"] for e in ex[50:]) / 100
                   for m in ("full", "cacheblend", "prophetkv")}
        cb50 = sum(e["modes"]["cacheblend"]["f1"] for e in ex[:50]) / 50
        pkv50 = sum(e["modes"]["prophetkv"]["f1"] for e in ex[:50]) / 50
        self.assertEqual((f"{first50:.3f}", f"{cb50:.3f}", f"{pkv50:.3f}"),
                         ("0.292", "0.252", "0.305"))
        self.assertEqual([f"{last100[m]:.3f}" for m in ("full", "cacheblend", "prophetkv")],
                         ["0.230", "0.321", "0.320"])
        lo = [e for e in ex if e["C"] < 6000]
        hi = [e for e in ex if e["C"] >= 6000]
        self.assertEqual((len(lo), len(hi)), (89, 61))
        dlo = sum(e["modes"]["prophetkv"]["f1"] - e["modes"]["full"]["f1"] for e in lo) / len(lo)
        dhi = sum(e["modes"]["prophetkv"]["f1"] - e["modes"]["full"]["f1"] for e in hi) / len(hi)
        self.assertEqual((f"{dlo:+.3f}", f"{dhi:+.3f}"), ("+0.046", "+0.090"))
        tn = " ".join(text.split())
        self.assertIn("first 50: full 0.292, CacheBlend 0.252, ProphetKV 0.305; "
                      "last 100: 0.230 / 0.321 / 0.320", tn)
        self.assertIn("+0.046 on the 89 examples below 6,000 tokens and +0.090 on the 61 at or above", tn)

    def test_3b_wikimqa_run_matches_findings_and_readme(self):
        """Second dataset on 3B: table, paired rows and the one nominal
        ProphetKV − CacheBlend separation match the stored run."""
        from bench.stats import compare
        d = _load("wikimqa_3b_n150_p02.json")
        self.assertEqual(d["model"], "Qwen/Qwen2.5-3B-Instruct")
        self.assertEqual(d["n"], 150)
        ex = d["examples"]
        f = lambda m: [e["modes"][m]["f1"] for e in ex]
        r = compare(f("prophetkv"), f("cacheblend"))
        self.assertAlmostEqual(r["mean"], 0.0512963, places=5)
        self.assertAlmostEqual(r["p"], 0.005976, places=4)
        self.assertEqual((r["wins"], r["losses"], r["ties"]), (14, 4, 132))
        self.assertAlmostEqual(compare(f("cacheblend"), f("full"))["mean"], -0.0732815, places=5)
        self.assertAlmostEqual(compare(f("prophetkv"), f("full"))["mean"], -0.0219852, places=5)
        self.assertAlmostEqual(compare(f("prophetkv"), f("naive"))["mean"], 0.1107967, places=5)
        MINUS = "\u2212"
        NAMES = {"prophetkv": "ProphetKV", "cacheblend": "CacheBlend",
                 "full": "full", "naive": "naive"}
        def sgn(x):
            return f"{x:+.3f}".replace("-", MINUS)
        def row(a, b):
            r = compare(f(a), f(b))
            p = "<0.001" if r["p"] < 0.0005 else f"{r['p']:.3f}"
            t = f"{r['t']:.2f}".replace("-", MINUS)
            return (f"| {NAMES[a]} {MINUS} {NAMES[b]} | {sgn(r['mean'])} | {r['se']:.3f} | "
                    f"{t} | {p} | [{sgn(r['ci_low'])}, {sgn(r['ci_high'])}] | "
                    f"{r['wins']}/{r['losses']}/{r['ties']} | {r['sign_p']:.3f} |")
        text = (ROOT / "docs" / "FINDINGS.md").read_text()
        for a, b in (("prophetkv", "naive"), ("cacheblend", "naive"),
                     ("prophetkv", "cacheblend"), ("prophetkv", "full"),
                     ("cacheblend", "full")):
            self.assertEqual(text.count(row(a, b) + "\n"), 1, (a, b))
        for m, f1, em in (("full", 0.365, 0.320), ("naive", 0.232, 0.173),
                          ("cacheblend", 0.291, 0.253), ("prophetkv", 0.343, 0.287)):
            self.assertAlmostEqual(sum(e["modes"][m]["f1"] for e in ex) / 150, f1, places=3, msg=m)
            self.assertAlmostEqual(sum(e["modes"][m]["em"] for e in ex) / 150, em, places=3, msg=m)
        tn = " ".join(text.split())
        self.assertIn("the first n = 150 setting where the two rules separate nominally", tn)
        self.assertIn("Bonferroni-style threshold 0.05/5 = 0.01 keeps three of them \u2014 "
                      "ProphetKV \u2212 naive (<0.001), CacheBlend \u2212 full (0.004) and ProphetKV \u2212 "
                      "CacheBlend (0.006)", tn)
        readme = (ROOT / "README.md").read_text()
        self.assertIn("**Qwen2.5-3B-Instruct, second dataset \u2014 WikiMQA**", readme)
        self.assertIn("ProphetKV \u2212 CacheBlend +0.051 (SE 0.019, t 2.75, p 0.006)", readme)
        # the 0.05/5 = 0.01 threshold keeps exactly three of the five pairs
        surv = sorted(f"{a}-{b}" for a, b in (("prophetkv", "naive"), ("cacheblend", "naive"),
                                               ("prophetkv", "cacheblend"), ("prophetkv", "full"),
                                               ("cacheblend", "full"))
                      if compare(f(a), f(b))["p"] < 0.05 / 5)
        self.assertEqual(surv, ["cacheblend-full", "prophetkv-cacheblend", "prophetkv-naive"])
        self.assertIn("three of the five pass 0.05/5 = 0.01", " ".join(readme.split()))

    def test_first_token_probe_summary_tables_and_agreement_in_findings(self):
        """Every probe's summary-table rows and Top-1 agreement line in
        FINDINGS are the canonical rendering of summarize(); the chat-vs-raw
        naive-exception sentence is pinned to the two 1.5B Musique probes."""
        from bench.first_token_probe import summarize
        text = (ROOT / "docs" / "FINDINGS.md").read_text()
        norm = " ".join(text.split())
        lab = {"full": "full prefill", "naive": "naive reuse",
               "cacheblend": "CacheBlend HKVD", "prophetkv": "ProphetKV"}
        probes = ["first_token_1.5b_n150_p02.json",
                  "first_token_1.5b_n150_p02_chat.json",
                  "first_token_0.5b_n150_p02.json",
                  "first_token_1.5b_wikimqa_n150_p02.json",
                  "first_token_0.5b_wikimqa_n150_p02.json",
                  "first_token_1.5b_wikimqa_n150_p02_chat.json",
                  "first_token_0.5b_n150_p02_chat.json",
                  "first_token_3b_n150_p02.json",
                  "first_token_3b_wikimqa_n150_p02.json"]
        summaries = {}
        for name in probes:
            s = summarize(_load(name)["examples"])
            summaries[name] = s
            for m, l in lab.items():
                r = s["modes"][m]
                row = (f"| {l} | {r['mean_top1_prob']:.3f} | {r['mean_entropy']:.3f} | "
                       f"{r['top1_gold_hit_rate']:.3f} | {r['mean_gold_prob']:.4f} | "
                       f"{r['median_gold_rank']:.1f} |")
                self.assertEqual(text.count(row + "\n"), 1, (name, row))
            pr = s["pairs"]
            self.assertIn(
                f"Top-1 agreement: ProphetKV vs full {pr['prophetkv vs full']['top1_agreement']:.3f}, "
                f"CacheBlend vs full {pr['cacheblend vs full']['top1_agreement']:.3f}, "
                f"ProphetKV vs CacheBlend {pr['prophetkv vs cacheblend']['top1_agreement']:.3f}.",
                norm, name)
        raw = summaries["first_token_1.5b_n150_p02.json"]["modes"]
        chat = summaries["first_token_1.5b_n150_p02_chat.json"]["modes"]
        k = text.index("**Anomaly study \u2014 first-token logit probe on the chat-template layout")
        win = " ".join(text[k:text.index("**Anomaly study", k + 10)].split())
        for m in ("full", "cacheblend", "prophetkv"):
            self.assertGreater(chat[m]["mean_top1_prob"], raw[m]["mean_top1_prob"], m)
            self.assertLess(chat[m]["mean_entropy"], raw[m]["mean_entropy"], m)
        self.assertLess(chat["naive"]["mean_top1_prob"], raw["naive"]["mean_top1_prob"])
        self.assertGreater(chat["naive"]["mean_entropy"], raw["naive"]["mean_entropy"])
        self.assertIn(
            "Naive reuse is the exception: it is slightly flatter under the chat template "
            f"(top-1 prob {chat['naive']['mean_top1_prob']:.3f} vs {raw['naive']['mean_top1_prob']:.3f}, "
            f"entropy {chat['naive']['mean_entropy']:.3f} vs {raw['naive']['mean_entropy']:.3f}).",
            win)
        self.assertIn(
            f"full: top-1 prob {chat['full']['mean_top1_prob']:.3f} vs {raw['full']['mean_top1_prob']:.3f}, "
            f"entropy {chat['full']['mean_entropy']:.3f} vs {raw['full']['mean_entropy']:.3f}, "
            f"mean gold prob {chat['full']['mean_gold_prob']:.3f} vs {raw['full']['mean_gold_prob']:.3f}, "
            f"median gold rank {chat['full']['median_gold_rank']:.1f} vs {raw['full']['median_gold_rank']:.1f}",
            win)
        self.assertIn(
            f"CacheBlend {chat['cacheblend']['mean_top1_prob']:.3f} vs {raw['cacheblend']['mean_top1_prob']:.3f}, "
            f"entropy {chat['cacheblend']['mean_entropy']:.3f} vs {raw['cacheblend']['mean_entropy']:.3f}", win)
        self.assertIn(
            f"ProphetKV {chat['prophetkv']['mean_top1_prob']:.3f} vs {raw['prophetkv']['mean_top1_prob']:.3f}, "
            f"entropy {chat['prophetkv']['mean_entropy']:.3f} vs {raw['prophetkv']['mean_entropy']:.3f}", win)

    def test_softmax_domain_table_matches_stored_runs(self):
        full_dom = _load("musique_0.5b_n30_p02_sdfull.json")
        default = _load("musique_0.5b_n150_p02.json")["examples"][:30]
        ex = full_dom["examples"]
        self.assertEqual(full_dom["softmax_domain"], "full")
        self.assertEqual(len(ex), 30)
        f1_full = sum(e["modes"]["prophetkv"]["f1"] for e in ex) / 30
        f1_def = sum(e["modes"]["prophetkv"]["f1"] for e in default) / 30
        em_full = sum(e["modes"]["prophetkv"]["em"] for e in ex) / 30
        em_def = sum(e["modes"]["prophetkv"]["em"] for e in default) / 30
        same = sum(1 for x, y in zip(ex, default)
                   if x["modes"]["prophetkv"]["text"] == y["modes"]["prophetkv"]["text"])
        self.assertEqual((f"{f1_def:.3f}", f"{f1_full:.3f}", f"{em_def:.3f}", f"{em_full:.3f}", same),
                         ("0.144", "0.138", "0.033", "0.033", 18))
        self.assertEqual(30 - same, 12)
        sel = sum(e["modes"]["prophetkv"]["selected"] for e in ex) / 30
        self.assertEqual(round(sel), 1187)
        text = (ROOT / "docs" / "FINDINGS.md").read_text()
        self.assertIn("| context keys only (Algorithm 1, default) | 0.144 | 0.033 | — |", text)
        self.assertIn("| full causal softmax, context columns kept as is | 0.138 | 0.033 | 18 / 30 |", text)
        tn = " ".join(text.split())
        self.assertIn("12 of 30 outputs differ, and the selected count is the same by construction "
                      "(mean 1187)", tn)

    def test_latency_accounts_recompute_and_findings_table(self):
        from bench.latency import account
        pairs = [("musique_0.5b_n150_p02.json", "latency_account_0.5b_n150.json"),
                 ("musique_1.5b_n150_p02.json", "latency_account_1.5b_n150.json"),
                 ("musique_3b_n150_p02.json", "latency_account_3b_n150.json"),
                 ("musique_3b_n150_p02_cudnn.json", "latency_account_3b_n150_cudnn.json"),
                 ("musique_0.5b_n150_p02_cudnn.json", "latency_account_0.5b_n150_cudnn.json"),
                 ("musique_1.5b_n150_p02_cudnn.json", "latency_account_1.5b_n150_cudnn.json")]
        for src, acc in pairs:
            self.assertEqual(account(_load(src)), _load(acc), acc)
        text = (ROOT / "docs" / "FINDINGS.md").read_text()
        rows = {
            "Qwen2.5-0.5B (un-suffixed post-fix run)": "latency_account_0.5b_n150.json",
            "Qwen2.5-1.5B (un-suffixed post-fix run)": "latency_account_1.5b_n150.json",
            "Qwen2.5-3B (pre-fix run)": "latency_account_3b_n150.json",
            "Qwen2.5-3B (current engine, `_cudnn`)": "latency_account_3b_n150_cudnn.json",
        }
        for label, acc in rows.items():
            d = _load(acc)
            mm = {m["mode"]: m for m in d["modes"]}
            be = d["breakeven_queries"]
            cells = [f"{mm[k]['sec_mode_mean'] * 1000:.1f} ms"
                     for k in ("full", "naive", "cacheblend", "prophetkv")]
            cells.append(f"{d['chunks']['mean'] * 1000:.1f} ms")
            cells.append(f"{be['cacheblend']:.1f}" if be.get("cacheblend") else "never")
            cells.append(f"{be['prophetkv']:.1f}" if be.get("prophetkv") else "never")
            self.assertIn(f"| {label} | " + " | ".join(cells) + " |", text, label)

    def test_3b_probe_pair_rows_match_the_probe_json(self):
        """The 3B first-token section: summary + paired rows match the stored
        probe, and the sharpness reversal (ProphetKV flatter than full) is
        recorded rather than smoothed over."""
        from bench.first_token_probe import summarize
        from bench.first_token_analyze import findings_rows
        d = _load("first_token_3b_n150_p02.json")
        self.assertEqual(summarize(d["examples"]), d["summary"])
        text = (ROOT / "docs" / "FINDINGS.md").read_text()
        for row in findings_rows(d["examples"]):
            self.assertEqual(text.count(row + "\n"), 1, row)
        k = text.index("**Anomaly study — first-token logit probe, Qwen2.5-3B-Instruct")
        window = " ".join(text[k:text.index("## 5.", k)].split())
        self.assertIn("ProphetKV is flatter than full", window)
        self.assertIn("+0.222 (t 3.22, p 0.001", window)
        self.assertIn("\u22120.066 (t \u22123.05, p 0.002", window)
        self.assertIn("does not extend to 3B", window)
        # naive is flatter still on entropy (1.487 > 1.460): not "the flattest mode"
        sm = d["summary"]["modes"]
        self.assertGreater(sm["naive"]["mean_entropy"], sm["prophetkv"]["mean_entropy"])
        self.assertIn("Naive is flatter still on entropy (1.487 vs ProphetKV 1.460", window)
        self.assertNotIn("flattest", window)

    def test_3b_wikimqa_probe_pair_rows_and_reading(self):
        """The 3B WikiMQA first-token section: summary + paired rows match the
        stored probe, all nine paired differences are n.s. (no significant
        sharpness split), the quoted gold-prob, sharpness, rank and agreement
        numbers recompute, crosscheck 150/150 x4, and the sharpness summary
        table names the probe."""
        from bench.first_token_probe import summarize
        from bench.first_token_analyze import findings_rows
        d = _load("first_token_3b_wikimqa_n150_p02.json")
        self.assertEqual(d["model"], "Qwen/Qwen2.5-3B-Instruct")
        self.assertEqual((d["n"], d["p"], d["layout"]), (150, 0.2, "raw"))
        self.assertEqual(summarize(d["examples"]), d["summary"])
        c = _load("first_token_3b_wikimqa_crosscheck.json")
        self.assertEqual({m: v["matched"] for m, v in c["modes"].items()},
                         {"full": 150, "naive": 150, "cacheblend": 150, "prophetkv": 150})
        for v in c["modes"].values():
            self.assertEqual((v["total"], v["decode_boundary"], v["tie"], v["other"]),
                             (150, 0, 0, 0))
        rows = findings_rows(d["examples"])
        self.assertEqual(len(rows), 9)
        text = (ROOT / "docs" / "FINDINGS.md").read_text()
        for row in rows:
            self.assertEqual(text.count(row + "\n"), 1, row)
        k = text.index("**Anomaly study — first-token logit probe, Qwen2.5-3B-Instruct, WikiMQA")
        window = " ".join(text[k:text.index("## 5.", k)].split())
        self.assertIn("No sharpness split at all: all nine paired differences are "
                      "non-significant", window)
        self.assertIn("CacheBlend − full entropy 95 % CI [−0.159, +0.071], "
                      "ProphetKV − full [−0.125, +0.114]", window)
        # recompute the quoted gold-prob, sharpness, rank and agreement numbers
        from bench.stats import compare
        ex = d["examples"]
        def vals(m, field):
            return [e["modes"][m][field] for e in ex]
        pairs = (("prophetkv", "full"), ("cacheblend", "full"), ("prophetkv", "cacheblend"))
        self.assertTrue(all(compare(vals(a, f), vals(b, f))["p"] >= 0.05
                            for a, b in pairs for f in ("gold_prob", "top1_prob", "entropy")))
        def sgn(x):
            return f"{x:+.3f}".replace("-", "\u2212")
        def td(x):
            return f"{x:.2f}".replace("-", "\u2212")
        r = compare(vals("prophetkv", "gold_prob"), vals("full", "gold_prob"))
        self.assertIn(f"ProphetKV \u2212 full {sgn(r['mean'])} "
                      f"(t {td(r['t'])}, p {r['p']:.3f})", window)
        r = compare(vals("cacheblend", "gold_prob"), vals("full", "gold_prob"))
        self.assertIn(f"CacheBlend \u2212 full {sgn(r['mean'])} "
                      f"(t {td(r['t'])}, p {r['p']:.3f})", window)
        r = compare(vals("prophetkv", "gold_prob"), vals("cacheblend", "gold_prob"))
        self.assertIn(f"ProphetKV \u2212 CacheBlend {sgn(r['mean'])} "
                      f"(t {td(r['t'])}, p {r['p']:.3f})", window)
        for a, b, f, want in (("cacheblend", "full", "entropy", "[−0.159, +0.071]"),
                              ("prophetkv", "full", "entropy", "[−0.125, +0.114]")):
            c = compare(vals(a, f), vals(b, f))
            self.assertEqual(f"[{c['ci_low']:+.3f}, {c['ci_high']:+.3f}]".replace("-", "−"),
                             want)
        names = {"prophetkv": "ProphetKV", "cacheblend": "CacheBlend"}
        for a, b in pairs:
            frags = []
            for f in ("top1_prob", "entropy"):
                r = compare(vals(a, f), vals(b, f))
                label = "top-1 prob" if f == "top1_prob" else "entropy"
                frags.append(f"{label} {sgn(r['mean'])}, t {td(r['t'])}")
            self.assertIn(f"{names[a]} \u2248 {names.get(b, 'full')} ({'; '.join(frags)})",
                          window, (a, b))
        sm = d["summary"]["modes"]
        self.assertIn("Median gold rank: " + ", ".join(
            f"{lab} {sm[m]['median_gold_rank']:.1f}" for m, lab in
            (("full", "full"), ("naive", "naive"), ("cacheblend", "CacheBlend"),
             ("prophetkv", "ProphetKV"))), window)
        self.assertIn("top-1 = gold on " + ", ".join(
            f"{round(100 * sm[m]['top1_gold_hit_rate'])} % ({lab})" for m, lab in
            (("full", "full"), ("naive", "naive"), ("cacheblend", "CacheBlend"),
             ("prophetkv", "ProphetKV"))) + ".", window)
        self.assertIn(f"Naive is flatter than full on entropy "
                      f"({sm['naive']['mean_entropy']:.3f} vs {sm['full']['mean_entropy']:.3f})",
                      window)
        pr = d["summary"]["pairs"]
        m3 = _load("first_token_3b_n150_p02.json")["summary"]["pairs"]
        w05 = _load("first_token_0.5b_wikimqa_n150_p02.json")["summary"]["pairs"]
        pct = lambda x: round(100 * x)
        self.assertIn(f"Top-1 agreement with full is {pct(pr['prophetkv vs full']['top1_agreement'])} % "
                      f"(ProphetKV) and {pct(pr['cacheblend vs full']['top1_agreement'])} % "
                      f"(CacheBlend), higher than in the 3B Musique raw probe "
                      f"({pct(m3['prophetkv vs full']['top1_agreement'])}/"
                      f"{pct(m3['cacheblend vs full']['top1_agreement'])} %) and lower than in the "
                      f"0.5B WikiMQA raw probe ({pct(w05['prophetkv vs full']['top1_agreement'])}/"
                      f"{pct(w05['cacheblend vs full']['top1_agreement'])} %)", window)
        self.assertIn("| 3B WikiMQA raw | no significant split: ProphetKV ≈ full, CacheBlend ≈ "
                      "full, ProphetKV ≈ CacheBlend (all nine paired differences n.s.; wide "
                      "CIs) |", text)
        self.assertIn("Summary of the sharpness ordering across the nine probes so far", text)
        self.assertIn("not a property of the 3B model alone", window)

    def test_timing_current_engine_tables_match_json(self):
        """The current-engine event-timing table (0.5B/1.5B/3B), the chunk
        sentence, the three-clock check table and the quoted ratios all
        recompute from the stored timing JSONs."""
        import statistics
        from bench.timing import sample_stats
        from bench.timing_sync_check import mean_clocks
        from decimal import Decimal, ROUND_HALF_UP
        def h1(x):
            return str(Decimal(str(x)).quantize(Decimal("0.1"), rounding=ROUND_HALF_UP))
        text = (ROOT / "docs" / "FINDINGS.md").read_text()
        norm = " ".join(text.split())
        readme = " ".join((ROOT / "README.md").read_text().split())
        names = {"full": "full prefill", "naive": "naive reuse",
                 "cacheblend": "CacheBlend", "prophetkv": "ProphetKV"}
        files = {"Qwen2.5-0.5B": "timing_0.5b_n3_cudnn_r20.json",
                 "Qwen2.5-1.5B": "timing_1.5b_n3_cudnn.json",
                 "Qwen2.5-3B": "timing_3b_n3_cudnn.json"}
        mu, chunks, fixed = {}, {}, {}
        for short, fn in files.items():
            d = _load(fn)
            self.assertEqual((d["warmups"], d["repeats"], d["n"], d["start"], d["p"],
                              d["check_layer"], d["layout"], d["softmax_domain"],
                              d["masked_attention"]),
                             (2, 20, 3, 0, 0.2, 1, "raw", "context", "auto"), fn)
            self.assertEqual(len(d["examples"]), 3)
            for ex in d["examples"]:
                for m in names:
                    self.assertEqual(len(ex["modes"][m]["samples_ms"]), 20)
                self.assertEqual(len(ex["chunks_samples_ms"]), 20)
            for m, lab in names.items():
                pooled = [x for r in d["examples"] for x in r["modes"][m]["samples_ms"]]
                st = sample_stats(pooled)
                s = d["summary"][m]
                self.assertEqual((s["n_samples"], s["mean_ms"], s["median_ms"], s["p90_ms"]),
                                 (60, round(st["mean"], 2), round(st["median"], 2),
                                  round(st["p90"], 2)), (fn, m))
                peak = sum(r["modes"][m]["peak_mb"] for r in d["examples"]) / 3
                self.assertEqual(s["mean_peak_mb"], round(peak, 1))
                # half-up from the sample statistics, not from the rounded summary
                row = (f"| {short} | {lab} | {h1(st['mean'])} | {h1(st['median'])} | "
                       f"{h1(st['p90'])} | {s['mean_peak_mb']:,.0f} |")
                self.assertEqual(text.count(row + "\n"), 1, row)
            ch = d["summary"]["chunks"]
            cpool = [x for r in d["examples"] for x in r["chunks_samples_ms"]]
            cst = sample_stats(cpool)
            self.assertEqual((ch["n_samples"], ch["mean_ms"], ch["median_ms"], ch["p90_ms"]),
                             (60, round(cst["mean"], 2), round(cst["median"], 2),
                              round(cst["p90"], 2)), fn)
            cpeak = sum(r["chunks_peak_mb"] for r in d["examples"]) / 3
            tag = "0.5B" if short == "Qwen2.5-0.5B" else short.split("-")[1]
            if short == "Qwen2.5-0.5B":
                self.assertIn(f"0.5B {h1(cst['mean'])} ms mean (median {h1(cst['median'])}, "
                              f"p90 {h1(cst['p90'])}), peak {cpeak:,.0f} MB", norm)
            else:
                self.assertIn(f"{tag} {h1(cst['mean'])} ms ({h1(cst['median'])}, "
                              f"{h1(cst['p90'])}), peak {cpeak:,.0f} MB", norm)
            mu[short] = {m: d["summary"][m]["mean_ms"] for m in names}
            chunks[short] = ch["mean_ms"]
            # round-56 correction: examples 1 and 2 counted the previous
            # example's context KV in chunks_peak_mb; subtract its size
            # (K and V, L layers, 2 kv heads, head_dim, bf16) from the stored
            # rounded peak
            L, hd = {"Qwen2.5-0.5B": (24, 64), "Qwen2.5-1.5B": (28, 128),
                     "Qwen2.5-3B": (36, 128)}[short]
            ctx_mib = lambda C: L * 2 * 2 * C * hd * 2 / (1024 * 1024)
            exs = d["examples"]
            corr = [exs[0]["chunks_peak_mb"],
                    exs[1]["chunks_peak_mb"] - ctx_mib(exs[0]["C"]),
                    exs[2]["chunks_peak_mb"] - ctx_mib(exs[1]["C"])]
            fixed[short] = {"ctx": (ctx_mib(exs[0]["C"]), ctx_mib(exs[1]["C"])),
                            "ex0": exs[0]["chunks_peak_mb"], "mean": sum(corr) / 3,
                            "C": (exs[0]["C"], exs[1]["C"])}
        c05, c15, c3 = (fixed[s] for s in ("Qwen2.5-0.5B", "Qwen2.5-1.5B", "Qwen2.5-3B"))
        self.assertIn(
            f"Example 0 is clean: {c05['ex0']:,.1f} / {c15['ex0']:,.1f} / {c3['ex0']:,.1f} MB; subtracting the "
            f"previous example's context KV ({c05['ctx'][0]:.2f} / {c15['ctx'][0]:.2f} / {c3['ctx'][0]:.2f} MiB "
            f"for C = {c05['C'][0]:,} and {c05['ctx'][1]:.2f} / {c15['ctx'][1]:.2f} / {c3['ctx'][1]:.2f} MiB for "
            f"C = {c05['C'][1]:,} at 0.5B / 1.5B / 3B) from examples 1 and 2 gives {c05['mean']:,.0f} / "
            f"{c15['mean']:,.0f} / {c3['mean']:,.0f} MB.", norm)
        self.assertEqual((f"{c05['mean']:,.0f}", f"{c15['mean']:,.0f}", f"{c3['mean']:,.0f}"),
                         ("1,231", "3,321", "6,456"))
        self.assertEqual((c05["C"], c15["C"], c3["C"]), ((6005, 5823),) * 3)
        order = ("Qwen2.5-0.5B", "Qwen2.5-1.5B", "Qwen2.5-3B")
        rev = order[::-1]
        def seq(fn):
            return " / ".join(fn(s) for s in order)
        def ratio(s, a, b, nd=2):
            return f"{mu[s][a] / mu[s][b]:.{nd}f}x"
        r_cb = seq(lambda s: ratio(s, "cacheblend", "full"))
        r_pk = seq(lambda s: ratio(s, "prophetkv", "full"))
        self.assertEqual(r_cb, "0.34x / 0.29x / 0.28x")
        self.assertEqual(r_pk, "0.41x / 0.32x / 0.31x")
        self.assertIn(f"CacheBlend is {r_cb} of full", norm)
        self.assertIn(f"ProphetKV {r_pk}", norm)
        self.assertEqual(seq(lambda s: ratio(s, "full", "cacheblend", 1)), "2.9x / 3.5x / 3.5x")
        self.assertEqual(seq(lambda s: ratio(s, "full", "prophetkv", 1)), "2.4x / 3.1x / 3.2x")
        self.assertIn("(2.9x / 3.5x / 3.5x faster)", norm)
        self.assertIn("(2.4x / 3.1x / 3.2x faster)", norm)
        self.assertEqual(seq(lambda s: ratio(s, "naive", "full")), "0.11x / 0.07x / 0.06x")
        self.assertIn(f"naive is {seq(lambda s: ratio(s, 'naive', 'full'))}", norm)
        self.assertEqual(seq(lambda s: ratio(s, "prophetkv", "cacheblend")),
                         "1.21x / 1.12x / 1.11x")
        self.assertIn(f"ProphetKV is {seq(lambda s: ratio(s, 'prophetkv', 'cacheblend'))} the "
                      f"CacheBlend time (+7.7 / +10.9 / +20.2 ms)", norm)
        self.assertEqual([round(mu[s]["prophetkv"] - mu[s]["cacheblend"], 1) for s in order],
                         [7.7, 10.9, 20.2])
        def rstar(s, m):
            return f"{chunks[s] / (mu[s]['full'] - mu[s][m]):.2f}"
        self.assertIn(f"is {' / '.join(rstar(s, 'cacheblend') for s in rev)} queries for CacheBlend, "
                      f"{' / '.join(rstar(s, 'prophetkv') for s in rev)} for ProphetKV and "
                      f"{' / '.join(rstar(s, 'naive') for s in rev)} for naive at 3B / 1.5B / 0.5B", norm)
        self.assertEqual([rstar(s, "cacheblend") for s in rev], ["1.54", "1.58", "1.96"])
        self.assertEqual([rstar(s, "prophetkv") for s in rev], ["1.61", "1.66", "2.19"])
        self.assertEqual([rstar(s, "naive") for s in rev], ["1.17", "1.21", "1.45"])
        cseq = " / ".join(f"{chunks[s] / mu[s]['full']:.2f}x" for s in rev)
        self.assertEqual(cseq, "1.11x / 1.13x / 1.29x")
        self.assertIn(f"the chunk prefill is {cseq} a single full prefill at 3B / 1.5B / 0.5B", norm)
        # the three-clock check at 0.5B, 1.5B and 3B
        sc = _load("timing_3b_sync_check.json")
        sync = {"0.5B": _load("timing_0.5b_sync_check.json"),
                "1.5B": _load("timing_1.5b_sync_check.json"), "3B": sc}
        for tag, d in sync.items():
            self.assertEqual((d["warmups"], d["repeat"], d["C"], d["Q"], d["index"],
                              d["p"], d["check_layer"]), (2, 5, 6005, 45, 0, 0.2, 1), tag)
            for m in d["summary"]:
                mc = mean_clocks(d["examples"][m])
                for k in ("event_ms", "call_only_ms", "call_plus_sync_ms"):
                    self.assertLessEqual(abs(mc[k] - d["summary"][m][k]), 0.02, (tag, m, k))
        for m, lab in (("full", "full prefill"), ("naive", "naive reuse"),
                       ("cacheblend", "CacheBlend"), ("prophetkv", "ProphetKV"),
                       ("chunks", "chunk prefill")):
            raw = lambda d: {k: statistics.fmean(e[k] for e in d["examples"][m])
                             for k in ("event_ms", "call_only_ms", "call_plus_sync_ms")}
            mc = raw(sc)
            row = (f"| {lab} | {h1(mc['call_only_ms'])} | {h1(mc['call_plus_sync_ms'])} | "
                   f"{h1(mc['event_ms'])} |")
            self.assertEqual(text.count(row + "\n"), 1, row)
            cells = []
            for tag in ("0.5B", "1.5B", "3B"):
                mcx = raw(sync[tag])
                cells += [h1(mcx["call_only_ms"]), h1(mcx["event_ms"])]
            row3 = f"| {lab} | " + " | ".join(cells) + " |"
            self.assertEqual(text.count(row3 + "\n"), 1, row3)
        def rc(d, m, k):
            return statistics.fmean(e[k] for e in d["examples"][m])
        modes4 = ("full", "naive", "cacheblend", "prophetkv")
        short = {tag: [100 * (1 - rc(d, m, "call_only_ms") / rc(d, m, "event_ms")) for m in modes4]
                 for tag, d in sync.items()}
        all_short = [x for v in short.values() for x in v]
        self.assertEqual((round(min(all_short)), round(max(all_short))), (24, 94))
        self.assertIn("The call-only clock is 24–94 % short of the GPU time", norm)
        for tag in ("0.5B", "1.5B", "3B"):
            self.assertIn(f"{min(short[tag]):.1f}–{max(short[tag]):.1f} % at {tag}", norm)
        self.assertEqual([round(short[t][0], 1) for t in ("0.5B", "1.5B", "3B")],
                         [93.5, 92.3, 71.9])
        for t in ("0.5B", "1.5B", "3B"):
            self.assertEqual(max(range(4), key=lambda i: short[t][i]), 0, t)
        self.assertIn("the full prefill is the most under-counted at every size (93.5 / 92.3 / 71.9 %; "
                      "7.4 vs 114.1 ms at 0.5B, 24.9 vs 323.7 ms at 1.5B)", norm)
        self.assertIn("C = 6,005, Q = 45, 5 repeats, 2 warm-ups", norm)
        self.assertIn("CUDA launches are asynchronous, so the clock stops when Python returns while "
                      "the GPU is still running the forward", norm)
        self.assertIn("agrees with the per-example means for example 0 of the timing runs above "
                      "within 8 %", norm)
        ch_short = [100 * (1 - rc(sync[t], "chunks", "call_only_ms") /
                           rc(sync[t], "chunks", "event_ms")) for t in ("0.5B", "1.5B", "3B")]
        self.assertEqual([f"{x:.1f}" for x in ch_short], ["7.0", "5.8", "3.6"])
        self.assertIn("(7.0 / 5.8 / 3.6 % short at 0.5B / 1.5B / 3B)", norm)
        gaps = [max(abs(rc(d, m, "call_plus_sync_ms") - rc(d, m, "event_ms"))
                    for m in d["summary"]) for d in sync.values()]
        self.assertEqual([f"{g:.3f}" for g in gaps], ["0.036", "0.044", "0.064"])
        self.assertLess(max(gaps), 0.0645)
        self.assertIn("matches the event mean within 0.064 ms at every size (largest gap 0.036, "
                      "0.044 and 0.064 ms at 0.5B, 1.5B, 3B)", norm)
        # the event column vs the example-0 rows of the timing run
        t0 = {tag: _load(fn) for tag, fn in (("0.5B", "timing_0.5b_n3_cudnn_r20.json"),
              ("1.5B", "timing_1.5b_n3_cudnn.json"), ("3B", "timing_3b_n3_cudnn.json"))}
        dev = {}
        for tag in ("0.5B", "1.5B", "3B"):
            ex0 = t0[tag]["examples"][0]
            dev[tag] = {m: 100 * (sync[tag]["summary"][m]["event_ms"] / ex0["modes"][m]["ms"] - 1)
                        for m in ("full", "naive", "cacheblend", "prophetkv")}
            dev[tag]["chunks"] = 100 * (sync[tag]["summary"]["chunks"]["event_ms"] /
                                        ex0["chunks_ms"] - 1)
        over = sorted(f"{t}/{k}" for t in dev for k, x in dev[t].items() if abs(x) > 8)
        self.assertEqual(over, ["0.5B/naive"])
        self.assertLess(abs(dev["0.5B"]["naive"]), 20)
        self.assertIn("within 8 % for every mode except the 0.5B naive call (11.3 vs 13.8 ms)", norm)
        self.assertEqual(f"{sync['0.5B']['summary']['naive']['event_ms']:.1f}", "11.3")
        self.assertEqual(f"{t0['0.5B']['examples'][0]['modes']['naive']['ms']:.1f}", "13.8")
        self.assertIn("reads 7.4 of 114.1 ms and 24.9 of 323.7 ms", readme)
        self.assertIn("24–94 % short of GPU time for the four modes at every size", readme)
        self.assertIn("bench/results/timing_{0.5b,1.5b,3b}_sync_check.json", readme)
        # 0.5B repeat-20 vs single-sample cuDNN table
        old = _load("timing_0.5b_n3_cudnn.json")["summary"]
        new = _load("timing_0.5b_n3_cudnn_r20.json")["summary"]
        pct = [round(100 * (new[m]["mean_ms"] - old[m]["mean_ms"]) / old[m]["mean_ms"])
               for m in ("full", "naive", "cacheblend", "prophetkv")]
        self.assertEqual(pct, [-1, -5, -5, -6])
        self.assertIn("within 1–6 % (mean −1 %, −5 %, −5 %, −6 %)", norm)
        # per-example 3B means quoted
        ex3 = _load("timing_3b_n3_cudnn.json")["examples"]
        self.assertIn("full " + " / ".join(f"{e['modes']['full']['ms']:.1f}" for e in ex3) + " ms",
                      norm)
        cb_seq = " / ".join(f"{e['modes']['cacheblend']['ms']:.1f}" for e in ex3)
        pk_seq = " / ".join(f"{e['modes']['prophetkv']['ms']:.1f}" for e in ex3)
        self.assertEqual((cb_seq, pk_seq), ("188.1 / 182.1 / 188.4", "207.9 / 202.5 / 208.8"))
        self.assertIn(f"ms, CacheBlend {cb_seq}, ProphetKV {pk_seq}", norm)
        # the latency bullet's range: ProphetKV 1.11-1.21x the CacheBlend time
        ratios = [mu[s]["prophetkv"] / mu[s]["cacheblend"] for s in order]
        rng = f"{min(ratios):.2f}–{max(ratios):.2f}x"
        self.assertEqual(rng, "1.11–1.21x")
        self.assertIn(f"ProphetKV is {rng} the CacheBlend time at every size", norm)
        # README paragraph quotes the same numbers
        self.assertIn("full prefill is 109.6 / 326.9 / 655.7 ms, CacheBlend 37.4 / 94.2 / 186.2, "
                      "ProphetKV 45.1 / 105.1 / 206.4, naive 12.1 / 22.1 / 37.8", readme)
        self.assertIn(f"{sc['summary']['full']['call_only_ms']:.0f} ms for the 3B full prefill "
                      f"against {sc['summary']['full']['event_ms']:.0f} ms of GPU time", readme)
        self.assertNotIn("pays back after 1.5–2.2 queries. The", readme)
        self.assertIn("pays back after 1.5–2.2 queries for the two partial-reuse methods "
                      "(1.2–1.5 for naive)", readme)
        self.assertEqual(" / ".join(f"{chunks[s]:.0f}" for s in order), "141 / 369 / 725")
        self.assertIn("(141 / 369 / 725 ms)", readme)
        sp = [mu[s]["full"] / mu[s][m] for s in order for m in ("cacheblend", "prophetkv")]
        self.assertEqual(f"{min(sp):.1f}–{max(sp):.1f}x", "2.4–3.5x")
        self.assertIn("2.4–3.5x faster than full at every size", readme)
        slow = [100 * (mu[s]["prophetkv"] / mu[s]["cacheblend"] - 1) for s in order]
        self.assertEqual(f"{round(min(slow))}–{round(max(slow))} %", "11–21 %")
        self.assertIn("ProphetKV is 11–21 % slower than CacheBlend", readme)
        acc = {m["mode"]: m for m in _load("latency_account_3b_n150_cudnn.json")["modes"]}
        self.assertEqual(f"{acc['full']['sec_mode_mean'] * 1000:.1f} ms", "232.7 ms")
        self.assertIn("the n = 150 mean is 232.7 ms", readme)

    def test_default_attention_vs_cudnn_timing_tables_match_json(self):
        """Default SDPA kernel vs cuDNN masked attention at 0.5B/1.5B/3B:
        the rows, differences, percentages, peaks, chunk prefill, ratios
        and README sentence recompute from the stored JSONs."""
        from bench.timing import sample_stats
        text = (ROOT / "docs" / "FINDINGS.md").read_text()
        norm = " ".join(text.split())
        readme = " ".join((ROOT / "README.md").read_text().split())
        pairs = {"0.5B": ("Qwen2.5-0.5B", "timing_0.5b_n3_default_attn.json",
                          "timing_0.5b_n3_cudnn_r20.json"),
                 "1.5B": ("Qwen2.5-1.5B", "timing_1.5b_n3_default_attn.json",
                          "timing_1.5b_n3_cudnn.json"),
                 "3B": ("Qwen2.5-3B", "timing_3b_n3_default_attn.json",
                        "timing_3b_n3_cudnn.json")}
        labels = {"full": "full prefill", "naive": "naive reuse",
                  "cacheblend": "CacheBlend", "prophetkv": "ProphetKV"}
        minus = lambda x: x.replace("-", "\u2212")
        tags = ("0.5B", "1.5B", "3B")
        D, C = {}, {}
        for tag, (short, fd, fc) in pairs.items():
            a, b = _load(fd), _load(fc)
            self.assertEqual((a["masked_attention"], b["masked_attention"]),
                             ("default", "auto"), tag)
            self.assertEqual((a["layout"], a["softmax_domain"], a["torch"], a["gpu"]),
                             (b["layout"], b["softmax_domain"], b["torch"], b["gpu"]), tag)
            self.assertEqual([(r["index"], r["C"], r["Q"]) for r in a["examples"]],
                             [(r["index"], r["C"], r["Q"]) for r in b["examples"]], tag)
            for d, fn in ((a, fd), (b, fc)):
                self.assertEqual((d["warmups"], d["repeats"], d["n"], d["start"], d["p"],
                                  d["check_layer"], d["layout"], d["softmax_domain"]),
                                 (2, 20, 3, 0, 0.2, 1, "raw", "context"), fn)
                self.assertEqual([(r["index"], r["C"], r["Q"]) for r in d["examples"]],
                                 [(0, 6005, 45), (1, 5823, 41), (2, 5938, 42)], fn)
                for m in labels:
                    pooled = [x for r in d["examples"] for x in r["modes"][m]["samples_ms"]]
                    self.assertEqual(len(pooled), 60)
                    st = sample_stats(pooled)
                    s = d["summary"][m]
                    self.assertEqual((s["n_samples"], s["mean_ms"], s["median_ms"], s["p90_ms"]),
                                     (60, round(st["mean"], 2), round(st["median"], 2),
                                      round(st["p90"], 2)), (fn, m))
                    peak = sum(r["modes"][m]["peak_mb"] for r in d["examples"]) / 3
                    self.assertEqual(s["mean_peak_mb"], round(peak, 1), (fn, m))
                cpool = [x for r in d["examples"] for x in r["chunks_samples_ms"]]
                cst = sample_stats(cpool)
                ch = d["summary"]["chunks"]
                self.assertEqual((ch["n_samples"], ch["mean_ms"], ch["median_ms"], ch["p90_ms"]),
                                 (60, round(cst["mean"], 2), round(cst["median"], 2),
                                  round(cst["p90"], 2)), fn)
            D[tag], C[tag] = a["summary"], b["summary"]
            for m, lab in labels.items():
                da, db = D[tag][m]["mean_ms"], C[tag][m]["mean_ms"]
                diff = minus(f"{da - db:+.2f} ({100 * (da / db - 1):+.1f} %)")
                row = f"| {short} | {lab} | {da:.2f} | {db:.2f} | {diff} |"
                self.assertEqual(text.count(row + "\n"), 1, row)
        seq = lambda fn: " / ".join(fn(t) for t in tags)
        pct = lambda t, m: 100 * (D[t][m]["mean_ms"] / C[t][m]["mean_ms"] - 1)
        max_ctl = max(abs(pct(t, m)) for t in tags for m in ("full", "naive"))
        self.assertLess(max_ctl, 0.7)
        self.assertGreater(max_ctl, 0.6)
        self.assertIn("are unchanged (within 0.7 % at every size)", norm)
        # half-up on the stored 2-dp means: 260.45 - 206.40 = 54.05 -> 54.1
        from decimal import Decimal, ROUND_HALF_UP
        def d1(t, m):
            x = Decimal(str(D[t][m]["mean_ms"])) - Decimal(str(C[t][m]["mean_ms"]))
            return str(x.quantize(Decimal("0.1"), rounding=ROUND_HALF_UP))
        pk = seq(lambda t: d1(t, "prophetkv"))
        cb = seq(lambda t: d1(t, "cacheblend"))
        self.assertEqual((pk, cb), ("11.6 / 28.2 / 54.1", "11.7 / 26.6 / 53.1"))
        pkp = seq(lambda t: f"{pct(t, 'prophetkv'):+.1f}")
        cbp = seq(lambda t: f"{pct(t, 'cacheblend'):+.1f}")
        self.assertEqual(minus(pkp), "+25.7 / +26.8 / +26.2")
        self.assertEqual(minus(cbp), "+31.3 / +28.2 / +28.5")
        self.assertIn(f"removes {pk} ms from a ProphetKV call ({minus(pkp)} % on the default kernel) "
                      f"and {cb} ms from CacheBlend ({minus(cbp)} %) at 0.5B / 1.5B / 3B", norm)
        p0 = (D["0.5B"]["prophetkv"]["mean_peak_mb"], C["0.5B"]["prophetkv"]["mean_peak_mb"])
        self.assertEqual(f"{p0[0]:,.1f} vs {p0[1]:,.1f} MB", "1,219.2 vs 1,209.2 MB")
        self.assertIn("(1,219.2 vs 1,209.2 MB)", norm)
        rest = [abs(D[t]["prophetkv"]["mean_peak_mb"] - C[t]["prophetkv"]["mean_peak_mb"])
                for t in ("1.5B", "3B")]
        self.assertEqual(f"{max(rest):.1f}", "6.1")
        self.assertIn("differs by at most 6.1 MB at 1.5B and 3B", norm)
        for m in ("full", "naive", "cacheblend"):
            for t in tags:
                self.assertEqual(D[t][m]["mean_peak_mb"], C[t][m]["mean_peak_mb"], (t, m))
        chd = seq(lambda t: f"{D[t]['chunks']['mean_ms']:.2f}")
        chc = seq(lambda t: f"{C[t]['chunks']['mean_ms']:.2f}")
        self.assertEqual((chd, chc), ("142.41 / 370.15 / 731.38", "141.45 / 368.72 / 724.74"))
        self.assertLess(max(abs(100 * (D[t]["chunks"]["mean_ms"] /
                                       C[t]["chunks"]["mean_ms"] - 1)) for t in tags), 1.0)
        self.assertIn(f"{chd} ms on the default kernel vs {chc} ms, within 1 %", norm)
        self.assertEqual(seq(lambda t: f"{D[t]['cacheblend']['mean_ms'] / D[t]['full']['mean_ms']:.2f}x"),
                         "0.45x / 0.37x / 0.36x")
        self.assertEqual(seq(lambda t: f"{D[t]['prophetkv']['mean_ms'] / D[t]['full']['mean_ms']:.2f}x"),
                         "0.51x / 0.41x / 0.39x")
        self.assertEqual(seq(lambda t: f"{D[t]['prophetkv']['mean_ms'] / D[t]['cacheblend']['mean_ms']:.2f}x"),
                         "1.15x / 1.10x / 1.09x")
        self.assertIn("are 0.45x / 0.37x / 0.36x for CacheBlend and 0.51x / 0.41x / 0.39x for ProphetKV",
                      norm)
        self.assertIn("ProphetKV is 1.15x / 1.10x / 1.09x the CacheBlend time", norm)
        self.assertIn("timing_{0.5b,1.5b,3b}_n3_default_attn.json", norm)
        self.assertIn("a ProphetKV call costs 11.6 / 28.2 / 54.1 ms more (+25.7 / +26.8 / +26.2 %) "
                      "and CacheBlend 11.7 / 26.6 / 53.1 ms more (+31.3 / +28.2 / +28.5 %), while "
                      "full prefill and naive reuse are unchanged (within 0.7 %)", readme)
        self.assertIn("timing_{0.5b,1.5b,3b}_n3_default_attn.json", readme)

    def test_stage_profile_tables_match_json(self):
        """Stage I / select / Stage II / whole calls at 0.5B, 1.5B, 3B: the
        summary recomputes from the samples, the table rows, shares, sums,
        ratios and the agreement with the timing example-0 row are pinned."""
        import statistics
        from bench.latency import percentile
        text = (ROOT / "docs" / "FINDINGS.md").read_text()
        norm = " ".join(text.split())
        readme = " ".join((ROOT / "README.md").read_text().split())
        files = {"Qwen2.5-0.5B": "stage_profile_0.5b_example0_cudnn.json",
                 "Qwen2.5-1.5B": "stage_profile_1.5b_example0_cudnn.json",
                 "Qwen2.5-3B": "stage_profile_3b_example0_cudnn.json"}
        tm = {"Qwen2.5-0.5B": "timing_0.5b_n3_cudnn_r20.json",
              "Qwen2.5-1.5B": "timing_1.5b_n3_cudnn.json",
              "Qwen2.5-3B": "timing_3b_n3_cudnn.json"}
        stages = ("query_pass", "select", "stage2", "prophetkv", "cacheblend")
        order = ("Qwen2.5-0.5B", "Qwen2.5-1.5B", "Qwen2.5-3B")
        data = {}
        for short, fn in files.items():
            d = _load(fn)
            data[short] = d
            self.assertEqual((d["index"], d["C"], d["Q"], d["p"], d["check_layer"],
                              d["warmups"], d["repeats"], d["n_selected"]),
                             (0, 6005, 45, 0.2, 1, 2, 10, 1201), fn)
            self.assertEqual((d["softmax_domain"], d["masked_attention"]), ("context", "auto"))
            for k in stages:
                xs = d["samples_ms"][k]
                self.assertEqual(len(xs), 10)
                st = d["summary"][k]
                # the summary is computed from the unrounded samples; the stored
                # sample list is rounded to 2 dp, so allow 0.01 ms
                for got, want in ((st["mean_ms"], round(statistics.fmean(xs), 2)),
                                  (st["median_ms"], round(percentile(xs, 0.5), 2)),
                                  (st["p90_ms"], round(percentile(xs, 0.9), 2))):
                    self.assertLessEqual(abs(round(got * 100) - round(want * 100)), 1,
                                         (fn, k, got, want))
            sm = d["summary"]
            from decimal import Decimal, ROUND_HALF_UP
            def h1(x):
                return str(Decimal(str(x)).quantize(Decimal("0.1"), rounding=ROUND_HALF_UP))
            def t(k):
                # half-up from the 10 stored samples, not from the rounded summary
                xs = d["samples_ms"][k]
                return (f"{h1(statistics.fmean(xs))} / {h1(percentile(xs, 0.5))} / "
                        f"{h1(percentile(xs, 0.9))}")
            sel = sm["select"]
            sel_txt = (f"{sel['mean_ms']:.2f} / {sel['median_ms']:.2f} / {sel['p90_ms']:.2f}")
            row = (f"| {short} | {t('query_pass')} | {sel_txt} | {t('stage2')} | "
                   f"{t('prophetkv')} | {t('cacheblend')} |")
            self.assertEqual(text.count(row + "\n"), 1, row)
        sums, s2, s1, gaps, ratios, cls = [], [], [], [], [], []
        for short in order:
            sm = data[short]["summary"]
            tot = sm["query_pass"]["mean_ms"] + sm["select"]["mean_ms"] + sm["stage2"]["mean_ms"]
            sums.append(f"{tot:.1f}")
            s2.append(f"{100 * sm['stage2']['mean_ms'] / tot:.0f}")
            s1.append(f"{100 * sm['query_pass']['mean_ms'] / tot:.0f}")
            gaps.append(f"{sm['prophetkv']['mean_ms'] - tot:.2f}")
            ratios.append(f"{sm['prophetkv']['mean_ms'] / sm['cacheblend']['mean_ms']:.2f}x")
            cls.append(f"{sm['select']['mean_ms']:.2f}")
        self.assertEqual(" / ".join(sums), "48.0 / 104.7 / 205.2")
        self.assertEqual(" / ".join(s2), "73 / 79 / 82")
        self.assertEqual(" / ".join(s1), "27 / 20 / 18")
        self.assertIn("= 73 % / 79 % / 82 % of Stage I + select + Stage II (48.0 / 104.7 / "
                      "205.2 ms at 0.5B / 1.5B / 3B)", norm)
        self.assertIn("is 12.9 / 21.4 / 36.8 ms, 27 % / 20 % / 18 %", norm)
        self.assertEqual(gaps, ["-1.72", "-0.52", "-0.51"])
        gap_txt = " / ".join(g.replace("-", "\u2212") for g in gaps)
        self.assertIn(f"within 1.8 ms ({gap_txt} ms: the extra is launch latency", norm)
        self.assertIn("example-0 means of the repeat-20 timing run", norm)
        self.assertEqual(cls, ["0.18", "0.18", "0.19"])
        self.assertIn("is 0.18–0.19 ms at every size", norm)
        self.assertEqual(" / ".join(ratios), "1.19x / 1.13x / 1.12x")
        self.assertIn("costs ProphetKV 1.19x / 1.13x / 1.12x the CacheBlend time", norm)
        tp, tc, pk, cb = [], [], [], []
        for short in order:
            ex0 = _load(tm[short])["examples"][0]["modes"]
            sm = data[short]["summary"]
            tp.append(f"{100 * (sm['prophetkv']['mean_ms'] - ex0['prophetkv']['ms']) / ex0['prophetkv']['ms']:+.1f}")
            tc.append(f"{100 * (sm['cacheblend']['mean_ms'] - ex0['cacheblend']['ms']) / ex0['cacheblend']['ms']:+.1f}")
            pk.append(f"{ex0['prophetkv']['ms']:.1f}")
            cb.append(f"{ex0['cacheblend']['ms']:.1f}")
        minus = lambda x: x.replace("-", "\u2212")
        self.assertEqual(minus(" / ".join(tp)), "+1.0 / \u22120.9 / \u22121.6")
        self.assertEqual(minus(" / ".join(tc)), "+4.2 / \u22122.2 / \u22122.5")
        # the largest disagreement is CacheBlend 0.5B, +4.17 %, inside "within 5 %"
        worst = max(abs(float(x)) for x in tp + tc)
        self.assertLess(worst, 5.0)
        self.assertGreater(worst, 4.0)
        self.assertIn("(ProphetKV " + " / ".join(pk) + " ms, CacheBlend " + " / ".join(cb) +
                      " ms) within 5 % (stage profile " + minus(" / ".join(tp)) +
                      " % for ProphetKV, " + minus(" / ".join(tc)) + " % for CacheBlend)", norm)
        old = _load("stage_profile_0.5b_example0.json")
        qp, st2 = old["query_pass_ms"], old["stage2_ms"]
        self.assertEqual(old["repeats"], 3)
        self.assertIn("(`stage_profile_0.5b_example0.json`, 3 repeats, pre-lmhead, pre-cuDNN)",
                      norm)
        self.assertIn(f"Stage I {min(qp):.1f}\u2013{max(qp):.1f} ms and Stage II "
                      f"{min(st2):.1f}\u2013{max(st2):.1f} ms", norm)
        # 63.4 -> 47.7 ms come from the two timing files, not the stage profile
        p_old = _load("timing_0.5b_n3.json")["summary"]["prophetkv"]["mean_ms"]
        p_new = _load("timing_0.5b_n3_cudnn.json")["summary"]["prophetkv"]["mean_ms"]
        self.assertEqual((f"{p_old:.1f}", f"{p_new:.1f}"), ("63.4", "47.7"))
        # the old stage-profile file itself gives a different whole-call mean (64.8 ms)
        self.assertNotEqual(f"{statistics.fmean(old['prophetkv_ms']):.1f}", f"{p_old:.1f}")
        self.assertIn(f"which in the single-sample timing runs cut the whole 0.5B ProphetKV call "
                      f"from {p_old:.1f} ms (`timing_0.5b_n3.json`) to {p_new:.1f} ms "
                      f"(`timing_0.5b_n3_cudnn.json`)", norm)
        self.assertIn(f"the Stage II drop to {data['Qwen2.5-0.5B']['summary']['stage2']['mean_ms']:.1f} ms",
                      norm)
        self.assertIn("ProphetKV's Stage II is 35.0 / 83.1 / 168.2 ms (73 / 79 / 82 % of Stage I + "
                      "select + Stage II) and Stage I 12.9 / 21.4 / 36.8 ms at 0.5B / 1.5B / 3B",
                      readme)

    def test_stage2_breakdown_tables_match_json(self):
        """Inside Stage II at 0.5B / 1.5B / 3B: rows, totals, shares,
        replica-vs-engine gap, event-record count and README sentence
        recompute from the stored JSONs."""
        import statistics
        from decimal import Decimal, ROUND_HALF_UP
        from bench.latency import percentile
        text = (ROOT / "docs" / "FINDINGS.md").read_text()
        norm = " ".join(text.split())
        readme = " ".join((ROOT / "README.md").read_text().split())
        files = {"0.5B": "stage2_breakdown_0.5b_example0_cudnn.json",
                 "1.5B": "stage2_breakdown_1.5b_example0_cudnn.json",
                 "3B": "stage2_breakdown_3b_example0_cudnn.json"}
        tags = ("0.5B", "1.5B", "3B")
        labels = {"attention": "attention (`_attend`, cuDNN masked)",
                  "mlp": "MLP + post-attention norm + residual",
                  "qkv_rope": "q/k/v projections + input norm + RoPE",
                  "o_proj": "o_proj + residual",
                  "kv_scatter": "KV scatter (clone + index + cat)",
                  "setup": "setup (embed, mask, RoPE tables)",
                  "lm_head": "final norm + lm_head (last row)"}
        data = {}
        for tag in tags:
            d = _load(files[tag])
            data[tag] = d
            self.assertEqual((d["index"], d["C"], d["Q"], d["p"], d["warmups"],
                              d["repeats"], d["n_selected"]),
                             (0, 6005, 45, 0.2, 2, 10, 1201), tag)
            self.assertEqual((d["softmax_domain"], d["masked_attention"]), ("context", "auto"))
            self.assertEqual(d["n_layers"], {"0.5B": 24, "1.5B": 28, "3B": 36}[tag])
            self.assertTrue(d["replica_logits_equal"], tag)
            self.assertEqual(d["replica_max_abs_diff"], 0.0)
            self.assertEqual(list(d["segments"]), ["setup", "qkv_rope", "kv_scatter",
                                                   "attention", "o_proj", "mlp", "lm_head"])
            for k in d["segments"]:
                xs = d["samples_ms"][k]
                self.assertEqual(len(xs), 10)
                st = d["summary"][k]
                for got, want in ((st["mean_ms"], round(statistics.fmean(xs), 2)),
                                  (st["median_ms"], round(percentile(xs, 0.5), 2)),
                                  (st["p90_ms"], round(percentile(xs, 0.9), 2))):
                    self.assertLessEqual(abs(round(got * 100) - round(want * 100)), 1,
                                         (tag, k, got, want))
            for k, xs in (("replica_total", d["replica_total_samples_ms"]),
                          ("engine_partial", d["engine_partial_samples_ms"])):
                self.assertEqual(len(xs), 10)
                self.assertLessEqual(abs(round(d[k]["mean_ms"] * 100) -
                                         round(statistics.fmean(xs) * 100)), 1, (tag, k))
        for k in labels:
            means = [data[t]["summary"][k]["mean_ms"] for t in tags]
            row = f"| {labels[k]} | {means[0]:.2f} | {means[1]:.2f} | {means[2]:.2f} |"
            self.assertEqual(text.count(row + "\n"), 1, row)
        tot = [data[t]["replica_total"]["mean_ms"] for t in tags]
        eng = [data[t]["engine_partial"]["mean_ms"] for t in tags]
        for lab, xs in (("replica total (sum of stages)", tot),
                        ("engine `_partial_forward` (one event pair)", eng)):
            row = f"| {lab} | " + " | ".join(f"{x:.2f}" for x in xs) + " |"
            self.assertEqual(text.count(row + "\n"), 1, row)
        def share(t, k):
            return 100 * data[t]["summary"][k]["mean_ms"] / data[t]["replica_total"]["mean_ms"]
        self.assertEqual([f"{share(t, 'attention'):.1f}" for t in tags], ["44.0", "30.3", "29.2"])
        self.assertEqual([f"{share(t, 'mlp'):.1f}" for t in tags], ["39.1", "55.2", "57.3"])
        def p1(t, k):
            return f"{data[t]['summary'][k]['mean_ms']:.2f} ms ({share(t, k):.1f} %)"
        self.assertIn(f"attention {p1('0.5B', 'attention')} vs MLP {p1('0.5B', 'mlp')}", norm)
        self.assertIn(f"MLP takes over: {p1('1.5B', 'mlp')} and {p1('3B', 'mlp')} vs attention "
                      f"{p1('1.5B', 'attention')} and {p1('3B', 'attention')}", norm)
        both = [f"{100 * (data[t]['summary']['attention']['mean_ms'] + data[t]['summary']['mlp']['mean_ms']) / data[t]['replica_total']['mean_ms']:.0f}" for t in tags]
        self.assertEqual(both, ["83", "86", "86"])
        self.assertIn("Attention + MLP are 83 / 86 / 86 % of Stage II", norm)
        for k, key in (("qkv_rope", "q/k/v + RoPE"), ("o_proj", "o_proj"),
                       ("kv_scatter", "KV scatter")):
            vals = " / ".join(f"{share(t, k):.1f}" for t in tags)
            self.assertIn(f"{key} {vals} %", norm)
        small = max(share(t, k) for t in tags for k in ("setup", "lm_head"))
        self.assertLess(small, 1.4)
        self.assertGreater(small, 1.3)
        self.assertIn("setup and lm_head each at most 1.4 %", norm)
        ev = [5 * data[t]["n_layers"] + 2 for t in tags]
        self.assertEqual(ev, [122, 142, 182])
        self.assertIn("include the overhead of the 122 / 142 / 182 event records after the first", norm)
        diff = [data[t]["replica_total"]["mean_ms"] - data[t]["engine_partial"]["mean_ms"]
                for t in tags]
        self.assertEqual([f"{x:.2f}" for x in diff], ["0.49", "0.32", "3.10"])
        pct = [100 * (data[t]["replica_total"]["mean_ms"] /
                      data[t]["engine_partial"]["mean_ms"] - 1) for t in tags]
        self.assertEqual([f"{x:+.1f}" for x in pct], ["+1.5", "+0.4", "+1.9"])
        self.assertIn("by 0.49 / 0.32 / 3.10 ms (+1.5 / +0.4 / +1.9 %)", norm)
        r, e = data["3B"]["replica_total"], data["3B"]["engine_partial"]
        self.assertIn(f"3B replica total mean {r['mean_ms']:.2f}, median {r['median_ms']:.2f}, "
                      f"p90 {r['p90_ms']:.2f} ms; engine {e['mean_ms']:.2f}, {e['median_ms']:.2f}, "
                      f"{e['p90_ms']:.2f}", norm)
        xs15 = sorted(data["1.5B"]["replica_total_samples_ms"])
        self.assertEqual(f"{xs15[-1]:.2f}", "93.21")
        self.assertEqual((f"{xs15[0]:.2f}", f"{xs15[-2]:.2f}"), ("77.59", "83.00"))
        xs3 = sorted(data["3B"]["replica_total_samples_ms"])
        self.assertEqual([f"{x:.2f}" for x in xs3[-3:]], ["180.24", "186.98", "199.40"])
        self.assertEqual((f"{xs3[0]:.2f}", f"{xs3[-4]:.2f}"), ("158.66", "164.31"))
        self.assertIn("the 1.5B run had one slow repeat (93.21 ms vs 77.59–83.00 ms for the other "
                      "nine) and the 3B run three (180.24 / 186.98 / 199.40 ms vs 158.66–164.31 ms "
                      "for the other seven", norm)
        # the seven displayed stage means sum to the replica total (within rounding)
        for t in tags:
            sm = [data[t]["summary"][k]["mean_ms"] for k in labels]
            self.assertLessEqual(abs(sum(sm) - data[t]["replica_total"]["mean_ms"]), 0.011, t)
        spm = [f"{_load(f'stage_profile_{t.lower()}_example0_cudnn.json')['summary']['stage2']['mean_ms']:.2f}"
               for t in tags]
        self.assertEqual(spm, ["34.96", "83.07", "168.18"])
        self.assertIn("(34.96 / 83.07 / 168.18 ms)", norm)
        dd = [float(s) - x for s, x in zip(spm, eng)]
        self.assertEqual([f"{x:.2f}" for x in dd], ["1.95", "2.16", "1.22"])
        pct_sp = [100 * x / float(s) for x, s in zip(dd, spm)]
        self.assertEqual([f"{x:.1f}" for x in pct_sp], ["5.6", "2.6", "0.7"])
        self.assertEqual(f"{min(pct_sp):.1f}–{max(pct_sp):.1f} %", "0.7–5.6 %")
        self.assertIn("1.2–2.2 ms (0.7–5.6 %)", norm)
        h = lambda x: str(Decimal(str(x)).quantize(Decimal("0.1"), rounding=ROUND_HALF_UP))
        att = " / ".join(h(data[t]["summary"]["attention"]["mean_ms"]) for t in tags)
        mls = " / ".join(h(data[t]["summary"]["mlp"]["mean_ms"]) for t in tags)
        self.assertEqual((att, mls), ("14.7 / 24.6 / 49.6", "13.1 / 44.9 / 97.5"))
        self.assertIn(f"attention {att} ms (44.0 / 30.3 / 29.2 %) and MLP {mls} ms "
                      f"(39.1 / 55.2 / 57.3 %)", readme)
        self.assertIn("every other stage is at most 9.2 % of the Stage II time", readme)
        mx = max(share(t, k) for t in tags for k in ("qkv_rope", "o_proj", "kv_scatter",
                                                     "setup", "lm_head"))
        self.assertLess(mx, 9.2)
        self.assertGreater(mx, 9.1)


    def test_stage2_breakdown_p002_tables_match_json(self):
        """Inside Stage II at p = 0.02 (120 selected tokens): rows, the drop
        from the p = 0.2 breakdown, shares, marginal slopes, replica-vs-engine
        gap, sample ranges and the cross-checks against the timing sweep and
        the stage profile recompute from the stored JSONs."""
        import statistics
        from bench.latency import percentile
        text = (ROOT / "docs" / "FINDINGS.md").read_text()
        norm = " ".join(text.split())
        readme = " ".join((ROOT / "README.md").read_text().split())
        tags = ("0.5B", "1.5B", "3B")
        labels = {"attention": "attention (`_attend`, cuDNN masked)",
                  "mlp": "MLP + post-attention norm + residual",
                  "qkv_rope": "q/k/v projections + input norm + RoPE",
                  "o_proj": "o_proj + residual",
                  "kv_scatter": "KV scatter (clone + index + cat)",
                  "setup": "setup (embed, mask, RoPE tables)",
                  "lm_head": "final norm + lm_head (last row)"}
        models = {"0.5B": "Qwen/Qwen2.5-0.5B-Instruct",
                  "1.5B": "Qwen/Qwen2.5-1.5B-Instruct",
                  "3B": "Qwen/Qwen2.5-3B-Instruct"}
        new, old = {}, {}
        for t in tags:
            d = _load(f"stage2_breakdown_{t.lower()}_example0_p0.02_cudnn.json")
            new[t] = d
            self.assertEqual((d["index"], d["C"], d["Q"], d["p"], d["warmups"],
                              d["repeats"], d["n_selected"]),
                             (0, 6005, 45, 0.02, 2, 10, 120), t)
            self.assertEqual((d["softmax_domain"], d["masked_attention"]), ("context", "auto"))
            self.assertEqual(d["model"], models[t])
            self.assertEqual(d["dataset"], "../ref/cacheblend-ref/inputs/musique_s.json")
            self.assertEqual(d["n_layers"], {"0.5B": 24, "1.5B": 28, "3B": 36}[t])
            self.assertTrue(d["replica_logits_equal"], t)
            self.assertEqual(d["replica_max_abs_diff"], 0.0)
            self.assertEqual(list(d["segments"]), ["setup", "qkv_rope", "kv_scatter",
                                                   "attention", "o_proj", "mlp", "lm_head"])
            for k in d["segments"]:
                xs = d["samples_ms"][k]
                self.assertEqual(len(xs), 10)
                st = d["summary"][k]
                for got, want in ((st["mean_ms"], round(statistics.fmean(xs), 2)),
                                  (st["median_ms"], round(percentile(xs, 0.5), 2)),
                                  (st["p90_ms"], round(percentile(xs, 0.9), 2))):
                    self.assertLessEqual(abs(round(got * 100) - round(want * 100)), 1,
                                         (t, k, got, want))
            for k, xs in (("replica_total", d["replica_total_samples_ms"]),
                          ("engine_partial", d["engine_partial_samples_ms"])):
                self.assertEqual(len(xs), 10)
                self.assertLessEqual(abs(round(d[k]["mean_ms"] * 100) -
                                         round(statistics.fmean(xs) * 100)), 1, (t, k))
            old[t] = _load(f"stage2_breakdown_{t.lower()}_example0_cudnn.json")
            self.assertEqual((old[t]["p"], old[t]["n_selected"]), (0.2, 1201))
        # p = 0.02 table
        for k in labels:
            means = [new[t]["summary"][k]["mean_ms"] for t in tags]
            row = f"| {labels[k]} | {means[0]:.2f} | {means[1]:.2f} | {means[2]:.2f} |"
            self.assertEqual(text.count(row + "\n"), 1, row)
        for lab, key in (("replica total (sum of stages)", "replica_total"),
                         ("engine `_partial_forward` (one event pair)", "engine_partial")):
            row = f"| {lab} | " + " | ".join(f"{new[t][key]['mean_ms']:.2f}" for t in tags) + " |"
            self.assertEqual(text.count(row + "\n"), 1, row)
        # drop table
        tot_drop = [old[t]["replica_total"]["mean_ms"] - new[t]["replica_total"]["mean_ms"] for t in tags]
        self.assertEqual([f"{x:.2f}" for x in tot_drop], ["14.59", "58.14", "132.04"])
        row = "| replica total (sum of stages) | " + " | ".join(f"{x:.2f}" for x in tot_drop) + " | |"
        self.assertEqual(text.count(row + "\n"), 1, row)
        drop = {k: [old[t]["summary"][k]["mean_ms"] - new[t]["summary"][k]["mean_ms"] for t in tags]
                for k in labels}
        sh = {k: " / ".join(f"{100 * x / y:.1f}" for x, y in zip(drop[k], tot_drop)) for k in labels}
        for k in labels:
            row = (f"| {labels[k]} | " + " | ".join(f"{x:.2f}" for x in drop[k]) + f" | {sh[k]} % |")
            self.assertEqual(text.count(row + "\n"), 1, row)
        self.assertEqual(sh["mlp"], "73.1 / 65.0 / 62.6")
        self.assertEqual(sh["attention"], "11.4 / 23.4 / 25.6")
        self.assertEqual(sh["qkv_rope"], "10.7 / 7.7 / 7.4")
        self.assertEqual(sh["o_proj"], "4.0 / 3.4 / 4.0")
        self.assertEqual(sh["setup"], "0.5 / 0.2 / 0.2")
        self.assertEqual(sh["kv_scatter"], "0.3 / 0.3 / 0.2")
        self.assertEqual(sh["lm_head"], "0.0 / 0.0 / 0.0")
        sums = [sum(drop[k][i] for k in labels) for i in range(3)]
        self.assertEqual(" / ".join(f"{x:.2f}" for x in sums), "14.59 / 58.14 / 132.05")
        self.assertLess(abs(sums[0] - tot_drop[0]), 1e-9)
        self.assertLess(abs(sums[1] - tot_drop[1]), 1e-9)
        self.assertLessEqual(abs(sums[2] - tot_drop[2]), 0.011)
        self.assertEqual(f"{sum(old['3B']['summary'][k]['mean_ms'] for k in labels):.2f}", "170.07")
        self.assertEqual(f"{old['3B']['replica_total']['mean_ms']:.2f}", "170.06")
        self.assertIn("The 3B stage drops add to 132.05 ms, 0.01 above the replica-total row: in the "
                      "p = 0.2 3B JSON the stored stage means sum to 170.07 ms while the stored "
                      "`replica_total` is 170.06 ms.", norm)
        small = [100 * (drop["setup"][i] + drop["kv_scatter"][i] + drop["lm_head"][i]) / tot_drop[i]
                 for i in range(3)]
        self.assertEqual(f"{max(small):.4f}", "0.8225")
        ceil_small = math.ceil(max(small) * 10) / 10
        self.assertEqual(f"{ceil_small:.1f}", "0.9")
        self.assertIn(f"setup, KV scatter and lm_head together at most {ceil_small:.1f} %", norm)
        # shares at p = 0.02
        def share(t, k):
            return 100 * new[t]["summary"][k]["mean_ms"] / new[t]["replica_total"]["mean_ms"]
        att01 = " / ".join(f"{share(t, 'attention'):.1f}" for t in tags)
        self.assertEqual(att01, "69.1 / 47.7 / 41.8")
        self.assertEqual(" / ".join(f"{share(t, 'mlp'):.1f}" for t in tags), "12.8 / 30.4 / 38.8")
        both = " / ".join(f"{100 * (new[t]['summary']['attention']['mean_ms'] + new[t]['summary']['mlp']['mean_ms']) / new[t]['replica_total']['mean_ms']:.1f}" for t in tags)
        self.assertEqual(both, "81.9 / 78.2 / 80.5")
        others = [max(share(t, k) for k in ("qkv_rope", "o_proj", "kv_scatter", "setup", "lm_head"))
                  for t in tags]
        self.assertEqual(f"{max(others):.1f}", "9.4")
        self.assertEqual(" / ".join(f"{share(t, 'qkv_rope'):.1f}" for t in tags), "8.0 / 9.4 / 8.7")
        self.assertIn(f"13.07 / 11.02 / 15.88 ms = {att01} % of the replica total (44.0 / 30.3 / 29.2 % at "
                      f"p = 0.2)", norm)
        self.assertIn(f"MLP falls to 2.42 / 7.03 / 14.74 ms (12.8 / 30.4 / 38.8 %); attention + MLP are "
                      f"{both} % of the total and every other stage is at most {max(others):.1f} % "
                      f"(q/k/v 8.0 / 9.4 / 8.7 %)", norm)
        # row count and attention fall
        rows = (1201 + 45) / (120 + 45)
        self.assertEqual(f"{rows:.1f}", "7.6")
        falls = " / ".join(f"{100 * (1 - new[t]['summary']['attention']['mean_ms'] / old[t]['summary']['attention']['mean_ms']):.1f}" for t in ("1.5B", "3B"))
        self.assertEqual(falls, "55.2 / 68.0")
        self.assertIn(f"when the rows are cut {rows:.1f}x (13.07 vs 14.73 ms), so there its cost is set mainly by "
                      f"the context width, not the row count; at 1.5B and 3B it drops 55.2 % and 68.0 %", norm)
        # marginal slopes per 1,000 fewer selected tokens
        def p1k(k):
            return " / ".join(f"{x / 1.081:.1f}" for x in drop[k])
        self.assertEqual(p1k("mlp"), "9.9 / 35.0 / 76.5")
        self.assertEqual(p1k("attention"), "1.5 / 12.6 / 31.2")
        self.assertEqual(p1k("qkv_rope"), "1.4 / 4.1 / 9.1")
        self.assertEqual(p1k("o_proj"), "0.5 / 1.9 / 4.8")
        tot_sl = " / ".join(f"{x / 1.081:.1f}" for x in tot_drop)
        self.assertEqual(tot_sl, "13.5 / 53.8 / 122.1")
        self.assertIn(f"Per 1,000 fewer selected tokens the replica total falls {tot_sl} ms, of which MLP "
                      f"{p1k('mlp')} ms, attention {p1k('attention')} ms, q/k/v {p1k('qkv_rope')} ms and o_proj "
                      f"{p1k('o_proj')} ms", norm)
        eng_drop = [old[t]["engine_partial"]["mean_ms"] - new[t]["engine_partial"]["mean_ms"] for t in tags]
        self.assertEqual(" / ".join(f"{x:.2f}" for x in eng_drop), "14.40 / 58.12 / 129.55")
        eng_sl = [x / 1.081 for x in eng_drop]
        self.assertEqual(" / ".join(f"{x:.1f}" for x in eng_sl), "13.3 / 53.8 / 119.8")
        ts = {t: {pp: _load(f"timing_{t.lower()}_n1_p{pp}.json")["summary"] for pp in ("0.02", "0.2")}
              for t in tags}
        cb_f = [(ts[t]["0.2"]["cacheblend"]["mean_ms"] - ts[t]["0.02"]["cacheblend"]["mean_ms"]) / 1.081
                for t in tags]
        pk_f = [(ts[t]["0.2"]["prophetkv"]["mean_ms"] - ts[t]["0.02"]["prophetkv"]["mean_ms"]) / 1.081
                for t in tags]
        self.assertEqual(" / ".join(f"{x:.1f}" for x in cb_f), "13.6 / 54.9 / 119.8")
        self.assertEqual(" / ".join(f"{x:.1f}" for x in pk_f), "15.8 / 56.1 / 123.5")
        d_cb = " / ".join(f"{abs(a - b):.1f}" for a, b in zip(eng_sl, cb_f))
        d_pk = " / ".join(f"{abs(a - b):.1f}" for a, b in zip(eng_sl, pk_f))
        self.assertEqual((d_cb, d_pk), ("0.3 / 1.1 / 0.1", "2.5 / 2.3 / 3.6"))
        cb_vals = ", ".join(f"{ts[t]['0.2']['cacheblend']['mean_ms']:.2f} \u2192 "
                            f"{ts[t]['0.02']['cacheblend']['mean_ms']:.2f}" for t in tags)
        self.assertEqual(cb_vals, "37.18 \u2192 22.48, 93.97 \u2192 34.67, 189.25 \u2192 59.79")
        self.assertIn(f"The engine's `_partial_forward` falls 14.40 / 58.12 / 129.55 ms "
                      f"({' / '.join(f'{x:.1f}' for x in eng_sl)} ms per 1,000) \u2014 within {d_cb} ms per 1,000 "
                      f"of the whole-call CacheBlend slope over the same two p points in the timing sweep "
                      f"({cb_vals} ms: {' / '.join(f'{x:.1f}' for x in cb_f)} ms per 1,000); the differences are "
                      f"taken from the stored summary means before display rounding", norm)
        self.assertIn(f"The whole-call ProphetKV slope over those two points is {' / '.join(f'{x:.1f}' for x in pk_f)} "
                      f"ms per 1,000, {d_pk} ms above the engine `_partial_forward` slope (also computed before "
                      f"display rounding) \u2014 the Stage I + selection cost does not depend on p, so the two "
                      f"come from separate runs (the timing sweep and this breakdown)", norm)
        self.assertIn(f"Most of the Stage II drop from p = 0.2 to p = 0.02 is MLP ({sh['mlp']} % of the "
                      f"{' / '.join(f'{x:.2f}' for x in tot_drop)} ms replica drop); attention is {sh['attention']} %, "
                      f"q/k/v {sh['qkv_rope']} %, o_proj {sh['o_proj']} %", norm)
        # replica vs engine gap and sample ranges
        gap = [new[t]["replica_total"]["mean_ms"] - new[t]["engine_partial"]["mean_ms"] for t in tags]
        gap_pct = [100 * (new[t]["replica_total"]["mean_ms"] / new[t]["engine_partial"]["mean_ms"] - 1)
                   for t in tags]
        self.assertEqual(" / ".join(f"{x:.2f}" for x in gap), "0.30 / 0.30 / 0.61")
        self.assertEqual(" / ".join(f"{x:+.1f}" for x in gap_pct), "+1.6 / +1.3 / +1.6")
        old_gap = " / ".join(f"{old[t]['replica_total']['mean_ms'] - old[t]['engine_partial']['mean_ms']:+.2f}"
                             for t in tags)
        self.assertEqual(old_gap, "+0.49 / +0.32 / +3.10")
        self.assertIn(f"The replica total exceeds the engine `_partial_forward` by {' / '.join(f'{x:.2f}' for x in gap)} "
                      f"ms ({' / '.join(f'{x:+.1f}' for x in gap_pct)} %) at p = 0.02 (event overhead; "
                      f"{old_gap} ms at p = 0.2, where the 3B run was noisy)", norm)
        rngs = [f"{min(new[t]['replica_total_samples_ms']):.2f}\u2013{max(new[t]['replica_total_samples_ms']):.2f}"
                for t in tags]
        self.assertEqual(rngs, ["18.82\u201319.01", "22.97\u201323.17", "37.63\u201338.44"])
        self.assertIn(f"The 10 replica totals are tight at this p ({', '.join(rngs)} ms), with no slow repeat", norm)
        # cross-check against the timing sweep and the stage profile
        diff = [ts[t]["0.02"]["prophetkv"]["mean_ms"] - new[t]["engine_partial"]["mean_ms"] for t in tags]
        self.assertEqual(" / ".join(f"{x:.2f}" for x in diff), "10.09 / 22.10 / 39.06")
        sp = {t: _load(f"stage_profile_{t.lower()}_example0_cudnn.json")["summary"] for t in tags}
        si = [sp[t]["query_pass"]["mean_ms"] + sp[t]["select"]["mean_ms"] for t in tags]
        self.assertEqual(" / ".join(f"{x:.2f}" for x in si), "13.04 / 21.59 / 37.03")
        asm = [new[t]["engine_partial"]["mean_ms"] + s for t, s in zip(tags, si)]
        self.assertEqual(" / ".join(f"{x:.2f}" for x in asm), "31.65 / 44.38 / 74.44")
        pct = [100 * (a / ts[t]["0.02"]["prophetkv"]["mean_ms"] - 1) for a, t in zip(asm, tags)]
        pct_s = " / ".join(f"{x:+.1f}".replace("-", "\u2212") for x in pct)
        self.assertEqual(pct_s, "+10.3 / \u22121.1 / \u22122.7")
        self.assertIn(f"the timing sweep's ProphetKV call at p = 0.02 is 28.70 / 44.89 / 76.47 ms; minus this "
                      f"run's Stage II `_partial_forward` (18.61 / 22.79 / 37.41 ms) it leaves "
                      f"{' / '.join(f'{x:.2f}' for x in diff)} ms for Stage I plus selection, against "
                      f"`query_pass` + select {' / '.join(f'{x:.2f}' for x in si)} ms from the stage profile at "
                      f"p = 0.2 (the Stage I cost does not depend on p)", norm)
        self.assertIn(f"is {pct_s} % relative to the whole call; the pieces come from three separate runs", norm)
        # CacheBlend call vs replica
        cbg = [ts[t]["0.02"]["cacheblend"]["mean_ms"] - new[t]["replica_total"]["mean_ms"] for t in tags]
        self.assertEqual(" / ".join(f"{x:.2f}" for x in cbg), "3.57 / 11.58 / 21.77")
        self.assertIn(f"its p = 0.02 time in the timing sweep (22.48 / 34.67 / 59.79 ms) is "
                      f"{' / '.join(f'{x:.2f}' for x in cbg)} ms above the Stage II replica total "
                      f"(18.91 / 23.09 / 38.02 ms)", norm)
        # convention sentence: the replica sample ranges are a listed exception
        self.assertIn("the Stage II breakdown replica sample ranges (min\u2013max of the stored per-call "
                      "samples)", norm)
        sp0 = _load("stage_profile_0.5b_example0.json")
        self.assertEqual(("summary" in sp0, "query_pass_ms" in sp0), (False, True))
        self.assertEqual((f"{min(sp0['query_pass_ms']):.1f}", f"{max(sp0['query_pass_ms']):.1f}",
                          f"{min(sp0['stage2_ms']):.1f}", f"{max(sp0['stage2_ms']):.1f}"),
                         ("11.6", "14.9", "49.6", "58.5"))
        self.assertIn("has Stage I 11.6\u201314.9 ms and Stage II 49.6\u201358.5 ms", norm)
        self.assertIn("the 0.5B stage-profile ranges quoted for `stage_profile_0.5b_example0.json` "
                      "(min\u2013max of its raw per-call arrays; the file has no summary fields)", norm)
        # README
        att3 = " / ".join(f"{new[t]['summary']['attention']['mean_ms']:.2f}" for t in tags)
        tot3 = " / ".join(f"{new[t]['replica_total']['mean_ms']:.2f}" for t in tags)
        self.assertEqual((att3, tot3), ("13.07 / 11.02 / 15.88", "18.91 / 23.09 / 38.02"))
        self.assertIn(f"A Stage II breakdown at p = 0.02 (`stage2_breakdown_{{0.5b,1.5b,3b}}_example0_p0.02_cudnn.json`) "
                      f"shows the masked attention over the full context as the largest stage: {att3} ms of the "
                      f"{tot3} ms Stage II total ({att01} %), while MLP is {sh['mlp']} % of the drop from p = 0.2 "
                      f"(1,201 \u2192 120 selected tokens)", readme)


    def test_p_sweep_timing_3b_tables_match_json(self):
        """3B GPU-time p sweep on example 0 (p = 0.1..0.5): rows, ratios,
        R*, slopes, agreement with the n = 3 run and drift recompute from
        the stored JSONs."""
        import statistics
        from bench.timing import sample_stats
        text = (ROOT / "docs" / "FINDINGS.md").read_text()
        norm = " ".join(text.split())
        readme = " ".join((ROOT / "README.md").read_text().split())
        ps = ("0.1", "0.2", "0.3", "0.5")
        sel = {}
        for p in ps:
            sw = _load(f"musique_3b_n150_sweep_p{p}.json")["examples"][0]
            self.assertEqual((sw["index"], sw["C"], sw["Q"]), (0, 6005, 45))
            sel[p] = sw["modes"]["prophetkv"]["selected"]
            self.assertEqual(sw["modes"]["cacheblend"]["selected"], sel[p])
        self.assertEqual([sel[p] for p in ps], [600, 1201, 1801, 3002])
        S, M = {}, {}
        for p in ps:
            d = _load(f"timing_3b_n1_p{p}.json")
            self.assertEqual((d["n"], d["start"], d["warmups"], d["repeats"], d["p"]),
                             (1, 0, 2, 20, float(p)))
            self.assertEqual((d["layout"], d["softmax_domain"], d["masked_attention"]),
                             ("raw", "context", "auto"))
            ex = d["examples"][0]
            self.assertEqual((ex["index"], ex["C"], ex["Q"]), (0, 6005, 45))
            self.assertEqual(list(ex["modes"]), ["full", "cacheblend", "prophetkv"])
            for m in ex["modes"]:
                xs = ex["modes"][m]["samples_ms"]
                self.assertEqual(len(xs), 20)
                st = sample_stats(xs)
                s = d["summary"][m]
                self.assertEqual((s["n_samples"], s["mean_ms"]),
                                 (20, round(st["mean"], 2)), (p, m))
            S[p] = d["summary"]
            # means recomputed from the 20 stored samples (not the rounded summary)
            M[p] = {m: statistics.fmean(ex["modes"][m]["samples_ms"]) for m in ex["modes"]}
            M[p]["chunks"] = statistics.fmean(ex["chunks_samples_ms"])
        def rstar(p, m):
            return S[p]["chunks"]["mean_ms"] / (S[p]["full"]["mean_ms"] - S[p][m]["mean_ms"])
        for p in ps:
            s = S[p]
            gap = M[p]["prophetkv"] - M[p]["cacheblend"]
            row = (f"| {p} | {sel[p]:,} | {s['full']['mean_ms']:.2f} | "
                   f"{s['cacheblend']['mean_ms']:.2f} | {s['prophetkv']['mean_ms']:.2f} | "
                   f"{s['cacheblend']['mean_ms'] / s['full']['mean_ms']:.3f} | "
                   f"{s['prophetkv']['mean_ms'] / s['full']['mean_ms']:.3f} | +{gap:.2f} | "
                   f"{rstar(p, 'cacheblend'):.2f} | {rstar(p, 'prophetkv'):.2f} |")
            self.assertEqual(text.count(row + "\n"), 1, row)
        ch = " / ".join(f"{S[p]['chunks']['mean_ms']:.2f}" for p in ps)
        self.assertEqual(ch, "709.57 / 725.97 / 732.25 / 739.82")
        self.assertIn(f"chunk prefill {ch} ms at p = 0.1 / 0.2 / 0.3 / 0.5", norm)
        # least-squares line of mode time on selected tokens
        xs = [sel[p] for p in ps]
        mx = statistics.fmean(xs)
        lines, fit = {}, {}
        for m in ("cacheblend", "prophetkv"):
            ys = [M[p][m] for p in ps]
            my = statistics.fmean(ys)
            b = sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / sum((x - mx) ** 2 for x in xs)
            a = my - b * mx
            r2 = 1 - sum((y - (a + b * x)) ** 2 for x, y in zip(xs, ys)) / sum((y - my) ** 2 for y in ys)
            lines[m] = (f"{b * 1000:.1f}", f"{a:.1f}", f"{r2:.4f}")
            fit[m] = (a, b, r2)
        self.assertEqual(lines["cacheblend"], ("120.5", "43.3", "0.9986"))
        self.assertEqual(lines["prophetkv"], ("124.1", "60.3", "0.9988"))
        self.assertIn(f"least-squares slope {lines['cacheblend'][0]} ms per 1,000 selected tokens for "
                      f"CacheBlend and {lines['prophetkv'][0]} ms per 1,000 for ProphetKV "
                      f"(R² {lines['cacheblend'][2]} and {lines['prophetkv'][2]}), a good fit on four "
                      f"points rather than a proof of linearity", norm)
        self.assertIn(f"fitted intercepts, {lines['cacheblend'][1]} ms (CacheBlend) and "
                      f"{lines['prophetkv'][1]} ms (ProphetKV)", norm)
        self.assertIn("a good fit on four points rather than a proof of linearity", norm)
        self.assertIn("effective intercepts, not a measured fixed cost", norm)
        sp3 = _load("stage_profile_3b_example0_cudnn.json")["summary"]["query_pass"]["mean_ms"]
        self.assertEqual(f"{sp3:.1f}", "36.8")
        self.assertIn(f"ProphetKV's ({lines['prophetkv'][1]} ms) is larger than the {sp3:.1f} ms Stage I alone", norm)
        self.assertIn("the partial-reuse cost grows about linearly with the number of selected tokens", norm)
        # residuals at p = 0.3 and the three marginal slopes
        res = {m: M["0.3"][m] - (fit[m][0] + fit[m][1] * 1801) for m in fit}
        self.assertEqual((f"{res['cacheblend']:.1f}", f"{res['prophetkv']:.1f}"), ("-6.8", "-6.4"))
        res_txt = f"CacheBlend \u2212{abs(res['cacheblend']):.1f} ms, ProphetKV \u2212{abs(res['prophetkv']):.1f} ms"
        self.assertIn(f"at p = 0.3 both rules sit below the fitted line ({res_txt})", norm)
        marg = {}
        for m in fit:
            marg[m] = " / ".join(f"{(M[ps[i + 1]][m] - M[ps[i]][m]) / (sel[ps[i + 1]] - sel[ps[i]]) * 1000:.1f}" for i in range(3))
        self.assertEqual((marg["cacheblend"], marg["prophetkv"]),
                         ("118.6 / 107.1 / 128.7", "120.6 / 112.3 / 131.9"))
        self.assertIn(f"the marginal slopes across the three intervals are {marg['cacheblend']} ms per "
                      f"1,000 tokens for CacheBlend and {marg['prophetkv']} for ProphetKV", norm)
        steeper = (fit["prophetkv"][1] - fit["cacheblend"][1]) * 1000
        self.assertEqual(f"{steeper:.1f}", "3.6")
        self.assertIn("the gap widens with p (+19.5 to +27.7 ms) because the ProphetKV slope is "
                      f"steeper by about {steeper:.1f} ms per 1,000 selected tokens", norm)
        # ratios, speedups, PKV/CB
        cb_r = " / ".join(f"{S[p]['cacheblend']['mean_ms'] / S[p]['full']['mean_ms']:.2f}" for p in ps)
        pk_r = " / ".join(f"{S[p]['prophetkv']['mean_ms'] / S[p]['full']['mean_ms']:.2f}" for p in ps)
        self.assertEqual((cb_r, pk_r), ("0.18 / 0.28 / 0.38 / 0.60", "0.21 / 0.31 / 0.41 / 0.64"))
        self.assertIn(f"At p = 0.1 the call is {cb_r.split(' / ')[0]}x / {pk_r.split(' / ')[0]}x of full "
                      f"prefill (5.6x / 4.8x faster)", norm)
        self.assertIn("even at p = 0.5 (half the context recomputed) the two rules are 0.60x / 0.64x "
                      "of full (1.7x / 1.6x faster)", norm)
        pcb = " / ".join(f"{S[p]['prophetkv']['mean_ms'] / S[p]['cacheblend']['mean_ms']:.2f}x" for p in ps)
        self.assertEqual(pcb, "1.16x / 1.11x / 1.09x / 1.07x")
        self.assertIn(f"ProphetKV is {pcb} the CacheBlend time at p = 0.1 / 0.2 / 0.3 / 0.5", norm)
        gaps = [M[p]["prophetkv"] - M[p]["cacheblend"] for p in ps]
        self.assertEqual([f"{g:.2f}" for g in gaps], ["19.45", "20.66", "23.81", "27.72"])
        self.assertEqual(f"{min(gaps):.1f}", "19.5")
        self.assertEqual(f"{max(gaps):.1f}", "27.7")
        self.assertIn("(+19.5 to +27.7 ms)", norm)
        rcb = " / ".join(f"{rstar(p, 'cacheblend'):.2f}" for p in ps)
        rpk = " / ".join(f"{rstar(p, 'prophetkv'):.2f}" for p in ps)
        self.assertEqual((rcb, rpk), ("1.31 / 1.52 / 1.74 / 2.75", "1.36 / 1.59 / 1.85 / 3.07"))
        self.assertIn(f"{rcb} queries for CacheBlend and {rpk} for ProphetKV at p = 0.1 / 0.2 / 0.3 / 0.5",
                      norm)
        # agreement with the n = 3 timing run's example-0 row
        ex0 = _load("timing_3b_n3_cudnn.json")["examples"][0]
        self.assertEqual((f"{ex0['modes']['full']['ms']:.2f}", f"{ex0['modes']['cacheblend']['ms']:.2f}",
                          f"{ex0['modes']['prophetkv']['ms']:.2f}", f"{ex0['chunks_ms']:.2f}"),
                         ("663.14", "188.11", "207.93", "716.32"))
        dev = [100 * (S["0.2"][m]["mean_ms"] / ex0["modes"][m]["ms"] - 1)
               for m in ("full", "cacheblend", "prophetkv")]
        dev.append(100 * (S["0.2"]["chunks"]["mean_ms"] / ex0["chunks_ms"] - 1))
        self.assertLess(max(dev), 1.4)
        self.assertGreater(max(dev), 1.3)
        self.assertIn("(full 663.14, CacheBlend 188.11, ProphetKV 207.93, chunks 716.32 ms) within 1.4 %",
                      norm)
        drift_f = 100 * (S["0.5"]["full"]["mean_ms"] / S["0.1"]["full"]["mean_ms"] - 1)
        drift_c = 100 * (S["0.5"]["chunks"]["mean_ms"] / S["0.1"]["chunks"]["mean_ms"] - 1)
        self.assertEqual((f"{drift_f:+.1f}", f"{drift_c:+.1f}"), ("+2.6", "+4.3"))
        self.assertIn("rises from 659.64 to 677.05 ms (+2.6 %) and the chunk prefill from 709.57 to "
                      "739.82 ms (+4.3 %)", norm)
        # README sentence
        self.assertIn(f"CacheBlend at {cb_r}x of full prefill and ProphetKV at {pk_r}x "
                      f"(600 / 1,201 / 1,801 / 3,002 selected tokens)", readme)
        s1k = [fit[m][1] * 1000 for m in ("cacheblend", "prophetkv")]
        rng_sl = f"{round(min(s1k))}–{round(max(s1k))}"
        self.assertEqual(rng_sl, "120–124")
        self.assertGreater(min(fit[m][2] for m in fit), 0.998)
        self.assertIn(f"both grow roughly linearly with the selected count ({rng_sl} ms per 1,000 "
                      f"tokens, R² > 0.998)", readme)
        self.assertIn("the break-even against chunk prefill rises from 1.31 / 1.36 to 2.75 / 3.07 queries",
                      readme)
        self.assertEqual(f"{rstar('0.1', 'cacheblend'):.2f} / {rstar('0.1', 'prophetkv'):.2f} to "
                         f"{rstar('0.5', 'cacheblend'):.2f} / {rstar('0.5', 'prophetkv'):.2f}",
                         "1.31 / 1.36 to 2.75 / 3.07")


    def test_p_sweep_timing_05b_15b_tables_match_json(self):
        """0.5B and 1.5B GPU-time p sweep on example 0 (p = 0.1..0.5): rows,
        ratios, R*, slopes, cross-size slope ratios, agreement with the n = 3
        runs, drift and the README sentence recompute from the stored JSONs."""
        import statistics
        from bench.timing import sample_stats
        text = (ROOT / "docs" / "FINDINGS.md").read_text()
        norm = " ".join(text.split())
        readme = " ".join((ROOT / "README.md").read_text().split())
        ps = ("0.1", "0.2", "0.3", "0.5")
        names = {"0.5b": "Qwen2.5-0.5B", "1.5b": "Qwen2.5-1.5B"}
        n3file = {"0.5b": "timing_0.5b_n3_cudnn_r20.json",
                  "1.5b": "timing_1.5b_n3_cudnn.json"}
        data = {}
        for tag in ("0.5b", "1.5b"):
            sel = {}
            for p in ps:
                sw = _load(f"musique_{tag}_n150_sweep_p{p}.json")["examples"][0]
                self.assertEqual((sw["index"], sw["C"], sw["Q"]), (0, 6005, 45))
                sel[p] = sw["modes"]["prophetkv"]["selected"]
                self.assertEqual(sw["modes"]["cacheblend"]["selected"], sel[p])
            self.assertEqual([sel[p] for p in ps], [600, 1201, 1801, 3002])
            S, M = {}, {}
            for p in ps:
                d = _load(f"timing_{tag}_n1_p{p}.json")
                self.assertEqual((d["n"], d["start"], d["warmups"], d["repeats"], d["p"]),
                                 (1, 0, 2, 20, float(p)))
                self.assertEqual((d["layout"], d["softmax_domain"], d["masked_attention"]),
                                 ("raw", "context", "auto"))
                self.assertEqual(d["model"],
                                 {"0.5b": "Qwen/Qwen2.5-0.5B-Instruct",
                                  "1.5b": "Qwen/Qwen2.5-1.5B-Instruct"}[tag])
                self.assertEqual(d["dataset"], "../ref/cacheblend-ref/inputs/musique_s.json")
                ex = d["examples"][0]
                self.assertEqual((ex["index"], ex["C"], ex["Q"]), (0, 6005, 45))
                self.assertEqual(list(ex["modes"]), ["full", "cacheblend", "prophetkv"])
                for m in ex["modes"]:
                    xs = ex["modes"][m]["samples_ms"]
                    self.assertEqual(len(xs), 20)
                    st = sample_stats(xs)
                    s = d["summary"][m]
                    self.assertEqual((s["n_samples"], s["mean_ms"]),
                                     (20, round(st["mean"], 2)), (tag, p, m))
                S[p] = d["summary"]
                M[p] = {m: statistics.fmean(ex["modes"][m]["samples_ms"]) for m in ex["modes"]}
                M[p]["chunks"] = statistics.fmean(ex["chunks_samples_ms"])
            rk = {}
            for p in ps:
                rk[p] = tuple(f"{S[p]['chunks']['mean_ms'] / (S[p]['full']['mean_ms'] - S[p][m]['mean_ms']):.2f}"
                              for m in ("cacheblend", "prophetkv"))
                s = S[p]
                gap = M[p]["prophetkv"] - M[p]["cacheblend"]
                row = (f"| {names[tag]} | {p} | {sel[p]:,} | {s['full']['mean_ms']:.2f} | "
                       f"{s['cacheblend']['mean_ms']:.2f} | {s['prophetkv']['mean_ms']:.2f} | "
                       f"{s['cacheblend']['mean_ms'] / s['full']['mean_ms']:.3f} | "
                       f"{s['prophetkv']['mean_ms'] / s['full']['mean_ms']:.3f} | +{gap:.2f} | "
                       f"{rk[p][0]} | {rk[p][1]} |")
                self.assertEqual(text.count(row + "\n"), 1, row)
            xs = [sel[p] for p in ps]
            mx = statistics.fmean(xs)
            fit = {}
            for m in ("cacheblend", "prophetkv"):
                ys = [M[p][m] for p in ps]
                my = statistics.fmean(ys)
                b = sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / sum((x - mx) ** 2 for x in xs)
                a = my - b * mx
                r2 = 1 - sum((y - (a + b * x)) ** 2 for x, y in zip(xs, ys)) / sum((y - my) ** 2 for y in ys)
                fit[m] = (a, b, r2)
            data[tag] = (S, M, sel, fit, rk)
        S05, M05, sel05, fit05, rk05 = data["0.5b"]
        S15, M15, sel15, fit15, rk15 = data["1.5b"]
        # 3B slopes and cross-size slope ratios
        sel3, M3 = {}, {}
        for p in ps:
            sel3[p] = _load(f"musique_3b_n150_sweep_p{p}.json")["examples"][0]["modes"]["prophetkv"]["selected"]
            ex = _load(f"timing_3b_n1_p{p}.json")["examples"][0]
            M3[p] = {m: statistics.fmean(ex["modes"][m]["samples_ms"]) for m in ("cacheblend", "prophetkv")}
        xs3 = [sel3[p] for p in ps]
        mx3 = statistics.fmean(xs3)
        fit3 = {}
        for m in ("cacheblend", "prophetkv"):
            ys = [M3[p][m] for p in ps]
            my = statistics.fmean(ys)
            b = sum((x - mx3) * (y - my) for x, y in zip(xs3, ys)) / sum((x - mx3) ** 2 for x in xs3)
            fit3[m] = (my - b * mx3, b)
        sl = {t: {m: f"{data[t][3][m][1] * 1000:.1f}" for m in ("cacheblend", "prophetkv")}
              for t in ("0.5b", "1.5b")}
        r2 = {t: {m: f"{data[t][3][m][2]:.4f}" for m in ("cacheblend", "prophetkv")}
              for t in ("0.5b", "1.5b")}
        self.assertEqual((sl["0.5b"]["cacheblend"], sl["0.5b"]["prophetkv"]), ("20.6", "22.2"))
        self.assertEqual((sl["1.5b"]["cacheblend"], sl["1.5b"]["prophetkv"]), ("59.4", "62.1"))
        self.assertEqual((f"{fit3['cacheblend'][1] * 1000:.1f}", f"{fit3['prophetkv'][1] * 1000:.1f}"),
                         ("120.5", "124.1"))
        self.assertEqual((r2["0.5b"]["cacheblend"], r2["0.5b"]["prophetkv"]), ("0.9920", "0.9950"))
        self.assertEqual((r2["1.5b"]["cacheblend"], r2["1.5b"]["prophetkv"]), ("0.9954", "0.9957"))
        self.assertIn(f"least-squares slope {sl['0.5b']['cacheblend']} ms per 1,000 selected tokens for "
                      f"CacheBlend and {sl['0.5b']['prophetkv']} ms per 1,000 for ProphetKV at 0.5B "
                      f"(R² {r2['0.5b']['cacheblend']} and {r2['0.5b']['prophetkv']}), and "
                      f"{sl['1.5b']['cacheblend']} and {sl['1.5b']['prophetkv']} ms per 1,000 at 1.5B "
                      f"(R² {r2['1.5b']['cacheblend']} and {r2['1.5b']['prophetkv']})", norm)
        rr = {m: (f"{fit15[m][1] / fit05[m][1]:.1f}x", f"{fit3[m][1] / fit15[m][1]:.1f}x")
              for m in ("cacheblend", "prophetkv")}
        self.assertEqual((rr["cacheblend"], rr["prophetkv"]),
                         (("2.9x", "2.0x"), ("2.8x", "2.0x")))
        self.assertIn(f"the slope rises {rr['cacheblend'][0]} and {rr['cacheblend'][1]} for CacheBlend and "
                      f"{rr['prophetkv'][0]} and {rr['prophetkv'][1]} for ProphetKV across parameter counts "
                      f"that rise 3x (0.5B to 1.5B) and 2x (1.5B to 3B)", norm)
        res = {t: {m: data[t][1]["0.3"][m] - (data[t][3][m][0] + data[t][3][m][1] * 1801)
                   for m in ("cacheblend", "prophetkv")} for t in ("0.5b", "1.5b")}
        self.assertEqual((f"{res['0.5b']['cacheblend']:.1f}", f"{res['0.5b']['prophetkv']:.1f}",
                          f"{res['1.5b']['cacheblend']:.1f}", f"{res['1.5b']['prophetkv']:.1f}"),
                         ("-0.4", "-1.0", "-2.2", "-1.8"))
        self.assertIn(f"0.5B: CacheBlend \u2212{abs(res['0.5b']['cacheblend']):.1f} ms, ProphetKV "
                      f"\u2212{abs(res['0.5b']['prophetkv']):.1f} ms; 1.5B: CacheBlend "
                      f"\u2212{abs(res['1.5b']['cacheblend']):.1f} ms, ProphetKV "
                      f"\u2212{abs(res['1.5b']['prophetkv']):.1f} ms", norm)
        marg = {}
        for t in ("0.5b", "1.5b"):
            Mt, selt = data[t][1], data[t][2]
            marg[t] = {m: " / ".join(
                f"{(Mt[ps[i + 1]][m] - Mt[ps[i]][m]) / (selt[ps[i + 1]] - selt[ps[i]]) * 1000:.1f}"
                for i in range(3)) for m in ("cacheblend", "prophetkv")}
        self.assertEqual((marg["0.5b"]["cacheblend"], marg["0.5b"]["prophetkv"],
                          marg["1.5b"]["cacheblend"], marg["1.5b"]["prophetkv"]),
                         ("13.2 / 23.9 / 21.7", "16.4 / 23.3 / 23.8", "44.3 / 63.3 / 63.1", "46.3 / 67.4 / 65.4"))
        self.assertIn(f"the marginal slopes across the three intervals are {marg['0.5b']['cacheblend']} ms per "
                      f"1,000 tokens for CacheBlend and {marg['0.5b']['prophetkv']} for ProphetKV at 0.5B, "
                      f"{marg['1.5b']['cacheblend']} and {marg['1.5b']['prophetkv']} at 1.5B", norm)
        cb_ints = " / ".join([f"{data[t][3]['cacheblend'][0]:.1f}" for t in ("0.5b", "1.5b")]
                             + [f"{fit3['cacheblend'][0]:.1f}"])
        pv_ints = " / ".join([f"{data[t][3]['prophetkv'][0]:.1f}" for t in ("0.5b", "1.5b")]
                             + [f"{fit3['prophetkv'][0]:.1f}"])
        self.assertEqual((cb_ints, pv_ints), ("14.8 / 27.2 / 43.3", "20.8 / 35.9 / 60.3"))
        self.assertIn(f"intercepts, {cb_ints} ms for CacheBlend and {pv_ints} ms for ProphetKV at "
                      f"0.5B / 1.5B / 3B", norm)
        self.assertIn("effective intercepts, not a measured fixed cost", norm)
        qp = {t: _load(f"stage_profile_{t}_example0_cudnn.json")["summary"]["query_pass"]["mean_ms"]
              for t in ("0.5b", "1.5b", "3b")}
        self.assertEqual((f"{qp['0.5b']:.1f}", f"{qp['1.5b']:.1f}", f"{qp['3b']:.1f}"),
                         ("12.9", "21.4", "36.8"))
        stage = (f"({pv_ints.split(' / ')[0]} vs {qp['0.5b']:.1f} ms at 0.5B, "
                 f"{pv_ints.split(' / ')[1]} vs {qp['1.5b']:.1f} ms at 1.5B, "
                 f"{pv_ints.split(' / ')[2]} vs {qp['3b']:.1f} ms at 3B)")
        self.assertIn(stage, norm)
        # ratios, speedups, PKV/CB, gaps
        cbr = {t: " / ".join(f"{data[t][0][p]['cacheblend']['mean_ms'] / data[t][0][p]['full']['mean_ms']:.2f}"
                             for p in ps) for t in ("0.5b", "1.5b")}
        pkr = {t: " / ".join(f"{data[t][0][p]['prophetkv']['mean_ms'] / data[t][0][p]['full']['mean_ms']:.2f}"
                             for p in ps) for t in ("0.5b", "1.5b")}
        self.assertEqual((cbr["0.5b"], pkr["0.5b"]), ("0.26 / 0.33 / 0.45 / 0.67", "0.32 / 0.40 / 0.52 / 0.77"))
        self.assertEqual((cbr["1.5b"], pkr["1.5b"]), ("0.21 / 0.29 / 0.40 / 0.63", "0.24 / 0.32 / 0.44 / 0.68"))
        spd = {t: {m: " / ".join(f"{data[t][0][p]['full']['mean_ms'] / data[t][0][p][m]['mean_ms']:.1f}"
                                 for p in ps) for m in ("cacheblend", "prophetkv")} for t in ("0.5b", "1.5b")}
        first = lambda s: s.split(" / ")
        last = lambda s: s.split(" / ")[-1]
        self.assertIn(f"At p = 0.1 the call is {first(cbr['0.5b'])[0]}x / {first(pkr['0.5b'])[0]}x of full prefill "
                      f"at 0.5B and {first(cbr['1.5b'])[0]}x / {first(pkr['1.5b'])[0]}x at 1.5B (CacheBlend / "
                      f"ProphetKV; {first(spd['0.5b']['cacheblend'])[0]}x / {first(spd['0.5b']['prophetkv'])[0]}x "
                      f"and {first(spd['1.5b']['cacheblend'])[0]}x / {first(spd['1.5b']['prophetkv'])[0]}x "
                      f"faster)", norm)
        self.assertIn(f"the two rules are {last(cbr['0.5b'])}x / {last(pkr['0.5b'])}x of full at 0.5B "
                      f"({last(spd['0.5b']['cacheblend'])}x / {last(spd['0.5b']['prophetkv'])}x faster) and "
                      f"{last(cbr['1.5b'])}x / {last(pkr['1.5b'])}x at 1.5B "
                      f"({last(spd['1.5b']['cacheblend'])}x / {last(spd['1.5b']['prophetkv'])}x faster)", norm)
        pcb = {t: " / ".join(f"{data[t][0][p]['prophetkv']['mean_ms'] / data[t][0][p]['cacheblend']['mean_ms']:.2f}x"
                             for p in ps) for t in ("0.5b", "1.5b")}
        self.assertEqual((pcb["0.5b"], pcb["1.5b"]),
                         ("1.23x / 1.23x / 1.16x / 1.14x", "1.15x / 1.12x / 1.11x / 1.08x"))
        self.assertIn(f"ProphetKV is {pcb['0.5b']} the CacheBlend time at p = 0.1 / 0.2 / 0.3 / 0.5 at 0.5B "
                      f"and {pcb['1.5b']} at 1.5B", norm)
        gaps = {t: [data[t][1][p]["prophetkv"] - data[t][1][p]["cacheblend"] for p in ps] for t in ("0.5b", "1.5b")}
        self.assertEqual([f"{g:.2f}" for g in gaps["0.5b"]], ["6.67", "8.59", "8.26", "10.78"])
        self.assertEqual([f"{g:.2f}" for g in gaps["1.5b"]], ["10.34", "11.58", "14.06", "16.75"])
        self.assertIn(f"(+{min(gaps['0.5b']):.1f} to +{max(gaps['0.5b']):.1f} ms at 0.5B, "
                      f"+{min(gaps['1.5b']):.1f} to +{max(gaps['1.5b']):.1f} ms at 1.5B)", norm)
        narrower = gaps["0.5b"][1] - gaps["0.5b"][2]
        self.assertEqual(f"{narrower:.2f}", "0.33")
        self.assertIn(f"though not monotonically at 0.5B (+{gaps['0.5b'][1]:.2f} ms at p = 0.2, "
                      f"+{gaps['0.5b'][2]:.2f} ms at p = 0.3, {narrower:.2f} ms narrower)", norm)
        sd = {t: f"{(data[t][3]['prophetkv'][1] - data[t][3]['cacheblend'][1]) * 1000:.1f}"
              for t in ("0.5b", "1.5b")}
        sd3 = f"{(fit3['prophetkv'][1] - fit3['cacheblend'][1]) * 1000:.1f}"
        self.assertEqual((sd["0.5b"], sd["1.5b"], sd3), ("1.6", "2.7", "3.6"))
        self.assertIn(f"the slope differences are about {sd['0.5b']} ms per 1,000 selected tokens at 0.5B "
                      f"and {sd['1.5b']} ms at 1.5B ({sd3} ms at 3B)", norm)
        # chunks, R*, agreement with the n = 3 runs, drift
        ch = {t: " / ".join(f"{data[t][0][p]['chunks']['mean_ms']:.2f}" for p in ps) for t in ("0.5b", "1.5b")}
        self.assertEqual(ch, {"0.5b": "140.84 / 141.33 / 142.08 / 142.54",
                              "1.5b": "363.65 / 366.40 / 368.50 / 369.82"})
        self.assertIn(f"chunk prefill {ch['0.5b']} ms at 0.5B and {ch['1.5b']} ms at 1.5B", norm)
        rcb = {t: " / ".join(rk[p][0] for p in ps) for t, rk in (("0.5b", rk05), ("1.5b", rk15))}
        rpk = {t: " / ".join(rk[p][1] for p in ps) for t, rk in (("0.5b", rk05), ("1.5b", rk15))}
        self.assertEqual((rcb["0.5b"], rpk["0.5b"]), ("1.68 / 1.83 / 2.25 / 3.79", "1.82 / 2.06 / 2.59 / 5.31"))
        self.assertEqual((rcb["1.5b"], rpk["1.5b"]), ("1.40 / 1.56 / 1.86 / 2.98", "1.46 / 1.65 / 2.00 / 3.45"))
        self.assertIn(f"{rcb['0.5b']} queries for CacheBlend and {rpk['0.5b']} for ProphetKV at 0.5B, "
                      f"{rcb['1.5b']} and {rpk['1.5b']} at 1.5B (p = 0.1 / 0.2 / 0.3 / 0.5)", norm)
        agree = {}
        for t in ("0.5b", "1.5b"):
            ex0 = _load(n3file[t])["examples"][0]
            vals = [f"{ex0['modes'][m]['ms']:.2f}" for m in ("full", "cacheblend", "prophetkv")]
            vals.append(f"{ex0['chunks_ms']:.2f}")
            dev = [abs(100 * (data[t][0]["0.2"][m]["mean_ms"] / ex0["modes"][m]["ms"] - 1))
                   for m in ("full", "cacheblend", "prophetkv")]
            dev.append(abs(100 * (data[t][0]["0.2"]["chunks"]["mean_ms"] / ex0["chunks_ms"] - 1)))
            agree[t] = (vals, f"{max(dev):.2f}")
        self.assertEqual(agree["0.5b"], (["114.66", "37.21", "45.82", "142.09"], "0.53"))
        self.assertEqual(agree["1.5b"], (["329.58", "94.04", "105.06", "366.30"], "0.47"))
        self.assertIn(f"at 0.5B full {agree['0.5b'][0][0]}, CacheBlend {agree['0.5b'][0][1]}, "
                      f"ProphetKV {agree['0.5b'][0][2]}, chunks {agree['0.5b'][0][3]} ms within "
                      f"{agree['0.5b'][1]} %, and at 1.5B full {agree['1.5b'][0][0]}, "
                      f"CacheBlend {agree['1.5b'][0][1]}, ProphetKV {agree['1.5b'][0][2]}, "
                      f"chunks {agree['1.5b'][0][3]} ms within {agree['1.5b'][1]} %", norm)
        df = {t: 100 * (data[t][0]["0.5"]["full"]["mean_ms"] / data[t][0]["0.1"]["full"]["mean_ms"] - 1)
              for t in ("0.5b", "1.5b")}
        dc = {t: 100 * (data[t][0]["0.5"]["chunks"]["mean_ms"] / data[t][0]["0.1"]["chunks"]["mean_ms"] - 1)
              for t in ("0.5b", "1.5b")}
        self.assertEqual((f"{df['0.5b']:+.1f}", f"{df['1.5b']:+.1f}"), ("+1.6", "+1.3"))
        self.assertEqual((f"{dc['0.5b']:+.1f}", f"{dc['1.5b']:+.1f}"), ("+1.2", "+1.7"))
        self.assertIn(f"rises from {S05['0.1']['full']['mean_ms']:.2f} to {S05['0.5']['full']['mean_ms']:.2f} ms "
                      f"({df['0.5b']:+.1f} %) at 0.5B and from {S15['0.1']['full']['mean_ms']:.2f} to "
                      f"{S15['0.5']['full']['mean_ms']:.2f} ms ({df['1.5b']:+.1f} %) at 1.5B, and the chunk "
                      f"prefill from {S05['0.1']['chunks']['mean_ms']:.2f} to {S05['0.5']['chunks']['mean_ms']:.2f} "
                      f"ms ({dc['0.5b']:+.1f} %) and from {S15['0.1']['chunks']['mean_ms']:.2f} to "
                      f"{S15['0.5']['chunks']['mean_ms']:.2f} ms ({dc['1.5b']:+.1f} %)", norm)
        # command header: the quoted bench/timing.py command must carry --dataset (required)
        self.assertIn("`bench/timing.py --model Qwen/Qwen2.5-{0.5B,1.5B}-Instruct --dataset "
                      "../ref/cacheblend-ref/inputs/musique_s.json --n 1 --start 0 --modes "
                      "full,cacheblend,prophetkv --warmups 2 --repeats 20 --p {0.1,0.2,0.3,0.5}`", norm)
        # README sentence
        self.assertIn(f"The same sweep at 0.5B and 1.5B (`timing_{{0.5b,1.5b}}_n1_p{{0.1,0.2,0.3,0.5}}.json`) "
                      f"puts ProphetKV at {pkr['0.5b']}x of full at 0.5B and {pkr['1.5b']}x at 1.5B "
                      f"(CacheBlend {cbr['0.5b']}x and {cbr['1.5b']}x)", readme)
        self.assertIn(f"slopes {sl['0.5b']['prophetkv']} and {sl['1.5b']['prophetkv']} ms per 1,000 selected "
                      f"tokens (CacheBlend {sl['0.5b']['cacheblend']} and {sl['1.5b']['cacheblend']})", readme)
        self.assertIn(f"the ProphetKV break-even rises from {rk05['0.1'][1]} to {rk05['0.5'][1]} queries at "
                      f"0.5B and {rk15['0.1'][1]} to {rk15['0.5'][1]} at 1.5B", readme)


    def test_p_sweep_timing_low_p_6point_tables_match_json(self):
        """p = 0.02 and p = 0.05 GPU-time points at 0.5B / 1.5B / 3B: rows,
        ratios, R*, four-point-line residuals at the new points, six-point
        fits, drift and the FINDINGS / README text from the stored JSONs."""
        import math
        import statistics
        from bench.timing import sample_stats
        from prophetkv.scoring import top_p_count
        text = " ".join((ROOT / "docs" / "FINDINGS.md").read_text().split())
        readme = " ".join((ROOT / "README.md").read_text().split())
        ps = ("0.02", "0.05", "0.1", "0.2", "0.3", "0.5")
        newp = ("0.02", "0.05")
        four = ("0.1", "0.2", "0.3", "0.5")
        tags = ("0.5b", "1.5b", "3b")
        names = {"0.5b": "Qwen2.5-0.5B", "1.5b": "Qwen2.5-1.5B", "3b": "Qwen2.5-3B"}
        sel = {p: top_p_count(6005, float(p)) for p in ps}
        self.assertEqual([sel[p] for p in ps], [120, 300, 600, 1201, 1801, 3002])
        self.assertEqual([math.floor(float(p) * 6005 + 1e-9) for p in ps],
                         [120, 300, 600, 1201, 1801, 3002])
        data = {}
        for tag in tags:
            S, M = {}, {}
            for p in ps:
                d = _load(f"timing_{tag}_n1_p{p}.json")
                self.assertEqual((d["n"], d["start"], d["warmups"], d["repeats"], d["p"]),
                                 (1, 0, 2, 20, float(p)), (tag, p))
                self.assertEqual((d["layout"], d["softmax_domain"], d["masked_attention"]),
                                 ("raw", "context", "auto"))
                self.assertEqual(d["model"],
                                 {"0.5b": "Qwen/Qwen2.5-0.5B-Instruct",
                                  "1.5b": "Qwen/Qwen2.5-1.5B-Instruct",
                                  "3b": "Qwen/Qwen2.5-3B-Instruct"}[tag])
                self.assertEqual(d["dataset"], "../ref/cacheblend-ref/inputs/musique_s.json")
                ex = d["examples"][0]
                self.assertEqual((ex["index"], ex["C"], ex["Q"]), (0, 6005, 45))
                self.assertEqual(list(ex["modes"]), ["full", "cacheblend", "prophetkv"])
                for m in ex["modes"]:
                    xs = ex["modes"][m]["samples_ms"]
                    self.assertEqual(len(xs), 20)
                    st = sample_stats(xs)
                    s = d["summary"][m]
                    self.assertEqual((s["n_samples"], s["mean_ms"]),
                                     (20, round(st["mean"], 2)), (tag, p, m))
                S[p] = d["summary"]
                M[p] = {m: statistics.fmean(ex["modes"][m]["samples_ms"]) for m in ex["modes"]}
                M[p]["chunks"] = statistics.fmean(ex["chunks_samples_ms"])
            for p in newp:
                s = S[p]
                gap = M[p]["prophetkv"] - M[p]["cacheblend"]
                rc = s["chunks"]["mean_ms"] / (s["full"]["mean_ms"] - s["cacheblend"]["mean_ms"])
                rp = s["chunks"]["mean_ms"] / (s["full"]["mean_ms"] - s["prophetkv"]["mean_ms"])
                row = (f"| {names[tag]} | {p} | {sel[p]:,} | {s['full']['mean_ms']:.2f} | "
                       f"{s['cacheblend']['mean_ms']:.2f} | {s['prophetkv']['mean_ms']:.2f} | "
                       f"{s['cacheblend']['mean_ms'] / s['full']['mean_ms']:.3f} | "
                       f"{s['prophetkv']['mean_ms'] / s['full']['mean_ms']:.3f} | +{gap:.2f} | "
                       f"{rc:.2f} | {rp:.2f} |")
                self.assertEqual(text.count(row), 1, row)
            def fit(points, m):
                xs = [sel[p] for p in points]
                ys = [M[p][m] for p in points]
                mx = statistics.fmean(xs)
                my = statistics.fmean(ys)
                b = sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / sum((x - mx) ** 2 for x in xs)
                a = my - b * mx
                r2 = 1 - sum((y - (a + b * x)) ** 2 for x, y in zip(xs, ys)) / sum((y - my) ** 2 for y in ys)
                return a, b, r2
            f4 = {m: fit(four, m) for m in ("cacheblend", "prophetkv")}
            f6 = {m: fit(ps, m) for m in ("cacheblend", "prophetkv")}
            data[tag] = (S, M, f4, f6)
        def fmt(f, m):
            return (f"{f[m][0]:.1f}", f"{f[m][1] * 1000:.1f}", f"{f[m][2]:.4f}")
        F4 = {t: {m: fmt(data[t][2], m) for m in ("cacheblend", "prophetkv")} for t in tags}
        F6 = {t: {m: fmt(data[t][3], m) for m in ("cacheblend", "prophetkv")} for t in tags}
        self.assertEqual(F4["0.5b"], {"cacheblend": ("14.8", "20.6", "0.9920"),
                                      "prophetkv": ("20.8", "22.2", "0.9950")})
        self.assertEqual(F4["1.5b"], {"cacheblend": ("27.2", "59.4", "0.9954"),
                                      "prophetkv": ("35.9", "62.1", "0.9957")})
        self.assertEqual(F4["3b"], {"cacheblend": ("43.3", "120.5", "0.9986"),
                                    "prophetkv": ("60.3", "124.1", "0.9988")})
        self.assertEqual(F6["0.5b"], {"cacheblend": ("18.3", "19.0", "0.9876"),
                                      "prophetkv": ("24.2", "20.6", "0.9907")})
        self.assertEqual(F6["1.5b"], {"cacheblend": ("27.4", "59.3", "0.9975"),
                                      "prophetkv": ("36.6", "61.8", "0.9976")})
        self.assertEqual(F6["3b"], {"cacheblend": ("43.7", "120.2", "0.9992"),
                                    "prophetkv": ("60.8", "123.8", "0.9994")})
        def sgn(v):
            return f"+{v:.2f}" if v >= 0 else f"\u2212{abs(v):.2f}"
        def res(which, t, m, p):
            f = data[t][which][m]
            return data[t][1][p][m] - (f[0] + f[1] * sel[p])
        def pred(t, m, p):
            f = data[t][2][m]
            return f[0] + f[1] * sel[p]
        def pair(t, m):
            return f"{sgn(res(2, t, m, '0.02'))} / {sgn(res(2, t, m, '0.05'))}"
        self.assertEqual(pair("1.5b", "cacheblend"), "+0.34 / +0.08")
        self.assertEqual(pair("1.5b", "prophetkv"), "+1.58 / +0.49")
        self.assertEqual(pair("3b", "cacheblend"), "+2.06 / \u22120.88")
        self.assertEqual(pair("3b", "prophetkv"), "+1.30 / +0.23")
        self.assertIn(f"residuals (measured sample mean minus line) {pair('1.5b', 'cacheblend')} ms (CacheBlend) "
                      f"and {pair('1.5b', 'prophetkv')} ms (ProphetKV) at p = 0.02 / 0.05 at 1.5B, "
                      f"{pair('3b', 'cacheblend')} and {pair('3b', 'prophetkv')} ms at 3B", text)
        self.assertIn(f"The six-point fits stay close to the four-point ones: slopes "
                      f"{F6['1.5b']['cacheblend'][1]} / {F6['1.5b']['prophetkv'][1]} ms per 1,000 selected tokens "
                      f"(from {F4['1.5b']['cacheblend'][1]} / {F4['1.5b']['prophetkv'][1]}) at 1.5B and "
                      f"{F6['3b']['cacheblend'][1]} / {F6['3b']['prophetkv'][1]} "
                      f"(from {F4['3b']['cacheblend'][1]} / {F4['3b']['prophetkv'][1]}) at 3B, intercepts "
                      f"{F6['1.5b']['cacheblend'][0]} / {F6['1.5b']['prophetkv'][0]} "
                      f"(from {F4['1.5b']['cacheblend'][0]} / {F4['1.5b']['prophetkv'][0]}) and "
                      f"{F6['3b']['cacheblend'][0]} / {F6['3b']['prophetkv'][0]} "
                      f"(from {F4['3b']['cacheblend'][0]} / {F4['3b']['prophetkv'][0]}), R² "
                      f"{F6['1.5b']['cacheblend'][2]} / {F6['1.5b']['prophetkv'][2]} and "
                      f"{F6['3b']['cacheblend'][2]} / {F6['3b']['prophetkv'][2]}", text)
        # 0.5B: the four-point line misses the two new points
        self.assertEqual((pair("0.5b", "cacheblend"), pair("0.5b", "prophetkv")),
                         ("+5.16 / +4.40", "+5.20 / +4.21"))
        self.assertIn(f"At 0.5B the four-point line misses the two new points: measured is "
                      f"{pair('0.5b', 'cacheblend')} ms (CacheBlend) and {pair('0.5b', 'prophetkv')} ms "
                      f"(ProphetKV) above it at p = 0.02 / 0.05", text)
        def preds(t, m):
            return " / ".join(f"{pred(t, m, p):.2f}" for p in newp)
        def meas(t, m):
            return " / ".join(f"{data[t][0][p][m]['mean_ms']:.2f}" for p in newp)
        self.assertEqual((preds("0.5b", "cacheblend"), preds("0.5b", "prophetkv")),
                         ("17.32 / 21.02", "23.50 / 27.49"))
        self.assertEqual((meas("0.5b", "cacheblend"), meas("0.5b", "prophetkv")),
                         ("22.48 / 25.42", "28.70 / 31.70"))
        self.assertIn(f"The line predicts {preds('0.5b', 'cacheblend')} ms (CacheBlend) and "
                      f"{preds('0.5b', 'prophetkv')} ms (ProphetKV) against measured "
                      f"{meas('0.5b', 'cacheblend')} and {meas('0.5b', 'prophetkv')} ms, so at 0.5B it "
                      f"over-predicts the saving below 600 tokens", text)
        self.assertIn(f"The six-point fit absorbs this: slopes {F6['0.5b']['cacheblend'][1]} / "
                      f"{F6['0.5b']['prophetkv'][1]} ms per 1,000 selected tokens (from "
                      f"{F4['0.5b']['cacheblend'][1]} / {F4['0.5b']['prophetkv'][1]}), intercepts "
                      f"{F6['0.5b']['cacheblend'][0]} / {F6['0.5b']['prophetkv'][0]} ms (from "
                      f"{F4['0.5b']['cacheblend'][0]} / {F4['0.5b']['prophetkv'][0]}), R² "
                      f"{F6['0.5b']['cacheblend'][2]} / {F6['0.5b']['prophetkv'][2]}", text)
        def r6(t, m, p):
            return sgn(res(3, t, m, p))
        self.assertEqual((f"{r6('0.5b', 'cacheblend', '0.02')} / {r6('0.5b', 'cacheblend', '0.05')}",
                          f"{r6('0.5b', 'prophetkv', '0.02')} / {r6('0.5b', 'prophetkv', '0.05')}"),
                         ("+1.93 / +1.45", "+2.02 / +1.30"))
        self.assertEqual((r6("0.5b", "cacheblend", "0.2"), r6("0.5b", "prophetkv", "0.2")),
                         ("\u22123.96", "\u22123.22"))
        self.assertIn(f"with residuals {r6('0.5b', 'cacheblend', '0.02')} / {r6('0.5b', 'cacheblend', '0.05')} ms "
                      f"(CacheBlend) and {r6('0.5b', 'prophetkv', '0.02')} / {r6('0.5b', 'prophetkv', '0.05')} ms "
                      f"(ProphetKV) at p = 0.02 / 0.05 and {r6('0.5b', 'cacheblend', '0.2')} / "
                      f"{r6('0.5b', 'prophetkv', '0.2')} ms at p = 0.2", text)
        # ratios, speedups, R*, PKV/CB, gaps
        def ratio(t, p, m):
            s = data[t][0][p]
            return f"{s[m]['mean_ms'] / s['full']['mean_ms']:.3f}"
        def speed(t, p, m):
            s = data[t][0][p]
            return f"{s['full']['mean_ms'] / s[m]['mean_ms']:.1f}"
        def rp_p(t, p):
            return f"{ratio(t, p, 'cacheblend')}x / {ratio(t, p, 'prophetkv')}x"
        self.assertEqual((rp_p("0.5b", "0.02"), rp_p("1.5b", "0.02"), rp_p("3b", "0.02")),
                         ("0.197x / 0.252x", "0.106x / 0.138x", "0.090x / 0.115x"))
        self.assertEqual((rp_p("0.5b", "0.05"), rp_p("1.5b", "0.05"), rp_p("3b", "0.05")),
                         ("0.221x / 0.276x", "0.137x / 0.167x", "0.117x / 0.146x"))
        self.assertIn(f"At p = 0.02 the call is {rp_p('0.5b', '0.02')} of full prefill at 0.5B, "
                      f"{rp_p('1.5b', '0.02')} at 1.5B and {rp_p('3b', '0.02')} at 3B (CacheBlend / ProphetKV; "
                      f"{speed('0.5b', '0.02', 'cacheblend')}x / {speed('0.5b', '0.02', 'prophetkv')}x, "
                      f"{speed('1.5b', '0.02', 'cacheblend')}x / {speed('1.5b', '0.02', 'prophetkv')}x and "
                      f"{speed('3b', '0.02', 'cacheblend')}x / {speed('3b', '0.02', 'prophetkv')}x faster); "
                      f"at p = 0.05 the ratios are {rp_p('0.5b', '0.05')}, {rp_p('1.5b', '0.05')} and "
                      f"{rp_p('3b', '0.05')}", text)
        def rstar(t, p, m):
            s = data[t][0][p]
            return s["chunks"]["mean_ms"] / (s["full"]["mean_ms"] - s[m]["mean_ms"])
        def rstar_pair(t, p):
            return f"{rstar(t, p, 'cacheblend'):.2f} / {rstar(t, p, 'prophetkv'):.2f}"
        self.assertEqual((rstar_pair("0.5b", "0.02"), rstar_pair("1.5b", "0.02"), rstar_pair("3b", "0.02")),
                         ("1.55 / 1.66", "1.24 / 1.29", "1.19 / 1.23"))
        self.assertEqual((rstar_pair("0.5b", "0.05"), rstar_pair("1.5b", "0.05"), rstar_pair("3b", "0.05")),
                         ("1.59 / 1.71", "1.29 / 1.34", "1.23 / 1.27"))
        self.assertIn(f"The break-even query count falls to {rstar_pair('0.5b', '0.02')} (0.5B), "
                      f"{rstar_pair('1.5b', '0.02')} (1.5B) and {rstar_pair('3b', '0.02')} (3B) queries at "
                      f"p = 0.02, and {rstar_pair('0.5b', '0.05')}, {rstar_pair('1.5b', '0.05')} and "
                      f"{rstar_pair('3b', '0.05')} at p = 0.05", text)
        chs = [" / ".join(f"{data[t][0][p]['chunks']['mean_ms']:.2f}" for p in newp) for t in tags]
        self.assertEqual(chs, ["141.27 / 142.06", "362.95 / 366.04", "724.14 / 729.00"])
        self.assertIn(f"chunk prefill {chs[0]} ms at 0.5B, {chs[1]} ms at 1.5B and {chs[2]} ms at 3B at "
                      f"p = 0.02 / 0.05", text)
        self.assertIn("GPU-time p sweep below p = 0.1: the linear fit holds at 1.5B and 3B but "
                      "over-predicts the saving at 0.5B", text)
        def pcb(t, p):
            s = data[t][0][p]
            return f"{s['prophetkv']['mean_ms'] / s['cacheblend']['mean_ms']:.2f}x"
        def gap(t, p):
            return f"+{data[t][1][p]['prophetkv'] - data[t][1][p]['cacheblend']:.2f}"
        self.assertEqual((pcb("0.5b", "0.02"), pcb("0.5b", "0.05")), ("1.28x", "1.25x"))
        self.assertEqual((pcb("1.5b", "0.02"), pcb("1.5b", "0.05")), ("1.29x", "1.22x"))
        self.assertEqual((pcb("3b", "0.02"), pcb("3b", "0.05")), ("1.28x", "1.24x"))
        self.assertEqual((pcb("0.5b", "0.5"), pcb("1.5b", "0.5"), pcb("3b", "0.5")),
                         ("1.14x", "1.08x", "1.07x"))
        self.assertEqual((gap("0.5b", "0.02"), gap("0.5b", "0.05")), ("+6.23", "+6.27"))
        self.assertEqual((gap("1.5b", "0.02"), gap("1.5b", "0.05")), ("+10.22", "+9.89"))
        self.assertEqual((gap("3b", "0.02"), gap("3b", "0.05")), ("+16.69", "+19.19"))
        idiff = " / ".join(f"{data[t][2]['prophetkv'][0] - data[t][2]['cacheblend'][0]:.1f}" for t in tags)
        self.assertEqual(idiff, "6.0 / 8.7 / 17.0")
        self.assertIn(f"ProphetKV is {pcb('0.5b', '0.02')} / {pcb('0.5b', '0.05')} (0.5B), "
                      f"{pcb('1.5b', '0.02')} / {pcb('1.5b', '0.05')} (1.5B) and "
                      f"{pcb('3b', '0.02')} / {pcb('3b', '0.05')} (3B) the CacheBlend time at p = 0.02 / 0.05 "
                      f"(gaps {gap('0.5b', '0.02')} / {gap('0.5b', '0.05')}, {gap('1.5b', '0.02')} / "
                      f"{gap('1.5b', '0.05')} and {gap('3b', '0.02')} / {gap('3b', '0.05')} ms)", text)
        def dev(t):
            g = data[t][1]["0.02"]["prophetkv"] - data[t][1]["0.02"]["cacheblend"]
            d = data[t][2]["prophetkv"][0] - data[t][2]["cacheblend"][0]
            return g - d
        devs = " / ".join(f"{dev(t):+.2f}".replace("-", "\u2212") for t in tags)
        self.assertEqual(devs, "+0.23 / +1.56 / \u22120.32")
        self.assertIn(f"The gap at p = 0.02 is close in size to the difference between the two rules' fitted "
                      f"intercepts ({idiff} ms from the four-point fits; the deviations, from unrounded values, "
                      f"are {devs} ms), and "
                      f"ProphetKV's ratio to CacheBlend is largest at the smallest p "
                      f"({pcb('0.5b', '0.02')} / {pcb('1.5b', '0.02')} / {pcb('3b', '0.02')} at p = 0.02 against "
                      f"{pcb('0.5b', '0.5')} / {pcb('1.5b', '0.5')} / {pcb('3b', '0.5')} at p = 0.5)", text)
        nar = ((data["1.5b"][1]["0.02"]["prophetkv"] - data["1.5b"][1]["0.02"]["cacheblend"])
               - (data["1.5b"][1]["0.05"]["prophetkv"] - data["1.5b"][1]["0.05"]["cacheblend"]))
        self.assertEqual(f"{nar:.2f}", "0.33")
        self.assertIn(f"The 1.5B gap is not monotonic at the bottom end ({gap('1.5b', '0.02')} ms at p = 0.02, "
                      f"{gap('1.5b', '0.05')} ms at p = 0.05, {nar:.2f} ms narrower)", text)
        # drift against the earlier p = 0.1 run and within this session
        def ceil1(x):
            return math.ceil(x * 10 - 1e-9) / 10
        dfull = max(abs(100 * (data[t][0]["0.02"]["full"]["mean_ms"] / data[t][0]["0.1"]["full"]["mean_ms"] - 1))
                    for t in tags)
        dchunk = max(abs(100 * (data[t][0]["0.02"]["chunks"]["mean_ms"] / data[t][0]["0.1"]["chunks"]["mean_ms"] - 1))
                     for t in tags)
        self.assertEqual((f"{ceil1(dfull):.1f}", f"{ceil1(dchunk):.1f}"), ("1.1", "2.1"))
        fv = (f"{data['0.5b'][0]['0.02']['full']['mean_ms']:.2f} vs {data['0.5b'][0]['0.1']['full']['mean_ms']:.2f} "
              f"ms at 0.5B, {data['1.5b'][0]['0.02']['full']['mean_ms']:.2f} vs "
              f"{data['1.5b'][0]['0.1']['full']['mean_ms']:.2f} at 1.5B, "
              f"{data['3b'][0]['0.02']['full']['mean_ms']:.2f} vs {data['3b'][0]['0.1']['full']['mean_ms']:.2f} at 3B")
        cv = ", ".join(f"{data[t][0]['0.02']['chunks']['mean_ms']:.2f} vs {data[t][0]['0.1']['chunks']['mean_ms']:.2f}"
                       for t in tags)
        rise = " / ".join(f"{100 * (data[t][0]['0.05']['full']['mean_ms'] / data[t][0]['0.02']['full']['mean_ms'] - 1):+.1f} %"
                          for t in tags)
        self.assertEqual(rise, "+0.9 % / +0.8 % / +0.6 %")
        rv = ", ".join(f"{data[t][0]['0.02']['full']['mean_ms']:.2f} \u2192 {data[t][0]['0.05']['full']['mean_ms']:.2f}"
                       for t in tags)
        d05f = max(abs(100 * (data[t][0]["0.05"]["full"]["mean_ms"] / data[t][0]["0.1"]["full"]["mean_ms"] - 1))
                   for t in tags)
        d05c = max(abs(100 * (data[t][0]["0.05"]["chunks"]["mean_ms"] / data[t][0]["0.1"]["chunks"]["mean_ms"] - 1))
                   for t in tags)
        self.assertEqual((f"{ceil1(d05f):.1f}", f"{ceil1(d05c):.1f}"), ("1.6", "2.8"))
        def rel(t, k, p):
            return abs(100 * (data[t][0][p][k]["mean_ms"] / data[t][0]["0.1"][k]["mean_ms"] - 1))
        for p in ("0.02", "0.05"):
            self.assertEqual((max(tags, key=lambda t: rel(t, "full", p)),
                              max(tags, key=lambda t: rel(t, "chunks", p))), ("3b", "3b"), p)
        self.assertIn(f"The full prefill of the p = 0.02 run matches the earlier p = 0.1 run within "
                      f"{ceil1(dfull):.1f} % ({fv}) and the chunk prefill within {ceil1(dchunk):.1f} % ({cv} ms); "
                      f"the p = 0.05 run's full prefill is within {ceil1(d05f):.1f} % and its chunk prefill "
                      f"within {ceil1(d05c):.1f} % of the same p = 0.1 run (the largest gaps are at 3B). Within "
                      f"this session the full prefill rises {rise} from p = 0.02 to p = 0.05 ({rv} ms), so the "
                      f"ratios to the same run's full prefill are the more stable reading", text)
        self.assertGreaterEqual(text.count("Scope: one example, 20 repeats, one GPU; relative numbers inside this "
                                           "engine (same caveat as the timing table above)."), 2)
        # command headers: the quoted bench/timing.py commands must carry --dataset (required)
        ds = "../ref/cacheblend-ref/inputs/musique_s.json"
        self.assertIn(f"`bench/timing.py --model Qwen/Qwen2.5-{{0.5B,1.5B,3B}}-Instruct --dataset {ds} "
                      f"--n 1 --start 0 --modes full,cacheblend,prophetkv --warmups 2 --repeats 20 --p 0.02` "
                      f"and `--p 0.05`", text)
        self.assertIn(f"`bench/timing.py --model Qwen/Qwen2.5-{{0.5B,1.5B,3B}}-Instruct --dataset {ds} "
                      f"--warmups 2 --repeats 20`", text)
        self.assertIn(f"`bench/timing.py --model Qwen/Qwen2.5-{{0.5B,1.5B,3B}}-Instruct --dataset {ds} "
                      f"--masked-attention default --warmups 2 --repeats 20`", text)
        self.assertIn("`bench/timing.py --model Qwen/Qwen2.5-3B-Instruct --dataset "
                      "../ref/cacheblend-ref/inputs/musique_s.json --n 1 --start 0 --modes "
                      "full,cacheblend,prophetkv --warmups 2 --repeats 20 --p {0.1,0.2,0.3,0.5}`", text)
        self.assertIn(f"`bench/timing.py --model Qwen/Qwen2.5-{{0.5B,1.5B,3B}}-Instruct --dataset {ds} "
                      f"--warmups 2 --repeats 20`", readme)
        # README sentence
        def rk(t, p):
            return f"{data[t][0][p]['prophetkv']['mean_ms'] / data[t][0][p]['full']['mean_ms']:.2f}"
        self.assertEqual([rk("0.5b", "0.02"), rk("0.5b", "0.05"), rk("1.5b", "0.02"), rk("1.5b", "0.05"),
                          rk("3b", "0.02"), rk("3b", "0.05")], ["0.25", "0.28", "0.14", "0.17", "0.11", "0.15"])
        self.assertIn(f"Two low-`p` points (`timing_{{0.5b,1.5b,3b}}_n1_p{{0.02,0.05}}.json`, 120 / 300 selected "
                      f"tokens) put ProphetKV at {rk('0.5b', '0.02')} / {rk('0.5b', '0.05')}x of full at 0.5B, "
                      f"{rk('1.5b', '0.02')} / {rk('1.5b', '0.05')}x at 1.5B and {rk('3b', '0.02')} / "
                      f"{rk('3b', '0.05')}x at 3B", readme)
        lo = min(res(2, "0.5b", m, p) for m in ("cacheblend", "prophetkv") for p in newp)
        hi = max(res(2, "0.5b", m, p) for m in ("cacheblend", "prophetkv") for p in newp)
        self.assertEqual((f"{lo:.1f}", f"{hi:.1f}"), ("4.2", "5.2"))
        self.assertIn(f"The six-point linear fit barely moves at 1.5B and 3B (slopes "
                      f"{F6['1.5b']['cacheblend'][1]} / {F6['1.5b']['prophetkv'][1]} and "
                      f"{F6['3b']['cacheblend'][1]} / {F6['3b']['prophetkv'][1]} ms per 1,000 selected tokens) "
                      f"but at 0.5B the two low points sit {lo:.1f}\u2013{hi:.1f} ms above the four-point line "
                      f"(six-point slope {F6['0.5b']['cacheblend'][1]} / {F6['0.5b']['prophetkv'][1]} ms per 1,000, "
                      f"R² {F6['0.5b']['cacheblend'][2]} / {F6['0.5b']['prophetkv'][2]})", readme)


    def test_stage1_breakdown_tables_match_json(self):
        """Inside Stage I at 0.5B / 1.5B / 3B: rows, totals, shares,
        replica-vs-engine gap, event-record count and README sentence
        recompute from the stored JSONs."""
        import statistics
        from decimal import Decimal, ROUND_HALF_UP
        from bench.latency import percentile
        text = (ROOT / "docs" / "FINDINGS.md").read_text()
        norm = " ".join(text.split())
        readme = " ".join((ROOT / "README.md").read_text().split())
        files = {"0.5B": "stage1_breakdown_0.5b_example0_cudnn.json",
                 "1.5B": "stage1_breakdown_1.5b_example0_cudnn.json",
                 "3B": "stage1_breakdown_3b_example0_cudnn.json"}
        tags = ("0.5B", "1.5B", "3B")
        labels = {"setup": "setup (validation, embed, RoPE tables, masks)",
                  "qkv_rope": "q/k/v projections + input norm + RoPE",
                  "kv_cat": "KV concat (cached context + fresh query KV)",
                  "attention": "attention (dense probs: float32 scores, mask, softmax; bf16 probs @ V)",
                  "alpha": "alpha (context_attention + alpha_from_attention)",
                  "o_proj": "o_proj + residual",
                  "mlp": "MLP + post-attention norm + residual",
                  "lm_head": "final norm + lm_head (all Q rows)"}
        data = {}
        for tag in tags:
            d = _load(files[tag])
            data[tag] = d
            self.assertEqual((d["index"], d["C"], d["Q"], d["warmups"], d["repeats"]),
                             (0, 6005, 45, 2, 10), tag)
            self.assertEqual((d["softmax_domain"], d["masked_attention"]), ("context", "auto"))
            self.assertEqual(d["n_layers"], {"0.5B": 24, "1.5B": 28, "3B": 36}[tag])
            self.assertTrue(d["replica_logits_equal"], tag)
            self.assertTrue(d["replica_alpha_equal"], tag)
            self.assertEqual(d["replica_max_abs_diff"], 0.0)
            self.assertEqual(list(d["segments"]), ["setup", "qkv_rope", "kv_cat", "attention",
                                                   "alpha", "o_proj", "mlp", "lm_head"])
            for k in d["segments"]:
                xs = d["samples_ms"][k]
                self.assertEqual(len(xs), 10)
                st = d["summary"][k]
                for got, want in ((st["mean_ms"], round(statistics.fmean(xs), 2)),
                                  (st["median_ms"], round(percentile(xs, 0.5), 2)),
                                  (st["p90_ms"], round(percentile(xs, 0.9), 2))):
                    self.assertLessEqual(abs(round(got * 100) - round(want * 100)), 1, (tag, k))
            for k, xs in (("replica_total", d["replica_total_samples_ms"]),
                          ("engine_query_pass", d["engine_query_pass_samples_ms"])):
                self.assertEqual(len(xs), 10)
                self.assertLessEqual(abs(round(d[k]["mean_ms"] * 100) -
                                         round(statistics.fmean(xs) * 100)), 1, (tag, k))
            self.assertLessEqual(abs(sum(d["summary"][k]["mean_ms"] for k in labels) -
                                     d["replica_total"]["mean_ms"]), 0.011, tag)
        for k, lab in labels.items():
            row = ("| " + lab + " | " +
                   " | ".join(f"{data[t]['summary'][k]['mean_ms']:.2f}" for t in tags) + " |")
            self.assertEqual(text.count(row + "\n"), 1, row)
        for k, lab in (("replica_total", "replica total (sum of stages)"),
                       ("engine_query_pass", "engine `query_pass` (one event pair)")):
            row = ("| " + lab + " | " +
                   " | ".join(f"{data[t][k]['mean_ms']:.2f}" for t in tags) + " |")
            self.assertEqual(text.count(row + "\n"), 1, row)
        def share(t, k):
            return 100 * data[t]["summary"][k]["mean_ms"] / data[t]["replica_total"]["mean_ms"]
        self.assertEqual([f"{share(t, 'attention'):.1f}" for t in tags], ["52.1", "53.6", "54.8"])
        self.assertEqual([f"{share(t, 'mlp'):.1f}" for t in tags], ["14.4", "20.9", "23.2"])
        self.assertEqual([f"{share(t, 'qkv_rope'):.1f}" for t in tags], ["12.0", "8.8", "7.2"])
        self.assertEqual([f"{share(t, 'o_proj'):.1f}" for t in tags], ["2.3", "2.1", "2.1"])
        self.assertEqual([f"{share(t, 'alpha'):.1f}" for t in tags], ["8.5", "4.8", "5.7"])
        att = " / ".join(f"{data[t]['summary']['attention']['mean_ms']:.2f}" for t in tags)
        self.assertEqual(att, "6.00 / 11.50 / 20.23")
        self.assertIn(f"Attention is the largest stage of Stage I at every size: {att} ms = "
                      f"52.1 / 53.6 / 54.8 % of the replica total", norm)
        self.assertIn("The MLP is second (14.4 / 20.9 / 23.2 %)", norm)
        self.assertIn("the projections are 12.0 / 8.8 / 7.2 % (q/k/v + RoPE) and 2.3 / 2.1 / 2.1 % (o_proj)", norm)
        self.assertIn("alpha computation (context columns of the float32 probabilities, one score per "
                      "context token) is 8.5 / 4.8 / 5.7 %", norm)
        self.assertIn("Stage I is not small next to Stage II (35.0 / 83.1 / 168.2 ms in the stage "
                      "profile): it is 12.9 / 21.4 / 36.8 ms there", norm)
        ev = [6 * data[t]["n_layers"] + 3 for t in tags]
        self.assertEqual(ev, [147, 171, 219])
        self.assertEqual([x - 1 for x in ev], [146, 170, 218])
        self.assertIn("overhead of the 147 / 171 / 219 event records, 146 / 170 / 218 of them "
                      "after the first", norm)
        self.assertIn("logits and alpha tensor are `torch.equal` to the engine's `query_pass` "
                      "outputs at all three sizes (max |Δ| 0.0)", norm)
        self.assertIn("replica logits and alpha `torch.equal` to `query_pass`", readme)
        diff = [data[t]["replica_total"]["mean_ms"] - data[t]["engine_query_pass"]["mean_ms"]
                for t in tags]
        self.assertEqual([f"{x:.2f}" for x in diff], ["0.48", "0.56", "1.02"])
        pct = [100 * (data[t]["replica_total"]["mean_ms"] /
                      data[t]["engine_query_pass"]["mean_ms"] - 1) for t in tags]
        self.assertEqual([f"{x:+.1f}" for x in pct], ["+4.4", "+2.7", "+2.8"])
        self.assertIn("by 0.48 / 0.56 / 1.02 ms (+4.4 / +2.7 / +2.8 %)", norm)
        sp = [f"{_load(f'stage_profile_{t.lower()}_example0_cudnn.json')['summary']['query_pass']['mean_ms']:.2f}"
              for t in tags]
        self.assertEqual(sp, ["12.86", "21.41", "36.84"])
        dev = [100 * (data[t]["engine_query_pass"]["mean_ms"] / float(s) - 1) for t, s in zip(tags, sp)]
        self.assertEqual([f"{x:.1f}" for x in dev], ["-14.2", "-2.3", "-2.6"])
        self.assertIn("(12.86 / 21.41 / 36.84 ms) by 14.2 / 2.3 / 2.6 %", norm)
        h = lambda x: str(Decimal(str(x)).quantize(Decimal("0.1"), rounding=ROUND_HALF_UP))
        a_h = " / ".join(h(statistics.fmean(data[t]["samples_ms"]["attention"])) for t in tags)
        m_h = " / ".join(h(statistics.fmean(data[t]["samples_ms"]["mlp"])) for t in tags)
        self.assertEqual((a_h, m_h), ("6.0 / 11.5 / 20.2", "1.7 / 4.5 / 8.6"))
        self.assertIn(f"the dense-probs attention is {a_h} ms (52.1 / 53.6 / 54.8 %) and the MLP "
                      f"{m_h} ms (14.4 / 20.9 / 23.2 %) at 0.5B / 1.5B / 3B", readme)
        self.assertIn("projections and alpha are each at most 12.0 %", readme)
        mx = max(share(t, k) for t in tags for k in ("qkv_rope", "o_proj", "alpha"))
        self.assertLess(mx, 12.0)
        self.assertGreater(mx, 11.9)

    def test_stage1_alt_attention_evidence(self):
        """Cheaper Stage I attention probes: rows, speedups, alpha cost,
        swaps and the derived percentages recompute from the stored JSONs."""
        import statistics
        from decimal import Decimal, ROUND_HALF_UP
        text = " ".join((ROOT / "docs" / "FINDINGS.md").read_text().split())
        readme = " ".join((ROOT / "README.md").read_text().split())
        files = {"0.5B": "stage1_alt_attention_0.5b_example0_cudnn.json",
                 "1.5B": "stage1_alt_attention_1.5b_example0_cudnn.json",
                 "3B": "stage1_alt_attention_3b_example0_cudnn.json"}
        tags = ("0.5B", "1.5B", "3B")
        data = {}
        for tag in tags:
            d = _load(files[tag])
            data[tag] = d
            self.assertEqual((d["index"], d["C"], d["Q"], d["warmups"], d["repeats"]),
                             (0, 6005, 45, 2, 10), tag)
            self.assertEqual((d["softmax_domain"], d["masked_attention"]),
                             ("context", "auto"), tag)
            self.assertEqual(d["n_layers"], {"0.5B": 24, "1.5B": 28, "3B": 36}[tag])
            self.assertEqual(d["variants"], ["sdpa_split", "dense_bf16", "dense_bf16_mm"])
            self.assertTrue(d["checks"]["sdpa_split_no_alpha_logits_equal"], tag)
            for m in d["variants"]:
                self.assertTrue(d["checks"]["layer0_k_q_equal"][m], (tag, m))
                self.assertTrue(d["checks"]["layer0_v_q_equal"][m], (tag, m))
                r = d["results"][m]
                self.assertEqual(len(r["samples_ms"]), 10, (tag, m))
                self.assertLessEqual(
                    abs(round(r["query_pass"]["mean_ms"] * 100) -
                        round(statistics.fmean(r["samples_ms"]) * 100)), 1, (tag, m))
                self.assertEqual(r["speedup_vs_dense_mean"],
                                 round(statistics.fmean(d["dense_samples_ms"]) /
                                       statistics.fmean(r["samples_ms"]), 3), (tag, m))
                if m == "sdpa_split":
                    self.assertEqual(len(r["no_alpha_samples_ms"]), 10, tag)
                    self.assertLessEqual(
                        abs(round(r["no_alpha_query_pass"]["mean_ms"] * 100) -
                            round(statistics.fmean(r["no_alpha_samples_ms"]) * 100)), 1, tag)
                    self.assertEqual(r["alpha_cost_ms_mean"],
                                     round(statistics.fmean(r["samples_ms"]) -
                                           statistics.fmean(r["no_alpha_samples_ms"]), 2), tag)
        self.assertEqual(len(data["0.5B"]["dense_samples_ms"]), 10)
        for tag in tags:
            self.assertLessEqual(
                abs(round(data[tag]["dense_query_pass"]["mean_ms"] * 100) -
                    round(statistics.fmean(data[tag]["dense_samples_ms"]) * 100)), 1, tag)
        def nu(tag, m):
            return data[tag]["results"][m]["numerics"]
        def h3(x):
            return str(Decimal(str(x)).quantize(Decimal("0.001"), rounding=ROUND_HALF_UP))
        # table rows (2-dp summary means)
        rows = {"engine `query_pass` (dense float32 scores)":
                [data[t]["dense_query_pass"]["mean_ms"] for t in tags]}
        for m in data["0.5B"]["variants"]:
            rows["`" + m + "`"] = [data[t]["results"][m]["query_pass"]["mean_ms"] for t in tags]
        for lab, vals in rows.items():
            row = "| " + lab + " | " + " | ".join(f"{v:.2f}" for v in vals) + " |"
            self.assertEqual(text.count(row), 1, row)
        self.assertEqual([f"{v:.2f}" for v in rows["`dense_bf16`"]], ["9.25", "15.87", "26.46"])
        # sdpa_split
        sp3 = [f"{data[t]['results']['sdpa_split']['speedup_vs_dense_mean']:.3f}" for t in tags]
        self.assertEqual(sp3, ["0.560", "0.746", "0.779"])
        self.assertIn("dense mean / variant mean 0.560 / 0.746 / 0.779", text)
        na = [f"{data[t]['results']['sdpa_split']['no_alpha_query_pass']['mean_ms']:.2f}"
              for t in tags]
        self.assertEqual(na, ["15.15", "19.87", "30.90"])
        dn = [f"{data[t]['dense_query_pass']['mean_ms']:.2f}" for t in tags]
        self.assertEqual(dn, ["10.45", "20.12", "34.16"])
        self.assertIn(f"Without the alpha step it is {' / '.join(na)} ms against {' / '.join(dn)} ms "
                      f"for the whole dense `query_pass`: 4.70 ms above it at 0.5B, about equal at "
                      f"1.5B (0.25 ms below) and 3.26 ms below at 3B", text)
        self.assertEqual(round((float(na[0]) - float(dn[0])) * 100), 470)
        self.assertEqual(round((float(dn[1]) - float(na[1])) * 100), 25)
        self.assertEqual(round((float(dn[2]) - float(na[2])) * 100), 326)
        ac = [f"{data[t]['results']['sdpa_split']['alpha_cost_ms_mean']:.2f}" for t in tags]
        self.assertEqual(ac, ["3.50", "7.10", "12.93"])
        self.assertIn("the separate alpha step adds 3.50 / 7.10 / 12.93 ms", text)
        am = " / ".join(f"{nu(t, 'sdpa_split')['alpha_max_abs_diff']:.5f}" for t in tags)
        lm = " / ".join(f"{nu(t, 'sdpa_split')['logits_max_abs_diff']:.2f}" for t in tags)
        self.assertEqual((am, lm), ("0.00029 / 0.00024 / 0.00024", "1.19 / 1.41 / 1.20"))
        self.assertIn(f"alpha max |Δ| {am}, logits max |Δ| {lm}", text)
        ag = " / ".join(str(nu(t, "sdpa_split")["logits_argmax_agree_rows"]) for t in tags)
        self.assertEqual(ag, "45 / 44 / 44")
        self.assertIn("argmax agrees on 45 / 44 / 44 of the 45 logit rows", text)
        sw = " / ".join(str(nu(t, "sdpa_split")["top_p"]["0.2"]["swapped"]) for t in tags)
        self.assertEqual(sw, "3 / 2 / 1")
        self.assertIn("swaps 3 / 2 / 1 of 1,201 tokens", text)
        jc = " / ".join(h3(nu(t, 'sdpa_split')["top_p"]["0.2"]["jaccard"]) for t in tags)
        self.assertEqual(jc, "0.995 / 0.997 / 0.998")
        self.assertEqual(max(v["swapped"] for t in tags for v in nu(t, "sdpa_split")["top_p"].values()), 4)
        self.assertEqual(min(v["jaccard"] for t in tags for v in nu(t, "sdpa_split")["top_p"].values()), 0.9934)
        self.assertIn(f"(Jaccard {jc}; across p = 0.1–0.5 at most 4 swapped, Jaccard ≥ 0.993)", text)
        # dense_bf16
        sp3 = [f"{data[t]['results']['dense_bf16']['speedup_vs_dense_mean']:.3f}" for t in tags]
        self.assertEqual(sp3, ["1.129", "1.268", "1.291"])
        self.assertIn("1.129 / 1.268 / 1.291x the engine's `query_pass` speed", text)
        am = " / ".join(f"{nu(t, 'dense_bf16')['alpha_max_abs_diff']:.5f}" for t in tags)
        lm = " / ".join(f"{nu(t, 'dense_bf16')['logits_max_abs_diff']:.2f}" for t in tags)
        self.assertEqual((am, lm), ("0.00167 / 0.00824 / 0.00110", "2.37 / 12.30 / 2.44"))
        self.assertIn(f"alpha max |Δ| {am}, logits max |Δ| {lm}", text)
        ag = [nu(t, "dense_bf16")["logits_argmax_agree_rows"] for t in tags]
        self.assertEqual(ag, [43, 38, 43])
        self.assertIn("argmax agrees on 43 / 38 / 43 of 45 logit rows", text)
        last = [nu(t, "dense_bf16")["last_row_argmax_equal"] for t in tags]
        self.assertEqual(last, [False, True, True])
        self.assertIn("last-row argmax equal at 1.5B and 3B, not at 0.5B", text)
        sw = " / ".join(str(nu(t, "dense_bf16")["top_p"]["0.2"]["swapped"]) for t in tags)
        self.assertEqual(sw, "6 / 53 / 8")
        self.assertIn("swaps 6 / 53 / 8 of 1,201 tokens", text)
        jc = " / ".join(h3(nu(t, 'dense_bf16')["top_p"]["0.2"]["jaccard"]) for t in tags)
        self.assertEqual(jc, "0.990 / 0.916 / 0.987")
        self.assertIn(f"(Jaccard {jc};", text)
        allj = [(v["jaccard"], v["swapped"], v["selected"], t, p)
                for t in tags for p, v in nu(t, "dense_bf16")["top_p"].items()]
        self.assertEqual(h3(min(allj)[0]), "0.902")
        self.assertEqual(h3(max(allj, key=lambda x: x[0])[0]), "0.997")
        self.assertEqual(min(allj)[1:], (31, 600, "1.5B", "0.1"))
        self.assertIn("across all sizes and p = 0.1–0.5 the Jaccard range is 0.902–0.997, "
                      "the worst cell 1.5B p = 0.1 with 31 of 600 swapped", text)
        # dense_bf16_mm
        dm = [data[t]["results"]["dense_bf16_mm"]["query_pass"]["mean_ms"] -
              data[t]["results"]["dense_bf16"]["query_pass"]["mean_ms"] for t in tags]
        dms = " / ".join(f"{x:.2f}" for x in dm)
        self.assertEqual(dms, "0.37 / 0.22 / 1.29")
        self.assertIn("is slower than `dense_bf16` at every size (by 0.37 / 0.22 / 1.29 ms)", text)
        am = " / ".join(f"{nu(t, 'dense_bf16_mm')['alpha_max_abs_diff']:.5f}" for t in tags)
        lm = " / ".join(f"{nu(t, 'dense_bf16_mm')['logits_max_abs_diff']:.2f}" for t in tags)
        self.assertEqual((am, lm), ("0.00167 / 0.00825 / 0.00077", "2.37 / 12.70 / 2.06"))
        self.assertIn(f"alpha max |Δ| {am}, logits max |Δ| {lm}", text)
        ag = " / ".join(str(nu(t, "dense_bf16_mm")["logits_argmax_agree_rows"]) for t in tags)
        self.assertEqual(ag, "43 / 41 / 42")
        self.assertIn("argmax agrees on 43 / 41 / 42 of 45 rows", text)
        sw = " / ".join(str(nu(t, "dense_bf16_mm")["top_p"]["0.2"]["swapped"]) for t in tags)
        self.assertEqual(sw, "6 / 46 / 5")
        self.assertIn("p = 0.2 swaps 6 / 46 / 5 of 1,201", text)
        jc = " / ".join(h3(nu(t, 'dense_bf16_mm')["top_p"]["0.2"]["jaccard"]) for t in tags)
        self.assertEqual(jc, "0.990 / 0.926 / 0.992")
        self.assertIn(f"(Jaccard {jc};", text)
        self.assertGreaterEqual(min(v["jaccard"] for t in tags for v in nu(t, "dense_bf16_mm")["top_p"].values()), 0.923)
        self.assertIn("across p = 0.1–0.5 Jaccard ≥ 0.923", text)
        # 0.5B: logits and selection of dense_bf16_mm equal dense_bf16
        a, b = nu("0.5B", "dense_bf16"), nu("0.5B", "dense_bf16_mm")
        for k in ("logits_max_abs_diff", "logits_mean_abs_diff", "logits_argmax_agree_rows", "top_p"):
            self.assertEqual(a[k], b[k], k)
        self.assertNotEqual(nu("1.5B", "dense_bf16")["top_p"], nu("1.5B", "dense_bf16_mm")["top_p"])
        self.assertIn("At 0.5B its stored logit diffs and selection summaries equal `dense_bf16`'s "
                      "(the 0.5B scale 1/8 is exact in bf16)", text)
        # scale of the prize
        vals = []
        for t in tags:
            d = data[t]
            spf = _load(f"stage_profile_{t.lower()}_example0_cudnn.json")["summary"]
            pkv, qp = spf["prophetkv"]["mean_ms"], spf["query_pass"]["mean_ms"]
            dmean = statistics.fmean(d["dense_samples_ms"])
            smean = statistics.fmean(d["results"]["dense_bf16"]["samples_ms"])
            pct = 100 * ((pkv - qp * (1 - smean / dmean)) / pkv - 1)
            vals.append(str(Decimal(str(round(pct, 6))).quantize(
                Decimal("0.1"), rounding=ROUND_HALF_UP)).replace("-", "\u2212"))
        self.assertEqual(vals, ["\u22123.2", "\u22124.3", "\u22124.1"])
        qps = [f"{_load(f'stage_profile_{t.lower()}_example0_cudnn.json')['summary']['query_pass']['mean_ms']:.2f}"
               for t in tags]
        pkvs = [f"{_load(f'stage_profile_{t.lower()}_example0_cudnn.json')['summary']['prophetkv']['mean_ms']:.2f}"
                for t in tags]
        self.assertEqual((qps, pkvs), (["12.86", "21.41", "36.84"], ["46.28", "104.14", "204.70"]))
        self.assertIn(f"scaling the stage-profile `query_pass` mean ({' / '.join(qps)} ms) by the probe's "
                      f"`dense_bf16` / dense sample-mean ratio and leaving the rest unchanged would take "
                      f"the stage-profile ProphetKV totals ({' / '.join(pkvs)} ms) down by about "
                      f"{' / '.join(vals)} %", text)
        self.assertIn("the engine default stays `stage1_attention=\"dense\"`", text)
        # README sentence
        sl = [f"{statistics.fmean(data[t]['dense_samples_ms']) / statistics.fmean(data[t]['results']['sdpa_split']['samples_ms']):.2f}" for t in tags]
        bf = [f"{statistics.fmean(data[t]['dense_samples_ms']) / statistics.fmean(data[t]['results']['dense_bf16']['samples_ms']):.2f}" for t in tags]
        self.assertEqual((sl, bf), (["0.56", "0.75", "0.78"], ["1.13", "1.27", "1.29"]))
        self.assertIn(f"masked-SDPA output plus context-only float32 alpha is slower than the engine "
                      f"({' / '.join(sl)}x), while the all-bf16 dense path is {' / '.join(bf)}x faster "
                      f"and swaps 6 / 53 / 8 of the 1,201 p = 0.2 selected tokens", readme)
        self.assertIn("`bench/stage1_alt_attention.py`", readme)

    def test_bf16_stage1_eval_evidence(self):
        """bf16 Stage I attention option: 3B Musique n=150 eval against the
        dense baseline (F1, EM, first-token agreement) and the docs."""
        import statistics
        from bench.stats import sign_test
        text = " ".join((ROOT / "docs" / "FINDINGS.md").read_text().split())
        readme = " ".join((ROOT / "README.md").read_text().split())
        base = _load("musique_3b_n150_p02_cudnn.json")
        new = _load("musique_3b_n150_p02_cudnn_bf16stage1.json")
        self.assertEqual((new["model"], new["n"], new["p"], new["layout"]),
                         ("Qwen/Qwen2.5-3B-Instruct", 150, 0.2, "raw"))
        self.assertEqual((new["softmax_domain"], new["stage1_attention"]), ("context", "bf16"))
        self.assertEqual(new["modes"], ["prophetkv"])
        self.assertEqual((new["check_layer"], new["max_new_tokens"], new["store_indices"]),
                         (1, 16, False))
        self.assertNotIn("stage1_attention", base)
        self.assertEqual(base["modes"], ["full", "naive", "cacheblend", "prophetkv"])
        for d in (base, new):
            self.assertEqual((d["model"], d["n"], d["p"], d["layout"]),
                             ("Qwen/Qwen2.5-3B-Instruct", 150, 0.2, "raw"))
            self.assertEqual([e["index"] for e in d["examples"]], list(range(150)))
        self.assertTrue(all(a["C"] == b["C"] and a["Q"] == b["Q"]
                            for a, b in zip(base["examples"], new["examples"])))
        bx = [e["modes"]["prophetkv"] for e in base["examples"]]
        nx = [e["modes"]["prophetkv"] for e in new["examples"]]
        for xs, d in ((bx, base), (nx, new)):
            s = d["summary"]["prophetkv"]
            self.assertEqual(s["f1"], round(statistics.fmean(x["f1"] for x in xs), 4))
            self.assertEqual(s["em"], round(statistics.fmean(x["em"] for x in xs), 4))
            self.assertEqual(s["mean_selected"], round(statistics.fmean(x["selected"] for x in xs)))
            self.assertEqual(s["mean_mode_sec"], round(statistics.fmean(x["sec_mode"] for x in xs), 4))
        self.assertEqual((base["summary"]["prophetkv"]["f1"], base["summary"]["prophetkv"]["em"],
                          sum(x["em"] for x in bx)), (0.315, 0.18, 27))
        self.assertEqual((new["summary"]["prophetkv"]["f1"], new["summary"]["prophetkv"]["em"],
                          sum(x["em"] for x in nx)), (0.3124, 0.1733, 26))
        ft_equal = sum(1 for a, b in zip(bx, nx) if a["first_token_id"] == b["first_token_id"])
        txt_equal = sum(1 for a, b in zip(bx, nx) if a["text"] == b["text"])
        self.assertEqual((ft_equal, txt_equal), (143, 96))
        flips = [i for i, (a, b) in enumerate(zip(bx, nx))
                 if a["first_token_id"] != b["first_token_id"]]
        self.assertEqual(flips, [17, 27, 39, 59, 102, 121, 146])
        f1w = sum(1 for a, b in zip(bx, nx) if b["f1"] > a["f1"])
        f1l = sum(1 for a, b in zip(bx, nx) if b["f1"] < a["f1"])
        f1t = 150 - f1w - f1l
        self.assertEqual((f1w, f1l, f1t), (1, 3, 146))
        self.assertEqual(sign_test(f1w, f1l), 0.625)
        emw = sum(1 for a, b in zip(bx, nx) if b["em"] and not a["em"])
        eml = sum(1 for a, b in zip(bx, nx) if a["em"] and not b["em"])
        self.assertEqual((emw, eml), (0, 1))
        self.assertEqual(sign_test(emw, eml), 1.0)
        disc = [i for i, (a, b) in enumerate(zip(bx, nx)) if a["f1"] != b["f1"]]
        self.assertEqual(disc, [12, 39, 102, 142])
        for i in (17, 27, 59, 121, 146):
            self.assertEqual(bx[i]["f1"], nx[i]["f1"], i)
        self.assertEqual((bx[121]["f1"], bx[146]["f1"]), (0.0, 0.0))
        self.assertIn("| F1 mean | 0.315 | 0.3124 |", text)
        self.assertIn("| EM | 0.18 | 0.1733 |", text)
        self.assertIn("| EM count | 27 / 150 | 26 / 150 |", text)
        self.assertIn("| mean selected | 1,201 | 1,201 |", text)
        self.assertIn("| first token equal to dense | — | 143 / 150 |", text)
        self.assertIn("| decoded text equal to dense | — | 96 / 150 |", text)
        self.assertIn(f"Per example F1: {f1w} win for bf16, {f1l} losses, {f1t} ties (exact two-sided "
                      f"sign test p = {sign_test(f1w, f1l):.3f}); EM: one example lost, none gained "
                      f"(27 → 26, sign test p = {sign_test(emw, eml):.1f})", text)
        self.assertIn("The F1 discordant examples are 12 (0.333 → 0), 39 (0.667 → 0.444), 102 (0 → 0.5) "
                      "and 142 (1.0 → 0.667, the lost EM); 39 and 102 also flip the first token, 12 and "
                      "142 do not", text)
        self.assertIn("The first generated token differs from the dense run on 7 of 150 examples "
                      "(17, 27, 39, 59, 102, 121, 146); the decoded text differs on 54 of 150", text)
        self.assertEqual(150 - txt_equal, 54)
        self.assertIn("three keep the same answer text with a different leading space or token "
                      "split (17, 27, 59; same F1), two change a wrong answer for another wrong "
                      "answer (121, 146; F1 0 both) and two change the answer (39, 102)", text)
        # the four F1-discordant values and the flip classification from the JSONs
        def fl(x):
            return "0" if x == 0 else str(round(x, 3))
        self.assertEqual([f"{i} ({fl(bx[i]['f1'])} → {fl(nx[i]['f1'])}" for i in disc],
                         ["12 (0.333 → 0", "39 (0.667 → 0.444", "102 (0 → 0.5",
                          "142 (1.0 → 0.667"])
        self.assertTrue(bx[142]["em"] and not nx[142]["em"])
        self.assertEqual(disc, [12, 39, 102, 142])
        first = lambda r: r["text"].split("\n")[0].strip()
        for i in (17, 27, 59):
            self.assertEqual(first(bx[i]), first(nx[i]), i)
            self.assertNotEqual(bx[i]["text"], nx[i]["text"], i)
        for i in (39, 102):
            self.assertNotEqual(first(bx[i]), first(nx[i]), i)
        for i in (121, 146):
            self.assertEqual((bx[i]["f1"], nx[i]["f1"]), (0.0, 0.0), i)
            self.assertNotEqual(first(bx[i]), first(nx[i]), i)
        self.assertIn("mean_mode_sec` of `run_eval` is a call-only `perf_counter` wall time without a "
                      "synchronize (0.1268 vs 0.1567 s here)", text)
        self.assertEqual((base["summary"]["prophetkv"]["mean_mode_sec"],
                          new["summary"]["prophetkv"]["mean_mode_sec"]), (0.1268, 0.1567))
        self.assertIn("The option stays opt-in (default \"dense\")", text)
        self.assertIn("An opt-in `BlendEngine(stage1_attention=\"bf16\")` option (`bench/run_eval.py "
                      "--stage1-attention bf16`) implements that path; on 3B Musique n = 150 its "
                      "ProphetKV F1 is 0.3124 against 0.3150 for the dense Stage I (EM 26 vs 27 of "
                      "150, 1 F1 win / 3 losses, sign test p = 0.625; first token equal on 143 / 150 "
                      "examples), so the default stays dense", readme)
        dec_raw = (ROOT / "docs" / "DECISIONS.md").read_text()
        dec = " ".join(dec_raw.split())
        self.assertIn("| 21 | precision of the Stage I attention |", dec)
        self.assertIn("stage1_attention=\"dense\"`", dec)
        # DECISIONS rows are numbered 1..N, each once
        nums = [int(l.split("|")[1]) for l in dec_raw.splitlines()
                if l.startswith("| ") and l.split("|")[1].strip().isdigit()]
        self.assertEqual(nums, list(range(1, len(nums) + 1)))
        self.assertEqual(len(nums), len(set(nums)))
        # the DECISIONS row's numbers come from the stored JSONs
        alts = {t: _load(f"stage1_alt_attention_{t.lower()}_example0_cudnn.json")
                for t in ("0.5B", "1.5B", "3B")}
        sp = [alts[t]["results"]["dense_bf16"]["speedup_vs_dense_mean"] for t in ("0.5B", "1.5B", "3B")]
        sws = [alts[t]["results"]["dense_bf16"]["numerics"]["top_p"]["0.2"]["swapped"]
               for t in ("0.5B", "1.5B", "3B")]
        self.assertEqual((f"{min(sp):.2f}x", f"{max(sp):.2f}x"), ("1.13x", "1.29x"))
        self.assertEqual((min(sws), max(sws)), (6, 53))
        self.assertIn(f"{min(sp):.2f}–{max(sp):.2f}x faster in the probe but moves the top-p "
                      f"selection ({min(sws)}–{max(sws)} of 1,201 tokens on example 0)", dec)
        self.assertIn(f"3B Musique n=150 ProphetKV F1 {new['summary']['prophetkv']['f1']:.4f} vs "
                      f"{base['summary']['prophetkv']['f1']:.4f} (sign p {sign_test(f1w, f1l):.3f}), "
                      f"EM 26 vs 27 of 150", dec)

    def test_bf16_stage1_first_token_probe_evidence(self):
        """bf16 Stage I first-token probe vs the dense probe: summary,
        unchanged modes, paired differences and the FINDINGS/README text."""
        from bench.first_token_analyze import paired_metric
        from bench.first_token_probe import summarize
        from bench.stats import compare
        text = " ".join((ROOT / "docs" / "FINDINGS.md").read_text().split())
        readme = " ".join((ROOT / "README.md").read_text().split())
        new = _load("first_token_3b_n150_p02_bf16stage1.json")
        dense = _load("first_token_3b_n150_p02.json")
        self.assertEqual((new["model"], new["n"], new["start"], new["p"],
                          new["check_layer"], new["layout"], new["topk"]),
                         ("Qwen/Qwen2.5-3B-Instruct", 150, 0, 0.2, 1, "raw", 5))
        self.assertIn(f"`bench/first_token_probe.py --model {new['model']} --dataset "
                      f"{new['dataset']} --n 150 --p 0.2 --layout raw --stage1-attention bf16`", text)
        self.assertEqual(new["stage1_attention"], "bf16")
        self.assertNotIn("stage1_attention", dense)
        self.assertEqual(summarize(new["examples"]), new["summary"])
        self.assertEqual(summarize(dense["examples"]), dense["summary"])
        for m in ("full", "cacheblend"):
            self.assertTrue(all(x["modes"][m] == y["modes"][m]
                                for x, y in zip(dense["examples"], new["examples"])), m)
        for m, eq in (("naive", 144), ("prophetkv", 143)):
            n_eq = sum(1 for x, y in zip(dense["examples"], new["examples"])
                       if x["modes"][m]["top1"] == y["modes"][m]["top1"])
            self.assertEqual(n_eq, eq, m)
        for f in ("gold_prob", "top1_prob", "entropy"):
            self.assertFalse(all(x["modes"]["naive"][f] == y["modes"]["naive"][f]
                                 for x, y in zip(dense["examples"], new["examples"])), f)
        bxp = [r["modes"]["prophetkv"] for r in dense["examples"]]
        nxp = [r["modes"]["prophetkv"] for r in new["examples"]]
        gp = compare([r["gold_prob"] for r in nxp], [r["gold_prob"] for r in bxp])
        tp = compare([r["top1_prob"] for r in nxp], [r["top1_prob"] for r in bxp])
        en = compare([r["entropy"] for r in nxp], [r["entropy"] for r in bxp])
        def fm(x, nd):
            return f"{x:+.{nd}f}".replace("-", "\u2212")
        def ft(x, nd):
            return f"{x:.{nd}f}".replace("-", "\u2212")
        self.assertEqual(round(gp["mean"], 6), 0.000273)
        self.assertEqual((gp["wins"], gp["losses"], gp["ties"]), (61, 63, 26))
        self.assertIn(f"gold probability {fm(gp['mean'], 4)} (t {ft(gp['t'], 2)}, "
                      f"p {ft(gp['p'], 2)}; 61 / 63 / 26 wins/losses/ties)", text)
        self.assertIn(f"top-1 probability {fm(tp['mean'], 3)} (t {ft(tp['t'], 2)}, "
                      f"p {ft(tp['p'], 3)}; sign test p {ft(tp['sign_p'], 2)})", text)
        self.assertEqual((tp["wins"], tp["losses"], tp["ties"]), (84, 66, 0))
        self.assertIn(f"entropy {fm(en['mean'], 3)} (t {ft(en['t'], 2)}, p {ft(en['p'], 2)}; "
                      f"sign test p {ft(en['sign_p'], 3)}, lower on {en['losses']} of 150)", text)
        self.assertEqual((en["wins"], en["losses"]), (61, 89))
        # inside the bf16 probe: prophetkv vs full and vs cacheblend
        r = {}
        for a_, b_, f in (("prophetkv", "full", "top1_prob"), ("prophetkv", "full", "entropy"),
                          ("prophetkv", "cacheblend", "top1_prob"),
                          ("prophetkv", "cacheblend", "entropy"),
                          ("prophetkv", "full", "gold_prob"),
                          ("prophetkv", "cacheblend", "gold_prob")):
            r[(a_, b_, f)] = paired_metric(new["examples"], a_, b_, f)
        self.assertIn(f"top-1 probability {fm(r[('prophetkv', 'full', 'top1_prob')]['mean'], 3)} "
                      f"(t {ft(r[('prophetkv', 'full', 'top1_prob')]['t'], 2)}, "
                      f"p {ft(r[('prophetkv', 'full', 'top1_prob')]['p'], 3)}) and entropy "
                      f"{fm(r[('prophetkv', 'full', 'entropy')]['mean'], 3)} "
                      f"(t {ft(r[('prophetkv', 'full', 'entropy')]['t'], 2)}, "
                      f"p {ft(r[('prophetkv', 'full', 'entropy')]['p'], 3)})", text)
        cb_tp, cb_en = r[("prophetkv", "cacheblend", "top1_prob")], r[("prophetkv", "cacheblend", "entropy")]
        self.assertIn(f"against cacheblend {fm(cb_tp['mean'], 3)} (p {ft(cb_tp['p'], 3)}) and "
                      f"{fm(cb_en['mean'], 3)} (p < 0.001)", text)
        self.assertLess(cb_en["p"], 0.001)
        self.assertIn(f"gold probability vs full {fm(r[('prophetkv', 'full', 'gold_prob')]['mean'], 4)} "
                      f"(p {ft(r[('prophetkv', 'full', 'gold_prob')]['p'], 2)}), vs cacheblend "
                      f"{fm(r[('prophetkv', 'cacheblend', 'gold_prob')]['mean'], 4)} "
                      f"(p {ft(r[('prophetkv', 'cacheblend', 'gold_prob')]['p'], 2)})", text)
        # mode means
        bm, dm = new["summary"]["modes"], dense["summary"]["modes"]
        b_, d_ = bm["prophetkv"], dm["prophetkv"]
        self.assertIn(f"Mode means (bf16 / dense): top-1 probability {b_['mean_top1_prob']:.4f} / "
                      f"{d_['mean_top1_prob']:.4f}, entropy {b_['mean_entropy']:.4f} / "
                      f"{d_['mean_entropy']:.4f}, gold probability {b_['mean_gold_prob']:.4f} / "
                      f"{d_['mean_gold_prob']:.4f}, top-1 = gold hit rate {b_['top1_gold_hit_rate']:.4f} / "
                      f"{d_['top1_gold_hit_rate']:.4f}, median gold rank {b_['median_gold_rank']:.1f} / "
                      f"{d_['median_gold_rank']:.1f}", text)
        self.assertIn(f"`full` top-1 probability {bm['full']['mean_top1_prob']:.4f}, entropy "
                      f"{bm['full']['mean_entropy']:.4f}, gold probability "
                      f"{bm['full']['mean_gold_prob']:.4f}", text)
        self.assertIn("top-1 token equal on 143 / 150", text)
        self.assertIn("`naive` also calls `query_pass` and so moves with it (top-1 equal on 144 / 150)", text)
        self.assertIn("`full` and `cacheblend` are identical to the dense probe on all 150 examples", text)
        self.assertIn("A first-token probe on the same examples agrees: gold probability +0.0003 "
                      "(p 0.88) and top-1 token equal on 143 / 150 against the dense probe", readme)

    def test_stage1_lse_split_evidence(self):
        """Unmasked-flash + query-block LSE split probe: rows, speedups,
        alpha cost, numerics and the FINDINGS/README text from the JSONs."""
        import statistics
        from decimal import Decimal, ROUND_HALF_UP
        text = " ".join((ROOT / "docs" / "FINDINGS.md").read_text().split())
        readme = " ".join((ROOT / "README.md").read_text().split())
        files = {"0.5B": "stage1_lse_split_0.5b_example0_cudnn.json",
                 "1.5B": "stage1_lse_split_1.5b_example0_cudnn.json",
                 "3B": "stage1_lse_split_3b_example0_cudnn.json"}
        tags = ("0.5B", "1.5B", "3B")
        data = {}
        for tag in tags:
            d = _load(files[tag])
            data[tag] = d
            self.assertEqual((d["index"], d["C"], d["Q"], d["warmups"], d["repeats"]),
                             (0, 6005, 45, 2, 10), tag)
            self.assertEqual((d["softmax_domain"], d["masked_attention"]), ("context", "auto"))
            self.assertEqual(d["n_layers"], {"0.5B": 24, "1.5B": 28, "3B": 36}[tag])
            self.assertEqual(list(d["results"]), ["lse_split", "dense_bf16"])
            for k in ("lse_split_no_alpha_logits_equal", "layer0_k_q_equal", "layer0_v_q_equal"):
                self.assertTrue(d["checks"][k], (tag, k))
            for k, xs in (("dense_query_pass", d["dense_samples_ms"]),):
                self.assertLessEqual(abs(round(d[k]["mean_ms"] * 100) -
                                         round(statistics.fmean(xs) * 100)), 1, tag)
            for m in ("lse_split", "dense_bf16"):
                r = d["results"][m]
                self.assertLessEqual(abs(round(r["query_pass"]["mean_ms"] * 100) -
                                         round(statistics.fmean(r["samples_ms"]) * 100)), 1, (tag, m))
                # stored speedups use the unrounded samples: allow 0.001
                self.assertLessEqual(abs(r["speedup_vs_dense_mean"] -
                                         round(statistics.fmean(d["dense_samples_ms"]) /
                                               statistics.fmean(r["samples_ms"]), 3)), 0.0011, (tag, m))
            r = d["results"]["lse_split"]
            self.assertLessEqual(abs(round(r["no_alpha_query_pass"]["mean_ms"] * 100) -
                                     round(statistics.fmean(r["no_alpha_samples_ms"]) * 100)), 1, tag)
            self.assertEqual(r["alpha_cost_ms_mean"],
                             round(statistics.fmean(r["samples_ms"]) -
                                   statistics.fmean(r["no_alpha_samples_ms"]), 2), tag)
        def mn(tag, key, m=None):
            return (data[tag]["results"][m][key]["mean_ms"] if m else data[tag][key]["mean_ms"])
        rows = {"engine `query_pass` (dense float32 scores)": [mn(t, "dense_query_pass") for t in tags],
                "`lse_split`": [mn(t, "query_pass", "lse_split") for t in tags],
                "`lse_split` without alpha": [mn(t, "no_alpha_query_pass", "lse_split") for t in tags],
                "`dense_bf16` (same run)": [mn(t, "query_pass", "dense_bf16") for t in tags]}
        for lab, vals in rows.items():
            row = "| " + lab + " | " + " | ".join(f"{v:.2f}" for v in vals) + " |"
            self.assertEqual(text.count(row), 1, row)
        self.assertEqual([f"{v:.2f}" for v in rows["`lse_split`"]], ["12.02", "16.50", "28.34"])
        self.assertEqual([f"{v:.2f}" for v in rows["`lse_split` without alpha"]], ["10.91", "13.41", "21.31"])
        self.assertEqual([f"{v:.2f}" for v in rows["`dense_bf16` (same run)"]], ["9.16", "16.34", "27.50"])
        self.assertEqual([f"{v:.2f}" for v in rows["engine `query_pass` (dense float32 scores)"]],
                         ["10.34", "20.28", "35.20"])
        sp = [f"{data[t]['results']['lse_split']['speedup_vs_dense_mean']:.3f}" for t in tags]
        self.assertEqual(sp, ["0.860", "1.229", "1.242"])
        self.assertIn("is 0.86 / 1.229 / 1.242x the dense `query_pass` speed", text)
        bf = [f"{data[t]['results']['dense_bf16']['speedup_vs_dense_mean']:.3f}" for t in tags]
        self.assertEqual(bf, ["1.128", "1.242", "1.280"])
        self.assertIn("dense / `dense_bf16` 1.128 / 1.242 / 1.280x", text)
        b16, l15 = rows["`dense_bf16` (same run)"], rows["`lse_split`"]
        self.assertIn(f"all-bf16 dense path is faster in the same run at every size", text)
        self.assertNotIn("slightly faster in the same run", text)
        self.assertIn(f"{b16[0]:.2f} vs {l15[0]:.2f} ms at 0.5B, {b16[1]:.2f} vs {l15[1]:.2f} ms at 1.5B, "
                      f"{b16[2]:.2f} vs {l15[2]:.2f} ms at 3B", text)
        ac = " / ".join(f"{data[t]['results']['lse_split']['alpha_cost_ms_mean']:.2f}" for t in tags)
        self.assertEqual(ac, "1.11 / 3.09 / 7.03")
        self.assertIn(f"The alpha step costs {ac} ms (`lse_split` minus `no_alpha`)", text)
        def nu(t, m):
            return data[t]["results"][m]["numerics"]
        lm = " / ".join(f"{nu(t, 'lse_split')['logits_max_abs_diff']:.2f}" for t in tags)
        self.assertEqual(lm, "1.16 / 1.44 / 1.84")
        lm_bf = " / ".join(f"{nu(t, 'dense_bf16')['logits_max_abs_diff']:.2f}" for t in tags)
        self.assertEqual(lm_bf, "2.37 / 12.30 / 2.44")
        self.assertIn(f"max |Δ| {lm} (dense_bf16 {lm_bf})", text)
        ag = " / ".join(str(nu(t, "lse_split")["logits_argmax_agree_rows"]) for t in tags)
        ag_bf = " / ".join(str(nu(t, "dense_bf16")["logits_argmax_agree_rows"]) for t in tags)
        self.assertEqual((ag, ag_bf), ("43 / 45 / 43", "43 / 38 / 43"))
        self.assertIn(f"argmax agrees on {ag} of 45 rows (dense_bf16 {ag_bf})", text)
        def h3(x):
            return str(Decimal(str(x)).quantize(Decimal("0.001"), rounding=ROUND_HALF_UP))
        sw = " / ".join(str(nu(t, "lse_split")["top_p"]["0.2"]["swapped"]) for t in tags)
        sw_bf = " / ".join(str(nu(t, "dense_bf16")["top_p"]["0.2"]["swapped"]) for t in tags)
        self.assertEqual((sw, sw_bf), ("4 / 34 / 5", "6 / 53 / 8"))
        self.assertIn(f"selection swaps {sw} of 1,201 tokens (dense_bf16 {sw_bf};", text)
        jc = " / ".join(h3(nu(t, "lse_split")["top_p"]["0.2"]["jaccard"]) for t in tags)
        jc_bf = " / ".join(h3(nu(t, "dense_bf16")["top_p"]["0.2"]["jaccard"]) for t in tags)
        self.assertEqual((jc, jc_bf), ("0.993 / 0.945 / 0.992", "0.990 / 0.916 / 0.987"))
        self.assertIn(f"Jaccard {jc} against {jc_bf}). For `lse_split`", text)
        allsw = [(v["swapped"], t, p) for t in tags for p, v in nu(t, "lse_split")["top_p"].items()]
        self.assertEqual(max(allsw), (48, "1.5B", "0.5"))
        allsw_bf = [(v["swapped"], t, p) for t in tags for p, v in nu(t, "dense_bf16")["top_p"].items()]
        self.assertEqual(max(allsw_bf), (64, "1.5B", "0.5"))
        self.assertIn("For `lse_split`, across p = 0.1–0.5 at most 48 swapped, at 1.5B p = 0.5 "
                      "(`dense_bf16` reaches 64 at 1.5B p = 0.5)", text)
        am = " / ".join(f"{nu(t, 'lse_split')['alpha_max_abs_diff']:.5f}" for t in tags)
        self.assertEqual(am, "0.00167 / 0.00825 / 0.00077")
        alt_tags = ("0.5B", "1.5B", "3B")
        for t in alt_tags:
            alt = _load(f"stage1_alt_attention_{t.lower()}_example0_cudnn.json")
            self.assertEqual(nu(t, "lse_split")["alpha_max_abs_diff"],
                             alt["results"]["dense_bf16_mm"]["numerics"]["alpha_max_abs_diff"], t)
        self.assertIn(f"differs from the dense alpha by at most {am} — the same values as "
                      f"`dense_bf16_mm` in the other probe", text)
        self.assertIn("(34 of 1,201 tokens at 1.5B, p = 0.2)", text)
        self.assertIn("It is a probe only: the engine default stays `stage1_attention=\"dense\"`", text)
        # README sentence
        sl = [f"{statistics.fmean(data[t]['dense_samples_ms']) / statistics.fmean(data[t]['results']['lse_split']['samples_ms']):.2f}" for t in tags]
        self.assertEqual(sl, ["0.86", "1.23", "1.24"])
        self.assertIn(f"is {' / '.join(sl)}x the dense `query_pass` speed and 0.16 / 0.84 ms behind "
                      f"the all-bf16 path at 1.5B / 3B (slower than dense at 0.5B), with smaller logit "
                      f"drift (max |Δ| 1.16 / 1.44 / 1.84)", readme)
        self.assertIn("`bench/stage1_lse_split.py`", readme)
        ds = data["0.5B"]["dataset"]
        self.assertTrue(all(data[t]["dataset"] == ds for t in tags))
        self.assertEqual(ds, "../ref/cacheblend-ref/inputs/musique_s.json")
        self.assertIn(f"`bench/stage1_lse_split.py --model Qwen/Qwen2.5-{{0.5B,1.5B,3B}}-Instruct --dataset {ds} --warmups 2 --repeats 10`", text)
        self.assertIn("Stage I attention probes' speedup fields (stored by the probes, from "
                      "their unrounded samples)", text)
        self.assertNotIn("probes' speedup ratios", text)

    def test_quoted_bench_commands_parse(self):
        """Every quoted bench invocation in FINDINGS parses with the script's
        own argparse: dataset-taking scripts name --dataset; shell braces like
        {0.5B,1.5B,3B} expand to the three Qwen2.5 sizes and no literal brace
        reaches the parser; the one flag reference to bench/agreement.py
        (a library with no CLI) only keeps --reference."""
        import importlib
        import re
        import shlex
        import sys

        text = " ".join((ROOT / "docs" / "FINDINGS.md").read_text().split())

        def expand(cmd):
            m = re.search(r"\{([^{}]*)\}", cmd)
            if not m:
                return [cmd]
            out = []
            for alt in m.group(1).split(","):
                out.extend(expand(cmd[:m.start()] + alt + cmd[m.end():]))
            return out

        dataset_cmds = {"timing", "run_eval", "first_token_probe", "full_vs_hf",
                        "stage_profile", "stage2_breakdown", "stage1_breakdown",
                        "stage1_alt_attention", "stage1_lse_split", "masked_attn_scaling",
                        "mask_position", "engine_invariants"}
        # offline analysis CLIs (pure Python, no --model / --dataset flags;
        # normal_kernel_pairs reads stored JSONs, stage1_opcount and
        # stage1_gqa_fold count aten ops on a CPU tiny model, glimmer_geometry
        # reads the stored config and runs a tiny-replica check): parsed, but
        # they take no model flags
        offline_cmds = {"normal_kernel_pairs", "stage1_opcount", "stage1_gqa_fold",
                        "glimmer_geometry"}
        cmds = [seg for seg in re.findall(r"`([^`]+)`", text)
                if re.match(r"^bench/[A-Za-z0-9_]+\.py \S", seg)]
        self.assertGreaterEqual(len(cmds), 16)
        models_seen = set()
        models_list_seen = set()
        n_expanded = 0
        for seg in cmds:
            script = seg.split()[0]
            mod = script[len("bench/"):-len(".py")]
            fn = getattr(importlib.import_module(f"bench.{mod}"), "parse_args", None)
            if fn is None:
                self.assertEqual(mod, "agreement")
            cs = expand(seg)
            if "{" in seg:
                self.assertGreater(len(cs), 1, seg)
            for c in cs:
                self.assertNotIn("{", c)
                self.assertNotIn("}", c)
                n_expanded += 1
                argv = shlex.split(c)
                self.assertEqual(argv[0], script)
                if "--model" in argv:
                    models_seen.add(argv[argv.index("--model") + 1])
                if "--models" in argv:
                    models_list_seen.add(argv[argv.index("--models") + 1])
                if fn is None:
                    self.assertIn("--reference", argv, c)
                    continue
                if mod not in offline_cmds:
                    self.assertTrue("--model" in argv or "--models" in argv, c)
                if mod in dataset_cmds:
                    self.assertIn("--dataset", argv, c)
                else:
                    self.assertNotIn("--dataset", argv, c)
                old = sys.argv
                try:
                    sys.argv = argv
                    try:
                        fn()
                    except SystemExit as e:
                        self.fail(f"{c}: parse_args exited {e.code}")
                finally:
                    sys.argv = old
        self.assertEqual(models_seen, {"Qwen/Qwen2.5-0.5B-Instruct",
                                       "Qwen/Qwen2.5-1.5B-Instruct",
                                       "Qwen/Qwen2.5-3B-Instruct"})
        self.assertEqual(models_list_seen, {
            "Qwen/Qwen2.5-0.5B-Instruct,Qwen/Qwen2.5-1.5B-Instruct,Qwen/Qwen2.5-3B-Instruct"})
        self.assertGreaterEqual(n_expanded, 40)

    def test_masked_attn_scaling_tables_match_json(self):
        """Masked-attention scaling probe: grid tables, real-mask table,
        derived slopes/savings and the README paragraph from the JSON."""
        import statistics
        import torch
        from bench.latency import percentile
        from bench.masked_attn_scaling import make_inputs
        text = (ROOT / "docs" / "FINDINGS.md").read_text()
        norm = " ".join(text.split())
        readme = " ".join((ROOT / "README.md").read_text().split())
        d = _load("masked_attn_scaling.json")
        self.assertEqual((d["dtype"], d["query"], d["seed"], d["warmups"], d["repeats"]),
                         ("bfloat16", 45, 0, 3, 10))
        self.assertEqual((d["contexts"], d["rows"]),
                         ([1500, 3000, 6005], [45, 165, 600, 1246, 3047]))
        self.assertEqual(d["kernels"], ["cudnn", "default"])
        self.assertEqual((d["dataset"], d["index"], d["real_p"]),
                         ("../ref/cacheblend-ref/inputs/musique_s.json", 0, [0.02, 0.2]))
        self.assertEqual((d["torch"], d["gpu"]), ("2.12.1+cu130", "NVIDIA GeForce RTX 5080 Laptop GPU"))
        tags = ["0.5B", "1.5B", "3B"]
        label = {"0.5B": "Qwen2.5-0.5B", "1.5B": "Qwen2.5-1.5B", "3B": "Qwen2.5-3B"}
        tagfile = {"0.5B": "0.5b", "1.5B": "1.5b", "3B": "3b"}
        meta = {"0.5B": (14, 2, 64, 24), "1.5B": (12, 2, 128, 28), "3B": (16, 2, 128, 36)}

        def sh(tag, C, R):
            hits = [s for s in d["models"][tag]["shapes"] if s["C"] == C and s["rows"] == R]
            self.assertEqual(len(hits), 1, (tag, C, R))
            return hits[0]

        def v(tag, C, R, kern="cudnn"):
            return sh(tag, C, R)[kern]["mean_ms"]

        def j3(xs, fmt):
            return " / ".join(format(x, fmt) for x in xs)

        def js(xs, fmt):
            return j3(xs, fmt).replace("-", "\u2212")

        for tag in tags:
            m = d["models"][tag]
            self.assertEqual((m["num_heads"], m["num_kv_heads"], m["head_dim"], m["num_layers"]),
                             meta[tag])
            self.assertEqual(m["model"], f"Qwen/Qwen2.5-{tag}-Instruct")
            self.assertEqual(len(m["shapes"]), 13)
            for s in m["shapes"]:
                self.assertEqual((s["S"], s["rows"] - s["n_selected"]), (s["C"] + 45, 45))
                self.assertLessEqual(s["n_selected"], s["C"])
                for kern in ("cudnn", "default"):
                    xs = s[kern]["samples_ms"]
                    self.assertEqual(len(xs), 10)
                    self.assertEqual(s[kern]["mean_ms"], round(statistics.fmean(xs), 2))
                    self.assertEqual(s[kern]["median_ms"], round(percentile(xs, 0.5), 2))
                    self.assertEqual(s[kern]["p90_ms"], round(percentile(xs, 0.9), 2))
                    self.assertGreater(s[kern]["first_ms"], 0)
                self.assertTrue(s["cudnn_deterministic"])
                self.assertLessEqual(s["cudnn_vs_default_max_abs_diff"], 0.004)
                _, _, _, allow, _ = make_inputs(1, 1, s["rows"], s["C"], 45, 1, seed=0,
                                                device="cpu", dtype=torch.float32)
                self.assertEqual(f"{float(allow.float().mean()):.4f}", f"{s['allow_frac']:.4f}")
        # the two grid tables
        header = ("| model | rows R | C = 1,500 | C = 3,000 | C = 6,005 |\n"
                  "|---|---:|---:|---:|---:|")
        self.assertEqual(text.count(header), 2)
        for kern in ("cudnn", "default"):
            for tag in tags:
                for R in d["rows"]:
                    cells = []
                    for C in d["contexts"]:
                        hits = [s for s in d["models"][tag]["shapes"]
                                if s["C"] == C and s["rows"] == R]
                        cells.append(f"{hits[0][kern]['mean_ms']:.2f}" if hits else "\u2014")
                    row = f"| {label[tag]} | {R:,} | " + " | ".join(cells) + " |"
                    self.assertEqual(text.count(row + "\n"), 1, row)
        # real-mask table, consistent with the stored mean selected position
        for tag in tags:
            self.assertEqual([r["p"] for r in d["models"][tag]["real_masks"]], [0.02, 0.2])
            for r in d["models"][tag]["real_masks"]:
                g = sh(tag, 6005, r["rows"])
                n_t, C3 = r["n_selected"], r["C"]
                self.assertEqual((C3, r["S"], r["rows"]), (6005, 6050, n_t + 45))
                self.assertEqual(r["sorted"], True)
                allowed = n_t * (r["mean_selected_pos"] + 1) + 45 * C3 + 45 * 46 / 2
                self.assertAlmostEqual(allowed / (r["rows"] * r["S"]), r["allow_frac"], delta=0.0002)
                for kern in ("cudnn", "default"):
                    xs = r[kern]["samples_ms"]
                    self.assertEqual(len(xs), 10)
                    self.assertEqual(r[kern]["mean_ms"], round(statistics.fmean(xs), 2))
                    self.assertEqual(r[kern]["median_ms"], round(percentile(xs, 0.5), 2))
                    self.assertEqual(r[kern]["p90_ms"], round(percentile(xs, 0.9), 2))
                self.assertTrue(r["cudnn_deterministic"])
                row = (f"| {label[tag]} | {r['p']} | {r['rows']:,} | {r['allow_frac']:.4f} | "
                       f"{g['allow_frac']:.4f} | {r['mean_selected_pos']:,.1f} | "
                       f"{r['cudnn']['mean_ms']:.2f} | {g['cudnn']['mean_ms']:.2f} | "
                       f"{r['default']['mean_ms']:.2f} |")
                self.assertEqual(text.count(row + "\n"), 1, row)
        # derived numbers
        L = {t: d["models"][t]["num_layers"] for t in tags}
        cs165 = {t: (v(t, 6005, 165) - v(t, 1500, 165)) / (6005 - 1500) * 1000 for t in tags}
        cs45 = {t: (v(t, 6005, 45) - v(t, 1500, 45)) / (6005 - 1500) * 1000 for t in tags}
        rs = {t: (v(t, 6005, 3047) - v(t, 6005, 165)) / (3047 - 165) * 1000 for t in tags}
        rs2 = {t: (v(t, 6005, 3047) - v(t, 6005, 1246)) / (3047 - 1246) * 1000 for t in tags}
        frac45 = {t: 100 * v(t, 6005, 45) / v(t, 6005, 165) for t in tags}
        add_sel = {t: v(t, 6005, 165) - v(t, 6005, 45) for t in tags}
        pairs = {R: sh("3B", 6005, R)["rows"] * sh("3B", 6005, R)["S"]
                 * sh("3B", 6005, R)["allow_frac"] / 1e6 for R in d["rows"]}

        def work(t, R):
            s = sh(t, 6005, R)
            return (s["rows"] * s["S"] * s["allow_frac"] * d["models"][t]["num_heads"]
                    * d["models"][t]["head_dim"] / 1e9)

        tp165 = {t: work(t, 165) / v(t, 6005, 165) for t in tags}
        tp3047 = {t: work(t, 3047) / v(t, 6005, 3047) for t in tags}
        real = {t: {r["p"]: r for r in d["models"][t]["real_masks"]} for t in tags}
        bd = {}
        for t in tags:
            for p in (0.02, 0.2):
                fn = f"stage2_breakdown_{tagfile[t]}_example0{'_p0.02' if p == 0.02 else ''}_cudnn.json"
                bd[(t, p)] = _load(fn)["summary"]["attention"]["mean_ms"]
        opxL = {(t, p): real[t][p]["cudnn"]["mean_ms"] * L[t] for t in tags for p in (0.02, 0.2)}
        pct_bd = {k: 100 * opxL[k] / bd[k] for k in bd}
        rem = {(t, p): bd[(t, p)] / L[t] - real[t][p]["cudnn"]["mean_ms"]
               for t in tags for p in (0.02, 0.2)}
        ratio = {(t, s["C"], s["rows"]): s["default"]["mean_ms"] / s["cudnn"]["mean_ms"]
                 for t in tags for s in d["models"][t]["shapes"]}
        big_ratios = [ratio[(t, s["C"], s["rows"])] for t in ("1.5B", "3B")
                      for s in d["models"][t]["shapes"]]
        ctx_sav = {(t, c): (v(t, c, 165) - v(t, 6005, 165)) * L[t]
                   for t in tags for c in (3000, 1500)}
        ctx_ratio1246 = {t: v(t, 3000, 1246) / v(t, 6005, 1246) for t in tags}
        ctx_ratio1246_1500 = {t: v(t, 1500, 1246) / v(t, 6005, 1246) for t in tags}
        p_sav = {(t, r): (v(t, 6005, r) - v(t, 6005, 165)) * L[t]
                 for t in tags for r in (1246, 3047)}
        dflt_sav_165 = (v("0.5B", 6005, 165) - v("0.5B", 6005, 165, "default")) * L["0.5B"]
        att_seg_002 = bd[("0.5B", 0.02)]
        rep_total_002 = _load("stage2_breakdown_0.5b_example0_p0.02_cudnn.json")["replica_total"]["mean_ms"]
        firsts_sorted = sorted(s["cudnn"]["first_ms"] for t in tags for s in d["models"][t]["shapes"])
        p002 = {t: real[t][0.02] for t in tags}
        p02 = {t: real[t][0.2] for t in tags}
        r165 = {t: v(t, 6005, 165) for t in tags}
        c1500_165 = {t: v(t, 1500, 165) for t in tags}
        c3000_165 = {t: v(t, 3000, 165) for t in tags}
        keys02 = [(t, 0.02) for t in tags]
        keys2 = [(t, 0.2) for t in tags]
        # hardcoded constants of the prose are checked against the JSON
        self.assertEqual((f"{v('0.5B', 6005, 165, 'default'):.2f}", f"{v('0.5B', 6005, 165):.2f}",
                          f"{v('0.5B', 6005, 165, 'default') / v('0.5B', 6005, 165):.2f}",
                          f"{v('0.5B', 6005, 165) - v('0.5B', 6005, 165, 'default'):.2f}"),
                         ("0.36", "0.52", "0.69", "0.16"))
        self.assertEqual((f"{v('0.5B', 6005, 45, 'default'):.2f}", f"{v('0.5B', 6005, 45):.2f}",
                          f"{v('0.5B', 3000, 165, 'default'):.2f}", f"{v('0.5B', 3000, 165):.2f}",
                          f"{v('0.5B', 1500, 165, 'default'):.2f}", f"{v('0.5B', 1500, 165):.2f}"),
                         ("0.36", "0.45", "0.20", "0.29", "0.12", "0.17"))
        self.assertEqual((f"{dflt_sav_165:.1f}", f"{100 * dflt_sav_165 / att_seg_002:.0f}",
                          f"{100 * dflt_sav_165 / rep_total_002:.0f}"), ("3.8", "29", "20"))
        self.assertEqual((f"{(v('0.5B', 3000, 45) - v('0.5B', 3000, 45, 'default')) * 24:.1f}",
                          f"{(v('0.5B', 3000, 165) - v('0.5B', 3000, 165, 'default')) * 24:.1f}",
                          f"{(v('0.5B', 1500, 165) - v('0.5B', 1500, 165, 'default')) * 24:.1f}"),
                         ("2.2", "2.2", "1.2"))
        self.assertEqual((f"{ratio[('1.5B', 6005, 165)]:.2f}", f"{ratio[('3B', 6005, 165)]:.2f}",
                          f"{v('1.5B', 6005, 165, 'default'):.2f}",
                          f"{v('3B', 6005, 165, 'default'):.2f}"), ("1.35", "1.35", "0.46", "0.46"))
        self.assertEqual(f"{max(max(p002[t]['cudnn']['mean_ms'] - sh(t, 6005, 165)['cudnn']['mean_ms'], p02[t]['cudnn']['mean_ms'] - sh(t, 6005, 1246)['cudnn']['mean_ms']) for t in tags):.2f}", "0.13")
        self.assertEqual(f"{v('0.5B', 6005, 45):.2f}", "0.45")
        self.assertEqual(f"{min(big_ratios):.2f}", "1.17")
        self.assertEqual(f"{max(big_ratios):.2f}", "2.60")
        # further hardcoded literals of the prose, checked against the JSON
        maxd = max(s["cudnn_vs_default_max_abs_diff"] for t in tags
                   for s in d["models"][t]["shapes"] + d["models"][t]["real_masks"])
        self.assertEqual(f"{maxd:.4f}", "0.0039")
        self.assertEqual((f"{att_seg_002:.2f}", f"{rep_total_002:.2f}"), ("13.07", "18.91"))
        self.assertEqual((f"{v('1.5B', 6005, 165):.2f}", f"{v('3B', 6005, 165):.2f}"), ("0.34", "0.34"))
        mx = max((s["cudnn"]["first_ms"], t, s["C"], s["rows"])
                 for t in tags for s in d["models"][t]["shapes"])
        self.assertEqual((mx[1], mx[2], mx[3]), ("0.5B", 1500, 45))
        self.assertEqual(f"{mx[0]:.2f}", "108.22")
        self.assertEqual((f"{firsts_sorted[0]:.1f}", f"{firsts_sorted[-2]:.1f}"), ("17.8", "21.7"))
        self.assertEqual(f"{pairs[600] / pairs[45]:.0f}", "7")
        self.assertEqual((f"{v('0.5B', 6005, 600) - v('0.5B', 6005, 45):.2f}", f"{1246 / 45:.1f}"),
                         ("0.11", "27.7"))
        self.assertEqual(f"{sh('0.5B', 6005, 165)['allow_frac']:.2f}", "0.63")
        self.assertEqual(f"{p002['0.5B']['default']['mean_ms']:.2f}", "0.37")
        real_sav = (p002["0.5B"]["cudnn"]["mean_ms"] - p002["0.5B"]["default"]["mean_ms"]) * 24
        self.assertEqual((f"{real_sav:.1f}", f"{100 * real_sav / att_seg_002:.0f}",
                          f"{100 * real_sav / rep_total_002:.0f}"), ("3.6", "28", "19"))
        self.assertEqual((f"{p002['0.5B']['cudnn']['mean_ms'] - p002['0.5B']['default']['mean_ms']:.2f}",
                          f"{dflt_sav_165:.1f}"), ("0.15", "3.8"))
        self.assertEqual((f"{v('0.5B', 1500, 600, 'default'):.2f}", f"{v('0.5B', 1500, 600):.2f}",
                          f"{v('0.5B', 3000, 600, 'default'):.2f}", f"{v('0.5B', 3000, 600):.2f}",
                          f"{v('0.5B', 6005, 600):.2f}", f"{v('0.5B', 6005, 600, 'default'):.2f}"),
                         ("0.18", "0.19", "0.33", "0.34", "0.56", "0.63"))
        sm1246 = statistics.fmean(sh("0.5B", 6005, 1246)["cudnn"]["samples_ms"])
        sm165 = statistics.fmean(sh("0.5B", 6005, 165)["cudnn"]["samples_ms"])
        self.assertEqual((f"{sm1246 - sm165:.3f}", f"{(sm1246 - sm165) * 24:.2f}"), ("0.025", "0.60"))
        self.assertEqual((f"{v('0.5B', 6005, 1246) - v('0.5B', 6005, 165):.2f}",
                          f"{(v('0.5B', 6005, 1246) - v('0.5B', 6005, 165)) * 24:.1f}"), ("0.03", "0.7"))
        # the prose bullets
        b1 = (f"* Context-width part. At fixed rows the cuDNN time scales with C: at "
              f"R = 165 it goes {j3([c1500_165[t] for t in tags], '.2f')} → "
              f"{j3([c3000_165[t] for t in tags], '.2f')} → {j3([r165[t] for t in tags], '.2f')} ms "
              f"from C = 1,500 to 3,000 to 6,005 — {j3([cs165[t] for t in tags], '.3f')} ms per "
              f"1,000 context keys at 0.5B / 1.5B / 3B (from the 1,500 → 6,005 endpoints; the "
              f"R = 45 rows give {j3([cs45[t] for t in tags], '.3f')}). The 45 query rows alone "
              f"(R = 45, 0 selected) already cost {j3([v(t, 6005, 45) for t in tags], '.2f')} ms at "
              f"C = 6,005 — {j3([frac45[t] for t in tags], '.1f')} % of the R = 165 time — so the "
              f"120 selected rows of p = 0.02 add only {j3([add_sel[t] for t in tags], '+.2f')} ms. "
              f"At small rows the op is a function of the context width almost alone.")
        self.assertIn(" ".join(b1.split()), norm)
        b2 = (f"* Row-count part. At C = 6,005 the time changes little over a wide row range: at "
              f"0.5B 0.45 / 0.52 / 0.56 / 0.55 ms for R = 45 / 165 / 600 / 1,246 (0.11 ms over 27.7x "
              f"the rows) and at 1.5B 0.34 / 0.34 / 0.35 ms for R = 45 / 165 / 600, then grows: from "
              f"R = 165 to 3,047 the marginal slope is {j3([rs[t] for t in tags], '.2f')} ms per "
              f"1,000 rows at 0.5B / 1.5B / 3B ({j3([v(t, 6005, 165) for t in tags], '.2f')} → "
              f"{j3([v(t, 6005, 3047) for t in tags], '.2f')} ms); over R = 1,246 → 3,047 it is "
              f"{j3([rs2[t] for t in tags], '.2f')} ms per 1,000 rows. The allowed (row, key) pairs "
              f"grow {j3([pairs[r] for r in d['rows']], '.2f')} M over the five row counts (C = 6,005, "
              f"grid mask), yet 1.5B moves 0.34 → 0.35 ms from R = 45 to 600 (7x the pairs): the cost "
              f"is step-like in the shape, not a per-pair rate. Weighted by heads × head_dim the "
              f"throughput is the same at R = 3,047 ({j3([work(t, 3047) for t in tags], '.1f')} G of "
              f"allowed pairs × head_dim in {j3([v(t, 6005, 3047) for t in tags], '.2f')} ms = "
              f"{j3([tp3047[t] for t in tags], '.1f')} G per ms), but at R = 165 the 0.5B op is slower "
              f"than the two larger models despite less work ({j3([tp165[t] for t in tags], '.1f')} G "
              f"per ms): a kernel overhead at the small-row 0.5B shape.")
        self.assertIn(" ".join(b2.split()), norm)
        b3 = (f"* The real masks are denser than uniform. The engine's top-p selection biases towards "
              f"later context positions: at p = 0.02 the mean selected position is "
              f"{j3([p002[t]['mean_selected_pos'] for t in tags], ',.1f')} out of 6,005 (allowed "
              f"fraction {j3([p002[t]['allow_frac'] for t in tags], '.4f')} against the grid's "
              f"{j3([sh(t, 6005, 165)['allow_frac'] for t in tags], '.4f')}), and at p = 0.2 it is "
              f"{j3([p02[t]['mean_selected_pos'] for t in tags], ',.1f')} "
              f"({j3([p02[t]['allow_frac'] for t in tags], '.4f')} against "
              f"{j3([sh(t, 6005, 1246)['allow_frac'] for t in tags], '.4f')}).  The same op with those "
              f"real masks costs {j3([p002[t]['cudnn']['mean_ms'] for t in tags], '.2f')} ms at "
              f"p = 0.02 and {j3([p02[t]['cudnn']['mean_ms'] for t in tags], '.2f')} ms at p = 0.2 — "
              f"{j3([p002[t]['cudnn']['mean_ms'] - sh(t, 6005, 165)['cudnn']['mean_ms'] for t in tags], '+.2f')} "
              f"and {j3([p02[t]['cudnn']['mean_ms'] - sh(t, 6005, 1246)['cudnn']['mean_ms'] for t in tags], '+.2f')} "
              f"ms against the uniform-mask grid at the same shape (default kernel at p = 0.02: "
              f"{j3([p002[t]['default']['mean_ms'] for t in tags], '.2f')} ms; p = 0.2: "
              f"{j3([p02[t]['default']['mean_ms'] for t in tags], '.2f')} ms). The density changes the "
              f"time by at most 0.13 ms per layer and leaves the shape dependence unchanged.")
        self.assertIn(" ".join(b3.split()), norm)
        b4 = (f"* Cross-check against the engine breakdown. Per-layer op × layers (24 / 28 / 36) with "
              f"the real masks gives {j3([opxL[k] for k in keys02], '.2f')} ms at p = 0.02 and "
              f"{j3([opxL[k] for k in keys2], '.2f')} ms at p = 0.2, which is "
              f"{j3([pct_bd[k] for k in keys02], '.1f')} % and {j3([pct_bd[k] for k in keys2], '.1f')} % "
              f"of the `stage2_breakdown` attention segment ({j3([bd[k] for k in keys02], '.2f')} and "
              f"{j3([bd[k] for k in keys2], '.2f')} ms); the remainder "
              f"({j3([rem[k] for k in keys02], '.2f')} and {j3([rem[k] for k in keys2], '.2f')} ms per "
              f"layer) is `_repeat_kv`, the out reshape and the event pair inside that segment, and the "
              f"runs are from different sessions.  The row scaling matches: rows 1,246 → 165 cut the "
              f"uniform-mask op {j3([v(t, 6005, 1246) / v(t, 6005, 165) for t in tags], '.2f')}x "
              f"against the breakdown segment's {j3([bd[(t, 0.2)] / bd[(t, 0.02)] for t in tags], '.2f')}x.")
        self.assertIn(" ".join(b4.split()), norm)
        b5 = (f"* Cheaper kernel. On the probe's grid the default SDPA kernel is faster than cuDNN by "
              f"more than 0.01 ms only for the 0.5B shape at R = 45 or 165: at R = 165, C = 6,005 it is "
              f"0.36 vs 0.52 ms on the "
              f"grid (0.69x; −0.16 ms per layer) and 0.37 vs 0.52 ms on the real p = 0.02 mask "
              f"(−0.15 ms), at R = 45 0.36 vs 0.45 ms, and at C = 3,000 / 1,500 0.20 vs 0.29 and 0.12 "
              f"vs 0.17 ms. If the attention segment scaled 1:1 with the op that is 3.6 ms over 24 "
              f"layers on the real p = 0.02 mask — 28 % of the 13.07 ms attention segment and 19 % of "
              f"the 18.91 ms Stage II replica total (3.8 ms on the grid) — and 2.2 / 2.2 / 1.2 ms at "
              f"R = 45, C = 3,000, R = 165, C = 3,000 and R = 165, C = 1,500.  At 0.5B R = 600 the "
              f"default kernel is 0.01 ms faster at C = 1,500 and 3,000 (0.18 vs 0.19, 0.33 vs 0.34 ms) "
              f"and cuDNN wins at C = 6,005 (0.56 vs 0.63 ms); from R = 1,246 cuDNN wins at every C "
              f"(default/cuDNN {j3([ratio[('0.5B', 6005, 1246)]], '.2f')}x at R = 1,246, "
              f"{j3([ratio[('0.5B', 6005, 3047)]], '.2f')}x at R = 3,047).  At 1.5B and 3B cuDNN is "
              f"faster at every shape, the default kernel being {min(big_ratios):.2f}–{max(big_ratios):.2f}x "
              f"slower (1.35x at R = 165, C = 6,005: 0.46 vs 0.34 ms).  The engine checks at 0.5B extend "
              f"the default-kernel side to R = 345 (p = 0.05, faster by 0.85 / 0.96 ms) and find cuDNN "
              f"faster at R = 645 (p = 0.1); the grid has cuDNN faster at R = 600 for C = 6,005 and from "
              f"R = 1,246 at every C.")
        self.assertIn(" ".join(b5.split()), norm)
        b6 = (f"* Smaller context. At R = 165, cutting C from 6,005 to 3,000 cuts the cuDNN op to "
              f"{j3([v(t, 3000, 165) / v(t, 6005, 165) for t in tags], '.2f')}x "
              f"({j3([v(t, 3000, 165) for t in tags], '.2f')} ms; "
              f"{js([ctx_sav[(t, 3000)] for t in tags], '.1f')} ms over the layers), and to C = 1,500 "
              f"to {j3([v(t, 1500, 165) / v(t, 6005, 165) for t in tags], '.2f')}x "
              f"({js([ctx_sav[(t, 1500)] for t in tags], '.1f')} ms). At R = 1,246 the same halving "
              f"(6,005 → 3,000) gives {j3([ctx_ratio1246[t] for t in tags], '.2f')}x "
              f"({j3([v(t, 6005, 1246) for t in tags], '.2f')} → "
              f"{j3([v(t, 3000, 1246) for t in tags], '.2f')} ms) and C = 1,500 gives "
              f"{j3([ctx_ratio1246_1500[t] for t in tags], '.2f')}x: the context-width term is present "
              f"at every row count.")
        self.assertIn(" ".join(b6.split()), norm)
        b7 = (f"* Smaller p (fewer rows). From R = 1,246 to 165 at C = 6,005 the cuDNN op falls "
              f"{j3([v(t, 6005, 1246) - v(t, 6005, 165) for t in tags], '.2f')} ms per layer at "
              f"0.5B / 1.5B / 3B ({j3([p_sav[(t, 1246)] for t in tags], '.1f')} ms over the layers); "
              f"from R = 3,047 to 165 it falls "
              f"{j3([v(t, 6005, 3047) - v(t, 6005, 165) for t in tags], '.2f')} ms per layer "
              f"({j3([p_sav[(t, 3047)] for t in tags], '.1f')} ms). At 0.5B the row part is hidden "
              f"under a ~0.45 ms context-width floor at these row counts, which is why its attention "
              f"barely falls from p = 0.2 to p = 0.02 in the breakdown while 1.5B and 3B fall by more "
              f"than half.")
        self.assertIn(" ".join(b7.split()), norm)
        b8 = (f"* Agreement. cuDNN was deterministic on every shape (two calls `torch.equal`) and "
              f"agrees with the default kernel to bf16 rounding (max |Δ| 0.0039).  The first cuDNN "
              f"call on a new (R, S) shape at each model took {firsts_sorted[0]:.1f}–{firsts_sorted[-2]:.1f} ms "
              f"({firsts_sorted[-1]:.1f} ms once, 0.5B C = 1,500, R = 45) — the one-time plan build, "
              f"paid per model since the head shape differs; the real-mask shapes reuse grid shapes, "
              f"so their first call is warm.  The engine passes q as a non-contiguous [H, R, D] view "
              f"(after `_qkv`'s transpose and `apply_rope`); timing the op with that layout "
              f"(`bench/masked_attn_q_layout.py --models Qwen/Qwen2.5-0.5B-Instruct,Qwen/Qwen2.5-1.5B-Instruct,Qwen/Qwen2.5-3B-Instruct --out "
              f"bench/results/masked_attn_q_layout.json`; `bench/results/masked_attn_q_layout.json`) "
              f"differs from contiguous q by at most 0.01 ms per layer and gives `torch.equal` "
              f"outputs, so the remainder above is not a q-layout effect.")
        self.assertIn(" ".join(b8.split()), norm)
        b9 = (f"* Scope: one synthetic op per layer, bf16, random q/k/v, fixed seed 0; real masks from "
              f"Musique example 0 only; a kernel-level probe, not an end-to-end timing; the per-call "
              f"times multiply the per-layer op by the layer count and assume the attention segment "
              f"scales 1:1 with the op; derived differences and slopes subtract the stored 2-dp means "
              f"and carry ±0.01 ms per layer of rounding (the 0.5B R = 1,246 → 165 drop is 0.025 ms "
              f"per layer from the stored samples, 0.60 ms over 24 layers, against 0.03 ms / 0.7 ms "
              f"from the stored means); one example, 10 repeats, one GPU.")
        self.assertIn(" ".join(b9.split()), norm)
        rp = (f"A kernel-level probe of the Stage II masked attention (`bench/masked_attn_scaling.py`, "
              f"one layer's SDPA op) over context widths C = 1,500 / 3,000 / 6,005 and row counts "
              f"R = 45 / 165 / 600 / 1,246 / 3,047 shows why the 0.5B attention barely falls with p: "
              f"at C = 6,005 the 45 query rows alone take {j3([v(t, 6005, 45) for t in tags], '.2f')} ms "
              f"per layer ({j3([frac45[t] for t in tags], '.1f')} % of the R = 165 time, "
              f"{j3([r165[t] for t in tags], '.2f')} ms), and above R = 1,246 the marginal row cost is "
              f"{j3([rs2[t] for t in tags], '.2f')} ms per 1,000 rows at 0.5B / 1.5B / 3B. Halving the "
              f"context (6,005 → 3,000) cuts the R = 165 op to "
              f"{j3([v(t, 3000, 165) / v(t, 6005, 165) for t in tags], '.2f')}x. On the probe's grid "
              f"the default SDPA kernel is faster than cuDNN by more than 0.01 ms only at 0.5B for "
              f"R = 45 or 165 (0.36 vs 0.52 ms on the grid at R = 165, 0.37 vs 0.52 on the real "
              f"p = 0.02 mask → 3.6 ms over 24 layers on the real mask and 3.8 ms on the grid if the "
              f"attention segment scales 1:1; the engine check below extends this to R = 345 at "
              f"p = 0.05 and finds cuDNN faster from R = 645 at p = 0.1); at 1.5B and 3B cuDNN is "
              f"faster at every shape ({min(big_ratios):.2f}–{max(big_ratios):.2f}x slower). The "
              f"engine's real top-p masks are denser than the grid's uniform selection "
              f"({j3([p002[t]['allow_frac'] for t in tags], '.2f')} against 0.63 allowed at R = 165) "
              f"and cost up to +0.13 ms per layer more.")
        self.assertIn(rp, readme)

    def test_masked_attn_q_layout_matches_json(self):
        """The q-layout check: contiguous vs the engine's non-contiguous [H, R, D]
        view changes the masked attention op by at most 0.01 ms per layer,
        with identical outputs; FINDINGS says so."""
        import statistics
        from bench.latency import percentile
        q = _load("masked_attn_q_layout.json")
        norm = " ".join((ROOT / "docs" / "FINDINGS.md").read_text().split())
        self.assertEqual((q["tool"], q["dtype"], q["C"], q["rows"], q["query"]),
                         ("bench/masked_attn_q_layout.py", "bfloat16", 6005, [165, 1246], 45))
        self.assertEqual((q["warmups"], q["repeats"], q["kernels"]),
                         (3, 10, ["cudnn", "default"]))
        tags = ["0.5B", "1.5B", "3B"]
        meta = {"0.5B": (14, 2, 64), "1.5B": (12, 2, 128), "3B": (16, 2, 128)}
        diffs = []
        for t in tags:
            m = q["models"][t]
            self.assertEqual((m["num_heads"], m["num_kv_heads"], m["head_dim"]), meta[t])
            self.assertEqual([s["rows"] for s in m["shapes"]], [165, 1246])
            for s in m["shapes"]:
                self.assertEqual(s["S"], 6050)
                for kern in ("cudnn", "default"):
                    k = s[kern]
                    for lay in ("contiguous", "engine_layout"):
                        xs = k[lay]["samples_ms"]
                        self.assertEqual(len(xs), 10)
                        self.assertEqual(k[lay]["mean_ms"], round(statistics.fmean(xs), 2))
                        self.assertEqual(k[lay]["median_ms"], round(percentile(xs, 0.5), 2))
                        self.assertEqual(k[lay]["p90_ms"], round(percentile(xs, 0.9), 2))
                    self.assertTrue(k["equal"])
                    self.assertEqual(k["max_abs_diff"], 0.0)
                    self.assertEqual(k["diff_ms"], round(
                        k["engine_layout"]["mean_ms"] - k["contiguous"]["mean_ms"], 2))
                    diffs.append(abs(k["diff_ms"]))
        self.assertEqual(f"{max(diffs):.2f}", "0.01")
        self.assertEqual(diffs.count(0.01), 2)
        self.assertIn("timing the op with that layout (`bench/masked_attn_q_layout.py --models "
                      "Qwen/Qwen2.5-0.5B-Instruct,Qwen/Qwen2.5-1.5B-Instruct,Qwen/Qwen2.5-3B-Instruct --out "
                      "bench/results/masked_attn_q_layout.json`; "
                      "`bench/results/masked_attn_q_layout.json`) differs from contiguous q by at most "
                      "0.01 ms per layer and gives `torch.equal` outputs", norm)

    def test_masked_attn_engine_check_matches_json(self):
        """Engine check at 0.5B p = 0.02: default SDPA kernel vs cuDNN back
        to back — table, derived numbers and README sentence from the two
        timing JSONs (round-31 auto run for drift, n = 3 runs for p = 0.2,
        the scaling probe JSON for the crossover ratios)."""
        from bench.timing import sample_stats
        text = (ROOT / "docs" / "FINDINGS.md").read_text()
        norm = " ".join(text.split())
        readme = " ".join((ROOT / "README.md").read_text().split())
        a = _load("timing_0.5b_n1_p0.02_auto.json")
        b = _load("timing_0.5b_n1_p0.02_default_attn.json")
        old = _load("timing_0.5b_n1_p0.02.json")
        for d, mask in ((a, "auto"), (b, "default"), (old, "auto")):
            self.assertEqual((d["model"], d["n"], d["start"], d["p"], d["warmups"], d["repeats"]),
                             ("Qwen/Qwen2.5-0.5B-Instruct", 1, 0, 0.02, 2, 20))
            self.assertEqual(d["masked_attention"], mask)
            self.assertEqual(d["dataset"], "../ref/cacheblend-ref/inputs/musique_s.json")
            ex = d["examples"][0]
            self.assertEqual((ex["index"], ex["C"], ex["Q"]), (0, 6005, 45))
            for m in ("full", "cacheblend", "prophetkv"):
                xs = ex["modes"][m]["samples_ms"]
                self.assertEqual(len(xs), 20)
                self.assertEqual(d["summary"][m]["mean_ms"], round(sample_stats(xs)["mean"], 2))
                self.assertEqual(ex["modes"][m]["ms"], d["summary"][m]["mean_ms"])
            self.assertEqual(d["summary"]["chunks"]["mean_ms"],
                             round(sample_stats(ex["chunks_samples_ms"])["mean"], 2))
        sa, sb, so = a["summary"], b["summary"], old["summary"]
        labels = {"full": "full prefill", "cacheblend": "CacheBlend", "prophetkv": "ProphetKV"}
        for k in ("full", "cacheblend", "prophetkv"):
            dlt = sb[k]["mean_ms"] - sa[k]["mean_ms"]
            sgn = "+" if dlt > 0 else ""
            row = (f"| {labels[k]} | {sa[k]['mean_ms']:.2f} | {sb[k]['mean_ms']:.2f} | "
                   f"{sgn}{f'{dlt:.2f}'.replace('-', chr(0x2212))} |")
            self.assertEqual(text.count(row + "\n"), 1, row)
        d_cb = sb["cacheblend"]["mean_ms"] - sa["cacheblend"]["mean_ms"]
        d_pk = sb["prophetkv"]["mean_ms"] - sa["prophetkv"]["mean_ms"]
        r_cb = sb["cacheblend"]["mean_ms"] / sa["cacheblend"]["mean_ms"]
        r_pk = sb["prophetkv"]["mean_ms"] / sa["prophetkv"]["mean_ms"]
        self.assertEqual((f"{abs(d_cb):.2f}", f"{r_cb:.2f}"), ("3.46", "0.85"))
        self.assertEqual((f"{abs(d_pk):.2f}", f"{r_pk:.2f}"), ("3.70", "0.87"))
        pkv_full_a = sa["prophetkv"]["mean_ms"] / sa["full"]["mean_ms"]
        pkv_full_b = sb["prophetkv"]["mean_ms"] / sb["full"]["mean_ms"]
        self.assertEqual((f"{pkv_full_a:.3f}", f"{pkv_full_b:.3f}"), ("0.249", "0.216"))
        fu_pct = 100 * (sb["full"]["mean_ms"] / sa["full"]["mean_ms"] - 1)
        ch_pct = 100 * (sb["chunks"]["mean_ms"] / sa["chunks"]["mean_ms"] - 1)
        self.assertEqual((f"{fu_pct:+.1f}", f"{ch_pct:+.1f}"), ("+0.5", "+0.3"))
        drift = [100 * (sa[k]["mean_ms"] / so[k]["mean_ms"] - 1)
                 for k in ("full", "cacheblend", "prophetkv", "chunks")]
        self.assertEqual([f"{x:+.2f}" for x in drift], ["+1.69", "+0.58", "+0.52", "+1.63"])
        # p = 0.2 sign flip (n = 3 runs) and the probe crossover ratios
        n3c = _load("timing_0.5b_n3_cudnn_r20.json")["summary"]["prophetkv"]["mean_ms"]
        n3d = _load("timing_0.5b_n3_default_attn.json")["summary"]["prophetkv"]["mean_ms"]
        self.assertEqual((f"{n3c:.2f}", f"{n3d:.2f}"), ("45.07", "56.64"))
        self.assertEqual((f"{n3d - n3c:.2f}", f"{100 * (n3d / n3c - 1):.1f}"), ("11.57", "25.7"))
        sc = _load("masked_attn_scaling.json")
        r1246 = [s for s in sc["models"]["0.5B"]["shapes"] if s["C"] == 6005 and s["rows"] == 1246][0]
        r165 = [s for s in sc["models"]["0.5B"]["shapes"] if s["C"] == 6005 and s["rows"] == 165][0]
        self.assertEqual(f"{r1246['default']['mean_ms'] / r1246['cudnn']['mean_ms']:.2f}", "1.87")
        self.assertEqual(f"{r165['default']['mean_ms'] / r165['cudnn']['mean_ms']:.2f}", "0.69")
        self.assertEqual((f"{(0.52 - 0.37) * 24:.1f}", f"{(0.52 - 0.36) * 24:.1f}"), ("3.6", "3.8"))
        self.assertEqual((f"{r165['cudnn']['mean_ms']:.2f}", f"{r165['default']['mean_ms']:.2f}"), ("0.52", "0.36"))
        rm = [r for r in sc["models"]["0.5B"]["real_masks"] if r["p"] == 0.02][0]
        self.assertEqual((f"{rm['cudnn']['mean_ms']:.2f}", f"{rm['default']['mean_ms']:.2f}"), ("0.52", "0.37"))
        drift_fu = sb["full"]["mean_ms"] - sa["full"]["mean_ms"]
        drift_ch = sb["chunks"]["mean_ms"] - sa["chunks"]["mean_ms"]
        self.assertEqual((f"{drift_fu:+.2f}", f"{drift_ch:+.2f}"), ("+0.63", "+0.36"))
        sec = (f"Reading: at p = 0.02 the default SDPA kernel is faster on the whole call by "
               f"{abs(d_cb):.2f} ms for CacheBlend ({r_cb:.2f}x of the cuDNN time) and {abs(d_pk):.2f} ms "
               f"for ProphetKV ({r_pk:.2f}x; {pkv_full_b:.3f}x of full against {pkv_full_a:.3f}x with "
               f"cuDNN). The controls do not call the masked attention and stay within 0.6 % (full "
               f"{sa['full']['mean_ms']:.2f} → {sb['full']['mean_ms']:.2f} ms {fu_pct:+.1f} %, chunk prefill "
               f"{sa['chunks']['mean_ms']:.2f} → {sb['chunks']['mean_ms']:.2f} ms {ch_pct:+.1f} %), so the "
               f"runs are a controlled comparison. The saving is close to the scaling probe's op × layers "
               f"extrapolation at this shape — 3.6 ms from the real-mask op (0.52 vs 0.37 ms × 24 layers) "
               f"and 3.8 ms from the uniform grid (0.52 vs 0.36 ms) — but the match is approximate: the "
               f"controls drifted in the same direction ({drift_fu:+.2f} ms full, {drift_ch:+.2f} ms chunk "
               f"prefill, so the default run was slightly slower overall and a drift-adjusted saving would be "
               f"a little larger than the raw {abs(d_cb):.2f} / {abs(d_pk):.2f} ms), and CacheBlend runs 23 "
               f"masked-attention layers (check layer 1 and layers 2–23; ProphetKV 24) with an HKVD mask "
               f"rather than the probe's top-p mask. At "
               f"p = 0.2 the earlier n = 3 comparison found the opposite sign (ProphetKV 45.07 ms with cuDNN "
               f"against 56.64 ms on the default kernel, the default 25.7 % slower), which matches the probe's "
               f"crossover: at the 1,246-row shape cuDNN is 1.87x faster, at 165 rows the default kernel is "
               f"0.69x the cuDNN time. The same-session auto run is within 1.7 % of round 31's "
               f"`timing_0.5b_n1_p0.02.json` auto run (full {sa['full']['mean_ms']:.2f} vs "
               f"{so['full']['mean_ms']:.2f}, CacheBlend {sa['cacheblend']['mean_ms']:.2f} vs "
               f"{so['cacheblend']['mean_ms']:.2f}, ProphetKV {sa['prophetkv']['mean_ms']:.2f} vs "
               f"{so['prophetkv']['mean_ms']:.2f}, chunks {sa['chunks']['mean_ms']:.2f} vs "
               f"{so['chunks']['mean_ms']:.2f} ms). Peak allocated memory is unchanged for full and "
               f"CacheBlend ({sa['full']['mean_peak_mb']:.2f} and {sa['cacheblend']['mean_peak_mb']:.2f} MB); "
               f"ProphetKV peaks {sb['prophetkv']['mean_peak_mb'] - sa['prophetkv']['mean_peak_mb']:.1f} MB "
               f"higher on the default kernel ({sb['prophetkv']['mean_peak_mb']:.2f} vs "
               f"{sa['prophetkv']['mean_peak_mb']:.2f} MB). No engine change was made by this measurement: the "
               f"default stayed `auto`, with a row- and model-dependent kernel choice a candidate only — "
               f"implemented later as the row-adaptive switch below.")
        self.assertIn(sec, norm)
        rp = (f"An engine-level back-to-back check at 0.5B p = 0.02 (`timing_0.5b_n1_p0.02_auto.json` "
              f"against `timing_0.5b_n1_p0.02_default_attn.json`) confirms the trade: the default kernel is "
              f"faster on the whole call by {abs(d_cb):.2f} ms on CacheBlend ({r_cb:.2f}x) and {abs(d_pk):.2f} ms "
              f"on ProphetKV ({r_pk:.2f}x) at p = 0.02, while at p = 0.2 cuDNN was faster on ProphetKV by "
              f"{n3d - n3c:.2f} ms (n = 3 examples, R 1,205–1,246; the difference of the summary means "
              f"{n3d:.2f} vs {n3c:.2f} ms, per example 11.97 / 10.70 / 12.07 ms; the default kernel "
              f"{100 * (n3d / n3c - 1):.1f} % slower).")
        self.assertIn(rp, readme)

    def test_masked_attn_engine_check_crossover_matches_json(self):
        """Engine check at 0.5B p = 0.05 and p = 0.1: the default-kernel win
        ends between the two — table, derived numbers, loaded-session drift
        and README sentence from the four timing JSONs (round-31 auto runs
        for the drift, the scaling probe JSON for the row bracket)."""
        from bench.timing import sample_stats
        text = (ROOT / "docs" / "FINDINGS.md").read_text()
        norm = " ".join(text.split())
        readme = " ".join((ROOT / "README.md").read_text().split())
        data = {}
        olds = {}
        for p in ("0.05", "0.1"):
            for kind, mask in (("auto", "auto"), ("default_attn", "default")):
                fname = f"timing_0.5b_n1_p{p}_{kind}.json"
                d = _load(fname)
                data[(p, mask)] = d
                self.assertEqual((d["model"], d["n"], d["start"], d["p"], d["warmups"], d["repeats"],
                                  d["masked_attention"]),
                                 ("Qwen/Qwen2.5-0.5B-Instruct", 1, 0, float(p), 2, 20, mask), fname)
                self.assertEqual(d["dataset"], "../ref/cacheblend-ref/inputs/musique_s.json")
                self.assertEqual((d["layout"], d["softmax_domain"], d["check_layer"]), ("raw", "context", 1))
                self.assertTrue(d["torch"].startswith("2.12.1"))
                self.assertEqual(d["gpu"], "NVIDIA GeForce RTX 5080 Laptop GPU")
                ex = d["examples"][0]
                self.assertEqual((ex["index"], ex["C"], ex["Q"]), (0, 6005, 45))
                for m in ("full", "cacheblend", "prophetkv"):
                    xs = ex["modes"][m]["samples_ms"]
                    self.assertEqual(len(xs), 20)
                    self.assertEqual(d["summary"][m]["mean_ms"], round(sample_stats(xs)["mean"], 2))
                    self.assertEqual(ex["modes"][m]["ms"], d["summary"][m]["mean_ms"])
                self.assertEqual(d["summary"]["chunks"]["mean_ms"],
                                 round(sample_stats(ex["chunks_samples_ms"])["mean"], 2))
            old = _load(f"timing_0.5b_n1_p{p}.json")
            olds[p] = old["summary"]
            self.assertEqual((old["p"], old["masked_attention"], old["repeats"]), (float(p), "auto", 20))
            self.assertEqual(old["summary"]["full"]["mean_ms"], old["examples"][0]["modes"]["full"]["ms"])
        self.assertEqual((45 + math.floor(0.05 * 6005), 45 + math.floor(0.1 * 6005)), (345, 645))
        labels = {"full": "full prefill", "cacheblend": "CacheBlend", "prophetkv": "ProphetKV"}
        for p in ("0.05", "0.1"):
            sa, sb = data[(p, "auto")]["summary"], data[(p, "default")]["summary"]
            for k in ("full", "cacheblend", "prophetkv"):
                dlt = sb[k]["mean_ms"] - sa[k]["mean_ms"]
                sgn = "+" if dlt > 0 else ""
                row = (f"| {p} | {labels[k]} | {sa[k]['mean_ms']:.2f} | {sb[k]['mean_ms']:.2f} | "
                       f"{sgn}{f'{dlt:.2f}'.replace('-', chr(0x2212))} |")
                self.assertEqual(text.count(row + "\n"), 1, row)
        self.assertEqual(text.count(
            "| p | mode | auto (cuDNN) ms | default ms | default − auto ms |\n"
            "|---|---:|---:|---:|---:|\n"), 1)
        self.assertIn("Musique example 0, C = 6,005, Q = 45, 300 / 600 selected tokens = 345 / 645 rows, "
                      "20 samples per mode", norm)
        self.assertIn("20 samples per mode; both runs predate the row-adaptive change below, so `auto (cuDNN)` "
                      "is the kernel `auto` took then", norm)
        s05a, s05b = data[("0.05", "auto")]["summary"], data[("0.05", "default")]["summary"]
        s1a, s1b = data[("0.1", "auto")]["summary"], data[("0.1", "default")]["summary"]

        def fm(x):
            return f"{x:+.2f}".replace("-", chr(0x2212))

        d_cb05 = s05b["cacheblend"]["mean_ms"] - s05a["cacheblend"]["mean_ms"]
        d_pk05 = s05b["prophetkv"]["mean_ms"] - s05a["prophetkv"]["mean_ms"]
        d_cb1 = s1b["cacheblend"]["mean_ms"] - s1a["cacheblend"]["mean_ms"]
        d_pk1 = s1b["prophetkv"]["mean_ms"] - s1a["prophetkv"]["mean_ms"]
        r_cb05 = s05b["cacheblend"]["mean_ms"] / s05a["cacheblend"]["mean_ms"]
        r_pk05 = s05b["prophetkv"]["mean_ms"] / s05a["prophetkv"]["mean_ms"]
        r_cb1 = s1b["cacheblend"]["mean_ms"] / s1a["cacheblend"]["mean_ms"]
        r_pk1 = s1b["prophetkv"]["mean_ms"] / s1a["prophetkv"]["mean_ms"]
        self.assertEqual((f"{abs(d_cb05):.2f}", f"{r_cb05:.2f}", fm(100 * (r_cb05 - 1))), ("0.85", "0.97", "−2.90"))
        self.assertEqual((f"{abs(d_pk05):.2f}", f"{r_pk05:.2f}", fm(100 * (r_pk05 - 1))), ("0.96", "0.98", "−2.43"))
        self.assertEqual((f"{d_cb1:.2f}", f"{r_cb1:.2f}"), ("4.32", "1.12"))
        self.assertEqual((f"{d_pk1:.2f}", f"{r_pk1:.2f}"), ("3.49", "1.07"))
        ctrl = {}
        for p in ("0.05", "0.1"):
            sa, sb = data[(p, "auto")]["summary"], data[(p, "default")]["summary"]
            ctrl[p] = {k: 100 * (sb[k]["mean_ms"] / sa[k]["mean_ms"] - 1) for k in ("full", "chunks")}
        self.assertEqual([fm(ctrl[p][k]) for p in ("0.05", "0.1") for k in ("full", "chunks")],
                         ["+0.17", "+0.73", "+0.24", "+0.04"])
        self.assertLess(max(abs(x) for v in ctrl.values() for x in v.values()), 0.8)
        drift = {}
        for p in ("0.05", "0.1"):
            sa = data[(p, "auto")]["summary"]
            so = olds[p]
            drift[p] = {k: 100 * (sa[k]["mean_ms"] / so[k]["mean_ms"] - 1)
                        for k in ("full", "cacheblend", "prophetkv", "chunks")}
        self.assertEqual([f"{drift['0.05'][k]:+.2f}" for k in ("full", "cacheblend", "prophetkv", "chunks")],
                         ["+35.45", "+15.46", "+24.57", "+35.75"])
        self.assertEqual([f"{drift['0.1'][k]:+.2f}" for k in ("full", "cacheblend", "prophetkv", "chunks")],
                         ["+37.94", "+27.33", "+36.31", "+37.61"])
        ctrl_drift = [drift[p][k] for p in ("0.05", "0.1") for k in ("full", "chunks")]
        self.assertEqual(f"{min(ctrl_drift):.0f}\u2013{max(ctrl_drift):.0f}", "35\u201338")
        mode_drift = [drift[p][k] for p in ("0.05", "0.1") for k in ("cacheblend", "prophetkv")]
        self.assertEqual(f"{min(mode_drift):.0f}\u2013{max(mode_drift):.0f}", "15\u201336")
        self.assertEqual(s05a["full"]["mean_peak_mb"], s05b["full"]["mean_peak_mb"])
        self.assertEqual(s05a["cacheblend"]["mean_peak_mb"], s05b["cacheblend"]["mean_peak_mb"])
        self.assertEqual(s1a["full"]["mean_peak_mb"], s1b["full"]["mean_peak_mb"])
        self.assertEqual(s1a["cacheblend"]["mean_peak_mb"], s1b["cacheblend"]["mean_peak_mb"])
        self.assertEqual((f"{s05a['full']['mean_peak_mb']:.2f}", f"{s05a['cacheblend']['mean_peak_mb']:.2f}"),
                         ("1342.20", "1318.70"))
        g05 = s05b["prophetkv"]["mean_peak_mb"] - s05a["prophetkv"]["mean_peak_mb"]
        g1 = s1b["prophetkv"]["mean_peak_mb"] - s1a["prophetkv"]["mean_peak_mb"]
        self.assertEqual((f"{g05:.1f}", f"{g1:.1f}"), ("3.4", "6.4"))
        self.assertEqual((f"{s05b['prophetkv']['mean_peak_mb']:.1f}", f"{s05a['prophetkv']['mean_peak_mb']:.1f}",
                          f"{s1b['prophetkv']['mean_peak_mb']:.1f}", f"{s1a['prophetkv']['mean_peak_mb']:.1f}"),
                         ("1178.5", "1175.1", "1190.3", "1183.9"))
        # the p = 0.02 result quoted in the last sentence comes from its JSONs
        p02a = _load("timing_0.5b_n1_p0.02_auto.json")["summary"]
        p02b = _load("timing_0.5b_n1_p0.02_default_attn.json")["summary"]
        p02_cb = p02a["cacheblend"]["mean_ms"] - p02b["cacheblend"]["mean_ms"]
        p02_pk = p02a["prophetkv"]["mean_ms"] - p02b["prophetkv"]["mean_ms"]
        self.assertEqual((f"{p02_cb:.2f}", f"{p02_pk:.2f}"), ("3.46", "3.70"))
        prose1 = (
            f"Reading: at p = 0.05 (345 rows) the default kernel is still faster on the whole call, by "
            f"{abs(d_cb05):.2f} ms on CacheBlend ({r_cb05:.2f}x; {fm(100 * (r_cb05 - 1))} %) and "
            f"{abs(d_pk05):.2f} ms on ProphetKV ({r_pk05:.2f}x; {fm(100 * (r_pk05 - 1))} %); at p = 0.1 (645 rows) "
            f"cuDNN is faster again: the default kernel is {d_cb1:.2f} ms slower on CacheBlend ({r_cb1:.2f}x) and "
            f"{d_pk1:.2f} ms slower on ProphetKV ({r_pk1:.2f}x). The controls stay within 0.8 % (full "
            f"{fm(ctrl['0.05']['full'])} / {fm(ctrl['0.1']['full'])} %, chunk prefill "
            f"{fm(ctrl['0.05']['chunks'])} / {fm(ctrl['0.1']['chunks'])} %), so each auto/default pair is a "
            f"controlled comparison; the crossover at C = 6,005 lies between p = 0.05 and p = 0.1 (the probe's "
            f"row grid bracketed it between R = 165 and 600). This session's controls ran 35\u201338 % slower than "
            f"round 31's auto runs (full {s05a['full']['mean_ms']:.2f} / {s1a['full']['mean_ms']:.2f} ms against "
            f"{olds['0.05']['full']['mean_ms']:.2f} / {olds['0.1']['full']['mean_ms']:.2f}; chunk prefill "
            f"{s05a['chunks']['mean_ms']:.2f} / {s1a['chunks']['mean_ms']:.2f} against "
            f"{olds['0.05']['chunks']['mean_ms']:.2f} / {olds['0.1']['chunks']['mean_ms']:.2f} ms) and the "
            f"masked-attention modes 15\u201336 % slower (CacheBlend {drift['0.05']['cacheblend']:+.2f} / "
            f"{drift['0.1']['cacheblend']:+.2f} %, ProphetKV {drift['0.05']['prophetkv']:+.2f} / "
            f"{drift['0.1']['prophetkv']:+.2f} % at p = 0.05 / 0.1): the machine was loaded, so only the same-session "
            f"pairs are compared. Peak allocated memory is unchanged for full and CacheBlend "
            f"({s05a['full']['mean_peak_mb']:.2f} and {s05a['cacheblend']['mean_peak_mb']:.2f} MB); ProphetKV peaks "
            f"{g05:.1f} / {g1:.1f} MB higher on the default kernel at p = 0.05 / 0.1 "
            f"({s05b['prophetkv']['mean_peak_mb']:.1f} vs {s05a['prophetkv']['mean_peak_mb']:.1f}, "
            f"{s1b['prophetkv']['mean_peak_mb']:.1f} vs {s1a['prophetkv']['mean_peak_mb']:.1f} MB). With the p = 0.02 result "
            f"(default faster by {p02_cb:.2f} / {p02_pk:.2f} ms) there is no single model-independent row threshold "
            f"for a kernel switch: at 0.5B the default kernel wins at p = 0.02 and p = 0.05 and loses at p = 0.1 "
            f"(and at p = 0.2, the earlier n = 3 run); the 1.5B and 3B shapes showed no default-kernel win at any "
            f"measured shape.")
        self.assertIn(prose1, norm)
        self.assertIn("* Scope: one example, one GPU, 20 repeats, loaded machine; relative numbers inside this "
                      "session.", norm)
        # the probe's row grid bracketed the crossover between R = 165 and 600
        sc = _load("masked_attn_scaling.json")["models"]["0.5B"]["shapes"]
        self.assertEqual(sorted(s["rows"] for s in sc if s["C"] == 6005), [45, 165, 600, 1246, 3047])
        r165 = [s for s in sc if s["C"] == 6005 and s["rows"] == 165][0]
        r600 = [s for s in sc if s["C"] == 6005 and s["rows"] == 600][0]
        self.assertLess(r165["default"]["mean_ms"], r165["cudnn"]["mean_ms"])
        self.assertLess(r600["cudnn"]["mean_ms"], r600["default"]["mean_ms"])
        rp = (f"A crossover check at p = 0.05 and 0.1 (`timing_0.5b_n1_p0.05_auto.json` / `_default_attn.json`, "
              f"`timing_0.5b_n1_p0.1_auto.json` / `_default_attn.json`) puts the switch between them: the default "
              f"kernel still wins at p = 0.05 ({abs(d_cb05):.2f} / {abs(d_pk05):.2f} ms on CacheBlend / ProphetKV) "
              f"and loses at p = 0.1 ({d_cb1:.2f} / {d_pk1:.2f} ms slower, {r_cb1:.2f}x / {r_pk1:.2f}x), so a kernel "
              f"switch would be only for p \u2264 0.05 at 0.5B (the 1.5B and 3B shapes showed no default-kernel win "
              f"at any measured shape).")
        self.assertIn(rp, readme)


    def test_mask_position_tables_match_json(self):
        """Selection-position probe across models, datasets, layouts and p:
        tables, reading bullets, README sentence and cross-checks from the
        two stored JSONs (real masks in masked_attn_scaling.json, stored
        30-example indices)."""
        from bench.mask_position import summarize
        from prophetkv.scoring import top_p_count
        text = (ROOT / "docs" / "FINDINGS.md").read_text()
        norm = " ".join(text.split())
        readme = " ".join((ROOT / "README.md").read_text().split())
        data = {}
        for name, fname in (("Musique", "mask_position_musique.json"),
                            ("WikiMQA", "mask_position_wikimqa.json")):
            d = _load(fname)
            data[name] = d
            self.assertEqual(d["tool"], "bench/mask_position.py")
            self.assertEqual((d["n"], d["start"], d["p"], d["layouts"], d["check_layer"], d["rules"]),
                             (10, 0, [0.02, 0.2], ["raw", "chat"], 1, ["prophetkv", "cacheblend"]))
            self.assertEqual((d["torch"], d["gpu"]),
                             ("2.12.1+cu130", "NVIDIA GeForce RTX 5080 Laptop GPU"))
            self.assertTrue(d["dataset"].endswith(
                "musique_s.json" if name == "Musique" else "wikimqa_s.json"))
            self.assertEqual(sorted(d["models"]), ["0.5B", "1.5B", "3B"])
            for tag in ("0.5B", "1.5B", "3B"):
                m = d["models"][tag]
                self.assertEqual(m["model"], f"Qwen/Qwen2.5-{tag}-Instruct")
                self.assertEqual(m["num_layers"], {"0.5B": 24, "1.5B": 28, "3B": 36}[tag])
                self.assertEqual(len(m["examples"]), 20)
                for layout in ("raw", "chat"):
                    exs = [e for e in m["examples"] if e["layout"] == layout]
                    self.assertEqual([e["index"] for e in exs], list(range(10)))
                    for e in exs:
                        for rule in ("prophetkv", "cacheblend"):
                            for pk in ("0.02", "0.2"):
                                s = e["picks"][rule][pk]
                                n = s["selected"]
                                self.assertEqual(n, top_p_count(e["C"], float(pk)))
                                self.assertEqual(s["uniform_rel_pos"],
                                                 round((e["C"] - 1) / (2 * e["C"]), 6))
                                self.assertEqual(s["uniform_upper_half"],
                                                 round((e["C"] // 2) / e["C"], 6))
                                ua = (n * (e["C"] + 1) / 2.0 + e["Q"] * (e["C"] + 1)
                                      + e["Q"] * (e["Q"] - 1) // 2) / ((n + e["Q"]) * (e["C"] + e["Q"]))
                                self.assertEqual(s["uniform_allow_frac"], round(ua, 6))
                                self.assertLessEqual(abs(s["mean_pos"] - s["rel_pos"] * e["C"]), 0.06)
                                qp = e["Q"] * (e["C"] + 1) + e["Q"] * (e["Q"] - 1) // 2
                                est = (n * s["mean_pos"] + n + qp) / ((n + e["Q"]) * (e["C"] + e["Q"]))
                                self.assertLessEqual(abs(s["allow_frac"] - est), 1e-5)
                self.assertEqual(m["summary"], summarize(m["examples"], ["raw", "chat"], [0.02, 0.2]))
            ref = [(e["layout"], e["index"], e["C"], e["Q"]) for e in d["models"]["0.5B"]["examples"]]
            for tag in ("1.5B", "3B"):
                self.assertEqual([(e["layout"], e["index"], e["C"], e["Q"])
                                  for e in d["models"][tag]["examples"]], ref)
        M = ["0.5B", "1.5B", "3B"]
        L = ["raw", "chat"]
        P = ["0.02", "0.2"]

        def S(ds, tag, layout, rule, pk):
            return data[ds]["models"][tag]["summary"][layout][rule][pk]

        for ds in ("Musique", "WikiMQA"):
            for tag in M:
                for layout in L:
                    rel = [S(ds, tag, layout, r, pk)["rel_pos"] for pk in P for r in ("prophetkv", "cacheblend")]
                    row = f"| {tag} | {ds} | {layout} | " + " | ".join(f"{x:.3f}" for x in rel) + " |"
                    self.assertEqual(text.count(row + "\n"), 1, row)
                    al = [S(ds, tag, layout, "prophetkv", "0.02")["allow_frac"],
                          S(ds, tag, layout, "cacheblend", "0.02")["allow_frac"],
                          S(ds, tag, layout, "prophetkv", "0.02")["uniform_allow_frac"],
                          S(ds, tag, layout, "prophetkv", "0.2")["allow_frac"],
                          S(ds, tag, layout, "cacheblend", "0.2")["allow_frac"],
                          S(ds, tag, layout, "prophetkv", "0.2")["uniform_allow_frac"]]
                    row2 = f"| {tag} | {ds} | {layout} | " + " | ".join(f"{x:.3f}" for x in al) + " |"
                    self.assertEqual(text.count(row2 + "\n"), 1, row2)
                    self.assertEqual(S(ds, tag, layout, "prophetkv", "0.02")["uniform_allow_frac"],
                                     S(ds, tag, layout, "cacheblend", "0.02")["uniform_allow_frac"])
                    self.assertEqual(S(ds, tag, layout, "prophetkv", "0.2")["uniform_allow_frac"],
                                     S(ds, tag, layout, "cacheblend", "0.2")["uniform_allow_frac"])
        tiny = "Position bias of the selection rules across settings: ProphetKV's fused-alpha top-p set sits late in the context everywhere; CacheBlend's HKVD set is near uniform at p = 0.02"
        self.assertEqual(norm.count(tiny), 1)
        pkv_rel = [S(ds, t, l, "prophetkv", pk)["rel_pos"] for ds in data for t in M for l in L for pk in P]
        pkv_up = [S(ds, t, l, "prophetkv", pk)["upper_half"] for ds in data for t in M for l in L for pk in P]
        self.assertEqual((f"{min(pkv_rel):.3f}", f"{max(pkv_rel):.3f}"), ("0.540", "0.754"))
        self.assertEqual((f"{min(pkv_up):.3f}", f"{max(pkv_up):.3f}"), ("0.559", "0.782"))

        def above(rule, pk):
            cells_all, odd = 0, []
            for ds in data:
                for t in M:
                    for l in L:
                        vals = [e["picks"][rule][pk]["rel_pos"] for e in data[ds]["models"][t]["examples"]
                                if e["layout"] == l]
                        c = sum(1 for v in vals if v > 0.5)
                        if c == len(vals):
                            cells_all += 1
                        else:
                            odd.append((ds, t, l, c, min(vals)))
            return cells_all, odd

        pk02_all, pk02_odd = above("prophetkv", "0.02")
        pk2_all, _ = above("prophetkv", "0.2")
        cb02_all, _ = above("cacheblend", "0.02")
        cb2_all, _ = above("cacheblend", "0.2")
        self.assertEqual((pk02_all, pk2_all, cb02_all, cb2_all), (10, 12, 0, 12))
        self.assertEqual([(o[0], o[1], o[2], o[3]) for o in pk02_odd],
                         [("WikiMQA", "3B", "raw", 9), ("WikiMQA", "3B", "chat", 9)])
        min_wiki_3b = min(o[4] for o in pk02_odd)
        self.assertEqual(f"{min_wiki_3b:.3f}", "0.469")

        def mr(tag, pk):
            v = [S(ds, tag, l, "prophetkv", pk)["rel_pos"] for ds in data for l in L]
            return min(v), max(v)

        ranges_p02 = " / ".join(f"{mr(t, '0.02')[0]:.3f}–{mr(t, '0.02')[1]:.3f}" for t in M)
        ranges_p2 = " / ".join(f"{mr(t, '0.2')[0]:.3f}–{mr(t, '0.2')[1]:.3f}" for t in M)
        self.assertEqual(ranges_p02, "0.725–0.754 / 0.582–0.622 / 0.540–0.573")
        self.assertEqual(ranges_p2, "0.635–0.685 / 0.603–0.644 / 0.581–0.623")
        diffs = [S(ds, t, "chat", "prophetkv", pk)["rel_pos"] - S(ds, t, "raw", "prophetkv", pk)["rel_pos"]
                 for ds in data for t in M for pk in P]
        max_abs = max(abs(x) for x in diffs)
        self.assertEqual(f"{max_abs:.3f}", "0.041")
        self.assertLess(min(diffs), 0)
        self.assertGreater(max(diffs), 0)
        self.assertEqual((f"{S('Musique', '0.5B', 'raw', 'prophetkv', '0.02')['rel_pos']:.3f}",
                          f"{S('Musique', '0.5B', 'chat', 'prophetkv', '0.02')['rel_pos']:.3f}",
                          f"{S('Musique', '1.5B', 'raw', 'prophetkv', '0.02')['rel_pos']:.3f}",
                          f"{S('Musique', '1.5B', 'chat', 'prophetkv', '0.02')['rel_pos']:.3f}",
                          f"{S('WikiMQA', '0.5B', 'raw', 'prophetkv', '0.2')['rel_pos']:.3f}",
                          f"{S('WikiMQA', '0.5B', 'chat', 'prophetkv', '0.2')['rel_pos']:.3f}"),
                         ("0.726", "0.754", "0.582", "0.622", "0.675", "0.635"))

        def delta(ds, tag, layout, rule, pk):
            x = S(ds, tag, layout, rule, pk)
            return x["allow_frac"] - x["uniform_allow_frac"]

        def js(x):
            return f"{x:+.3f}".replace("-", "\u2212")

        pk_allow_02 = [delta(ds, t, l, "prophetkv", "0.02") for ds in data for t in M for l in L]
        pk_allow_2 = [delta(ds, t, l, "prophetkv", "0.2") for ds in data for t in M for l in L]
        cb_allow_02 = [delta(ds, t, l, "cacheblend", "0.02") for ds in data for t in M for l in L]
        cb_allow_2 = [delta(ds, t, l, "cacheblend", "0.2") for ds in data for t in M for l in L]
        self.assertEqual((js(min(pk_allow_02)), js(max(pk_allow_02))), ("+0.029", "+0.215"))
        self.assertEqual((js(min(pk_allow_2)), js(max(pk_allow_2))), ("+0.079", "+0.177"))
        self.assertEqual((js(min(cb_allow_02)), js(max(cb_allow_02))), ("−0.012", "+0.036"))
        self.assertEqual((js(min(cb_allow_2)), js(max(cb_allow_2))), ("+0.041", "+0.088"))
        cb02 = [S(ds, t, l, "cacheblend", "0.02")["rel_pos"] for ds in data for t in M for l in L]
        cb2 = [S(ds, t, l, "cacheblend", "0.2")["rel_pos"] for ds in data for t in M for l in L]
        self.assertEqual((f"{min(cb02):.3f}", f"{max(cb02):.3f}", f"{min(cb2):.3f}", f"{max(cb2):.3f}"),
                         ("0.486", "0.550", "0.542", "0.592"))
        b1 = (
            f"ProphetKV's fused-alpha top-p set leans late in all 24 setting cells (3 models × 2 datasets × 2 "
            f"layouts × 2 p): rel_pos {min(pkv_rel):.3f}–{max(pkv_rel):.3f} against the uniform 0.500, and the "
            f"upper-half share {min(pkv_up):.3f}–{max(pkv_up):.3f} against 0.500. All 10 examples sit above 0.500 "
            f"in {pk02_all + pk2_all} of the 24 cells; the two exceptions are 3B WikiMQA at p = 0.02 (9 of 10 in raw "
            f"and chat, the lowest example {min_wiki_3b:.3f}).")
        self.assertIn(b1, norm)
        def mm(ds, tag):
            return (S(ds, tag, "raw", "prophetkv", "0.2")["rel_pos"]
                    + S(ds, tag, "chat", "prophetkv", "0.2")["rel_pos"]) / 2

        mus2 = " / ".join(f"{mm('Musique', t):.3f}" for t in M)
        wik2 = " / ".join(f"{mm('WikiMQA', t):.3f}" for t in M)
        self.assertEqual((mus2, wik2), ("0.675 / 0.630 / 0.609", "0.655 / 0.619 / 0.596"))
        self.assertGreaterEqual(mr("0.5B", "0.02")[0], mr("1.5B", "0.02")[1])
        self.assertGreaterEqual(mr("1.5B", "0.02")[0], mr("3B", "0.02")[1])
        self.assertLess(mr("0.5B", "0.2")[0], mr("1.5B", "0.2")[1])
        self.assertLess(mr("1.5B", "0.2")[0], mr("3B", "0.2")[1])
        p2_overlap = "(" + ranges_p2.replace(" / ", ", ") + ")"
        b2 = (
            f"On the per-model means the lean is largest at 0.5B and smallest at 3B: at p = 0.02 the cell ranges "
            f"are disjoint ({ranges_p02} at 0.5B / 1.5B / 3B); at p = 0.2 the per-model means are {mus2} (Musique) and {wik2} "
            f"(WikiMQA) and the cell ranges overlap slightly {p2_overlap}. Dataset and layout do not reverse it: "
            f"raw → chat shifts rel_pos by at most {max_abs:.3f} with mixed sign (0.5B Musique p = 0.02 raw 0.726 "
            f"→ chat 0.754; 1.5B Musique p = 0.02 raw 0.582 → chat 0.622; 0.5B WikiMQA p = 0.2 raw 0.675 → chat "
            f"0.635), and WikiMQA gives the same per-model order as Musique.")
        self.assertIn(b2, norm)
        gaps2 = [(S(ds, t_, l, "prophetkv", "0.2")["rel_pos"] - S(ds, t_, l, "cacheblend", "0.2")["rel_pos"],
                  ds, t_, l) for ds in data for t_ in M for l in L]
        self.assertTrue(all(g[0] > 0 for g in gaps2))
        gap2min = min(g[0] for g in gaps2)
        gap2max = max(g[0] for g in gaps2)
        self.assertEqual((f"{gap2min:.3f}", f"{gap2max:.3f}"), ("0.012", "0.134"))
        gaps02 = [(S(ds, t_, l, "prophetkv", "0.02")["rel_pos"] - S(ds, t_, l, "cacheblend", "0.02")["rel_pos"],
                   ds, t_, l) for ds in data for t_ in M for l in L]
        pos02 = [g for g in gaps02 if g[0] > 0]
        neg02 = [g for g in gaps02 if g[0] <= 0]
        self.assertEqual((len(pos02), len(neg02)), (11, 1))
        self.assertEqual((neg02[0][1], neg02[0][2], neg02[0][3]), ("Musique", "3B", "raw"))
        self.assertEqual((f"{S('Musique', '3B', 'raw', 'prophetkv', '0.02')['rel_pos']:.3f}",
                          f"{S('Musique', '3B', 'raw', 'cacheblend', '0.02')['rel_pos']:.3f}"), ("0.550", "0.550"))
        for pk_g, gapset in (("0.2", gaps2), ("0.02", gaps02)):
            by_model = {tm: [g[0] for g in gapset if g[2] == tm] for tm in M}
            self.assertEqual(min(by_model, key=lambda tm: min(by_model[tm])), "3B", pk_g)
        b3 = (
            f"CacheBlend's HKVD set behaves differently: at p = 0.02 it is near uniform (rel_pos {min(cb02):.3f}–"
            f"{max(cb02):.3f}; no cell has all 10 examples above 0.500), and at p = 0.2 it is mildly late in every "
            f"cell ({min(cb2):.3f}–{max(cb2):.3f}; all 10 examples above 0.500 in all 12 cells). ProphetKV's set "
            f"sits later than CacheBlend's in all 12 cells at p = 0.2 (gap {gap2min:.3f}–{gap2max:.3f}) and in 11 "
            f"of 12 at p = 0.02 (the exception a tie at 0.550, Musique 3B raw); the gap is smallest at 3B.")
        self.assertIn(b3, norm)
        self.assertEqual((f"{S('WikiMQA', '3B', 'raw', 'prophetkv', '0.02')['allow_frac']:.3f}",
                          f"{S('WikiMQA', '3B', 'raw', 'prophetkv', '0.02')['uniform_allow_frac']:.3f}",
                          f"{S('Musique', '0.5B', 'chat', 'prophetkv', '0.02')['allow_frac']:.3f}",
                          f"{S('Musique', '0.5B', 'chat', 'prophetkv', '0.02')['uniform_allow_frac']:.3f}",
                          js(delta('Musique', '1.5B', 'chat', 'cacheblend', '0.02')),
                          js(delta('Musique', '3B', 'raw', 'cacheblend', '0.02'))),
                         ("0.660", "0.631", "0.788", "0.573", "−0.012", "+0.036"))
        b4 = (
            f"The Stage II mask density follows the position lean. For ProphetKV, allow_frac exceeds the "
            f"uniform-spread expectation at every cell: at p = 0.02 by {js(min(pk_allow_02))} (3B WikiMQA raw, 0.660 "
            f"against 0.631) to {js(max(pk_allow_02))} (0.5B Musique chat, 0.788 against 0.573), and at p = 0.2 by "
            f"{js(min(pk_allow_2))} to {js(max(pk_allow_2))}. For CacheBlend at p = 0.02 the difference stays within "
            f"±0.036 of the expectation (−0.012 at 1.5B Musique chat to +0.036 at 3B Musique raw), and it is +0.041 "
            f"to +0.088 at p = 0.2.")
        self.assertIn(b4, norm)
        def extreme(rule, pk, fn):
            cells = [(delta(ds, t_, l, rule, pk), ds, t_, l) for ds in data for t_ in M for l in L]
            return fn(cells)
        self.assertEqual(extreme("prophetkv", "0.02", min)[1:], ("WikiMQA", "3B", "raw"))
        self.assertEqual(extreme("prophetkv", "0.02", max)[1:], ("Musique", "0.5B", "chat"))
        self.assertEqual(extreme("prophetkv", "0.2", min)[1:], ("WikiMQA", "3B", "chat"))
        self.assertEqual(extreme("prophetkv", "0.2", max)[1:], ("Musique", "0.5B", "raw"))
        self.assertEqual(extreme("cacheblend", "0.02", min)[1:], ("Musique", "1.5B", "chat"))
        self.assertEqual(extreme("cacheblend", "0.02", max)[1:], ("Musique", "3B", "raw"))
        self.assertEqual(extreme("cacheblend", "0.2", min)[1:], ("WikiMQA", "0.5B", "chat"))
        self.assertEqual(extreme("cacheblend", "0.2", max)[1:], ("Musique", "3B", "raw"))
        ms = _load("masked_attn_scaling.json")
        pos = {"0.02": [], "0.2": []}
        afs = {"0.02": [], "0.2": []}
        for tag in M:
            rm = {r["p"]: r for r in ms["models"][tag]["real_masks"]}
            ex0 = [e for e in data["Musique"]["models"][tag]["examples"]
                   if e["index"] == 0 and e["layout"] == "raw"][0]
            for pk in P:
                s = ex0["picks"]["prophetkv"][pk]
                r = rm[float(pk)]
                self.assertEqual((s["mean_pos"], s["selected"], ex0["C"]),
                                 (r["mean_selected_pos"], r["n_selected"], r["C"]))
                self.assertEqual(f"{s['allow_frac']:.4f}", f"{r['allow_frac']:.4f}")
                pos[pk].append(f"{s['mean_pos']:,.1f}")
                afs[pk].append(f"{s['allow_frac']:.4f}")
        self.assertEqual(" / ".join(pos["0.02"]) + " at p = 0.02 and " + " / ".join(pos["0.2"]) + " at p = 0.2",
                         "4,477.6 / 3,617.2 / 3,339.4 at p = 0.02 and 4,189.7 / 4,075.1 / 3,928.3 at p = 0.2")
        self.assertEqual(" / ".join(afs["0.02"]) + " and " + " / ".join(afs["0.2"]),
                         "0.8101 / 0.7067 / 0.6733 and 0.7036 / 0.6854 / 0.6620")
        ov = _load("musique_0.5b_n30_p02_indices.json")
        self.assertEqual((ov["model"], ov["n"], ov["start"], ov["p"], ov["check_layer"]),
                         ("Qwen/Qwen2.5-0.5B-Instruct", 30, 0, 0.2, 1))
        self.assertEqual([e["index"] for e in ov["examples"]], list(range(30)))

        def mrp(idxs, C):
            return sum(idxs) / (len(idxs) * C)

        f10 = {m: round(sum(mrp(e["modes"][m]["selected_indices"], e["C"]) for e in ov["examples"][:10]) / 10, 4)
               for m in ("prophetkv", "cacheblend")}
        f30 = {m: round(sum(mrp(e["modes"][m]["selected_indices"], e["C"]) for e in ov["examples"]) / 30, 3)
               for m in ("prophetkv", "cacheblend")}
        self.assertEqual(f10, {"prophetkv": S("Musique", "0.5B", "raw", "prophetkv", "0.2")["rel_pos"],
                               "cacheblend": S("Musique", "0.5B", "raw", "cacheblend", "0.2")["rel_pos"]})
        self.assertEqual((f10["prophetkv"], f10["cacheblend"], f30["prophetkv"], f30["cacheblend"]),
                         (0.6855, 0.5519, 0.682, 0.555))
        b5 = (
            f"Cross-checks. Raw example 0 is the masked-attention scaling probe's example, and its six ProphetKV "
            f"(model, p) selections reproduce the stored real-mask entries exactly: mean selected position "
            f"{' / '.join(pos['0.02'])} at p = 0.02 and {' / '.join(pos['0.2'])} at p = 0.2, allow_frac "
            f"{' / '.join(afs['0.02'])} and {' / '.join(afs['0.2'])} (`masked_attn_scaling.json`). On the first 10 "
            f"Musique examples at 0.5B, raw, p = 0.2 the mean rel_pos is {f10['prophetkv']:.4f} (ProphetKV) / "
            f"{f10['cacheblend']:.4f} (CacheBlend), matching the stored 30-example indices "
            f"(`musique_0.5b_n30_p02_indices.json`) over the same first 10 examples and agreeing with its 30-example "
            f"means (0.682 / 0.555, the overlap paragraph above).")
        self.assertIn(b5, norm)
        b6 = ("* Scope: 10 consecutive examples per cell from example 0 (Musique 0–9; WikiMQA 0–9; not a random "
              "sample, no uncertainty estimate), one GPU, deterministic selections (no timing recorded, no repeats); "
              "C varies 5,746–6,005 (Musique) and 5,660–6,748 (WikiMQA), Q 15–54; the uniform columns are exact "
              "expectations for a uniformly random subset of the same size, not measured baselines; rel_pos and "
              "allow_frac describe which tokens are selected and say nothing by themselves about answer quality. "
              "The n = 30 section below re-measures the same cells with a per-cell sign test; it supersedes this "
              "10-example description where they differ (CacheBlend at p = 0.02 is slightly late at 3B there, "
              "0.519–0.542).")
        self.assertIn(b6, norm)
        mus_c = [e["C"] for e in data["Musique"]["models"]["0.5B"]["examples"]]
        wik_c = [e["C"] for e in data["WikiMQA"]["models"]["0.5B"]["examples"]]
        qs = [e["Q"] for d in data.values() for e in d["models"]["0.5B"]["examples"]]
        self.assertEqual((min(mus_c), max(mus_c), min(wik_c), max(wik_c), min(qs), max(qs)),
                         (5746, 6005, 5660, 6748, 15, 54))
        rp = (
            f"Selection positions across settings (`bench/mask_position.py`: 3 models × Musique / WikiMQA × raw / "
            f"chat × p = 0.02, 0.2, 10 examples each; `mask_position_musique.json`, `mask_position_wikimqa.json`) "
            f"show ProphetKV's fused-alpha top-p set leaning late in the context in every setting (mean relative "
            f"position {min(pkv_rel):.3f}–{max(pkv_rel):.3f} against 0.500 uniform), most at 0.5B "
            f"({mr('0.5B', '0.02')[0]:.3f}–{mr('0.5B', '0.02')[1]:.3f} at p = 0.02) and least at 3B "
            f"({mr('3B', '0.02')[0]:.3f}–{mr('3B', '0.02')[1]:.3f} at p = 0.02), while CacheBlend's HKVD set is near "
            f"uniform at p = 0.02 ({min(cb02):.3f}–{max(cb02):.3f}) and mildly late at p = 0.2 ({min(cb2):.3f}–"
            f"{max(cb2):.3f}; ProphetKV's set sits later in all 12 cells at p = 0.2 and in 11 of 12 at p = 0.02); "
            f"ProphetKV's Stage II mask is therefore denser than a uniform sample of the same size (allow_frac "
            f"{js(min(pk_allow_02))} to {js(max(pk_allow_02))} above the uniform-spread expectation at p = 0.02).")
        self.assertIn(rp, readme)

    def test_row_adaptive_kernel_switch_matches_json(self):
        """Row-adaptive masked-attention switch: same-session timing JSONs
        after the change vs --masked-attention default, the round 35/36
        back-to-back differences, FINDINGS section, README sentences and
        DECISIONS row."""
        from prophetkv.hf_engine import (DEFAULT_KERNEL_HEADS, DEFAULT_KERNEL_ROWS_MAX,
                                         prefer_default_kernel)
        from bench.timing import sample_stats
        text = (ROOT / "docs" / "FINDINGS.md").read_text()
        norm = " ".join(text.split())
        readme = " ".join((ROOT / "README.md").read_text().split())
        dec = " ".join((ROOT / "docs" / "DECISIONS.md").read_text().split())
        from prophetkv.scoring import top_p_count
        # R = top-p selected context tokens + the Q = 45 query rows
        rows_n = {pk: top_p_count(6005, float(pk)) + 45 for pk in ("0.02", "0.05", "0.1")}
        self.assertEqual(rows_n, {"0.02": 165, "0.05": 345, "0.1": 645})
        self.assertEqual({pk: top_p_count(6005, float(pk)) for pk in rows_n},
                         {"0.02": 120, "0.05": 300, "0.1": 600})
        self.assertEqual((DEFAULT_KERNEL_HEADS, DEFAULT_KERNEL_ROWS_MAX), ((14, 2, 64), 400))
        self.assertTrue(rows_n["0.05"] <= DEFAULT_KERNEL_ROWS_MAX < rows_n["0.1"])
        d = {}
        for p in ("0.02", "0.05", "0.1"):
            rs = _load(f"timing_0.5b_n1_p{p}_auto_rowswitch.json")
            df = _load(f"timing_0.5b_n1_p{p}_default_ref.json")
            d[p] = (rs, df)
            for x, mask in ((rs, "auto"), (df, "default")):
                self.assertEqual((x["model"], x["n"], x["start"], x["warmups"], x["repeats"],
                                  x["masked_attention"], x["layout"], x["softmax_domain"]),
                                 ("Qwen/Qwen2.5-0.5B-Instruct", 1, 0, 2, 20, mask, "raw", "context"))
                self.assertEqual(x["p"], float(p))
                self.assertEqual((x["examples"][0]["C"], x["examples"][0]["Q"]), (6005, 45))
                for m in ("full", "cacheblend", "prophetkv"):
                    xs = x["examples"][0]["modes"][m]["samples_ms"]
                    self.assertEqual(len(xs), 20)
                    self.assertEqual(x["summary"][m]["mean_ms"], round(sample_stats(xs)["mean"], 2))
            self.assertEqual(prefer_default_kernel(14, 2, 64, rows_n[p]), float(p) <= 0.05)
            for key, label in ((0, "auto after the switch"), (1, "`--masked-attention default`")):
                s = d[p][key]["summary"]
                row = (f"| {p} | {rows_n[p]} | {label} | {s['full']['mean_ms']:.2f} | "
                       f"{s['cacheblend']['mean_ms']:.2f} | {s['prophetkv']['mean_ms']:.2f} | "
                       f"{s['prophetkv']['mean_peak_mb']:.1f} |")
                self.assertEqual(text.count(row + "\n"), 1, row)

        def fm(x):
            return f"{x:+.2f}".replace("-", "\u2212")

        diffs = {p: {k: round(d[p][0]["summary"][k]["mean_ms"] - d[p][1]["summary"][k]["mean_ms"], 2)
                     for k in ("full", "cacheblend", "prophetkv", "chunks")} for p in d}
        self.assertEqual(diffs["0.02"], {"full": -0.57, "cacheblend": -0.06, "prophetkv": -0.71, "chunks": -1.72})
        self.assertEqual(diffs["0.05"], {"full": -0.57, "cacheblend": -0.15, "prophetkv": -0.22, "chunks": -0.85})
        self.assertEqual(diffs["0.1"], {"full": -0.49, "cacheblend": -4.29, "prophetkv": -3.31, "chunks": -1.51})
        pk = {p: tuple(d[p][k]["summary"]["prophetkv"]["mean_peak_mb"] for k in (0, 1)) for p in d}
        old = {p: (_load(f"timing_0.5b_n1_p{p}_auto.json")["summary"]["prophetkv"]["mean_peak_mb"],
                   _load(f"timing_0.5b_n1_p{p}_default_attn.json")["summary"]["prophetkv"]["mean_peak_mb"])
               for p in d}
        self.assertEqual((pk["0.02"], pk["0.05"], pk["0.1"]),
                         ((1171.0, 1171.0), (1178.5, 1178.5), (1183.9, 1190.3)))
        self.assertEqual(old, {"0.02": (1169.3, 1171.0), "0.05": (1175.1, 1178.5),
                               "0.1": (1183.9, 1190.3)})
        # p = 0.02 / 0.05: auto lands on the default path (same peak); p = 0.1: cuDNN side
        self.assertEqual(pk["0.02"][0], old["0.02"][1])
        self.assertEqual(pk["0.05"][0], old["0.05"][1])
        self.assertEqual(pk["0.1"][0], old["0.1"][0])
        self.assertNotEqual(pk["0.02"][0], old["0.02"][0])
        # round 35/36 back-to-back differences old default - old auto (ms)
        ref = {"0.02": ("-3.46", "-3.70"), "0.05": ("-0.85", "-0.96"), "0.1": ("+4.32", "+3.49")}
        for p in ("0.02", "0.05", "0.1"):
            oa = _load(f"timing_0.5b_n1_p{p}_auto.json")["summary"]
            od = _load(f"timing_0.5b_n1_p{p}_default_attn.json")["summary"]
            self.assertEqual((f"{od['cacheblend']['mean_ms'] - oa['cacheblend']['mean_ms']:+.2f}",
                              f"{od['prophetkv']['mean_ms'] - oa['prophetkv']['mean_ms']:+.2f}"), ref[p])
        head = ("Row-adaptive kernel in the engine: masked_attention=\"auto\" uses the default SDPA kernel for "
                "the 0.5B head shape at R ≤ 400 rows")
        self.assertEqual(norm.count(head), 1)
        d02, d05, d1 = diffs["0.02"], diffs["0.05"], diffs["0.1"]
        b1 = (
            f"At R = 165 (p = 0.02) and R = 345 (p = 0.05) the post-change auto run lands on the same-session "
            f"default-kernel run: CacheBlend {fm(d02['cacheblend'])} / {fm(d05['cacheblend'])} ms, ProphetKV "
            f"{fm(d02['prophetkv'])} / {fm(d05['prophetkv'])} ms, while the controls are also lower in the auto "
            f"pair (full {fm(d02['full'])} / {fm(d05['full'])} ms, chunk prefill {fm(d02['chunks'])} / "
            f"{fm(d05['chunks'])} ms: the controls are lower in every auto run, consistent with the session "
            f"drifting slightly upward during each pair), and the ProphetKV "
            f"peak matches the default path ({pk['0.02'][0]:.1f} / {pk['0.05'][0]:.1f} MB against "
            f"{old['0.02'][0]:.1f} / {old['0.05'][0]:.1f} MB when cuDNN ran the op at these shapes in rounds 35 / "
            f"36). So auto now takes the default kernel at both shapes.")
        self.assertIn(b1, norm)
        b2 = (
            f"At R = 645 (p = 0.1) the post-change auto run is {-d1['cacheblend']:.2f} ms (CacheBlend) and "
            f"{-d1['prophetkv']:.2f} ms (ProphetKV) faster than the same-session default run "
            f"({d['0.1'][0]['summary']['cacheblend']['mean_ms']:.2f} vs "
            f"{d['0.1'][1]['summary']['cacheblend']['mean_ms']:.2f}; "
            f"{d['0.1'][0]['summary']['prophetkv']['mean_ms']:.2f} vs "
            f"{d['0.1'][1]['summary']['prophetkv']['mean_ms']:.2f} ms) and peaks at {pk['0.1'][0]:.1f} instead of "
            f"{pk['0.1'][1]:.1f} MB: cuDNN is still taken, with the same gap as round 36's back-to-back pair at "
            f"this shape (4.32 / 3.49 ms).")
        self.assertIn(b2, norm)
        b3 = (
            f"The expected gain is the one measured back-to-back in rounds 35–36: default faster by 3.46 / 3.70 ms "
            f"at p = 0.02 (normal session) and 0.85 / 0.96 ms at p = 0.05; this session was loaded, so its "
            f"absolute times do not measure the gain. Nothing changes for R > 400 or for the 1.5B / 3B head shapes "
            f"(cuDNN faster at every measured shape); the threshold 400 sits between the measured default win at "
            f"345 rows and the cuDNN win at 645 rows.")
        self.assertIn(b3, norm)
        self.assertIn("* Scope: one example, one GPU, 20 repeats, loaded session; the auto and default runs of a "
                      "pair are back to back in the same session.", norm)
        self.assertIn("Since the row-adaptive change, `masked_attention=\"auto\"` uses the default SDPA kernel "
                      "instead for the 0.5B head shape at R ≤ 400 rows (FINDINGS §4).", readme)
        self.assertIn("The engine implements the row form of that rule: `prefer_default_kernel` in `prophetkv/hf_engine.py` sends "
                      "`masked_attention=\"auto\"` to the default kernel for the 0.5B head shape (14, 2, 64) at "
                      "R ≤ 400 rows; after the change, auto matches same-session `--masked-attention default` "
                      "runs at p = 0.02 and p = 0.05 and stays on cuDNN at p = 0.1 "
                      "(`timing_0.5b_n1_p{0.02,0.05,0.1}_auto_rowswitch.json` against `..._default_ref.json`).",
                      readme)
        self.assertIn("| 22 | masked Stage II kernel at small row counts |", dec)
        self.assertIn("from row 22 `\"auto\"` uses the default kernel instead on the 0.5B head shape at R ≤ 400 "
                      "rows", dec)
        self.assertIn("default faster by 3.46 / 3.70 ms at R = 165 (p = 0.02), 0.85 / 0.96 ms at R = 345 "
                      "(p = 0.05); cuDNN faster by 4.32 / 3.49 ms at R = 645 (p = 0.1) and 11.57 ms on "
                      "ProphetKV at p = 0.2 (difference of the n = 3 summary means 56.64 vs 45.07, R 1,205–1,246; "
                      "per example 11.97 / 10.70 / 12.07 ms)", dec)
        n3a = _load("timing_0.5b_n3_cudnn_r20.json")
        n3b = _load("timing_0.5b_n3_default_attn.json")
        n3c = n3a["summary"]["prophetkv"]["mean_ms"]
        n3d = n3b["summary"]["prophetkv"]["mean_ms"]
        self.assertEqual((f"{n3c:.2f}", f"{n3d - n3c:.2f}"), ("45.07", "11.57"))
        # the n = 3 mean spans examples 0–2 at R 1,205–1,246; at example 0
        # (R = 1,246) the ProphetKV gap is 11.97 ms
        rs_n3 = [top_p_count(e["C"], 0.2) + e["Q"] for e in n3a["examples"]]
        self.assertEqual((rs_n3, min(rs_n3), max(rs_n3)), ([1246, 1205, 1229], 1205, 1246))
        gaps_n3 = [b["modes"]["prophetkv"]["ms"] - a["modes"]["prophetkv"]["ms"]
                   for a, b in zip(n3a["examples"], n3b["examples"])]
        self.assertEqual([f"{g:.2f}" for g in gaps_n3], ["11.97", "10.70", "12.07"])
        # 11.57 is the difference of the stored 2-dp summary means
        # (56.64 - 45.07); the mean of the per-example gaps is 11.5777
        self.assertEqual(f"{sum(gaps_n3) / 3:.2f}", "11.58")
        self.assertEqual((f"{n3d:.2f}", f"{n3c:.2f}", f"{n3d - n3c:.2f}"), ("56.64", "45.07", "11.57"))
        # qualifiers added by the round-39 review fold are pinned too
        self.assertIn("That describes the engine before the row-adaptive change: since it, `\"auto\"` uses the "
                      "default kernel for the 0.5B head shape at R ≤ 400 rows — see the row-adaptive kernel "
                      "section below.", norm)
        self.assertIn("At the time of this probe cuDNN was the kernel that `masked_attention=\"auto\"` took "
                      "(`bench/results/timing_*_default_attn.json` against the cuDNN run; since the row-adaptive "
                      "change below, `\"auto\"` uses the default kernel for the 0.5B head shape at R ≤ 400 rows, "
                      "the small-R rows here); the default-kernel rows are the plain `scaled_dot_product_attention` "
                      "call that `masked_attention=\"default\"` runs.", norm)

    def test_mask_position_n30_matches_json(self):
        """Selection-position probe with 30 examples per cell (Musique and
        WikiMQA): metadata, n = 10 cross-check, summary, tables, sign tests,
        reading bullets and README sentence from the two stored JSONs."""
        from bench.mask_position import cell_tests, summarize
        from bench.stats import holm, sign_test
        text = (ROOT / "docs" / "FINDINGS.md").read_text()
        norm = " ".join(text.split())
        readme = " ".join((ROOT / "README.md").read_text().split())
        M = ["0.5B", "1.5B", "3B"]
        L = ["raw", "chat"]
        P = ["0.02", "0.2"]
        RULES = ["prophetkv", "cacheblend"]
        data, tests = {}, {}
        for name, key in (("Musique", "musique"), ("WikiMQA", "wikimqa")):
            d = _load(f"mask_position_{key}_n30.json")
            data[name] = d
            self.assertEqual(d["tool"], "bench/mask_position.py")
            self.assertEqual((d["n"], d["start"], d["p"], d["layouts"], d["check_layer"], d["rules"]),
                             (30, 0, [0.02, 0.2], ["raw", "chat"], 1, ["prophetkv", "cacheblend"]))
            self.assertEqual((d["torch"], d["gpu"]),
                             ("2.12.1+cu130", "NVIDIA GeForce RTX 5080 Laptop GPU"))
            self.assertTrue(d["dataset"].endswith("musique_s.json" if name == "Musique" else "wikimqa_s.json"))
            self.assertEqual(sorted(d["models"]), ["0.5B", "1.5B", "3B"])
            tests[name] = {}
            for tag in M:
                m = d["models"][tag]
                self.assertEqual(m["model"], f"Qwen/Qwen2.5-{tag}-Instruct")
                self.assertEqual(len(m["examples"]), 60)
                for layout in L:
                    self.assertEqual([e["index"] for e in m["examples"] if e["layout"] == layout],
                                     list(range(30)))
                self.assertEqual(m["summary"], summarize(m["examples"], L, [0.02, 0.2]))
                tests[name][tag] = cell_tests(m["examples"], L, [0.02, 0.2])
                for layout in L:
                    for rule in RULES:
                        for pk in P:
                            c = tests[name][tag][layout][rule][pk]
                            self.assertEqual(c["n"], 30)
                            # the plain mean rounds (once) to summarize's 4-dp aggregate
                            self.assertEqual(round(c["rel_pos"]["mean"], 4),
                                             m["summary"][layout][rule][pk]["rel_pos"])
                            self.assertEqual(round(c["allow_frac"]["mean"], 4),
                                             m["summary"][layout][rule][pk]["allow_frac"])
                            self.assertLessEqual(c["rel_pos"]["ci_low"], c["rel_pos"]["mean"])
                            self.assertGreaterEqual(c["rel_pos"]["ci_high"], c["rel_pos"]["mean"])
            ref = [(e["layout"], e["index"], e["C"], e["Q"]) for e in d["models"]["0.5B"]["examples"]]
            for tag in ("1.5B", "3B"):
                self.assertEqual([(e["layout"], e["index"], e["C"], e["Q"])
                                  for e in d["models"][tag]["examples"]], ref)
        # n = 10 cross-check: the first 10 examples of each cell are identical
        n10 = {"Musique": _load("mask_position_musique.json"), "WikiMQA": _load("mask_position_wikimqa.json")}
        for name in data:
            for tag in M:
                by = {(e["layout"], e["index"]): e for e in data[name]["models"][tag]["examples"]}
                for e in n10[name]["models"][tag]["examples"]:
                    f = by[(e["layout"], e["index"])]
                    self.assertEqual((f["C"], f["Q"], f["picks"]), (e["C"], e["Q"], e["picks"]))

        def T(ds, tag, layout, rule, pk):
            return tests[ds][tag][layout][rule][pk]["rel_pos"]

        def A(ds, tag, layout, rule, pk):
            return tests[ds][tag][layout][rule][pk]["allow_frac"]

        def U(ds, tag, layout, rule, pk):
            exs = [e for e in data[ds]["models"][tag]["examples"] if e["layout"] == layout]
            return sum(e["picks"][rule][pk]["uniform_allow_frac"] for e in exs) / len(exs)

        def fp(p):
            return "<0.001" if p < 0.001 else f"{p:.3f}"

        def fm(x):
            return f"{x:+.3f}".replace("-", "\u2212")

        order = [(tag, ds, layout) for ds in ("Musique", "WikiMQA") for tag in M for layout in L]
        for tag, ds, layout in order:
            rel = [T(ds, tag, layout, r, pk)["mean"] for pk in P for r in RULES]
            row = f"| {tag} | {ds} | {layout} | " + " | ".join(f"{x:.3f}" for x in rel) + " |"
            self.assertEqual(text.count(row + "\n"), 1, row)
            cells = []
            for pk in P:
                for r in RULES:
                    c = T(ds, tag, layout, r, pk)
                    self.assertEqual((c["ties"], c["above"] + c["below"]), (0, 30))
                    self.assertEqual(c["sign_p"], sign_test(c["above"], c["below"]))
                    self.assertEqual(c["above"], sum(
                        1 for e in data[ds]["models"][tag]["examples"] if e["layout"] == layout
                        and e["picks"][r][pk]["rel_pos"] > e["picks"][r][pk]["uniform_rel_pos"]))
                    cells.append(f"{c['above']}/30 ({fp(c['sign_p'])})")
            row2 = f"| {tag} | {ds} | {layout} | " + " | ".join(cells) + " |"
            self.assertEqual(text.count(row2 + "\n"), 1, row2)

        # --- reading bullets, recomputed from the JSONs
        dsx = ("Musique", "WikiMQA")
        pkv_cells = [(ds, tag, l, pk) for ds in dsx for tag in M for l in L for pk in P]
        pkv_rel = [T(ds, tag, l, "prophetkv", pk)["mean"] for ds, tag, l, pk in pkv_cells]
        pkv_min, pkv_max = min(pkv_rel), max(pkv_rel)
        pkv_min_cell = min(pkv_cells, key=lambda k: T(k[0], k[1], k[2], "prophetkv", k[3])["mean"])
        pkv_max_cell = max(pkv_cells, key=lambda k: T(k[0], k[1], k[2], "prophetkv", k[3])["mean"])
        pkv_ps = [T(ds, tag, l, "prophetkv", pk)["sign_p"] for ds, tag, l, pk in pkv_cells]
        pkv_pmax = max(pkv_ps)
        adj24 = holm(pkv_ps)
        pkv_holm_max = max(adj24)
        pkv_holm_next = sorted(adj24)[-2]
        all_ps = pkv_ps + [T(ds, tag, l, "cacheblend", pk)["sign_p"] for ds, tag, l, pk in pkv_cells]
        adj48 = holm(all_ps)
        adj48_worst = adj48[all_ps.index(pkv_pmax)]
        pkv_pmax_bound = math.ceil(pkv_pmax * 10000 - 1e-12) / 10000
        pkv_holm_bound = math.ceil(pkv_holm_max * 10000 - 1e-12) / 10000
        self.assertLessEqual(pkv_pmax, pkv_pmax_bound)
        self.assertLess(pkv_holm_next, pkv_holm_max)
        self.assertGreater(adj48_worst, 0.05)  # pooled 48-test family would not clear the bar
        self.assertLess(pkv_holm_max, 0.05)
        all30 = [k for k in pkv_cells if T(*k[:3], "prophetkv", k[3])["above"] == 30]
        part = [k for k in pkv_cells if T(*k[:3], "prophetkv", k[3])["above"] != 30]
        part_txt = ", ".join(f"{tag} {l} {T(ds, tag, l, 'prophetkv', pk)['above']}/30"
                             for ds, tag, l, pk in part)
        ci_cells = [(ds, tag, l, pk, T(ds, tag, l, "prophetkv", pk)) for ds, tag, l, pk in pkv_cells]
        ci_low_min_cell = min(ci_cells, key=lambda c: c[4]["ci_low"])
        ci_widest = max(ci_cells, key=lambda c: c[4]["ci_high"] - c[4]["ci_low"])
        ci_widest_half = (ci_widest[4]["ci_high"] - ci_widest[4]["ci_low"]) / 2.0
        self.assertGreater(min(c[4]["ci_low"] for c in ci_cells), 0.5)

        def model_mean(ds, pk, rule, tag):
            return sum(T(ds, tag, l, rule, pk)["mean"] for l in L) / 2.0

        def four_mean(pk, rule, tag):
            return sum(model_mean(ds, pk, rule, tag) for ds in dsx) / 2.0

        def cell_range(pk, rule, tag):
            v = [T(ds, tag, l, rule, pk)["mean"] for ds in dsx for l in L]
            return min(v), max(v)

        pkv02_means = [four_mean("0.02", "prophetkv", t) for t in M]
        pkv2_means = [four_mean("0.2", "prophetkv", t) for t in M]
        pkv02_ranges = [cell_range("0.02", "prophetkv", t) for t in M]
        pkv2_ranges = [cell_range("0.2", "prophetkv", t) for t in M]
        self.assertEqual(pkv02_ranges[1][0] > pkv02_ranges[2][1], True)  # disjoint at 4 dp
        cb02_means = [four_mean("0.02", "cacheblend", t) for t in M]
        cb2_means = [four_mean("0.2", "cacheblend", t) for t in M]
        cb02_ranges = [cell_range("0.02", "cacheblend", t) for t in M]
        cb2_ranges = [cell_range("0.2", "cacheblend", t) for t in M]
        mus02 = [model_mean("Musique", "0.02", "prophetkv", t) for t in M]
        wik02 = [model_mean("WikiMQA", "0.02", "prophetkv", t) for t in M]
        mus2 = [model_mean("Musique", "0.2", "prophetkv", t) for t in M]
        wik2 = [model_mean("WikiMQA", "0.2", "prophetkv", t) for t in M]
        sh02 = {(ds, t): T(ds, t, "chat", "prophetkv", "0.02")["mean"]
                - T(ds, t, "raw", "prophetkv", "0.02")["mean"] for ds in dsx for t in M}
        sh2 = {(ds, t): T(ds, t, "chat", "prophetkv", "0.2")["mean"]
               - T(ds, t, "raw", "prophetkv", "0.2")["mean"] for ds in dsx for t in M}
        sh02_up = [k for k, v in sh02.items() if v > 0]
        sh02_up_min = min(v for v in sh02.values() if v > 0)
        sh02_up_max = max(sh02.values())
        sh02_dn = min(sh02.items(), key=lambda kv: kv[1])
        cb02_lo = [T(ds, t, l, "cacheblend", "0.02") for ds in dsx for t in ("0.5B", "1.5B") for l in L]
        cb02_3b = {(ds, l): T(ds, "3B", l, "cacheblend", "0.02") for ds in dsx for l in L}
        cb2_rel = [T(ds, t, l, "cacheblend", "0.2")["mean"] for ds in dsx for t in M for l in L]
        gap = {(pk, t): [T(ds, t, l, "prophetkv", pk)["mean"] - T(ds, t, l, "cacheblend", pk)["mean"]
                         for ds in dsx for l in L] for pk in P for t in M}
        self.assertTrue(all(g > 0 for k in gap for g in gap[k]))
        gap02_3b_raw = {ds: T(ds, "3B", "raw", "prophetkv", "0.02")["mean"]
                        - T(ds, "3B", "raw", "cacheblend", "0.02")["mean"] for ds in dsx}
        al = {(rule, pk): [(ds, t, l, A(ds, t, l, rule, pk)["mean"] - U(ds, t, l, rule, pk))
                           for ds in dsx for t in M for l in L] for rule in RULES for pk in P}
        pk02_al, pk2_al = al[("prophetkv", "0.02")], al[("prophetkv", "0.2")]
        cb02_al, cb2_al = al[("cacheblend", "0.02")], al[("cacheblend", "0.2")]
        pk02_al_min = min(pk02_al, key=lambda x: x[3])
        pk02_al_max = max(pk02_al, key=lambda x: x[3])
        pk2_al_min = min(pk2_al, key=lambda x: x[3])[3]
        pk2_al_max = max(pk2_al, key=lambda x: x[3])[3]
        cb02_al_min = min(cb02_al, key=lambda x: x[3])[3]
        cb02_al_max = max(cb02_al, key=lambda x: x[3])[3]
        cb2_al_min = min(cb2_al, key=lambda x: x[3])[3]
        cb2_al_max = max(cb2_al, key=lambda x: x[3])[3]

        def xmean(rule):
            v = [e["picks"][rule]["0.2"]["rel_pos"]
                 for e in data["Musique"]["models"]["0.5B"]["examples"] if e["layout"] == "raw"]
            return sum(v) / len(v)

        xchk = (xmean("prophetkv"), xmean("cacheblend"))
        cr = {}
        for ds in dsx:
            ex = data[ds]["models"]["0.5B"]["examples"]
            cr[ds] = (min(e["C"] for e in ex), max(e["C"] for e in ex),
                      min(e["Q"] for e in ex), max(e["Q"] for e in ex))

        heading = ("**Position bias with 30 examples per cell: ProphetKV's late lean holds in all 24 cells; CacheBlend's "
                   "p = 0.2 lean is largest at 3B as ProphetKV's shrinks with model size**")
        self.assertEqual(norm.count(heading), 1)
        body = (
            "(`bench/mask_position.py --models "
            "Qwen/Qwen2.5-0.5B-Instruct,Qwen/Qwen2.5-1.5B-Instruct,Qwen/Qwen2.5-3B-Instruct --dataset "
            "../ref/cacheblend-ref/inputs/musique_s.json --n 30 --start 0 --p 0.02,0.2 --layouts raw,chat --out "
            "bench/results/mask_position_musique_n30.json` and the same with `--dataset "
            "../ref/cacheblend-ref/inputs/wikimqa_s.json --out bench/results/mask_position_wikimqa_n30.json`; the probe and "
            "settings of the n = 10 run above with 30 consecutive examples from example 0; the first 10 examples reproduce "
            "the stored n = 10 values exactly). This section re-measures the same cells with a per-cell sign test and "
            "supersedes the 10-example description where the two differ: CacheBlend at p = 0.02 is slightly late at 3B here "
            "(the 0.550 Musique 3B raw mean above is the first 10 of the 30 examples, which average 0.542). Per cell, "
            '"above" counts the examples whose rel_pos exceeds their own uniform expectation `uniform_rel_pos`, "sign p" '
            "is the exact two-sided sign test over above vs below (`bench.stats.sign_test`; no ties occur). The 95 % "
            "interval is the percentile bootstrap of the mean over the 30 examples (`bench.stats.bootstrap_ci`, 2,000 "
            "resamples, seed 0); the intervals are narrow: every ProphetKV cell's interval lies above 0.500 (lowest bound "
            f"{ci_low_min_cell[4]['ci_low']:.3f}, {ci_low_min_cell[0]} {ci_low_min_cell[1]} {ci_low_min_cell[2]} "
            f"[{ci_low_min_cell[4]['ci_low']:.3f}, {ci_low_min_cell[4]['ci_high']:.3f}]) and the widest is "
            f"{ci_widest[0]} {ci_widest[1]} {ci_widest[2]} "
            f"[{ci_widest[4]['ci_low']:.3f}, {ci_widest[4]['ci_high']:.3f}] (half-width {ci_widest_half:.4f}).")
        self.assertIn(heading + " " + body, norm)
        b1 = (
            f"ProphetKV's fused-alpha top-p set sits late in all 24 cells: mean rel_pos {pkv_min:.3f}–{pkv_max:.3f} "
            f"(lowest {pkv_min_cell[0]} {pkv_min_cell[1]} {pkv_min_cell[2]} {pkv_min:.3f}, highest {pkv_max_cell[0]} "
            f"{pkv_max_cell[1]} {pkv_max_cell[2]} {pkv_max:.3f}), sign p ≤ {pkv_pmax_bound:.4f} in every cell (largest "
            f"{pkv_min_cell[0]} {pkv_min_cell[1]} {pkv_min_cell[2]}, {T(*pkv_min_cell[:3], 'prophetkv', pkv_min_cell[3])['above']}/30 "
            f"above, p {pkv_pmax:.4f}; Holm over the 24 ProphetKV cells leaves the largest adjusted p at {pkv_holm_max:.4f} "
            f"and the next largest at {pkv_holm_next:.5f}; in a pooled 48-test family with the 24 CacheBlend cells that "
            f"cell's adjusted p would be {adj48_worst:.3f}). All 30 examples lie above the expectation in {len(all30)} of "
            f"the 24 cells (all 12 at p = 0.2, {len(all30) - 12} of 12 at p = 0.02); the four partial cells are WikiMQA at "
            f"p = 0.02: {part_txt}.")
        self.assertIn(b1, norm)
        b2 = (
            f"The model-size order holds at p = 0.02: per-model means {pkv02_means[0]:.3f} / {pkv02_means[1]:.3f} / "
            f"{pkv02_means[2]:.3f} at 0.5B / 1.5B / 3B (mean of the four cells each) and disjoint cell ranges "
            f"({pkv02_ranges[0][0]:.3f}–{pkv02_ranges[0][1]:.3f} / {pkv02_ranges[1][0]:.3f}–{pkv02_ranges[1][1]:.3f} / "
            f"{pkv02_ranges[2][0]:.3f}–{pkv02_ranges[2][1]:.3f}; the 1.5B bottom {pkv02_ranges[1][0]:.4f} and the 3B top "
            f"{pkv02_ranges[2][1]:.4f} meet at the rounding boundary). At p = 0.2 the per-model means are {pkv2_means[0]:.3f} / "
            f"{pkv2_means[1]:.3f} / {pkv2_means[2]:.3f}; the 0.5B range ({pkv2_ranges[0][0]:.3f}–{pkv2_ranges[0][1]:.3f}) is "
            f"above the 1.5B range ({pkv2_ranges[1][0]:.3f}–{pkv2_ranges[1][1]:.3f}) and the 1.5B and 3B ranges overlap "
            f"(3B {pkv2_ranges[2][0]:.3f}–{pkv2_ranges[2][1]:.3f}). Layout shifts are small and change sign with p: at "
            f"p = 0.02 raw → chat raises rel_pos in {len(sh02_up)} of 6 (dataset, model) pairs by {sh02_up_min:.3f}–"
            f"{sh02_up_max:.3f} ({sh02_dn[0][0]} {sh02_dn[0][1]} {fm(sh02_dn[1])}); at p = 0.2 it lowers it in all 6 pairs "
            f"by {-max(sh2.values()):.3f}–{-min(sh2.values()):.3f}. Dataset does not change the per-model order at either p (Musique "
            f"{mus02[0]:.3f} / {mus02[1]:.3f} / {mus02[2]:.3f} and WikiMQA {wik02[0]:.3f} / {wik02[1]:.3f} / {wik02[2]:.3f} "
            f"at p = 0.02; {mus2[0]:.3f} / {mus2[1]:.3f} / {mus2[2]:.3f} and {wik2[0]:.3f} / {wik2[1]:.3f} / {wik2[2]:.3f} "
            f"at p = 0.2).")
        self.assertIn(b2, norm)
        lo_min = min(c["mean"] for c in cb02_lo)
        lo_max = max(c["mean"] for c in cb02_lo)
        lo_pmin = min(c["sign_p"] for c in cb02_lo)
        lo_pmax = max(c["sign_p"] for c in cb02_lo)
        lo_amin = min(c["above"] for c in cb02_lo)
        lo_amax = max(c["above"] for c in cb02_lo)
        b3_min, b3_max = min(c["mean"] for c in cb02_3b.values()), max(c["mean"] for c in cb02_3b.values())
        self.assertEqual((cb02_3b[("Musique", "raw")]["above"], cb02_3b[("WikiMQA", "raw")]["above"]), (27, 25))
        self.assertLess(cb02_3b[("Musique", "raw")]["sign_p"], 0.001)
        self.assertLess(cb02_3b[("WikiMQA", "raw")]["sign_p"], 0.001)
        self.assertEqual((f"{cb02_3b[('WikiMQA', 'chat')]['sign_p']:.3f}", f"{cb02_3b[('Musique', 'chat')]['sign_p']:.3f}"),
                         ("0.043", "0.099"))
        self.assertTrue(all(T(ds, t, l, "cacheblend", "0.2")["above"] == 30 for ds in dsx for t in M for l in L))
        b3 = (
            f"CacheBlend's HKVD set is near uniform at p = 0.02 for 0.5B and 1.5B (8 cells, {lo_min:.3f}–"
            f"{lo_max:.3f}, sign p {lo_pmin:.2f}–{lo_pmax:.2f}, {lo_amin}–{lo_amax} of 30 examples "
            f"above) and slightly late at 3B (4 cells, {b3_min:.3f}–{b3_max:.3f}: Musique raw 27/30 and WikiMQA "
            f"raw 25/30 p < 0.001, WikiMQA chat 21/30 p 0.043, Musique chat 20/30 p 0.099). At p = 0.2 all 30 examples are "
            f"above the expectation in all 12 cells (sign p < 0.001), means {min(cb2_rel):.3f}–{max(cb2_rel):.3f}, and "
            f"the lean is largest at 3B: per-model means {cb2_means[0]:.3f} / {cb2_means[1]:.3f} / {cb2_means[2]:.3f} at "
            f"0.5B / 1.5B / 3B (ranges {cb2_ranges[0][0]:.3f}–{cb2_ranges[0][1]:.3f}, {cb2_ranges[1][0]:.3f}–"
            f"{cb2_ranges[1][1]:.3f}, {cb2_ranges[2][0]:.3f}–{cb2_ranges[2][1]:.3f}; the 3B range lies above both others "
            f"and the 0.5B and 1.5B ranges overlap slightly, {cb2_ranges[0][1]:.4f} against {cb2_ranges[1][0]:.4f}), the "
            f"opposite direction to ProphetKV's.")
        self.assertIn(b3, norm)
        g02 = [g for t in M for g in gap[("0.02", t)]]
        g2 = [g for t in M for g in gap[("0.2", t)]]
        b4 = (
            f"ProphetKV's set sits later than CacheBlend's in all 24 cells. At p = 0.02 the within-cell gap is "
            f"{min(g02):.3f}–{max(g02):.3f} ({min(gap[('0.02', '0.5B')]):.3f}–{max(gap[('0.02', '0.5B')]):.3f} at 0.5B, "
            f"{min(gap[('0.02', '1.5B')]):.3f}–{max(gap[('0.02', '1.5B')]):.3f} at 1.5B, {min(gap[('0.02', '3B')]):.3f}–"
            f"{max(gap[('0.02', '3B')]):.3f} at 3B; the two 3B raw cells are effectively tied, {gap02_3b_raw['Musique']:.3f} "
            f"Musique and {gap02_3b_raw['WikiMQA']:.3f} WikiMQA). At p = 0.2 it is {min(g2):.3f}–{max(g2):.3f} "
            f"({min(gap[('0.2', '0.5B')]):.3f}–{max(gap[('0.2', '0.5B')]):.3f} at 0.5B, {min(gap[('0.2', '1.5B')]):.3f}–"
            f"{max(gap[('0.2', '1.5B')]):.3f} at 1.5B, {min(gap[('0.2', '3B')]):.3f}–{max(gap[('0.2', '3B')]):.3f} at 3B), "
            f"smallest at 3B, where ProphetKV's lean is smallest and CacheBlend's largest.")
        self.assertIn(b4, norm)
        b5 = (
            f"The Stage II mask density follows. ProphetKV's allow_frac exceeds the uniform-spread expectation in every "
            f"cell: by {fm(pk02_al_min[3])} ({pk02_al_min[0]} {pk02_al_min[1]} {pk02_al_min[2]}) to {fm(pk02_al_max[3])} "
            f"({pk02_al_max[0]} {pk02_al_max[1]} {pk02_al_max[2]}) at p = 0.02 and by {fm(pk2_al_min)} to {fm(pk2_al_max)} "
            f"at p = 0.2. CacheBlend's stays within {fm(cb02_al_min)} to {fm(cb02_al_max)} of the expectation at p = 0.02 "
            f"({sum(1 for x in cb02_al if x[3] > 0)} of 12 cells above) and is {fm(cb2_al_min)} to {fm(cb2_al_max)} at p = 0.2 (all 30 examples "
            f"above in every cell).")
        self.assertIn(b5, norm)
        self.assertTrue(all(A(ds, t, l, "cacheblend", "0.2")["above"] == 30 for ds in dsx for t in M for l in L))
        b6 = (
            f"Cross-checks: the first 10 examples of every cell reproduce the n = 10 JSON fields exactly; the 0.5B "
            f"Musique raw p = 0.2 mean over all 30 examples is {xchk[0]:.3f} (ProphetKV) / {xchk[1]:.3f} (CacheBlend), "
            f"equal to the 30-example means of the stored indices quoted in the overlap paragraph above (0.682 / 0.555).")
        self.assertIn(b6, norm)
        b7 = (
            f"Scope: 30 consecutive examples per cell from example 0 (Musique 0–29; WikiMQA 0–29; not a random sample), "
            f"one GPU, deterministic selections (no timing recorded); the sign test treats examples as independent, "
            f"which consecutive examples may not be; C varies {cr['Musique'][0]:,}–{cr['Musique'][1]:,} (Musique) and "
            f"{cr['WikiMQA'][0]:,}–{cr['WikiMQA'][1]:,} (WikiMQA), Q {cr['Musique'][2]}–{cr['Musique'][3]} and "
            f"{cr['WikiMQA'][2]}–{cr['WikiMQA'][3]}; each example's uniform expectation is the exact (C − 1) / (2 C) for a "
            f"uniformly random subset of the same size (0.4999 at these C; stored to 6 dp, the value compared), not a "
            f"measured baseline; rel_pos and allow_frac "
            f"say nothing by themselves about answer quality.")
        self.assertIn(b7, norm)
        rp = (
            f"On 30 consecutive examples per cell (`mask_position_musique_n30.json`, "
            f"`mask_position_wikimqa_n30.json`; per-cell sign tests, which supersede the 10-example description where the "
            f"two differ) every ProphetKV cell is still late ({pkv_min:.3f}–{pkv_max:.3f}; exact sign test p ≤ "
            f"{pkv_pmax_bound:.4f} in all 24 ProphetKV cells, Holm over those 24 cells ≤ {pkv_holm_bound:.4f}), the lean "
            f"shrinks with model size at p = 0.02 (per-model means {pkv02_means[0]:.3f} / {pkv02_means[1]:.3f} / "
            f"{pkv02_means[2]:.3f}) while CacheBlend's p = 0.2 lean is largest at 3B ({cb2_means[0]:.3f} / "
            f"{cb2_means[1]:.3f} / {cb2_means[2]:.3f}) and its p = 0.02 set is uniform at 0.5B / 1.5B ({lo_min:.3f}–"
            f"{lo_max:.3f}) but slightly late at 3B ({b3_min:.3f}–{b3_max:.3f}).")
        self.assertIn(rp, readme)


    def test_mask_position_p_curve_matches_json(self):
        """Selection-position probe across p = 0.02 / 0.05 / 0.1 / 0.2 on the
        same 30 examples: metadata, n = 30 cross-check, tables, bullets,
        README sentence."""
        from bench.mask_position import cell_tests, summarize
        from bench.stats import holm, sign_test
        text = (ROOT / "docs" / "FINDINGS.md").read_text()
        norm = " ".join(text.split())
        readme = " ".join((ROOT / "README.md").read_text().split())
        M = ["0.5B", "1.5B", "3B"]
        L = ["raw", "chat"]
        P = ["0.02", "0.05", "0.1", "0.2"]
        RULES = ["prophetkv", "cacheblend"]
        DS = ("Musique", "WikiMQA")
        data, tests = {}, {}
        for name, key in (("Musique", "musique"), ("WikiMQA", "wikimqa")):
            d = _load(f"mask_position_{key}_n30_p4.json")
            n30 = _load(f"mask_position_{key}_n30.json")
            data[name] = d
            self.assertEqual(d["tool"], "bench/mask_position.py")
            self.assertEqual((d["n"], d["start"], d["p"], d["layouts"], d["check_layer"], d["rules"]),
                             (30, 0, [0.02, 0.05, 0.1, 0.2], ["raw", "chat"], 1, ["prophetkv", "cacheblend"]))
            self.assertEqual((d["torch"], d["gpu"]),
                             ("2.12.1+cu130", "NVIDIA GeForce RTX 5080 Laptop GPU"))
            self.assertEqual(d["dataset"], "../ref/cacheblend-ref/inputs/musique_s.json" if name == "Musique"
                             else "../ref/cacheblend-ref/inputs/wikimqa_s.json")
            self.assertEqual(sorted(d["models"]), ["0.5B", "1.5B", "3B"])
            tests[name] = {}
            for tag in M:
                m = d["models"][tag]
                self.assertEqual(m["model"], f"Qwen/Qwen2.5-{tag}-Instruct")
                self.assertEqual(len(m["examples"]), 60)
                for layout in L:
                    self.assertEqual([e["index"] for e in m["examples"] if e["layout"] == layout],
                                     list(range(30)))
                self.assertEqual(m["summary"], summarize(m["examples"], L, [0.02, 0.05, 0.1, 0.2]))
                tests[name][tag] = cell_tests(m["examples"], L, [0.02, 0.05, 0.1, 0.2])
                for layout in L:
                    for rule in RULES:
                        for pk in P:
                            c = tests[name][tag][layout][rule][pk]
                            self.assertEqual(c["n"], 30)
                            self.assertEqual(c["rel_pos"]["ties"], 0)
                            self.assertEqual(round(c["rel_pos"]["mean"], 4),
                                             m["summary"][layout][rule][pk]["rel_pos"])
                            self.assertEqual(round(c["allow_frac"]["mean"], 4),
                                             m["summary"][layout][rule][pk]["allow_frac"])
                # the p = 0.02 and 0.2 picks equal the stored n = 30 JSONs exactly
                by30 = {(e["layout"], e["index"]): e for e in n30["models"][tag]["examples"]}
                for e in m["examples"]:
                    f = by30[(e["layout"], e["index"])]
                    self.assertEqual((e["C"], e["Q"]), (f["C"], f["Q"]))
                    for rule in RULES:
                        for pk in ("0.02", "0.2"):
                            self.assertEqual(e["picks"][rule][pk], f["picks"][rule][pk])
            ref = [(e["layout"], e["index"], e["C"], e["Q"]) for e in d["models"]["0.5B"]["examples"]]
            for tag in ("1.5B", "3B"):
                self.assertEqual([(e["layout"], e["index"], e["C"], e["Q"])
                                  for e in d["models"][tag]["examples"]], ref)

        def T(ds, tag, l, rule, pk):
            return tests[ds][tag][l][rule][pk]["rel_pos"]

        order = [(tag, ds, l) for ds in DS for tag in M for l in L]
        for rule in RULES:
            for tag, ds, l in order:
                row = (f"| {tag} | {ds} | {l} | "
                       + " | ".join(f"{T(ds, tag, l, rule, pk)['mean']:.3f}" for pk in P) + " |")
                self.assertEqual(text.count(row + "\n"), 1, row)

        cells = [(ds, tag, l) for ds in DS for tag in M for l in L]
        rises = {(ds, tag, l): T(ds, tag, l, "prophetkv", "0.05")["mean"] - T(ds, tag, l, "prophetkv", "0.02")["mean"]
                 for ds, tag, l in cells}
        pos_r = [v for v in rises.values() if v > 0]
        neg_r = [(k, v) for k, v in rises.items() if v <= 0]
        self.assertEqual(len(neg_r), 1)
        peak_idx = {(ds, tag, l): max(range(4), key=lambda i: T(ds, tag, l, "prophetkv", P[i])["mean"])
                    for ds, tag, l in cells}
        peak_0501 = [k for k in cells if P[peak_idx[k]] in ("0.05", "0.1")]
        peak_002 = [k for k in cells if peak_idx[k] == 0]
        peak_02 = [k for k in cells if peak_idx[k] == 3]
        self.assertEqual((len(peak_0501), len(peak_002), len(peak_02)), (10, 1, 1))
        drops = [T(ds, tag, l, "prophetkv", "0.2")["mean"]
                 - max(T(ds, tag, l, "prophetkv", pk)["mean"] for pk in P) for ds, tag, l in cells]
        neg_d = [d for d in drops if d < 0]
        self.assertEqual(len(neg_d), 11)
        pkv_rel_all = [T(ds, tag, l, "prophetkv", pk)["mean"] for ds, tag, l in cells for pk in P]
        pkv_min, pkv_max = min(pkv_rel_all), max(pkv_rel_all)
        pkv_min_cell = min(((ds, tag, l, pk) for ds, tag, l in cells for pk in P),
                           key=lambda k: T(*k[:3], "prophetkv", k[3])["mean"])
        pkv_max_cell = max(((ds, tag, l, pk) for ds, tag, l in cells for pk in P),
                           key=lambda k: T(*k[:3], "prophetkv", k[3])["mean"])
        pkv_ps = [T(ds, tag, l, "prophetkv", pk)["sign_p"] for ds, tag, l in cells for pk in P]
        pkv_pmax = max(pkv_ps)
        pkv_holm_max = max(holm(pkv_ps))
        # the largest sign p is the 22/30 WikiMQA 3B raw cell at p = 0.02:
        # the value itself and the 4-dp ceiling the docs print are pinned
        worst = max(((ds, tag, l, pk) for ds, tag, l in cells for pk in P),
                    key=lambda k: T(*k[:3], "prophetkv", k[3])["sign_p"])
        self.assertEqual(worst, ("WikiMQA", "3B", "raw", "0.02"))
        self.assertEqual(T(*worst[:3], "prophetkv", worst[3])["above"], 22)
        self.assertAlmostEqual(pkv_pmax, 0.0161248, places=7)
        self.assertEqual(pkv_holm_max, pkv_pmax)
        pkv_pmax_bound = math.ceil(pkv_pmax * 10000 - 1e-12) / 10000
        pkv_holm_bound = math.ceil(pkv_holm_max * 10000 - 1e-12) / 10000
        self.assertEqual((pkv_pmax_bound, pkv_holm_bound), (0.0162, 0.0162))
        all30_by_p = {pk: sum(1 for ds, tag, l in cells if T(ds, tag, l, "prophetkv", pk)["above"] == 30) for pk in P}
        part = [(ds, tag, l, pk, T(ds, tag, l, "prophetkv", pk)["above"]) for ds, tag, l in cells for pk in P
                if T(ds, tag, l, "prophetkv", pk)["above"] != 30]
        counts = {}
        for ds, tag, l, pk, n in part:
            counts.setdefault(n, []).append((ds, tag, l, pk))
        self.assertEqual(sorted(counts), [22, 25, 27, 28, 29])
        n29 = counts[29]
        self.assertEqual(len(n29), 4)
        self.assertEqual(({c[0] for c in n29}, {c[2] for c in n29}), ({"WikiMQA"}, {"chat"}))
        n29_tags = " and ".join(f"{t} chat" for t in M if any(c[1] == t for c in n29))
        n29_ps = " and ".join(p for p in P if any(c[3] == p for c in n29))
        self.assertEqual((n29_tags, n29_ps), ("1.5B chat and 3B chat", "0.05 and 0.1"))
        tail_ns = [n for n in sorted(counts, reverse=True) if n != 29]
        tail_txt = ", ".join(f"{n}/30" for n in tail_ns[:-1]) + f" and {tail_ns[-1]}/30"
        self.assertEqual(tail_txt, "28/30, 27/30, 25/30 and 22/30")
        self.assertEqual(48 - sum(all30_by_p.values()), 8)

        def fourmean(pk, rule, tag):
            return sum(T(ds, tag, l, rule, pk)["mean"] for ds in DS for l in L) / 4.0

        def rng(pk, rule, tag):
            v = [T(ds, tag, l, rule, pk)["mean"] for ds in DS for l in L]
            return min(v), max(v)

        pkv_means = {pk: [fourmean(pk, "prophetkv", t) for t in M] for pk in P}
        cb_means = {pk: [fourmean(pk, "cacheblend", t) for t in M] for pk in P}
        pkv_ranges = {(pk, t): rng(pk, "prophetkv", t) for pk in P for t in M}
        cb_ranges = {(pk, t): rng(pk, "cacheblend", t) for pk in P for t in M}
        cb_inc = sum(1 for ds, tag, l in cells
                     if all(T(ds, tag, l, "cacheblend", P[i])["mean"] < T(ds, tag, l, "cacheblend", P[i + 1])["mean"]
                            for i in range(3)))
        cb_sig = {pk: sum(1 for ds, tag, l in cells if T(ds, tag, l, "cacheblend", pk)["sign_p"] < 0.05) for pk in P}
        cb_maxp = {pk: max(T(ds, tag, l, "cacheblend", pk)["sign_p"] for ds, tag, l in cells) for pk in P}
        cb_above_min = {pk: min(T(ds, tag, l, "cacheblend", pk)["above"] for ds, tag, l in cells) for pk in P}
        cb_above_max = {pk: max(T(ds, tag, l, "cacheblend", pk)["above"] for ds, tag, l in cells) for pk in P}
        gaps = {pk: [T(ds, tag, l, "prophetkv", pk)["mean"] - T(ds, tag, l, "cacheblend", pk)["mean"]
                     for ds, tag, l in cells] for pk in P}
        self.assertTrue(all(g > 0 for pk in P for g in gaps[pk]))
        gap02_3b_raw = {ds: T(ds, "3B", "raw", "prophetkv", "0.02")["mean"]
                        - T(ds, "3B", "raw", "cacheblend", "0.02")["mean"] for ds in DS}
        cr = {}
        for ds in DS:
            ex = data[ds]["models"]["0.5B"]["examples"]
            cr[ds] = (min(e["C"] for e in ex), max(e["C"] for e in ex),
                      min(e["Q"] for e in ex), max(e["Q"] for e in ex))

        def steps(k):
            v = [T(*k, "prophetkv", pk)["mean"] for pk in P]
            if all(v[i] > v[i + 1] for i in range(3)):
                return "falls at every step"
            if all(v[i] < v[i + 1] for i in range(3)):
                return "rises at every step"
            return "mixed"

        self.assertEqual((steps(peak_002[0]), steps(peak_02[0])), ("falls at every step", "rises at every step"))
        heading = ("**Position bias vs recompute ratio p: ProphetKV's late lean peaks at p = 0.05–0.1, while CacheBlend's rises monotonically with p and its 3B set is the latest at every p**")
        self.assertEqual(norm.count(heading), 1)
        body = ("(`bench/mask_position.py --models Qwen/Qwen2.5-0.5B-Instruct,Qwen/Qwen2.5-1.5B-Instruct,Qwen/Qwen2.5-3B-Instruct --dataset ../ref/cacheblend-ref/inputs/musique_s.json --n 30 --start 0 --p 0.02,0.05,0.1,0.2 --layouts raw,chat --out bench/results/mask_position_musique_n30_p4.json` and the same with `--dataset ../ref/cacheblend-ref/inputs/wikimqa_s.json --out bench/results/mask_position_wikimqa_n30_p4.json`; the same 30 consecutive examples as the n = 30 run above, with p = 0.05 and 0.1 added; the p = 0.02 and 0.2 picks of every example equal the stored n = 30 JSONs exactly). Per cell the sign test compares rel_pos with the example's own `uniform_rel_pos` (exact two-sided, `bench.stats.sign_test`; no ties).")
        self.assertIn(heading + " " + body, norm)
        b1 = (
            f"ProphetKV's lean is not monotone in p: from p = 0.02 to p = 0.05 rel_pos rises in {len(pos_r)} of 12 cells "
            f"(+{min(pos_r):.3f} to +{max(pos_r):.3f}; the exception {neg_r[0][0][0]} {neg_r[0][0][1]} {neg_r[0][0][2]}, "
            f"{neg_r[0][1]:+.3f}".replace("-", "\u2212") + f"), the cell maximum sits at p = 0.05 or 0.1 in {len(peak_0501)} of 12 cells (p = 0.02 in "
            f"{peak_002[0][0]} {peak_002[0][1]} {peak_002[0][2]}, which {steps(peak_002[0])}; p = 0.2 in {peak_02[0][0]} "
            f"{peak_02[0][1]} {peak_02[0][2]}, which {steps(peak_02[0])}), and rel_pos falls from that maximum to p = 0.2 in "
            f"{len(neg_d)} of 12 cells (by {min(-d for d in neg_d):.3f} to {max(-d for d in neg_d):.3f}). Per-model means at "
            f"p = 0.02 / 0.05 / 0.1 / 0.2 (mean of the four cells): 0.5B "
            f"{pkv_means['0.02'][0]:.3f} / {pkv_means['0.05'][0]:.3f} / {pkv_means['0.1'][0]:.3f} / {pkv_means['0.2'][0]:.3f}; "
            f"1.5B {pkv_means['0.02'][1]:.3f} / {pkv_means['0.05'][1]:.3f} / {pkv_means['0.1'][1]:.3f} / {pkv_means['0.2'][1]:.3f}; "
            f"3B {pkv_means['0.02'][2]:.3f} / {pkv_means['0.05'][2]:.3f} / {pkv_means['0.1'][2]:.3f} / {pkv_means['0.2'][2]:.3f}: "
            f"the peak is at p = 0.05 for 0.5B and at p = 0.1 for 1.5B and 3B (at 3B p = 0.05–0.2 are nearly level).")
        self.assertIn(b1, norm)
        b2 = (
            f"ProphetKV is late in all 48 cells (12 cells × 4 p): rel_pos {pkv_min:.3f}–{pkv_max:.3f}, sign p ≤ "
            f"{pkv_pmax_bound:.4f} in every cell (largest {pkv_min_cell[0]} {pkv_min_cell[1]} {pkv_min_cell[2]} at p = "
            f"{pkv_min_cell[3]}, p {pkv_pmax:.4f}; Holm over the 48 cells leaves it at {pkv_holm_max:.4f}). All 30 examples "
            f"lie above the expectation in {sum(all30_by_p.values())} of the 48 cells ({all30_by_p['0.02']} of 12 at p = 0.02, "
            f"{all30_by_p['0.05']} of 12 at p = 0.05, {all30_by_p['0.1']} of 12 at p = 0.1, {all30_by_p['0.2']} of 12 at "
            f"p = 0.2); the other 8 cells have 29/30 ({len(n29)} cells: WikiMQA {n29_tags} at p = {n29_ps}), "
            f"{tail_txt} (the partial cells of the n = 30 section).")
        self.assertIn(b2, norm)
        b3 = (
            f"Model size at each p: the per-model mean order 0.5B > 1.5B > 3B holds at all four p, the 0.5B range lies above "
            f"the 1.5B range at every p ({pkv_ranges[('0.05', '0.5B')][0]:.3f}–{pkv_ranges[('0.05', '0.5B')][1]:.3f} against "
            f"{pkv_ranges[('0.05', '1.5B')][0]:.3f}–{pkv_ranges[('0.05', '1.5B')][1]:.3f} at p = 0.05 and "
            f"{pkv_ranges[('0.1', '0.5B')][0]:.3f}–{pkv_ranges[('0.1', '0.5B')][1]:.3f} against {pkv_ranges[('0.1', '1.5B')][0]:.3f}–"
            f"{pkv_ranges[('0.1', '1.5B')][1]:.3f} at p = 0.1), "
            f"and the 1.5B and 3B ranges are disjoint at p = 0.05 (1.5B bottom {pkv_ranges[('0.05', '1.5B')][0]:.4f} against "
            f"3B top {pkv_ranges[('0.05', '3B')][1]:.4f}) and by only "
            f"{pkv_ranges[('0.02', '1.5B')][0] - pkv_ranges[('0.02', '3B')][1]:.4f} at p = 0.02 "
            f"({pkv_ranges[('0.02', '1.5B')][0]:.4f} against {pkv_ranges[('0.02', '3B')][1]:.4f}, tied at table precision), "
            f"and overlap slightly at p = 0.1 ({pkv_ranges[('0.1', '1.5B')][0]:.4f} against "
            f"{pkv_ranges[('0.1', '3B')][1]:.4f}) and p = 0.2 ({pkv_ranges[('0.2', '1.5B')][0]:.4f} against "
            f"{pkv_ranges[('0.2', '3B')][1]:.4f}).")
        self.assertIn(b3, norm)
        for pk in P:
            lo, hi = pkv_ranges[(pk, "0.5B")]
            self.assertGreater(lo, pkv_ranges[(pk, "1.5B")][1])
        for pk in ("0.02", "0.05"):
            self.assertGreater(pkv_ranges[(pk, "1.5B")][0], pkv_ranges[(pk, "3B")][1])
        for pk in ("0.1", "0.2"):
            self.assertLess(pkv_ranges[(pk, "1.5B")][0], pkv_ranges[(pk, "3B")][1])
        self.assertEqual(f"{pkv_ranges[('0.02', '1.5B')][0] - pkv_ranges[('0.02', '3B')][1]:.4f}", "0.0001")
        self.assertEqual((cb_inc, cb_sig["0.02"], cb_sig["0.05"], cb_sig["0.1"], cb_sig["0.2"]), (12, 3, 9, 12, 12))
        cb02_other = (min(cb_ranges[("0.02", "0.5B")][0], cb_ranges[("0.02", "1.5B")][0]),
                      max(cb_ranges[("0.02", "0.5B")][1], cb_ranges[("0.02", "1.5B")][1]))
        sig02 = [(ds, tag, l) for ds, tag, l in cells if T(ds, tag, l, "cacheblend", "0.02")["sign_p"] < 0.05]
        self.assertEqual(len(sig02), 3)
        sig02_tags = " and ".join(t for t in M if any(tag == t for _, tag, _ in sig02))
        self.assertEqual(sig02_tags, "3B")
        b4 = (
            f"CacheBlend's rel_pos rises monotonically with p in all 12 cells. Per-model means at p = 0.02 / "
            f"0.05 / 0.1 / 0.2 (0.5B / 1.5B / 3B): {cb_means['0.02'][0]:.3f} / {cb_means['0.02'][1]:.3f} / {cb_means['0.02'][2]:.3f}, "
            f"{cb_means['0.05'][0]:.3f} / {cb_means['0.05'][1]:.3f} / {cb_means['0.05'][2]:.3f}, {cb_means['0.1'][0]:.3f} / "
            f"{cb_means['0.1'][1]:.3f} / {cb_means['0.1'][2]:.3f}, {cb_means['0.2'][0]:.3f} / {cb_means['0.2'][1]:.3f} / "
            f"{cb_means['0.2'][2]:.3f}. The 3B range lies above both others at every p ({cb_ranges[('0.02', '3B')][0]:.3f}–"
            f"{cb_ranges[('0.02', '3B')][1]:.3f} against {cb02_other[0]:.3f}–{cb02_other[1]:.3f} at "
            f"p = 0.02; {cb_ranges[('0.05', '3B')][0]:.3f}–{cb_ranges[('0.05', '3B')][1]:.3f} against "
            f"{cb_ranges[('0.05', '0.5B')][0]:.3f}–{cb_ranges[('0.05', '0.5B')][1]:.3f} and "
            f"{cb_ranges[('0.05', '1.5B')][0]:.3f}–{cb_ranges[('0.05', '1.5B')][1]:.3f} at p = 0.05; "
            f"{cb_ranges[('0.2', '3B')][0]:.3f}–{cb_ranges[('0.2', '3B')][1]:.3f} against {cb_ranges[('0.2', '0.5B')][0]:.3f}–"
            f"{cb_ranges[('0.2', '0.5B')][1]:.3f} and {cb_ranges[('0.2', '1.5B')][0]:.3f}–{cb_ranges[('0.2', '1.5B')][1]:.3f} at "
            f"p = 0.2). The sign test reaches p < 0.05 in {cb_sig['0.02']} of 12 cells at p = 0.02 (all at {sig02_tags}), {cb_sig['0.05']} "
            f"of 12 at p = 0.05 (largest p {cb_maxp['0.05']:.2f}), and {cb_sig['0.1']} of 12 at p = 0.1 (all p < 0.001; "
            f"{cb_above_min['0.1']}–{cb_above_max['0.1']} of 30 examples above) and {cb_sig['0.2']} of 12 at p = 0.2 (all 30/30).")
        self.assertIn(b4, norm)
        for pk in P:
            lo, hi = cb_ranges[(pk, "3B")]
            self.assertGreater(lo, cb_ranges[(pk, "0.5B")][1])
            self.assertGreater(lo, cb_ranges[(pk, "1.5B")][1])
        b5 = (
            f"ProphetKV's set is later than CacheBlend's in all 48 cells: the within-cell gap is {min(gaps['0.02']):.3f}–"
            f"{max(gaps['0.02']):.3f} at p = 0.02 (the two 3B raw cells are effectively tied, {gap02_3b_raw['Musique']:.3f} and "
            f"{gap02_3b_raw['WikiMQA']:.3f}), {min(gaps['0.05']):.3f}–{max(gaps['0.05']):.3f} at p = 0.05, "
            f"{min(gaps['0.1']):.3f}–{max(gaps['0.1']):.3f} at p = 0.1 and {min(gaps['0.2']):.3f}–{max(gaps['0.2']):.3f} at "
            f"p = 0.2.")
        self.assertIn(b5, norm)
        b6 = (
            f"Scope: 30 consecutive examples per cell from example 0 (Musique 0–29; WikiMQA 0–29; not a random sample), one "
            f"GPU, deterministic selections (no timing recorded); p = 0.05 and 0.1 are the new points and p = 0.02 and 0.2 "
            f"reproduce the n = 30 JSONs exactly; the sign tests treat examples as independent; C varies "
            f"{cr['Musique'][0]:,}–{cr['Musique'][1]:,} (Musique) and {cr['WikiMQA'][0]:,}–{cr['WikiMQA'][1]:,} (WikiMQA), "
            f"Q {cr['Musique'][2]}–{cr['Musique'][3]} and {cr['WikiMQA'][2]}–{cr['WikiMQA'][3]}; the uniform expectation is "
            f"each example's exact (C − 1) / (2 C) (0.4999 at these C; stored to 6 dp, the value compared); rel_pos says "
            f"nothing by itself about answer quality.")
        self.assertIn(b6, norm)
        rp = (
            f"Across p = 0.02 / 0.05 / 0.1 / 0.2 on the same 30 examples (`mask_position_musique_n30_p4.json`, "
            f"`mask_position_wikimqa_n30_p4.json`) ProphetKV's lean is not monotone in p: per-model means are "
            f"{pkv_means['0.02'][0]:.3f} / {pkv_means['0.05'][0]:.3f} / {pkv_means['0.1'][0]:.3f} / {pkv_means['0.2'][0]:.3f} "
            f"(0.5B), {pkv_means['0.02'][1]:.3f} / {pkv_means['0.05'][1]:.3f} / {pkv_means['0.1'][1]:.3f} / "
            f"{pkv_means['0.2'][1]:.3f} (1.5B) and {pkv_means['0.02'][2]:.3f} / {pkv_means['0.05'][2]:.3f} / "
            f"{pkv_means['0.1'][2]:.3f} / {pkv_means['0.2'][2]:.3f} (3B), peaking at p = 0.05–0.1, while CacheBlend's rel_pos "
            f"rises monotonically with p in all 12 cells (per-model means {cb_means['0.02'][0]:.3f} / {cb_means['0.02'][1]:.3f} "
            f"/ {cb_means['0.02'][2]:.3f} at p = 0.02 to {cb_means['0.2'][0]:.3f} / {cb_means['0.2'][1]:.3f} / "
            f"{cb_means['0.2'][2]:.3f} at p = 0.2).")
        self.assertIn(rp, readme)


    def test_mask_position_replication_matches_json(self):
        """Selection-position probe on a second sample (examples 30–59) across
        p = 0.02 / 0.05 / 0.1 / 0.2: metadata, disjointness from the first
        sample, tables, bullets, README sentence."""
        from bench.mask_position import cell_tests, summarize
        from bench.stats import holm
        text = (ROOT / "docs" / "FINDINGS.md").read_text()
        norm = " ".join(text.split())
        self.assertNotIn("* * ", text)
        readme = " ".join((ROOT / "README.md").read_text().split())
        M = ["0.5B", "1.5B", "3B"]
        L = ["raw", "chat"]
        P = ["0.02", "0.05", "0.1", "0.2"]
        RULES = ["prophetkv", "cacheblend"]
        DS = ("Musique", "WikiMQA")
        data, pri, tests, tests_pri = {}, {}, {}, {}
        for name, key in (("Musique", "musique"), ("WikiMQA", "wikimqa")):
            d = _load(f"mask_position_{key}_ex30_n30_p4.json")
            pr = _load(f"mask_position_{key}_n30_p4.json")
            data[name], pri[name] = d, pr
            self.assertEqual(d["tool"], "bench/mask_position.py")
            self.assertEqual((d["n"], d["start"], d["p"], d["layouts"], d["check_layer"], d["rules"]),
                             (30, 30, [0.02, 0.05, 0.1, 0.2], ["raw", "chat"], 1, ["prophetkv", "cacheblend"]))
            self.assertEqual((d["torch"], d["gpu"]),
                             ("2.12.1+cu130", "NVIDIA GeForce RTX 5080 Laptop GPU"))
            self.assertEqual(d["dataset"], "../ref/cacheblend-ref/inputs/musique_s.json" if name == "Musique"
                             else "../ref/cacheblend-ref/inputs/wikimqa_s.json")
            self.assertEqual(sorted(d["models"]), ["0.5B", "1.5B", "3B"])
            tests[name] = {}
            tests_pri[name] = {}
            for tag in M:
                m = d["models"][tag]
                self.assertEqual(m["model"], f"Qwen/Qwen2.5-{tag}-Instruct")
                self.assertEqual(len(m["examples"]), 60)
                for layout in L:
                    self.assertEqual([e["index"] for e in m["examples"] if e["layout"] == layout],
                                     list(range(30, 60)))
                self.assertEqual(m["summary"], summarize(m["examples"], L, [0.02, 0.05, 0.1, 0.2]))
                tests[name][tag] = cell_tests(m["examples"], L, [0.02, 0.05, 0.1, 0.2])
                tests_pri[name][tag] = cell_tests(pr["models"][tag]["examples"], L, [0.02, 0.05, 0.1, 0.2])
                for layout in L:
                    for rule in RULES:
                        for pk in P:
                            c = tests[name][tag][layout][rule][pk]
                            self.assertEqual(c["n"], 30)
                            self.assertEqual(c["rel_pos"]["ties"], 0)
                            self.assertEqual(round(c["rel_pos"]["mean"], 4),
                                             m["summary"][layout][rule][pk]["rel_pos"])
                            self.assertEqual(round(c["allow_frac"]["mean"], 4),
                                             m["summary"][layout][rule][pk]["allow_frac"])
                # the replication sample (30–59) is disjoint from the first (0–29)
                self.assertEqual({e["index"] for e in pr["models"][tag]["examples"]}, set(range(30)))
                self.assertEqual({e["index"] for e in m["examples"]} & set(range(30)), set())
            ref = [(e["layout"], e["index"], e["C"], e["Q"]) for e in d["models"]["0.5B"]["examples"]]
            for tag in ("1.5B", "3B"):
                self.assertEqual([(e["layout"], e["index"], e["C"], e["Q"])
                                  for e in d["models"][tag]["examples"]], ref)

        def T(ds, tag, l, rule, pk):
            return tests[ds][tag][l][rule][pk]["rel_pos"]

        def TP(ds, tag, l, rule, pk):
            return tests_pri[ds][tag][l][rule][pk]["rel_pos"]

        def sci(x):
            m, e = f"{x:.1e}".split("e")
            sup = str.maketrans("0123456789-", "⁰¹²³⁴⁵⁶⁷⁸⁹⁻")
            return f"{m} × 10{str(int(e)).translate(sup)}"

        def pm(x):
            return f"{x:+.3f}".replace("-", "\u2212")

        order = [(tag, ds, l) for ds in DS for tag in M for l in L]
        for rule in RULES:
            for tag, ds, l in order:
                # rounded once from the cell_tests mean (unrounded); the stored 4-dp
                # summary field would round 7 of the 96 cells the other way
                row = (f"| {tag} | {ds} | {l} | "
                       + " | ".join(f"{T(ds, tag, l, rule, pk)['mean']:.3f}" for pk in P) + " |")
                self.assertEqual(text.count(row + "\n"), 1, row)

        cells = [(ds, tag, l) for ds in DS for tag in M for l in L]
        pkv_all = [T(ds, tag, l, "prophetkv", pk)["mean"] for ds, tag, l in cells for pk in P]
        pkv_min, pkv_max = min(pkv_all), max(pkv_all)
        mincell = min(((ds, tag, l, pk) for ds, tag, l in cells for pk in P),
                      key=lambda k: T(*k[:3], "prophetkv", k[3])["mean"])
        maxcell = max(((ds, tag, l, pk) for ds, tag, l in cells for pk in P),
                      key=lambda k: T(*k[:3], "prophetkv", k[3])["mean"])
        self.assertEqual(mincell, ("WikiMQA", "3B", "raw", "0.02"))
        self.assertEqual(maxcell, ("Musique", "0.5B", "chat", "0.05"))
        self.assertEqual((f"{pkv_min:.3f}", f"{pkv_max:.3f}"), ("0.543", "0.758"))
        pkv_ps = [T(ds, tag, l, "prophetkv", pk)["sign_p"] for ds, tag, l in cells for pk in P]
        pkv_pmax = max(pkv_ps)
        pkv_holm_max = max(holm(pkv_ps))
        # every cell has at least 29 of 30 above; the three 29/30 cells are all
        # at p = 0.02 and carry the largest sign p (29/30: p = 62 / 2**30)
        part = [(ds, tag, l, pk, T(ds, tag, l, "prophetkv", pk)["above"]) for ds, tag, l in cells for pk in P
                if T(ds, tag, l, "prophetkv", pk)["above"] != 30]
        self.assertEqual(len(part), 3)
        self.assertTrue(all(c[4] == 29 and c[3] == "0.02" for c in part))
        self.assertEqual({c[0] for c in part}, set(DS))
        n29 = part
        n29_desc = ", ".join(f"{c[0]} {c[1]} {c[2]}" for c in n29[:-1]) + f" and {n29[-1][0]} {n29[-1][1]} {n29[-1][2]}"
        self.assertEqual(n29_desc, "Musique 3B raw, WikiMQA 1.5B chat and WikiMQA 3B raw")
        for c in part:
            self.assertEqual(T(*c[:3], "prophetkv", c[3])["sign_p"], pkv_pmax)
        self.assertAlmostEqual(pkv_pmax, 62 / 2 ** 30, places=15)
        self.assertEqual(pkv_holm_max, 3 * pkv_pmax)
        all30 = {pk: sum(1 for ds, tag, l in cells if T(ds, tag, l, "prophetkv", pk)["above"] == 30) for pk in P}
        self.assertEqual(all30, {"0.02": 9, "0.05": 12, "0.1": 12, "0.2": 12})
        self.assertEqual(sum(all30.values()), 45)

        # p-curve shape on the second sample
        rises = {(ds, tag, l): T(ds, tag, l, "prophetkv", "0.05")["mean"] - T(ds, tag, l, "prophetkv", "0.02")["mean"]
                 for ds, tag, l in cells}
        self.assertTrue(all(v > 0 for v in rises.values()))
        self.assertEqual((f"{min(rises.values()):.3f}", f"{max(rises.values()):.3f}"), ("0.004", "0.068"))
        peak = {k: P[max(range(4), key=lambda i: T(*k, "prophetkv", P[i])["mean"])] for k in cells}
        peak_counts = {pk: sum(1 for k in cells if peak[k] == pk) for pk in P}
        self.assertEqual(peak_counts, {"0.02": 0, "0.05": 7, "0.1": 3, "0.2": 2})
        peak_02 = [k for k in cells if peak[k] == "0.2"]
        self.assertEqual(peak_02, [("Musique", "3B", "raw"), ("WikiMQA", "3B", "raw")])
        for k in peak_02:
            v = [T(*k, "prophetkv", pk)["mean"] for pk in P]
            self.assertTrue(all(v[i] < v[i + 1] for i in range(3)))
        drops = [T(ds, tag, l, "prophetkv", "0.2")["mean"]
                 - max(T(ds, tag, l, "prophetkv", pk)["mean"] for pk in P) for ds, tag, l in cells]
        neg_d = [d for d in drops if d < 0]
        self.assertEqual(len(neg_d), 10)
        self.assertEqual((f"{min(-d for d in neg_d):.3f}", f"{max(-d for d in neg_d):.3f}"), ("0.010", "0.082"))

        def fourmean(tbl, pk, rule, tag):
            return sum(tbl(ds, tag, l, rule, pk)["mean"] for ds in DS for l in L) / 4.0

        def rng(tbl, pk, rule, tag):
            v = [tbl(ds, tag, l, rule, pk)["mean"] for ds in DS for l in L]
            return min(v), max(v)

        pkv_means = {pk: [fourmean(T, pk, "prophetkv", t) for t in M] for pk in P}
        pkv_ranges = {(pk, t): rng(T, pk, "prophetkv", t) for pk in P for t in M}
        pri_pkv_means = {pk: [fourmean(TP, pk, "prophetkv", t) for t in M] for pk in P}
        self.assertEqual([f"{pkv_means[pk][i]:.3f}" for pk in P for i in range(3)],
                         ["0.739", "0.606", "0.560", "0.750", "0.645", "0.616",
                          "0.727", "0.650", "0.623", "0.681", "0.633", "0.618"])
        for pk in P:
            self.assertTrue(pkv_means[pk][0] > pkv_means[pk][1] > pkv_means[pk][2])
        for pk in P:
            self.assertGreater(pkv_ranges[(pk, "0.5B")][0], pkv_ranges[(pk, "1.5B")][1])
        d3 = {}
        for pk in P:
            a = pkv_ranges[(pk, "1.5B")][0]
            b = pkv_ranges[(pk, "3B")][1]
            d3[pk] = (a, b, a > b)
        self.assertTrue(all(d3[pk][2] for pk in ("0.02", "0.05", "0.1")))
        self.assertFalse(d3["0.2"][2])
        d3p = {}
        for pk in P:
            a = rng(TP, pk, "prophetkv", "1.5B")[0]
            b = rng(TP, pk, "prophetkv", "3B")[1]
            d3p[pk] = (a, b, a - b)
        self.assertEqual(f"{d3p['0.02'][2]:.4f}", "0.0001")
        self.assertGreater(d3p["0.05"][2], 0)

        cb_means = {pk: [fourmean(T, pk, "cacheblend", t) for t in M] for pk in P}
        pri_cb_means = {pk: [fourmean(TP, pk, "cacheblend", t) for t in M] for pk in P}
        cb_ranges = {(pk, t): rng(T, pk, "cacheblend", t) for pk in P for t in M}
        self.assertEqual([f"{cb_means[pk][i]:.3f}" for pk in P for i in range(3)],
                         ["0.499", "0.499", "0.522", "0.511", "0.521", "0.543",
                          "0.527", "0.541", "0.563", "0.547", "0.563", "0.581"])
        cb_inc = sum(1 for ds, tag, l in cells
                     if all(T(ds, tag, l, "cacheblend", P[i])["mean"] < T(ds, tag, l, "cacheblend", P[i + 1])["mean"]
                            for i in range(3)))
        self.assertEqual(cb_inc, 12)
        for pk in P:
            self.assertGreater(cb_ranges[(pk, "3B")][0], cb_ranges[(pk, "0.5B")][1])
            self.assertGreater(cb_ranges[(pk, "3B")][0], cb_ranges[(pk, "1.5B")][1])
        cb_sig = {pk: sum(1 for ds, tag, l in cells if T(ds, tag, l, "cacheblend", pk)["sign_p"] < 0.05) for pk in P}
        self.assertEqual(cb_sig, {"0.02": 3, "0.05": 10, "0.1": 12, "0.2": 12})
        cb_maxp = {pk: max(T(ds, tag, l, "cacheblend", pk)["sign_p"] for ds, tag, l in cells) for pk in P}
        cb_above_min = {pk: min(T(ds, tag, l, "cacheblend", pk)["above"] for ds, tag, l in cells) for pk in P}
        cb_above_max = {pk: max(T(ds, tag, l, "cacheblend", pk)["above"] for ds, tag, l in cells) for pk in P}
        cb_all30 = {pk: sum(1 for ds, tag, l in cells if T(ds, tag, l, "cacheblend", pk)["above"] == 30) for pk in P}
        self.assertEqual(cb_all30, {"0.02": 0, "0.05": 2, "0.1": 6, "0.2": 8})
        pri_cb_all30 = {pk: sum(1 for ds, tag, l in cells
                                if TP(ds, tag, l, "cacheblend", pk)["above"] == 30) for pk in P}
        self.assertEqual(pri_cb_all30["0.2"], 12)
        sig02 = [(ds, tag, l) for ds, tag, l in cells if T(ds, tag, l, "cacheblend", "0.02")["sign_p"] < 0.05]
        self.assertEqual(len(sig02), 3)
        sig02_tags = " and ".join(t for t in M if any(tag == t for _, tag, _ in sig02))
        self.assertEqual(sig02_tags, "3B")
        cb02_other = (min(cb_ranges[("0.02", "0.5B")][0], cb_ranges[("0.02", "1.5B")][0]),
                      max(cb_ranges[("0.02", "0.5B")][1], cb_ranges[("0.02", "1.5B")][1]))

        gaps = {pk: {k: T(*k, "prophetkv", pk)["mean"] - T(*k, "cacheblend", pk)["mean"] for k in cells} for pk in P}
        self.assertTrue(all(g > 0 for pk in P for g in gaps[pk].values()))
        gap02_3b_raw = {ds: gaps["0.02"][(ds, "3B", "raw")] for ds in DS}

        # per-model means, second sample minus first sample
        pkv_diff = [pkv_means[pk][i] - pri_pkv_means[pk][i] for pk in P for i in range(3)]
        cb_diff = [cb_means[pk][i] - pri_cb_means[pk][i] for pk in P for i in range(3)]
        cb_diff_by_tag = {t: [cb_means[pk][i] - pri_cb_means[pk][i] for pk in P] for i, t in enumerate(M)}
        self.assertTrue(all(d > 0 for d in pkv_diff))
        self.assertEqual((f"{min(pkv_diff):.3f}", f"{max(pkv_diff):.3f}"), ("0.007", "0.013"))
        self.assertTrue(all(d < 0 for d in cb_diff_by_tag["0.5B"] + cb_diff_by_tag["3B"]))
        self.assertTrue(all(d > 0 for d in cb_diff_by_tag["1.5B"]))
        cb_lo = min(-d for d in cb_diff_by_tag["0.5B"] + cb_diff_by_tag["3B"])
        cb_hi = max(-d for d in cb_diff_by_tag["0.5B"] + cb_diff_by_tag["3B"])
        cell_diff_pkv = [T(ds, tag, l, "prophetkv", pk)["mean"] - TP(ds, tag, l, "prophetkv", pk)["mean"]
                         for ds, tag, l in cells for pk in P]
        self.assertEqual(sum(1 for d in cell_diff_pkv if d > 0), 40)

        cr = {}
        for ds in DS:
            ex = data[ds]["models"]["0.5B"]["examples"]
            cr[ds] = (min(e["C"] for e in ex), max(e["C"] for e in ex),
                      min(e["Q"] for e in ex), max(e["Q"] for e in ex))
        self.assertEqual(cr["Musique"], (5489, 6763, 16, 61))
        self.assertEqual(cr["WikiMQA"], (5675, 7020, 16, 60))

        heading = ("**Position bias on a second sample (examples 30–59): the p-curve directions replicate, "
                   "with ProphetKV's per-model means 0.007–0.013 higher than on the first sample**")
        self.assertEqual(norm.count(heading), 1)
        body = ("(`bench/mask_position.py --models Qwen/Qwen2.5-0.5B-Instruct,Qwen/Qwen2.5-1.5B-Instruct,"
                "Qwen/Qwen2.5-3B-Instruct --dataset ../ref/cacheblend-ref/inputs/musique_s.json --n 30 --start 30 --p "
                "0.02,0.05,0.1,0.2 --layouts raw,chat --out bench/results/mask_position_musique_ex30_n30_p4.json` and the "
                "same with `--dataset ../ref/cacheblend-ref/inputs/wikimqa_s.json --out "
                "bench/results/mask_position_wikimqa_ex30_n30_p4.json`; the probe, models, layouts and p of the p-curve "
                "section on the next 30 consecutive examples of each dataset, indices 30–59, none shared with examples "
                "0–29). Per cell the sign test compares rel_pos with the example's own `uniform_rel_pos` as in the p-curve "
                "section (exact two-sided, `bench.stats.sign_test`; no ties).")
        self.assertIn(heading + " " + body, norm)
        self.assertEqual(norm.count("ProphetKV mean relative selected position on the second sample (uniform 0.500), 30 examples per cell:"), 1)
        self.assertEqual(norm.count("CacheBlend mean relative selected position on the second sample (uniform 0.500), 30 examples per cell:"), 1)

        b1 = (
            f"ProphetKV is late in all 48 cells on the second sample too: rel_pos {pkv_min:.3f}–{pkv_max:.3f} (lowest "
            f"{mincell[0]} {mincell[1]} {mincell[2]} at p = {mincell[3]}, {pkv_min:.4f}; highest {maxcell[0]} {maxcell[1]} "
            f"{maxcell[2]} at p = {maxcell[3]}, {pkv_max:.4f}), sign p ≤ {sci(pkv_pmax)} in every cell (largest the "
            f"three 29/30 cells, all at p = 0.02: {n29_desc}; Holm over the 48 cells leaves the largest adjusted p at "
            f"{sci(pkv_holm_max)}). All 30 examples lie above the expectation in {sum(all30.values())} of the 48 cells "
            f"({all30['0.02']} of 12 at p = 0.02, and 12 of 12 at each of p = 0.05, 0.1 and 0.2); the other three have 29/30.")
        self.assertIn(b1, norm)
        b2 = (
            f"The p-curve shape repeats: rel_pos rises from p = 0.02 to p = 0.05 in all 12 cells (+{min(rises.values()):.3f} "
            f"to +{max(rises.values()):.3f}), the cell maximum sits at p = 0.05 ({peak_counts['0.05']} cells), 0.1 "
            f"({peak_counts['0.1']} cells) or 0.2 ({peak_counts['0.2']} cells: " + " and ".join(f"{k[0]} {k[1]} {k[2]}" for k in peak_02)
            + f", which rise at every step; no cell peaks at p = 0.02), and rel_pos falls from that maximum to p = 0.2 in "
            f"{len(neg_d)} of 12 cells (by {min(-d for d in neg_d):.3f} to {max(-d for d in neg_d):.3f}). Per-model means at "
            f"p = 0.02 / 0.05 / 0.1 / 0.2 (mean of the four cells): 0.5B "
            f"{pkv_means['0.02'][0]:.3f} / {pkv_means['0.05'][0]:.3f} / {pkv_means['0.1'][0]:.3f} / {pkv_means['0.2'][0]:.3f}; "
            f"1.5B {pkv_means['0.02'][1]:.3f} / {pkv_means['0.05'][1]:.3f} / {pkv_means['0.1'][1]:.3f} / {pkv_means['0.2'][1]:.3f}; "
            f"3B {pkv_means['0.02'][2]:.3f} / {pkv_means['0.05'][2]:.3f} / {pkv_means['0.1'][2]:.3f} / {pkv_means['0.2'][2]:.3f}: "
            f"the peak is at p = 0.05 for 0.5B and at p = 0.1 for 1.5B and 3B, as in the first sample.")
        self.assertIn(b2, norm)
        b3 = (
            f"Model size at each p: the per-model mean order 0.5B > 1.5B > 3B holds at all four p, and the 0.5B range lies "
            f"above the 1.5B range at every p ({pkv_ranges[('0.02', '0.5B')][0]:.3f}–{pkv_ranges[('0.02', '0.5B')][1]:.3f} "
            f"against {pkv_ranges[('0.02', '1.5B')][0]:.3f}–{pkv_ranges[('0.02', '1.5B')][1]:.3f} at p = 0.02). The 1.5B and 3B "
            f"ranges are disjoint at p = 0.02, 0.05 and 0.1 (1.5B bottom {d3['0.02'][0]:.4f}, {d3['0.05'][0]:.4f} and "
            f"{d3['0.1'][0]:.4f} against 3B top {d3['0.02'][1]:.4f}, {d3['0.05'][1]:.4f} and {d3['0.1'][1]:.4f}) and overlap "
            f"slightly at p = 0.2 ({d3['0.2'][0]:.4f} against {d3['0.2'][1]:.4f}); the first sample was disjoint at p = 0.05 "
            f"and by only {d3p['0.02'][2]:.4f} at p = 0.02.")
        self.assertIn(b3, norm)
        b4 = (
            f"CacheBlend's rel_pos rises monotonically with p in all {cb_inc} cells and its 3B range lies above both others at "
            f"every p ({cb_ranges[('0.02', '3B')][0]:.3f}–{cb_ranges[('0.02', '3B')][1]:.3f} against {cb02_other[0]:.3f}–"
            f"{cb02_other[1]:.3f} at p = 0.02). Per-model means at p = 0.02 / 0.05 / 0.1 / 0.2 (0.5B / 1.5B / 3B): "
            f"{cb_means['0.02'][0]:.3f} / {cb_means['0.02'][1]:.3f} / {cb_means['0.02'][2]:.3f}, {cb_means['0.05'][0]:.3f} / "
            f"{cb_means['0.05'][1]:.3f} / {cb_means['0.05'][2]:.3f}, {cb_means['0.1'][0]:.3f} / {cb_means['0.1'][1]:.3f} / "
            f"{cb_means['0.1'][2]:.3f}, {cb_means['0.2'][0]:.3f} / {cb_means['0.2'][1]:.3f} / {cb_means['0.2'][2]:.3f}. The sign "
            f"test reaches p < 0.05 in {cb_sig['0.02']} of 12 cells at p = 0.02 (all at {sig02_tags}), {cb_sig['0.05']} of 12 at "
            f"p = 0.05 (largest p {cb_maxp['0.05']:.2f}), 12 of 12 at p = 0.1 (largest p {sci(cb_maxp['0.1'])}; "
            f"{cb_above_min['0.1']}–{cb_above_max['0.1']} of 30 examples above) and 12 of 12 at p = 0.2 (largest p "
            f"{sci(cb_maxp['0.2'])}; {cb_above_min['0.2']}–{cb_above_max['0.2']} above; {cb_all30['0.2']} cells all 30/30 "
            f"against {pri_cb_all30['0.2']} in the first sample).")
        self.assertIn(b4, norm)
        b5 = (
            f"ProphetKV's set is later than CacheBlend's in all 48 cells: the within-cell gap is {min(gaps['0.02'].values()):.3f}–"
            f"{max(gaps['0.02'].values()):.3f} at p = 0.02 (the two 3B raw cells, effectively tied at 0.007 and 0.001 in the "
            f"first sample, are {gap02_3b_raw['Musique']:.4f} and {gap02_3b_raw['WikiMQA']:.4f} here), "
            f"{min(gaps['0.05'].values()):.3f}–{max(gaps['0.05'].values()):.3f} at p = 0.05, "
            f"{min(gaps['0.1'].values()):.3f}–{max(gaps['0.1'].values()):.3f} at p = 0.1 and "
            f"{min(gaps['0.2'].values()):.3f}–{max(gaps['0.2'].values()):.3f} at p = 0.2.")
        self.assertIn(b5, norm)
        b6 = (
            f"Sample-to-sample shift: ProphetKV's 12 per-model means (model × p) are all higher than on examples 0–29, by "
            f"{min(pkv_diff):.3f} to {max(pkv_diff):.3f} (e.g. 0.5B at p = 0.05: {pkv_means['0.05'][0]:.3f} against "
            f"{pri_pkv_means['0.05'][0]:.3f}; 0.5B at p = 0.2: {pkv_means['0.2'][0]:.3f} against {pri_pkv_means['0.2'][0]:.3f}), "
            f"and {sum(1 for d in cell_diff_pkv if d > 0)} of 48 cell means are higher (by up to {max(cell_diff_pkv):.3f}; the "
            f"other {sum(1 for d in cell_diff_pkv if d <= 0)} are lower by up to {-min(cell_diff_pkv):.3f}). CacheBlend's "
            f"per-model means differ by {pm(min(cb_diff))} to {pm(max(cb_diff))}: lower at 0.5B and 3B at all four p (by "
            f"{cb_lo:.3f} to {cb_hi:.3f}) and higher at 1.5B at all four p (by {min(cb_diff_by_tag['1.5B']):.4f} to "
            f"{max(cb_diff_by_tag['1.5B']):.3f}).")
        self.assertIn(b6, norm)
        b7 = (
            f"Scope: 30 consecutive examples per cell (Musique 30–59; WikiMQA 30–59; none shared with the 0–29 first "
            f"sample; not a random sample), one GPU, deterministic selections (no timing recorded); the sign tests treat "
            f"examples as independent, and the 30 examples are shared across p within a cell, so the cells are not "
            f"independent either; C varies {cr['Musique'][0]:,}–{cr['Musique'][1]:,} (Musique) and "
            f"{cr['WikiMQA'][0]:,}–{cr['WikiMQA'][1]:,} (WikiMQA), Q {cr['Musique'][2]}–{cr['Musique'][3]} and "
            f"{cr['WikiMQA'][2]}–{cr['WikiMQA'][3]}; the uniform expectation is each example's exact (C − 1) / (2 C) "
            f"(0.4999 at these C; stored to 6 dp, the value compared); rel_pos says nothing by itself about answer quality; "
            f"same checkpoints and GPU as the first sample, so this repeats the probe on new examples, not a new engine.")
        self.assertIn(b7, norm)
        rp2 = (
            f"On the next 30 examples of each dataset (indices 30–59; `mask_position_musique_ex30_n30_p4.json`, "
            f"`mask_position_wikimqa_ex30_n30_p4.json`) the same probe gives the same directions: ProphetKV is late in all "
            f"48 cells ({pkv_min:.3f}–{pkv_max:.3f}, sign p < 0.001), its per-model means "
            f"{pkv_means['0.02'][0]:.3f} / {pkv_means['0.05'][0]:.3f} / {pkv_means['0.1'][0]:.3f} / {pkv_means['0.2'][0]:.3f} "
            f"(0.5B), {pkv_means['0.02'][1]:.3f} / {pkv_means['0.05'][1]:.3f} / {pkv_means['0.1'][1]:.3f} / "
            f"{pkv_means['0.2'][1]:.3f} (1.5B) and {pkv_means['0.02'][2]:.3f} / {pkv_means['0.05'][2]:.3f} / "
            f"{pkv_means['0.1'][2]:.3f} / {pkv_means['0.2'][2]:.3f} (3B) are {min(pkv_diff):.3f}–{max(pkv_diff):.3f} above "
            f"those of examples 0–29 and peak at p = 0.05 (0.5B) and p = 0.1 (1.5B, 3B), CacheBlend's rel_pos rises "
            f"monotonically in all 12 cells with 3B latest at every p, and ProphetKV is later than CacheBlend in all 48 cells.")
        self.assertIn(rp2, readme)

    def test_mask_position_paired_steps_match_json(self):
        """Paired p-curve steps over the pooled samples (examples 0–59):
        metadata, every pooled and by-file comparison recomputed from the
        source probes, the Holm family, tables, bullets, README sentence."""
        from bench.stats import compare, holm
        text = (ROOT / "docs" / "FINDINGS.md").read_text()
        norm = " ".join(text.split())
        self.assertNotIn("* * ", text)
        readme = " ".join((ROOT / "README.md").read_text().split())
        M = ["0.5B", "1.5B", "3B"]
        L = ["raw", "chat"]
        P = ["0.02", "0.05", "0.1", "0.2"]
        RULES = ["prophetkv", "cacheblend"]
        DS = ["Musique", "WikiMQA"]
        PAIRS = ["0.02>0.05", "0.05>0.1", "0.1>0.2"]
        d = _load("mask_position_rise_paired.json")
        self.assertEqual(d["tool"], "bench/mask_position_paired.py")
        self.assertEqual(d["pairs"], PAIRS)
        self.assertEqual((d["n_boot"], d["seed"]), (2000, 0))
        self.assertEqual(d["models"], {"0.5B": "Qwen/Qwen2.5-0.5B-Instruct",
                                       "1.5B": "Qwen/Qwen2.5-1.5B-Instruct",
                                       "3B": "Qwen/Qwen2.5-3B-Instruct"})
        self.assertEqual(list(d["datasets"]), DS)
        pooled_level = {}
        for label, key in (("Musique", "musique"), ("WikiMQA", "wikimqa")):
            ds = d["datasets"][label]
            self.assertEqual((ds["n"], ds["start"], ds["layouts"], ds["rules"]),
                             (60, 0, ["raw", "chat"], ["prophetkv", "cacheblend"]))
            self.assertEqual(ds["dataset"], "../ref/cacheblend-ref/inputs/musique_s.json"
                             if label == "Musique" else "../ref/cacheblend-ref/inputs/wikimqa_s.json")
            want = [f"bench/results/mask_position_{key}_n30_p4.json",
                    f"bench/results/mask_position_{key}_ex30_n30_p4.json"]
            self.assertEqual([f["path"] for f in ds["files"]], want)
            self.assertEqual([(f["n"], f["start"], f["indices"]) for f in ds["files"]],
                             [(30, 0, list(range(30))), (30, 30, list(range(30, 60)))])
            docs = [_load(f"mask_position_{key}_n30_p4.json"), _load(f"mask_position_{key}_ex30_n30_p4.json")]
            for fi, doc in enumerate(docs):
                self.assertEqual(doc["tool"], "bench/mask_position.py")
                self.assertEqual((doc["n"], doc["start"], doc["check_layer"], doc["p"], doc["layouts"], doc["rules"]),
                                 (30, 30 * fi, 1, [0.02, 0.05, 0.1, 0.2], ["raw", "chat"], ["prophetkv", "cacheblend"]))
                self.assertEqual((doc["torch"], doc["gpu"]),
                                 ("2.12.1+cu130", "NVIDIA GeForce RTX 5080 Laptop GPU"))
                self.assertEqual(doc["dataset"], ds["dataset"])
                for tag in M:
                    self.assertEqual(doc["models"][tag]["model"], f"Qwen/Qwen2.5-{tag}-Instruct")
            for tag in M:
                merged = {}
                for doc in docs:
                    for e in doc["models"][tag]["examples"]:
                        k = (e["layout"], e["index"])
                        self.assertNotIn(k, merged)
                        merged[k] = e
                self.assertEqual(len(merged), 120)
                self.assertEqual(sorted({i for (_, i) in merged}), list(range(60)))
                for layout in L:
                    for pk in P:
                        vals = [merged[(layout, i)]["picks"]["prophetkv"][pk]["rel_pos"] for i in range(60)]
                        pooled_level[(label, tag, layout, pk)] = sum(vals) / 60.0
                    for rule in RULES:
                        for pk in PAIRS:
                            p1, p2 = pk.split(">")
                            a = [merged[(layout, i)]["picks"][rule][p1]["rel_pos"] for i in range(60)]
                            b = [merged[(layout, i)]["picks"][rule][p2]["rel_pos"] for i in range(60)]
                            c = compare(b, a, n_boot=2000, seed=0)
                            cell = ds["cells"][tag][layout][rule][pk]
                            pooled = cell["pooled"]
                            for k in ("mean", "se", "t", "p", "ci_low", "ci_high", "sign_p"):
                                self.assertAlmostEqual(pooled[k], c[k], places=12,
                                                       msg=(label, tag, layout, rule, pk, k))
                            for k in ("n", "wins", "losses", "ties"):
                                self.assertEqual(pooled[k], c[k])
                            self.assertEqual(pooled["n"], 60)
                            for fi, (lo, hi) in enumerate(((0, 30), (30, 60))):
                                c2 = compare(b[lo:hi], a[lo:hi], n_boot=2000, seed=0)
                                bf = cell["by_file"][fi]
                                self.assertEqual(bf["path"], want[fi])
                                self.assertEqual(bf["indices"], list(range(lo, hi)))
                                for k in ("mean", "se", "t", "p", "ci_low", "ci_high", "sign_p"):
                                    self.assertAlmostEqual(bf[k], c2[k], places=12,
                                                           msg=(label, tag, layout, rule, pk, fi, k))
                                for k in ("n", "wins", "losses", "ties"):
                                    self.assertEqual(bf[k], c2[k])
        for rule in RULES:
            for pk in PAIRS:
                keys = [(l, t, ly) for l in DS for t in M for ly in L]
                ps = [d["datasets"][l]["cells"][t][ly][rule][pk]["pooled"]["p"] for l, t, ly in keys]
                got = [d["datasets"][l]["cells"][t][ly][rule][pk]["pooled"]["holm_p"] for l, t, ly in keys]
                self.assertEqual(got, holm(ps))

        cells = [(ds, tag, l) for ds in DS for tag in M for l in L]

        def C(ds, tag, l, rule, pk):
            return d["datasets"][ds]["cells"][tag][l][rule][pk]["pooled"]

        def BF(ds, tag, l, rule, pk, fi):
            return d["datasets"][ds]["cells"][tag][l][rule][pk]["by_file"][fi]

        def fp3(p):
            return "<0.001" if p < 0.001 else f"{p:.3f}"

        def fp2g(p):
            return "<0.001" if p < 0.001 else f"{p:.2g}"

        def sg(x, nd=4):
            return f"{x:+.{nd}f}".replace("-", "\u2212")

        def tt(t):
            return f"{t:+.2f}".replace("-", "\u2212")

        # literal pins (round once from the stored floats)
        pkv01 = [(k, C(*k, "prophetkv", "0.02>0.05")) for k in cells]
        self.assertEqual(sum(1 for _, c in pkv01 if c["mean"] > 0), 12)
        self.assertEqual(sum(1 for _, c in pkv01 if c["p"] < 0.05), 10)
        self.assertEqual({k for k, c in pkv01 if c["p"] >= 0.05},
                         {("Musique", "0.5B", "chat"), ("WikiMQA", "0.5B", "chat")})
        self.assertEqual(f"{C('WikiMQA', '0.5B', 'raw', 'prophetkv', '0.02>0.05')['holm_p']:.3g}", "0.000375")
        self.assertEqual(f"{C('Musique', '0.5B', 'chat', 'prophetkv', '0.02>0.05')['p']:.3f}", "0.210")
        self.assertEqual(f"{C('WikiMQA', '0.5B', 'chat', 'prophetkv', '0.02>0.05')['p']:.3f}", "0.516")
        peak = {k: P[max(range(4), key=lambda i: pooled_level[(*k, P[i])])] for k in cells}
        peak_counts = {pk: sum(1 for k in cells if peak[k] == pk) for pk in P}
        self.assertEqual(peak_counts, {"0.02": 0, "0.05": 8, "0.1": 3, "0.2": 1})
        exp_peak = {}
        for k in cells:
            ds_name, tag, lay = k
            if tag == "0.5B" or lay == "chat":
                exp_peak[k] = "0.05"
            elif tag == "1.5B":
                exp_peak[k] = "0.1"
            else:
                exp_peak[k] = "0.1" if ds_name == "Musique" else "0.2"
        self.assertEqual(peak, exp_peak)
        top2 = [k for k, _ in sorted(pkv01, key=lambda kc: -kc[1]["mean"])[:2]]
        self.assertEqual(set(top2), {("Musique", "3B", "raw"), ("WikiMQA", "3B", "raw")})

        head1 = ("| dataset | model | layout | Δ | SE | t | p | 95 % CI | W/L/T | sign p |\n"
                 "|---|---|---:|---:|---:|---:|---:|---|---:|---:|")
        # the 90-example section reuses these headers; count inside the 60-example section
        sec60 = text[text.index("**Paired tests of the p-curve steps over both samples"):
                     text.index("**Paired tests of the p-curve steps over all three samples")]
        self.assertEqual(sec60.count(head1), 1)
        for ds, tag, l in cells:
            c = C(ds, tag, l, "prophetkv", "0.02>0.05")
            row = (f"| {ds} | {tag} | {l} | {sg(c['mean'])} | {c['se']:.4f} | {tt(c['t'])} | {fp3(c['p'])} | "
                   f"[{sg(c['ci_low'])}, {sg(c['ci_high'])}] | {c['wins']}/{c['losses']}/{c['ties']} | {fp3(c['sign_p'])} |")
            self.assertEqual(text.count(row + "\n"), 1, row)
        head2 = ("| dataset | model | layout | PKV 0.02→0.05 | PKV 0.05→0.1 | PKV 0.1→0.2 | CB 0.02→0.05 | "
                 "CB 0.05→0.1 | CB 0.1→0.2 |\n|---|---|---:|---:|---:|---:|---:|---:|---:|")
        self.assertEqual(sec60.count(head2), 1)
        for ds, tag, l in cells:
            vals = []
            for rule in RULES:
                for pk in PAIRS:
                    c = C(ds, tag, l, rule, pk)
                    vals.append(f"{sg(c['mean'])} ({fp2g(c['p'])})")
            row = f"| {ds} | {tag} | {l} | " + " | ".join(vals) + " |"
            self.assertEqual(text.count(row + "\n"), 1, row)

        ns = [(k, c) for k, c in pkv01 if c["p"] >= 0.05]
        holm_sig = [k for k, c in pkv01 if c["holm_p"] < 0.05]
        self.assertEqual(len(holm_sig), 10)
        sign_sig = [k for k, c in pkv01 if c["sign_p"] < 0.05]
        self.assertEqual({k for k in sign_sig}, {k for k, c in pkv01 if c["p"] < 0.05})
        ns_desc = "; ".join(
            f"{k[0]} {k[1]} {k[2]} {sg(c['mean'])}, t {tt(c['t'])}, p {fp3(c['p'])}, {c['wins']}/{c['losses']}"
            for k, c in ns)
        ns_holm = {f"{k[0]} {k[1]} {k[2]}": c["holm_p"] for k, c in ns}
        ns_sign = {f"{k[0]} {k[1]} {k[2]}": c["sign_p"] for k, c in ns}
        sig_holm_max = max(c["holm_p"] for k, c in pkv01 if k in holm_sig)
        sig_holm_cell = max(((k, c) for k, c in pkv01 if k in holm_sig), key=lambda kc: kc[1]["holm_p"])
        self.assertEqual(sig_holm_cell[0], ("WikiMQA", "0.5B", "raw"))
        top_w = [(k, c) for k, c in pkv01 if c["wins"] >= 59]
        top_w_desc = ", ".join(f"{k[0]} {k[1]} {k[2]} ({c['wins']}/60)" for k, c in top_w)
        self.assertEqual(len(top_w), 4)
        same_sign = sum(1 for k in cells
                        if (BF(*k, "prophetkv", "0.02>0.05", 0)["mean"] > 0) == (BF(*k, "prophetkv", "0.02>0.05", 1)["mean"] > 0))
        flip = [k for k in cells
                if (BF(*k, "prophetkv", "0.02>0.05", 0)["mean"] > 0) != (BF(*k, "prophetkv", "0.02>0.05", 1)["mean"] > 0)]
        self.assertEqual((same_sign, flip), (11, [("WikiMQA", "0.5B", "chat")]))
        sig_ts = [(k, BF(*k, "prophetkv", "0.02>0.05", 0), BF(*k, "prophetkv", "0.02>0.05", 1)) for k in holm_sig]
        self.assertTrue(all(a["mean"] > 0 and b["mean"] > 0 for _, a, b in sig_ts))
        low_t_cells = [(k, a, b) for k, a, b in sig_ts if min(abs(a["t"]), abs(b["t"])) < 4.0]
        self.assertEqual([c[0] for c in low_t_cells], [("WikiMQA", "0.5B", "raw")])
        min_abs_t_both = min(min(abs(a["t"]), abs(b["t"])) for k, a, b in sig_ts if k != low_t_cells[0][0])
        min_abs_t_bound = math.floor(min_abs_t_both * 100) / 100
        self.assertEqual(f"{min_abs_t_bound:.2f}", "4.38")
        pkv12 = {k: C(*k, "prophetkv", "0.05>0.1") for k in cells}
        r12 = [k for k in cells if pkv12[k]["p"] < 0.05 and pkv12[k]["mean"] > 0]
        f12 = [k for k in cells if pkv12[k]["p"] < 0.05 and pkv12[k]["mean"] < 0]
        n12 = [k for k in cells if pkv12[k]["p"] >= 0.05]
        self.assertEqual((len(r12), len(f12), len(n12)), (4, 6, 2))
        self.assertEqual({k[1:] for k in r12}, {("1.5B", "raw"), ("3B", "raw")})
        self.assertEqual({k: peak[k] for k in r12},
                         {("Musique", "1.5B", "raw"): "0.1", ("WikiMQA", "1.5B", "raw"): "0.1",
                          ("Musique", "3B", "raw"): "0.1", ("WikiMQA", "3B", "raw"): "0.2"})
        self.assertEqual({k for k in cells if peak[k] == "0.1"},
                         {("Musique", "1.5B", "raw"), ("WikiMQA", "1.5B", "raw"), ("Musique", "3B", "raw")})
        pkv23 = {k: C(*k, "prophetkv", "0.1>0.2") for k in cells}
        f23 = [k for k in cells if pkv23[k]["p"] < 0.05 and pkv23[k]["mean"] < 0]
        r23 = [k for k in cells if pkv23[k]["p"] < 0.05 and pkv23[k]["mean"] > 0]
        n23 = [k for k in cells if pkv23[k]["p"] >= 0.05]
        self.assertEqual((len(f23), len(r23), len(n23)), (10, 1, 1))
        self.assertEqual(r23, [("WikiMQA", "3B", "raw")])
        self.assertEqual(n23, [("Musique", "3B", "raw")])
        f23_holm = [k for k in f23 if pkv23[k]["holm_p"] < 0.05]
        self.assertEqual(len(f23_holm), 10)
        cb_all = {pk: [C(*k, "cacheblend", pk) for k in cells] for pk in PAIRS}
        cb_hmax = {pk: max(c["holm_p"] for c in cb_all[pk]) for pk in PAIRS}
        self.assertLess(cb_hmax["0.05>0.1"], 0.001)
        self.assertLess(cb_hmax["0.1>0.2"], 0.001)
        cb02_bound = math.ceil(cb_hmax["0.02>0.05"] * 1e6) / 1e6
        self.assertEqual(f"{cb02_bound:.3g}", "0.000216")
        for pk in PAIRS:
            self.assertEqual(sum(1 for c in cb_all[pk] if c["p"] < 0.05), 12)
            self.assertEqual(sum(1 for c in cb_all[pk] if c["holm_p"] < 0.05), 12)
            self.assertEqual(sum(1 for k in cells
                                 if (BF(*k, "cacheblend", pk, 0)["mean"] > 0) == (BF(*k, "cacheblend", pk, 1)["mean"] > 0)), 12)

        heading = ("**Paired tests of the p-curve steps over both samples (60 examples per cell): ProphetKV's 0.02 → 0.05 "
                   "rise is significant in 10 of 12 cells (the two 0.5B chat cells are not), while CacheBlend rises at every "
                   "adjacent step in all 12**")
        self.assertEqual(norm.count(heading), 1)
        body = ("(`bench/mask_position_paired.py --models Qwen/Qwen2.5-0.5B-Instruct,Qwen/Qwen2.5-1.5B-Instruct,"
                "Qwen/Qwen2.5-3B-Instruct --samples "
                "Musique=bench/results/mask_position_musique_n30_p4.json,bench/results/mask_position_musique_ex30_n30_p4.json "
                "WikiMQA=bench/results/mask_position_wikimqa_n30_p4.json,bench/results/mask_position_wikimqa_ex30_n30_p4.json "
                "--out bench/results/mask_position_rise_paired.json`; CPU, reads the two stored samples of each dataset — "
                "examples 0–29 and 30–59, 60 per cell — and takes, per example, rel_pos(later p) − rel_pos(earlier p) on the "
                "same layout and rule. Per cell: mean Δ, SE, t, normal-approximation p, 95 % percentile bootstrap CI (2,000 "
                "resamples, seed 0), W/L/T and the exact sign-test p (`bench.stats.compare`); `holm_p` adjusts the pooled p "
                "over the 12 cells of the same (rule, step), both datasets and all models and layouts).")
        self.assertIn(heading + " " + body, norm)
        cap1 = "ProphetKV rise from p = 0.02 to p = 0.05, paired per example over both samples (60 examples per cell; Δ = rel_pos(0.05) − rel_pos(0.02)):"
        cap2 = "Adjacent steps, pooled over both samples (mean Δ over 60 examples, normal-approximation p in parentheses; PKV = ProphetKV, CB = CacheBlend):"
        self.assertEqual(norm.count(cap1), 1)
        self.assertEqual(norm.count(cap2), 1)

        ns_holm_txt = " and ".join(f"{v:.3g}" for v in ns_holm.values())
        min_d = min(c["mean"] for _, c in pkv01)
        max_d = max(c["mean"] for _, c in pkv01)
        b1 = (
            f"ProphetKV's rise from p = 0.02 to p = 0.05 over 60 examples is positive in all 12 cells (Δ {sg(min_d, 3)} to "
            f"{sg(max_d, 3)}) and significant (normal p < 0.05) in 10; the exceptions are 0.5B chat ({ns_desc}). Holm over the "
            f"12 cells keeps the 10 (adjusted p ≤ {sig_holm_max:.3g}; largest {sig_holm_cell[0][0]} {sig_holm_cell[0][1]} "
            f"{sig_holm_cell[0][2]}, p {sig_holm_cell[1]['p']:.3g} → {sig_holm_cell[1]['holm_p']:.3g}) and leaves the two 0.5B "
            f"chat cells at {ns_holm_txt}. The exact sign test agrees: p < 0.05 in the same 10 cells (the two failures have sign p "
            f"{ns_sign['Musique 0.5B chat']:.3f} and {ns_sign['WikiMQA 0.5B chat']:.3f}). The largest rises are at 3B raw "
            f"({sg(C('Musique', '3B', 'raw', 'prophetkv', '0.02>0.05')['mean'], 3)} Musique, "
            f"{sg(C('WikiMQA', '3B', 'raw', 'prophetkv', '0.02>0.05')['mean'], 3)} WikiMQA); 59 or more of the 60 examples rise "
            f"at {top_w_desc}.")
        self.assertIn(b1, norm)
        b2 = (
            f"The two 30-example samples point the same way in {same_sign} of 12 cells: per-sample Δ is positive in both everywhere "
            f"except {flip[0][0]} {flip[0][1]} {flip[0][2]} (primary {sg(BF(*flip[0], 'prophetkv', '0.02>0.05', 0)['mean'])}, "
            f"t {tt(BF(*flip[0], 'prophetkv', '0.02>0.05', 0)['t'])}; replication {sg(BF(*flip[0], 'prophetkv', '0.02>0.05', 1)['mean'])}, "
            f"t {tt(BF(*flip[0], 'prophetkv', '0.02>0.05', 1)['t'])}). In the 10 cells that are significant pooled, both samples' Δ is "
            f"positive with per-sample |t| ≥ {min_abs_t_bound:.2f} in 9, the exception {low_t_cells[0][0][0]} {low_t_cells[0][0][1]} "
            f"{low_t_cells[0][0][2]} (primary {sg(low_t_cells[0][1]['mean'])}, t {tt(low_t_cells[0][1]['t'])}; replication "
            f"{sg(low_t_cells[0][2]['mean'])}, t {tt(low_t_cells[0][2]['t'])}); Musique 0.5B chat is positive but small in both "
            f"({sg(BF('Musique', '0.5B', 'chat', 'prophetkv', '0.02>0.05', 0)['mean'])}, t {tt(BF('Musique', '0.5B', 'chat', 'prophetkv', '0.02>0.05', 0)['t'])}; "
            f"{sg(BF('Musique', '0.5B', 'chat', 'prophetkv', '0.02>0.05', 1)['mean'])}, t {tt(BF('Musique', '0.5B', 'chat', 'prophetkv', '0.02>0.05', 1)['t'])}).")
        self.assertIn(b2, norm)
        f05b = [k for k in f12 if k[1] == "0.5B"]
        m23 = pkv23[('Musique', '3B', 'raw')]
        w23 = pkv23[('WikiMQA', '3B', 'raw')]
        f23_tmin = min(abs(pkv23[k]['t']) for k in f23)
        b3 = (
            f"The rest of the ProphetKV ladder: 0.05 → 0.1 rises in the raw cells at 1.5B and 3B ({len(r12)} cells, "
            f"{sg(min(pkv12[k]['mean'] for k in r12), 3)} to {sg(max(pkv12[k]['mean'] for k in r12), 3)}, t "
            f"{tt(min(pkv12[k]['t'] for k in r12))} to {tt(max(pkv12[k]['t'] for k in r12))}; three of the four then peak at p = 0.1, "
            f"WikiMQA 3B raw keeps rising to 0.2) and "
            f"falls in the 0.5B cells ({len(f05b)} cells, {sg(min(pkv12[k]['mean'] for k in f05b), 3)} to "
            f"{sg(max(pkv12[k]['mean'] for k in f05b), 3)}, t ≤ {tt(max(pkv12[k]['t'] for k in f05b))}) and in 1.5B chat "
            f"(2 cells, {sg(pkv12[('Musique', '1.5B', 'chat')]['mean'], 3)} / {sg(pkv12[('WikiMQA', '1.5B', 'chat')]['mean'], 3)}, t "
            f"{tt(pkv12[('Musique', '1.5B', 'chat')]['t'])} / {tt(pkv12[('WikiMQA', '1.5B', 'chat')]['t'])}); 3B chat is flat between "
            f"0.05 and 0.1 ({sg(pkv12[('Musique', '3B', 'chat')]['mean'])} p {fp2g(pkv12[('Musique', '3B', 'chat')]['p'])}; "
            f"{sg(pkv12[('WikiMQA', '3B', 'chat')]['mean'])} p {fp2g(pkv12[('WikiMQA', '3B', 'chat')]['p'])}). Then 0.1 → 0.2 falls "
            f"in {len(f23)} of 12 cells (by {sg(min(-pkv23[k]['mean'] for k in f23), 3)[1:]} to {sg(max(-pkv23[k]['mean'] for k in f23), 3)[1:]}; "
            f"|t| ≥ {f23_tmin:.2f}; Holm < 0.05 in all {len(f23_holm)}), is flat at Musique 3B raw ({sg(m23['mean'])} p {fp2g(m23['p'])}) "
            f"and rises slightly at WikiMQA 3B raw ({sg(w23['mean'])} p {fp2g(w23['p'])}, Holm {w23['holm_p']:.3g}). On the pooled 60 "
            f"examples the cell peak sits at p = 0.05 in {peak_counts['0.05']} cells (0.5B, 1.5B chat, 3B chat, both datasets), p = 0.1 in "
            f"{peak_counts['0.1']} (both 1.5B raw; and Musique 3B raw, where p = 0.1 and 0.2 are level) and p = 0.2 in {peak_counts['0.2']} "
            f"(WikiMQA 3B raw).")
        self.assertIn(b3, norm)
        cb1 = cb_all['0.02>0.05']; cb2 = cb_all['0.05>0.1']; cb3 = cb_all['0.1>0.2']
        b4 = (
            f"CacheBlend rises at every adjacent step in all 12 cells: 0.02 → 0.05 by {sg(min(c['mean'] for c in cb1), 3)} to "
            f"{sg(max(c['mean'] for c in cb1), 3)} (Holm p ≤ {cb02_bound:.3g}), 0.05 → 0.1 by "
            f"{sg(min(c['mean'] for c in cb2), 3)} to {sg(max(c['mean'] for c in cb2), 3)} (Holm p < 0.001) and 0.1 → 0.2 by "
            f"{sg(min(c['mean'] for c in cb3), 3)} to {sg(max(c['mean'] for c in cb3), 3)} (Holm p < 0.001): p < 0.05 in all 36 "
            f"step-by-cell tests, Holm < 0.05 in all 36, and per-sample Δ has the same sign in both samples in 12 of 12 cells for "
            f"each step.")
        self.assertIn(b4, norm)
        b5 = (
            "Scope: the pooled sample is the 60 consecutive examples per cell (indices 0–59: the first sample 0–29 and the replication "
            "30–59; not a random sample), from one GPU and the same checkpoints; the paired difference is taken within the same example, "
            "layout and rule; the pooled SE and CI include any shift between the two samples; the p column is the normal-approximation "
            "p of `bench.stats.compare` (a t distribution with 59 df gives slightly larger p in the borderline cells; the exact sign p "
            "is reported beside it in the first table); the sign tests treat examples as independent, which consecutive examples may not be; Holm is "
            "applied within each (rule, step) over the 12 cells of both datasets, models and layouts, treating the 12 tests as "
            "independent though they share examples and layouts; rel_pos says nothing by itself about answer quality.")
        self.assertIn(b5, norm)
        rp3 = (
            f"In the paired test over both samples (`bench/mask_position_paired.py`, `mask_position_rise_paired.json`), ProphetKV's "
            f"rel_pos rise from p = 0.02 to 0.05 is positive in all 12 cells and significant in 10 (Holm 10; the two 0.5B chat cells "
            f"are not: normal p {fp2g(C('Musique', '0.5B', 'chat', 'prophetkv', '0.02>0.05')['p'])} and "
            f"{fp2g(C('WikiMQA', '0.5B', 'chat', 'prophetkv', '0.02>0.05')['p'])}), while CacheBlend rises at every adjacent step in all 12 cells "
            f"(36 of 36 tests, Holm < 0.05 in all).")
        self.assertIn(rp3, readme)

    def test_rstar_default_kernel_matches_json(self):
        """Break-even query count R* on the default kernel: metadata of the
        three same-session 0.5B pairs (six files, n = 1) and the three n = 3
        pairs, the R* tables recomputed from the stored mean_ms summaries,
        the reading bullets, the pre-switch qualifier and the README
        sentences."""
        from bench.timing import sample_stats
        from prophetkv.hf_engine import prefer_default_kernel
        from prophetkv.scoring import top_p_count
        text = (ROOT / "docs" / "FINDINGS.md").read_text()
        norm = " ".join(text.split())
        readme = " ".join((ROOT / "README.md").read_text().split())
        ids = {"0.5b": "Qwen/Qwen2.5-0.5B-Instruct", "1.5b": "Qwen/Qwen2.5-1.5B-Instruct",
               "3b": "Qwen/Qwen2.5-3B-Instruct"}
        disp = {"0.5b": "Qwen2.5-0.5B", "1.5b": "Qwen2.5-1.5B", "3b": "Qwen2.5-3B"}
        SHAPES = [(0, 6005, 45), (1, 5823, 41), (2, 5938, 42)]

        def check(name, tag, n, p, mask):
            d = _load(name)
            self.assertEqual((d["model"], d["n"], d["start"], d["warmups"], d["repeats"], d["p"],
                              d["masked_attention"], d["layout"], d["softmax_domain"], d["dataset"],
                              d["check_layer"], d["torch"], d["gpu"]),
                             (ids[tag], n, 0, 2, 20, p, mask, "raw", "context",
                              "../ref/cacheblend-ref/inputs/musique_s.json", 1, "2.12.1+cu130",
                              "NVIDIA GeForce RTX 5080 Laptop GPU"), name)
            self.assertEqual([(e["index"], e["C"], e["Q"]) for e in d["examples"]], SHAPES[:n], name)
            pooled = {"full": [], "cacheblend": [], "prophetkv": [], "chunks": []}
            for e in d["examples"]:
                for m in ("full", "cacheblend", "prophetkv"):
                    self.assertEqual(len(e["modes"][m]["samples_ms"]), 20, (name, m))
                    pooled[m] += e["modes"][m]["samples_ms"]
                self.assertEqual(len(e["chunks_samples_ms"]), 20, name)
                pooled["chunks"] += e["chunks_samples_ms"]
            for m, xs in pooled.items():
                self.assertEqual(len(xs), 20 * n)
                self.assertEqual(d["summary"][m]["mean_ms"], round(sample_stats(xs)["mean"], 2), (name, m))
            return d

        def rs(s, m):
            return s["chunks"]["mean_ms"] / (s["full"]["mean_ms"] - s[m]["mean_ms"])

        rows_n = {pk: top_p_count(6005, float(pk)) + 45 for pk in ("0.02", "0.05", "0.1")}
        self.assertEqual(rows_n, {"0.02": 165, "0.05": 345, "0.1": 645})
        # the current engine's auto takes the default kernel at p = 0.02 / 0.05 and cuDNN at p = 0.1:
        # the set-1 auto files (masked_attention "auto", cuDNN values) predate the switch
        self.assertEqual([prefer_default_kernel(14, 2, 64, rows_n[p]) for p in ("0.02", "0.05", "0.1")],
                         [True, True, False])
        rows2 = [top_p_count(C, 0.2) + Q for _, C, Q in SHAPES]
        self.assertEqual(rows2, [1246, 1205, 1229])
        # set 1: 0.5B, n = 1, same-session pairs: auto (cuDNN, before the switch) then default
        S1, S2, R = {}, {}, {}
        for p in ("0.02", "0.05", "0.1"):
            S1[p] = (check(f"timing_0.5b_n1_p{p}_auto.json", "0.5b", 1, float(p), "auto"),
                     check(f"timing_0.5b_n1_p{p}_default_attn.json", "0.5b", 1, float(p), "default"))
            for key, label, k in ((0, "cuDNN (`auto` before the switch)", "cuDNN"), (1, "default", "default")):
                s = S1[p][key]["summary"]
                for m in ("cacheblend", "prophetkv"):
                    R[(p, k, m)] = rs(s, m)
                row = (f"| {p} | {rows_n[p]} | {label} | {s['full']['mean_ms']:.2f} | "
                       f"{s['cacheblend']['mean_ms']:.2f} | {s['prophetkv']['mean_ms']:.2f} | "
                       f"{s['chunks']['mean_ms']:.2f} | {R[(p, k, 'cacheblend')]:.2f} | {R[(p, k, 'prophetkv')]:.2f} |")
                self.assertEqual(text.count(row + "\n"), 1, row)
        # set 2: p = 0.2, n = 3, cuDNN (auto) runs then default runs, separate sessions
        for tag, cud in (("0.5b", "timing_0.5b_n3_cudnn_r20.json"), ("1.5b", "timing_1.5b_n3_cudnn.json"),
                         ("3b", "timing_3b_n3_cudnn.json")):
            S2[tag] = (check(cud, tag, 3, 0.2, "auto"), check(f"timing_{tag}_n3_default_attn.json", tag, 3, 0.2, "default"))
            for key, label, k in ((0, "cuDNN", "cuDNN"), (1, "default", "default")):
                s = S2[tag][key]["summary"]
                for m in ("cacheblend", "prophetkv"):
                    R[(tag, k, m)] = rs(s, m)
                row = (f"| {disp[tag]} | {label} | {s['full']['mean_ms']:.2f} | {s['cacheblend']['mean_ms']:.2f} | "
                       f"{s['prophetkv']['mean_ms']:.2f} | {s['chunks']['mean_ms']:.2f} | "
                       f"{R[(tag, k, 'cacheblend')]:.2f} | {R[(tag, k, 'prophetkv')]:.2f} |")
                self.assertEqual(text.count(row + "\n"), 1, row)
        self.assertEqual(len(R), 24)

        def d(k, m):
            return R[(k, "default", m)] - R[(k, "cuDNN", m)]

        def pct(k, m):
            return (R[(k, "default", m)] / R[(k, "cuDNN", m)] - 1) * 100

        # signs: lower inside the switch (0.5B, R <= 400: p = 0.02, 0.05), higher outside
        for k in ("0.02", "0.05"):
            for m in ("cacheblend", "prophetkv"):
                self.assertLess(d(k, m), 0)
        for k in ("0.1", "0.5b", "1.5b", "3b"):
            for m in ("cacheblend", "prophetkv"):
                self.assertGreater(d(k, m), 0)
        # literal pins (rounded once from the recomputed R* floats)
        self.assertEqual((f"{R[('0.02', 'cuDNN', 'cacheblend')]:.4f}", f"{R[('0.02', 'cuDNN', 'prophetkv')]:.4f}"),
                         ("1.5406", "1.6512"))
        self.assertEqual((f"{R[('0.05', 'cuDNN', 'prophetkv')]:.4f}", f"{R[('0.05', 'default', 'prophetkv')]:.4f}"),
                         ("1.6606", "1.6552"))
        self.assertEqual([f"{abs(d(k, m)):.3f}" for k in ("0.02", "0.05") for m in ("cacheblend", "prophetkv")],
                         ["0.061", "0.074", "0.002", "0.005"])
        self.assertEqual([f"{d(k, m):+.3f}" for k in ("0.1", "0.5b", "1.5b", "3b") for m in ("cacheblend", "prophetkv")],
                         ["+0.056", "+0.055", "+0.373", "+0.469", "+0.200", "+0.236", "+0.196", "+0.219"])
        self.assertEqual([f"{pct(k, m):+.1f}" for k in ("0.02", "0.1", "0.5b", "1.5b", "3b") for m in ("cacheblend", "prophetkv")],
                         ["-4.0", "-4.5", "+3.5", "+3.0", "+19.0", "+21.4", "+12.6", "+14.2", "+12.7", "+13.6"])
        self.assertEqual([f"{pct('0.05', m):+.2f}" for m in ("cacheblend", "prophetkv")], ["-0.15", "-0.32"])

        def sg(x, nd=3):
            return f"{x:+.{nd}f}".replace("-", "\u2212")

        def pc(x, nd):
            return f"{x:+.{nd}f} %".replace("-", "\u2212")

        def r2(k, kk, m):
            return f"{R[(k, kk, m)]:.2f}"

        gain = max(abs(d(k, m)) for k in ("0.02", "0.05") for m in ("cacheblend", "prophetkv"))
        self.assertEqual((f"{gain:.4f}", f"{math.ceil(gain * 1000) / 1000:.3f}"), ("0.0744", "0.075"))
        b1 = (f"Inside the switch's region (0.5B head shape, R ≤ 400: p = 0.02 at R = 165 and p = 0.05 at R = 345) the "
              f"default kernel lowers the break-even by {abs(d('0.02', 'cacheblend')):.3f} queries for CacheBlend and "
              f"{abs(d('0.02', 'prophetkv')):.3f} for ProphetKV at p = 0.02 ({r2('0.02', 'cuDNN', 'cacheblend')} → "
              f"{r2('0.02', 'default', 'cacheblend')}, {r2('0.02', 'cuDNN', 'prophetkv')} → {r2('0.02', 'default', 'prophetkv')}; "
              f"{pc(pct('0.02', 'cacheblend'), 1)} / {pc(pct('0.02', 'prophetkv'), 1)}), and by "
              f"{abs(d('0.05', 'cacheblend')):.3f} / {abs(d('0.05', 'prophetkv')):.3f} at p = 0.05 "
              f"({r2('0.05', 'cuDNN', 'cacheblend')} → {r2('0.05', 'default', 'cacheblend')}; "
              f"{r2('0.05', 'cuDNN', 'prophetkv')} → {r2('0.05', 'default', 'prophetkv')} at two decimals, "
              f"{R[('0.05', 'cuDNN', 'prophetkv')]:.4f} → {R[('0.05', 'default', 'prophetkv')]:.4f}; "
              f"{pc(pct('0.05', 'cacheblend'), 2)} / {pc(pct('0.05', 'prophetkv'), 2)}). In break-even terms the switch's "
              f"gain is at most {math.ceil(gain * 1000) / 1000:.3f} queries.")
        self.assertIn(b1, norm)
        lo = min(d(t, m) for t in ("0.5b", "1.5b", "3b") for m in ("cacheblend", "prophetkv"))
        hi = max(d(t, m) for t in ("0.5b", "1.5b", "3b") for m in ("cacheblend", "prophetkv"))
        b2 = (f"Outside the switch the default kernel raises R*. At 0.5B p = 0.1 (R = 645, above the 400-row threshold, where "
              f"`auto` keeps cuDNN) by {abs(d('0.1', 'cacheblend')):.3f} / {abs(d('0.1', 'prophetkv')):.3f} queries "
              f"({r2('0.1', 'cuDNN', 'cacheblend')} → {r2('0.1', 'default', 'cacheblend')}, {r2('0.1', 'cuDNN', 'prophetkv')} → "
              f"{r2('0.1', 'default', 'prophetkv')}; {pc(pct('0.1', 'cacheblend'), 1)} / {pc(pct('0.1', 'prophetkv'), 1)}). At "
              f"p = 0.2 (n = 3, R = {min(rows2):,}–{max(rows2):,} rows) at every size: 0.5B {sg(d('0.5b', 'cacheblend'))} / {sg(d('0.5b', 'prophetkv'))} "
              f"({r2('0.5b', 'cuDNN', 'cacheblend')} → {r2('0.5b', 'default', 'cacheblend')}, {r2('0.5b', 'cuDNN', 'prophetkv')} → "
              f"{r2('0.5b', 'default', 'prophetkv')}; {pc(pct('0.5b', 'cacheblend'), 1)} / {pc(pct('0.5b', 'prophetkv'), 1)}), "
              f"1.5B {sg(d('1.5b', 'cacheblend'))} / {sg(d('1.5b', 'prophetkv'))} ({r2('1.5b', 'cuDNN', 'cacheblend')} → "
              f"{r2('1.5b', 'default', 'cacheblend')}, {r2('1.5b', 'cuDNN', 'prophetkv')} → {r2('1.5b', 'default', 'prophetkv')}; "
              f"{pc(pct('1.5b', 'cacheblend'), 1)} / {pc(pct('1.5b', 'prophetkv'), 1)}) and 3B {sg(d('3b', 'cacheblend'))} / "
              f"{sg(d('3b', 'prophetkv'))} ({r2('3b', 'cuDNN', 'cacheblend')} → {r2('3b', 'default', 'cacheblend')}, "
              f"{r2('3b', 'cuDNN', 'prophetkv')} → {r2('3b', 'default', 'prophetkv')}; {pc(pct('3b', 'cacheblend'), 1)} / "
              f"{pc(pct('3b', 'prophetkv'), 1)}) (CacheBlend / ProphetKV). So at the p = 0.2 shapes, which the switch excludes, "
              f"the default kernel would cost {lo:.2f}–{hi:.2f} queries of break-even, and at 0.5B p = 0.1 the R ≤ 400 row condition "
              f"leaves cuDNN in place where the default kernel would cost {abs(d('0.1', 'cacheblend')):.3f} / {abs(d('0.1', 'prophetkv')):.3f} queries.")
        self.assertIn(b2, norm)
        pw = {}
        for p in ("0.02", "0.05"):
            d0 = _load(f"timing_0.5b_n1_p{p}.json")
            self.assertEqual((d0["model"], d0["n"], d0["p"], d0["masked_attention"]),
                             ("Qwen/Qwen2.5-0.5B-Instruct", 1, float(p), "auto"))
            self.assertEqual((d0["examples"][0]["index"], d0["examples"][0]["C"], d0["examples"][0]["Q"]), (0, 6005, 45))
            pw[p] = d0["summary"]
        b3 = ("Relation to the R* rows of the p-sweep tables above: those were timed with cuDNN, the kernel `auto` took before "
              "the row-adaptive switch (and still takes at 1.5B / 3B and at 0.5B R > 400). The switch changes only the 0.5B "
              f"p = 0.02 and p = 0.05 shapes (R = 165 and 345 ≤ 400); the same-session pairs there put the default-kernel R* "
              f"lower by {abs(d('0.02', 'cacheblend')):.3f} / {abs(d('0.02', 'prophetkv')):.3f} and "
              f"{abs(d('0.05', 'cacheblend')):.3f} / {abs(d('0.05', 'prophetkv')):.3f} queries (CacheBlend / ProphetKV). Those "
              f"p-sweep rows' absolute values ({rs(pw['0.02'], 'cacheblend'):.2f} / {rs(pw['0.02'], 'prophetkv'):.2f} at 0.5B p = 0.02, "
              f"{rs(pw['0.05'], 'cacheblend'):.2f} / {rs(pw['0.05'], 'prophetkv'):.2f} at p = 0.05) come from a different session and one "
              "cuDNN run per p; the within-pair differences here are the quantity the switch changes. Every other p-sweep row "
              "(0.5B p ≥ 0.1, all 1.5B and 3B rows) is unaffected.")
        self.assertIn(b3, norm)
        self.assertEqual((f"{rs(pw['0.02'], 'cacheblend'):.2f}", f"{rs(pw['0.02'], 'prophetkv'):.2f}",
                          f"{rs(pw['0.05'], 'cacheblend'):.2f}", f"{rs(pw['0.05'], 'prophetkv'):.2f}"),
                         ("1.55", "1.66", "1.59", "1.71"))
        rmin = min(R.items(), key=lambda kv: kv[1])
        rmax = max(R.items(), key=lambda kv: kv[1])
        self.assertEqual((rmin[0], rmax[0]), (("0.02", "default", "cacheblend"), ("0.5b", "default", "prophetkv")))
        ad = [abs(d(k, m)) for k in ("0.02", "0.05", "0.1", "0.5b", "1.5b", "3b") for m in ("cacheblend", "prophetkv")]
        ap = [abs(pct(k, m)) for k in ("0.02", "0.05", "0.1", "0.5b", "1.5b", "3b") for m in ("cacheblend", "prophetkv")]
        b4 = (f"Across the 24 R* values of the two tables the range is {rmin[1]:.2f} (CacheBlend, 0.5B p = 0.02 on the default "
              f"kernel) to {rmax[1]:.2f} queries (ProphetKV, 0.5B p = 0.2 on the default kernel): the one-time chunk prefill pays "
              f"back within three queries per document set at every shape in these two tables. The kernel choice moves R* by "
              f"{min(ad):.3f}–{max(ad):.3f} queries ({min(ap):.2f}–{max(ap):.1f} %).")
        self.assertIn(b4, norm)
        self.assertEqual((f"{min(ad):.3f}", f"{max(ad):.3f}", f"{min(ap):.2f}", f"{max(ap):.1f}"), ("0.002", "0.469", "0.15", "21.4"))
        # set 2 controls: full / naive within 0.7 %, chunks within 1 %, and the chunk gap adds at most 0.02 queries
        cr = {t: S2[t][1]["summary"]["chunks"]["mean_ms"] / S2[t][0]["summary"]["chunks"]["mean_ms"] for t in ("0.5b", "1.5b", "3b")}
        self.assertEqual([f"{cr[t]:.4f}" for t in ("0.5b", "1.5b", "3b")], ["1.0068", "1.0039", "1.0092"])
        self.assertTrue(all(1 < cr[t] < 1.01 for t in cr))
        ctrl = [S2[t][1]["summary"][m]["mean_ms"] / S2[t][0]["summary"][m]["mean_ms"]
                for t in ("0.5b", "1.5b", "3b") for m in ("full", "naive")]
        self.assertLess(max(abs(x - 1) for x in ctrl), 0.007)
        self.assertLess(max(R[(t, "default", m)] * (cr[t] - 1) for t in cr for m in ("cacheblend", "prophetkv")), 0.02)
        b5 = ("Scope: arithmetic on the stored `mean_ms` summaries (`R* = chunks / (full − mode)`), not new timing; R is the "
              "top-p selected tokens plus the Q query rows: 165 / 345 / 645 at p = 0.02 / 0.05 / 0.1 (example 0, Q = 45) and "
              f"{rows2[0]:,} / {rows2[1]:,} / {rows2[2]:,} at p = 0.2 on examples 0 / 1 / 2 (Q = 45 / 41 / 42). In set 1 the "
              "`auto` and `default` runs of each p are same-session back-to-back pairs — round 35 for "
              "p = 0.02 in a normal session (full 115.80 ms), round 36 for p = 0.05 and 0.1 in a loaded session (full 155.62 / "
              "156.27 ms) — so absolute times compare within a pair only. In set 2 the cuDNN and default runs are separate "
              "sessions: the controls stay within 0.7 % (full, naive) and the chunk prefill within 1 % (default / cuDNN "
              "1.0068 / 1.0039 / 1.0092 at 0.5B / 1.5B / 3B), and the higher chunk prefill of the default run alone would add "
              f"at most 0.02 queries to its R* — far below the +{lo:.2f} to +{hi:.2f} query differences. One example per p in set 1, "
              "three examples in set 2, one GPU, 20 repeats per mode. The 0.5B n = 3 cuDNN row is `timing_0.5b_n3_cudnn_r20.json`, "
              "the 20-repeat run (the older `timing_0.5b_n3_cudnn.json` is a single-repeat file and is not used).")
        self.assertIn(b5, norm)
        old = _load("timing_0.5b_n3_cudnn.json")
        self.assertNotIn("repeats", old)
        self.assertEqual(list(old["examples"][0]["modes"]["prophetkv"]), ["ms", "peak_mb"])
        rs_readme = (f"On the break-even query count against one chunk prefill (`R* = chunks / (full − mode)`), the default kernel "
                     f"lowers R* (CacheBlend / ProphetKV) by {abs(d('0.02', 'cacheblend')):.3f} / {abs(d('0.02', 'prophetkv')):.3f} queries at p = 0.02 (R = 165) and "
                     f"{abs(d('0.05', 'cacheblend')):.3f} / {abs(d('0.05', 'prophetkv')):.3f} at "
                     f"p = 0.05 (R = 345) but raises it by {abs(d('0.1', 'cacheblend')):.3f} / {abs(d('0.1', 'prophetkv')):.3f} at p = 0.1 (R = 645) and by "
                     f"{lo:.2f}–{hi:.2f} queries at "
                     f"p = 0.2 (n = 3, all three sizes) (FINDINGS §4).")
        self.assertIn(rs_readme, readme)

        # the below-0.1 p-sweep rows are cuDNN rows (before the switch): FINDINGS qualifier and README parenthetical
        def ratio(k, key, m):
            sm = S1[k][key]["summary"]
            return f"{sm[m]['mean_ms'] / sm['full']['mean_ms']:.3f}x"

        qual = ("These runs predate the row-adaptive kernel switch, when `masked_attention=\"auto\"` took cuDNN at every shape: "
                "the 0.5B p = 0.02 and p = 0.05 rows (R = 165 and 345 rows) are the cuDNN kernel's numbers, and on the current "
                "engine `auto` takes the default kernel at those two shapes — on the same-session default runs CacheBlend / "
                f"ProphetKV are {ratio('0.02', 1, 'cacheblend')} / {ratio('0.02', 1, 'prophetkv')} of full at p = 0.02 and "
                f"{ratio('0.05', 1, 'cacheblend')} / {ratio('0.05', 1, 'prophetkv')} at p = 0.05, against "
                f"{ratio('0.02', 0, 'cacheblend')} / {ratio('0.02', 0, 'prophetkv')} and "
                f"{ratio('0.05', 0, 'cacheblend')} / {ratio('0.05', 0, 'prophetkv')} on the cuDNN runs paired with them (the "
                "table's own rows, an earlier session, read 0.197x / 0.252x and 0.221x / 0.276x); the default-kernel tables and "
                "R* on both kernels are in the R*-on-the-default-kernel section below. At 1.5B and 3B `auto` still takes "
                "cuDNN, so those rows are unchanged.")
        self.assertIn(qual, norm)
        self.assertIn("timed with cuDNN before the row-adaptive switch; on the current engine `auto` takes the default kernel at the two "
                      "0.5B shapes: ProphetKV 0.216x / 0.247x of full, CacheBlend 0.164x / 0.183x; FINDINGS §4", readme)

    def test_mask_position_paired_three_samples_match_json(self):
        """Paired p-curve steps over all three samples (examples 0–89, 90 per
        cell): the third-sample probe files, the 90-example paired JSON
        recomputed from the source probes, the tables, bullets and the
        README sentence."""
        from bench.mask_position import summarize
        from bench.stats import compare, holm
        text = (ROOT / "docs" / "FINDINGS.md").read_text()
        norm = " ".join(text.split())
        self.assertNotIn("* * ", text)
        readme = " ".join((ROOT / "README.md").read_text().split())
        M = ["0.5B", "1.5B", "3B"]
        L = ["raw", "chat"]
        P = ["0.02", "0.05", "0.1", "0.2"]
        RULES = ["prophetkv", "cacheblend"]
        DS = ["Musique", "WikiMQA"]
        PAIRS = ["0.02>0.05", "0.05>0.1", "0.1>0.2"]
        SFX = ["n30_p4", "ex30_n30_p4", "ex60_n30_p4"]
        LAYERS = {"0.5B": 24, "1.5B": 28, "3B": 36}
        d = _load("mask_position_rise_paired90.json")
        self.assertEqual(d["tool"], "bench/mask_position_paired.py")
        self.assertEqual(d["pairs"], PAIRS)
        self.assertEqual((d["n_boot"], d["seed"]), (2000, 0))
        self.assertEqual(d["models"], {"0.5B": "Qwen/Qwen2.5-0.5B-Instruct",
                                       "1.5B": "Qwen/Qwen2.5-1.5B-Instruct",
                                       "3B": "Qwen/Qwen2.5-3B-Instruct"})
        self.assertEqual(list(d["datasets"]), DS)
        levels, levels60, merged_all = {}, {}, {}
        for label, key in (("Musique", "musique"), ("WikiMQA", "wikimqa")):
            ds = d["datasets"][label]
            self.assertEqual((ds["n"], ds["start"], ds["layouts"], ds["rules"]),
                             (90, 0, ["raw", "chat"], ["prophetkv", "cacheblend"]))
            self.assertEqual(ds["dataset"], f"../ref/cacheblend-ref/inputs/{key}_s.json")
            want = [f"bench/results/mask_position_{key}_{s}.json" for s in SFX]
            self.assertEqual([f["path"] for f in ds["files"]], want)
            self.assertEqual([(f["n"], f["start"], f["indices"]) for f in ds["files"]],
                             [(30, 0, list(range(0, 30))), (30, 30, list(range(30, 60))), (30, 60, list(range(60, 90)))])
            docs = [_load(f"mask_position_{key}_{s}.json") for s in SFX]
            for fi, doc in enumerate(docs):
                self.assertEqual(doc["tool"], "bench/mask_position.py")
                self.assertEqual((doc["n"], doc["start"], doc["check_layer"], doc["p"], doc["layouts"], doc["rules"]),
                                 (30, 30 * fi, 1, [0.02, 0.05, 0.1, 0.2], ["raw", "chat"], ["prophetkv", "cacheblend"]))
                self.assertEqual((doc["torch"], doc["gpu"], doc["dataset"]),
                                 ("2.12.1+cu130", "NVIDIA GeForce RTX 5080 Laptop GPU", ds["dataset"]))
                for tag in M:
                    m = doc["models"][tag]
                    self.assertEqual(m["model"], f"Qwen/Qwen2.5-{tag}-Instruct")
                    self.assertEqual(m["num_layers"], LAYERS[tag])
                    self.assertEqual(sorted({e["index"] for e in m["examples"]}), list(range(30 * fi, 30 * fi + 30)))
                    self.assertEqual(m["summary"], summarize(m["examples"], L, [0.02, 0.05, 0.1, 0.2]))
            for tag in M:
                merged = {}
                for doc in docs:
                    for e in doc["models"][tag]["examples"]:
                        k = (e["layout"], e["index"])
                        self.assertNotIn(k, merged)
                        merged[k] = e
                self.assertEqual(len(merged), 180)
                self.assertEqual(sorted({i for (_, i) in merged}), list(range(90)))
                merged_all[(label, tag)] = merged
                for layout in L:
                    for pk in P:
                        v90 = [merged[(layout, i)]["picks"]["prophetkv"][pk]["rel_pos"] for i in range(90)]
                        levels[(label, tag, layout, pk)] = sum(v90) / 90.0
                        levels60[(label, tag, layout, pk)] = sum(v90[:60]) / 60.0
                    for rule in RULES:
                        for pair in PAIRS:
                            p1, p2 = pair.split(">")
                            a = [merged[(layout, i)]["picks"][rule][p1]["rel_pos"] for i in range(90)]
                            b = [merged[(layout, i)]["picks"][rule][p2]["rel_pos"] for i in range(90)]
                            c = compare(b, a, n_boot=2000, seed=0)
                            cell = ds["cells"][tag][layout][rule][pair]
                            pooled = cell["pooled"]
                            for k in ("mean", "se", "t", "p", "ci_low", "ci_high", "sign_p"):
                                self.assertAlmostEqual(pooled[k], c[k], places=12, msg=(label, tag, layout, rule, pair, k))
                            for k in ("n", "wins", "losses", "ties"):
                                self.assertEqual(pooled[k], c[k])
                            self.assertEqual(pooled["n"], 90)
                            for fi in range(3):
                                lo, hi = 30 * fi, 30 * fi + 30
                                c2 = compare(b[lo:hi], a[lo:hi], n_boot=2000, seed=0)
                                bf = cell["by_file"][fi]
                                self.assertEqual(bf["path"], want[fi])
                                self.assertEqual(bf["indices"], list(range(lo, hi)))
                                for k in ("mean", "se", "t", "p", "ci_low", "ci_high", "sign_p"):
                                    self.assertAlmostEqual(bf[k], c2[k], places=12, msg=(label, tag, layout, rule, pair, fi, k))
                                for k in ("n", "wins", "losses", "ties"):
                                    self.assertEqual(bf[k], c2[k])
        for label in DS:
            for ly in L:
                for i in range(90):
                    shape = {(merged_all[(label, t)][(ly, i)]["C"], merged_all[(label, t)][(ly, i)]["Q"]) for t in M}
                    self.assertEqual(len(shape), 1, (label, ly, i))
        for rule in RULES:
            for pair in PAIRS:
                keys = [(l, t, ly) for l in DS for t in M for ly in L]
                ps = [d["datasets"][l]["cells"][t][ly][rule][pair]["pooled"]["p"] for l, t, ly in keys]
                got = [d["datasets"][l]["cells"][t][ly][rule][pair]["pooled"]["holm_p"] for l, t, ly in keys]
                self.assertEqual(got, holm(ps))
        cells = [(ds, t, ly) for ds in DS for t in M for ly in L]

        def C(ds, t, ly, rule, pair):
            return d["datasets"][ds]["cells"][t][ly][rule][pair]["pooled"]

        def BF(ds, t, ly, rule, pair, fi):
            return d["datasets"][ds]["cells"][t][ly][rule][pair]["by_file"][fi]

        def sg(x, nd=4):
            return f"{x:+.{nd}f}".replace("-", "\u2212")

        def fp3(p):
            return "<0.001" if p < 0.001 else f"{p:.3f}"

        def fp2g(p):
            return "<0.001" if p < 0.001 else f"{p:.2g}"

        p12 = {k: C(*k, "prophetkv", "0.02>0.05") for k in cells}
        # table 1: PKV 0.02 -> 0.05 rows
        for k in cells:
            c = p12[k]
            row = (f"| {k[0]} | {k[1]} | {k[2]} | {sg(c['mean'])} | {c['se']:.4f} | {sg(c['t'], 2)} | {fp3(c['p'])} | "
                   f"[{sg(c['ci_low'])}, {sg(c['ci_high'])}] | {c['wins']}/{c['losses']}/{c['ties']} | {fp3(c['sign_p'])} |")
            self.assertEqual(text.count(row + "\n"), 1, row)
        # table 2: the two 0.5B chat cells by sample
        EXS = [("1", "0–29"), ("2", "30–59"), ("3", "60–89"), ("pooled", "0–89")]
        for ds in DS:
            chat = ("0.5B", "chat")
            for fi, (sno, ex) in enumerate(EXS[:3]):
                b = BF(ds, *chat, "prophetkv", "0.02>0.05", fi)
                row = (f"| {ds} | 0.5B | chat | {sno} | {ex} | {sg(b['mean'])} | {b['se']:.4f} | {sg(b['t'], 2)} | {fp3(b['p'])} | "
                       f"{b['wins']}/{b['losses']}/{b['ties']} |")
                self.assertEqual(text.count(row + "\n"), 1, row)
            c = p12[(ds, *chat)]
            row = (f"| {ds} | 0.5B | chat | pooled | 0–89 | {sg(c['mean'])} | {c['se']:.4f} | {sg(c['t'], 2)} | {fp3(c['p'])} | "
                   f"{c['wins']}/{c['losses']}/{c['ties']} |")
            self.assertEqual(text.count(row + "\n"), 1, row)
        # table 3: adjacent steps pooled over 90
        for ds in DS:
            for t in M:
                for ly in L:
                    row = [ds, t, ly]
                    for rule in RULES:
                        for pair in PAIRS:
                            c = C(ds, t, ly, rule, pair)
                            row.append(f"{sg(c['mean'])} ({fp2g(c['p'])})")
                    line = "| " + " | ".join(row) + " |"
                    self.assertEqual(text.count(line + "\n"), 1, line)
        a90 = text.index("**Paired tests of the p-curve steps over all three samples")
        sec90 = text[a90:text.index("**Anomaly study — first-token logit probe, Qwen2.5-3B-Instruct, Musique", a90)]
        head1 = ("| dataset | model | layout | Δ | SE | t | p | 95 % CI | W/L/T | sign p |\n"
                 "|---|---|---:|---:|---:|---:|---:|---|---:|---:|")
        head2 = ("| dataset | model | layout | PKV 0.02→0.05 | PKV 0.05→0.1 | PKV 0.1→0.2 | CB 0.02→0.05 | "
                 "CB 0.05→0.1 | CB 0.1→0.2 |\n|---|---|---:|---:|---:|---:|---:|---:|---:|")
        self.assertEqual(sec90.count(head1), 1)
        self.assertEqual(sec90.count(head2), 1)
        head3 = ("| dataset | model | layout | sample | examples | Δ | SE | t | p | W/L/T |\n"
                 "|---|---|---|---:|---|---:|---:|---:|---:|---:|")
        self.assertEqual(sec90.count(head3), 1)
        mus = ",".join(f"bench/results/mask_position_musique_{s}.json" for s in SFX)
        wik = ",".join(f"bench/results/mask_position_wikimqa_{s}.json" for s in SFX)
        heading = ("**Paired tests of the p-curve steps over all three samples (90 examples per cell): ProphetKV's 0.02 → 0.05 rise is "
                   "significant in 10 of 12 cells, the same two 0.5B chat cells excepted; the third sample agrees with the replication on "
                   "WikiMQA 0.5B chat, where the pooled 90 is still not significant** (`bench/mask_position_paired.py --models "
                   "Qwen/Qwen2.5-0.5B-Instruct,Qwen/Qwen2.5-1.5B-Instruct,Qwen/Qwen2.5-3B-Instruct --samples "
                   f"Musique={mus} WikiMQA={wik} --out bench/results/mask_position_rise_paired90.json`; CPU, reads the three stored samples")
        self.assertEqual(norm.count(heading), 1)
        for cap in ("ProphetKV rise from p = 0.02 to p = 0.05, paired per example over all three samples (90 examples per cell; Δ = rel_pos(0.05) − rel_pos(0.02)):",
                    "The two 0.5B chat cells by sample (Δ = rel_pos(0.05) − rel_pos(0.02); samples of 30 examples each; `pooled` is the 90-example result of the table above):",
                    "Adjacent steps, pooled over all three samples (mean Δ over 90 examples, normal-approximation p in parentheses; PKV = ProphetKV, CB = CacheBlend):"):
            self.assertEqual(norm.count(cap), 1, cap)

        # pins and bullets
        self.assertEqual(sum(1 for k in cells if p12[k]["mean"] > 0), 12)
        sig = [k for k in cells if p12[k]["p"] < 0.05]
        self.assertEqual(len(sig), 10)
        self.assertEqual({k for k in cells if p12[k]["p"] >= 0.05}, {("Musique", "0.5B", "chat"), ("WikiMQA", "0.5B", "chat")})
        self.assertEqual(sum(1 for k in cells if p12[k]["holm_p"] < 0.05), 10)
        lo_sig = min(p12[k]["mean"] for k in sig)
        hi_sig = max(p12[k]["mean"] for k in sig)
        t_lo = min(p12[k]["t"] for k in sig)
        t_hi = max(p12[k]["t"] for k in sig)
        h_max = max(p12[k]["holm_p"] for k in sig)
        self.assertEqual((sg(lo_sig), sg(hi_sig), f"{t_lo:.2f}", f"{t_hi:.2f}", f"{h_max:.3g}"),
                         ("+0.0132", "+0.0704", "5.59", "26.60", "6.75e-08"))
        self.assertEqual(min(sig, key=lambda k: p12[k]["mean"]), ("WikiMQA", "0.5B", "raw"))
        mc = p12[("Musique", "0.5B", "chat")]
        wc = p12[("WikiMQA", "0.5B", "chat")]
        b1 = (f"ProphetKV 0.02 → 0.05 over 90: positive in 12 of 12 cells, p < 0.05 and Holm < 0.05 in 10. The ten significant cells rise by "
              f"{sg(lo_sig)} to {sg(hi_sig)} (t +{t_lo:.2f} to +{t_hi:.2f}; Holm p ≤ {h_max:.3g}, the largest the WikiMQA 0.5B raw cell) — the same ten "
              f"as at 60 examples. The two 0.5B chat cells stay insignificant: Musique {sg(mc['mean'])} (t {sg(mc['t'], 2)}, p {fp3(mc['p'])}, "
              f"{mc['wins']}/{mc['losses']}/{mc['ties']}) and WikiMQA {sg(wc['mean'])} (t {sg(wc['t'], 2)}, p {fp3(wc['p'])}, "
              f"{wc['wins']}/{wc['losses']}/{wc['ties']}, sign p {fp3(wc['sign_p'])}).")
        self.assertIn(b1, norm)
        f = [BF("WikiMQA", "0.5B", "chat", "prophetkv", "0.02>0.05", i) for i in range(3)]
        m = [BF("Musique", "0.5B", "chat", "prophetkv", "0.02>0.05", i) for i in range(3)]
        wr = ("WikiMQA", "0.5B", "raw")
        wrf = [BF(*wr, "prophetkv", "0.02>0.05", i) for i in range(3)]
        same3 = sum(1 for k in cells if len({BF(*k, "prophetkv", "0.02>0.05", i)["mean"] > 0 for i in range(3)}) == 1)
        all3 = [k for k in sig if all(BF(*k, "prophetkv", "0.02>0.05", i)["p"] < 0.05 for i in range(3))]
        self.assertEqual((same3, len(all3), [k for k in sig if k not in all3]), (10, 9, [wr]))
        b2 = (f"The sign flip between the first two samples in WikiMQA 0.5B chat is followed by a third sample that agrees with the replication: the sample means are "
              f"{sg(f[0]['mean'])} (p {fp3(f[0]['p'])}), {sg(f[1]['mean'])} (p {fp3(f[1]['p'])}) and {sg(f[2]['mean'])} (p {fp3(f[2]['p'])}). Two of the three "
              f"samples are positive and of similar size, but the pooled 90-example mean {sg(wc['mean'])} is still not significant "
              f"(p {fp3(wc['p'])}; sign p {fp3(wc['sign_p'])}). Musique 0.5B chat is near zero in all three samples ({sg(m[0]['mean'])}, "
              f"{sg(m[1]['mean'])}, {sg(m[2]['mean'])}; pooled {sg(mc['mean'])}). Per sample, the sign of Δ agrees in all three samples in 10 of 12 "
              f"cells (every cell except these two); in the ten cells significant at 90, all three samples are individually significant "
              f"(p < 0.05) in 9 — the exception is WikiMQA 0.5B raw (sample p {fp3(wrf[0]['p'])}, {wrf[1]['p']:.3g}, {wrf[2]['p']:.3g}; "
              f"pooled {sg(p12[wr]['mean'])}).")
        self.assertIn(b2, norm)
        pv1 = {k: C(*k, "prophetkv", "0.05>0.1") for k in cells}
        rise = [k for k in cells if k[1] in ("1.5B", "3B") and k[2] == "raw"]
        falls = [k for k in cells if k[1] == "0.5B" or (k[1] == "1.5B" and k[2] == "chat")]
        up = [pv1[k]["mean"] for k in rise]
        fv = [pv1[k]["mean"] for k in falls]
        self.assertEqual((len(rise), len(falls), sum(1 for k in cells if pv1[k]["p"] < 0.05), sum(1 for k in cells if pv1[k]["holm_p"] < 0.05)),
                         (4, 6, 10, 10))
        self.assertEqual((sg(min(up)), sg(max(up)), sg(max(fv)), sg(min(fv)), max(pv1[k]["p"] for k in rise) < 0.001),
                         ("+0.0144", "+0.0216", "−0.0062", "−0.0316", True))
        m3c, w3c = pv1[("Musique", "3B", "chat")], pv1[("WikiMQA", "3B", "chat")]
        self.assertEqual((sg(m3c["mean"]), fp3(m3c["p"]), sg(w3c["mean"]), fp3(w3c["p"])), ("−0.0026", "0.058", "+0.0002", "0.905"))
        b3 = (f"0.05 → 0.1 over 90: rises in the four raw 1.5B / 3B cells ({sg(min(up))} to {sg(max(up))}, p < 0.001), falls in the 0.5B cells (4) "
              f"and the 1.5B chat cells (2) ({sg(max(fv))} to {sg(min(fv))}) and is flat at 3B chat (Musique {sg(m3c['mean'])}, p {fp3(m3c['p'])}; "
              f"WikiMQA {sg(w3c['mean'])}, p {fp3(w3c['p'])}); p < 0.05 and Holm < 0.05 in 10 of 12 cells.")
        self.assertIn(b3, norm)
        pv2 = {k: C(*k, "prophetkv", "0.1>0.2") for k in cells}
        neg = [k for k in cells if pv2[k]["mean"] < 0]
        negsig = [k for k in neg if pv2[k]["holm_p"] < 0.05]
        nv = [-pv2[k]["mean"] for k in negsig]
        self.assertEqual((len(neg), len(negsig), sum(1 for k in cells if pv2[k]["p"] < 0.05)), (11, 10, 11))
        self.assertEqual((f"{min(nv):.4f}", f"{max(nv):.4f}", f"{min(abs(pv2[k]['t']) for k in negsig):.2f}"), ("0.0063", "0.0501", "4.08"))
        m32, w32 = pv2[("Musique", "3B", "raw")], pv2[("WikiMQA", "3B", "raw")]
        self.assertEqual((sg(m32["mean"]), fp3(m32["p"]), sg(w32["mean"]), fp3(w32["p"]), f"{w32['holm_p']:.3f}"),
                         ("−0.0004", "0.706", "+0.0029", "0.033", "0.066"))
        b4 = (f"0.1 → 0.2 over 90: negative and significant in 10 of 12 cells (by {min(nv):.4f} to {max(nv):.4f}; "
              f"|t| ≥ {min(abs(pv2[k]['t']) for k in negsig):.2f}; Holm < 0.05 in 10); another is negative but flat (Musique 3B raw, "
              f"{sg(m32['mean'])}, p {fp3(m32['p'])}) and WikiMQA 3B raw rises slightly ({sg(w32['mean'])}, p {fp3(w32['p'])}, Holm {w32['holm_p']:.3f}).")
        self.assertIn(b4, norm)
        pk90 = {k: max(P, key=lambda pk: levels[(*k, pk)]) for k in cells}
        pk60 = {k: max(P, key=lambda pk: levels60[(*k, pk)]) for k in cells}
        cnt90 = {pk: sum(1 for k in cells if pk90[k] == pk) for pk in P}
        self.assertEqual(cnt90, {"0.02": 0, "0.05": 7, "0.1": 4, "0.2": 1})
        self.assertEqual({pk: sum(1 for k in cells if pk60[k] == pk) for pk in P}, {"0.02": 0, "0.05": 8, "0.1": 3, "0.2": 1})
        self.assertEqual([k for k in cells if pk60[k] != pk90[k]], [("WikiMQA", "3B", "chat")])
        self.assertEqual(pk60[("WikiMQA", "3B", "chat")], "0.05")
        lvl9 = levels[("WikiMQA", "3B", "chat", "0.05")], levels[("WikiMQA", "3B", "chat", "0.1")]
        self.assertEqual((f"{lvl9[0]:.4f}", f"{lvl9[1]:.4f}", pk90[("WikiMQA", "3B", "chat")]), ("0.6138", "0.6140", "0.1"))
        b5 = (f"Pooled over 90 examples the ProphetKV rel_pos peak sits at p = 0.05 in 7 cells, p = 0.1 in 4 and p = 0.2 in 1. Against the "
              f"60-example peak counts (8 / 3 / 1) one cell moves: WikiMQA 3B chat, from 0.05 to 0.1, where p = 0.05 and 0.1 are level "
              f"({lvl9[0]:.4f} against {lvl9[1]:.4f}).")
        self.assertIn(b5, norm)
        for pair in PAIRS:
            self.assertEqual(sum(1 for k in cells if C(*k, "cacheblend", pair)["mean"] > 0), 12)
            self.assertEqual(sum(1 for k in cells if C(*k, "cacheblend", pair)["p"] < 0.05), 12)
            self.assertEqual(sum(1 for k in cells if C(*k, "cacheblend", pair)["holm_p"] < 0.05), 12)
            same = sum(1 for k in cells if len({BF(*k, "cacheblend", pair, i)["mean"] > 0 for i in range(3)}) == 1)
            self.assertEqual(same, 12, pair)
        cb02 = [C(*k, "cacheblend", "0.02>0.05")["mean"] for k in cells]
        cb051 = [C(*k, "cacheblend", "0.05>0.1")["mean"] for k in cells]
        cb012 = [C(*k, "cacheblend", "0.1>0.2")["mean"] for k in cells]
        h02 = max(C(*k, "cacheblend", "0.02>0.05")["holm_p"] for k in cells)
        self.assertEqual((f"{min(cb02):.3f}", f"{max(cb02):.3f}", f"{h02:.3g}", f"{min(cb051):.3f}", f"{max(cb051):.3f}",
                          f"{max(C(*k, 'cacheblend', '0.05>0.1')['holm_p'] for k in cells) < 0.001}",
                          f"{min(cb012):.3f}", f"{max(cb012):.3f}",
                          f"{max(C(*k, 'cacheblend', '0.1>0.2')['holm_p'] for k in cells) < 0.001}"),
                         ("0.010", "0.030", "2.74e-06", "0.013", "0.022", "True", "0.014", "0.024", "True"))
        b6 = (f"CacheBlend rises at every adjacent step in all 12 cells: 0.02 → 0.05 by +{min(cb02):.3f} to +{max(cb02):.3f} (Holm p ≤ {h02:.3g}), "
              f"0.05 → 0.1 by +{min(cb051):.3f} to +{max(cb051):.3f} (Holm p < 0.001) and 0.1 → 0.2 by +{min(cb012):.3f} to +{max(cb012):.3f} (Holm p < 0.001): "
              f"p < 0.05 in all 36 step-by-cell tests, Holm < 0.05 in all 36, and per-sample Δ has the same sign in all three samples in 12 of 12 cells for each step.")
        self.assertIn(b6, norm)
        sc = (f"Scope: the pooled sample is the 90 consecutive examples per cell (indices 0–89: three samples of 30, not a random sample), from "
              f"one GPU and the same checkpoints; the paired difference is taken within the same example, layout and rule; the pooled SE and CI "
              f"include any shift between the samples; the p column is the normal-approximation p of `bench.stats.compare` (the exact sign p is "
              f"reported beside it in the first table); the sign tests treat examples as independent, which consecutive examples may not be; Holm "
              f"is applied within each (rule, step) over the 12 cells of both datasets, models and layouts, treating the 12 tests as independent "
              f"though they share examples and layouts; rel_pos says nothing by itself about answer quality.")
        self.assertIn(sc, norm)
        rd = (f"Over all three samples (indices 0–89, 90 per cell; `mask_position_rise_paired90.json`, the third sample in "
              f"`mask_position_musique_ex60_n30_p4.json` / `mask_position_wikimqa_ex60_n30_p4.json`) the same test keeps the same ten significant "
              f"cells for ProphetKV (0.02 → 0.05 positive in 12 of 12, Holm < 0.05 in 10; the two 0.5B chat cells: pooled {sg(mc['mean'])}, p {fp2g(mc['p'])} "
              f"and {sg(wc['mean'])}, p {fp2g(wc['p'])}, with sample means {sg(m[0]['mean'])}, {sg(m[1]['mean'])}, {sg(m[2]['mean'])} for Musique and "
              f"{sg(f[0]['mean'])}, {sg(f[1]['mean'])}, {sg(f[2]['mean'])} for WikiMQA), 0.05 → 0.1 rising only in the four raw 1.5B / 3B cells, "
              f"0.1 → 0.2 negative and significant in 10 cells, while CacheBlend rises at every adjacent step in 12 of 12 cells (36 of 36, Holm < 0.05 in all).")
        self.assertIn(rd, readme)

    def test_masked_attn_kernel_crossover_second_session_matches_json(self):
        """Forced-kernel pairs on the current engine at 0.5B p = 0.05 / 0.1:
        metadata of the six kernel runs, samples vs summary, the table rows,
        differences, ratios, peaks, R*, the bullets, README and DECISIONS."""
        from bench.timing import sample_stats
        text = (ROOT / "docs" / "FINDINGS.md").read_text()
        norm = " ".join(text.split())
        readme = " ".join((ROOT / "README.md").read_text().split())
        dec = " ".join((ROOT / "docs" / "DECISIONS.md").read_text().split())
        D = {}
        for p in ("0.05", "0.1"):
            for k in ("cudnn", "default", "auto"):
                name = f"timing_0.5b_n1_p{p}_kernel_{k}.json"
                d = _load(name)
                self.assertEqual((d["model"], d["n"], d["start"], d["warmups"], d["repeats"], d["p"],
                                  d["masked_attention"], d["layout"], d["softmax_domain"], d["dataset"],
                                  d["check_layer"], d["torch"], d["gpu"]),
                                 ("Qwen/Qwen2.5-0.5B-Instruct", 1, 0, 2, 20, float(p), k, "raw", "context",
                                  "../ref/cacheblend-ref/inputs/musique_s.json", 1, "2.12.1+cu130",
                                  "NVIDIA GeForce RTX 5080 Laptop GPU"), name)
                ex = d["examples"][0]
                self.assertEqual((len(d["examples"]), ex["index"], ex["C"], ex["Q"]), (1, 0, 6005, 45))
                pooled = {"chunks": ex["chunks_samples_ms"]}
                for m in ("full", "cacheblend", "prophetkv"):
                    pooled[m] = ex["modes"][m]["samples_ms"]
                for m, xs in pooled.items():
                    self.assertEqual(len(xs), 20, (name, m))
                    self.assertEqual(d["summary"][m]["mean_ms"], round(sample_stats(xs)["mean"], 2), (name, m))
                for m in ("full", "cacheblend", "prophetkv"):
                    self.assertEqual(d["summary"][m]["mean_peak_mb"], ex["modes"][m]["peak_mb"], (name, m))
                D[(p, k)] = d["summary"]

        def S(p, k):
            return D[(p, k)]

        def rstar(p, k, m):
            s = S(p, k)
            return s["chunks"]["mean_ms"] / (s["full"]["mean_ms"] - s[m]["mean_ms"])

        for p in ("0.05", "0.1"):
            for k in ("cudnn", "default", "auto"):
                s = S(p, k)
                row = (f"| {p} | `--masked-attention {k}` | {s['full']['mean_ms']:.2f} | {s['cacheblend']['mean_ms']:.2f} | "
                       f"{s['prophetkv']['mean_ms']:.2f} | {s['chunks']['mean_ms']:.2f} | {rstar(p, k, 'cacheblend'):.2f} | "
                       f"{rstar(p, k, 'prophetkv'):.2f} | {s['prophetkv']['mean_peak_mb']:.1f} |")
                self.assertEqual(text.count(row + "\n"), 1, row)

        def fm(x, nd=2):
            return f"{x:+.{nd}f}".replace("-", "\u2212")

        def diff(p, a, b):
            return {m: round(S(p, a)[m]["mean_ms"] - S(p, b)[m]["mean_ms"], 2) for m in ("full", "cacheblend", "prophetkv", "chunks")}

        self.assertEqual(diff("0.05", "default", "cudnn"), {"full": 0.07, "cacheblend": -0.55, "prophetkv": -1.33, "chunks": 1.26})
        self.assertEqual(diff("0.1", "default", "cudnn"), {"full": 0.32, "cacheblend": 4.14, "prophetkv": 3.72, "chunks": -0.32})
        self.assertEqual(diff("0.05", "auto", "default"), {"full": 0.55, "cacheblend": 0.09, "prophetkv": 0.15, "chunks": 0.52})
        self.assertEqual(diff("0.1", "auto", "cudnn"), {"full": 0.69, "cacheblend": 0.4, "prophetkv": -0.41, "chunks": -0.37})
        pk = {p: tuple(S(p, k)["prophetkv"]["mean_peak_mb"] for k in ("cudnn", "default", "auto")) for p in ("0.05", "0.1")}
        self.assertEqual(pk, {"0.05": (1175.1, 1178.5, 1178.5), "0.1": (1183.9, 1190.3, 1183.9)})
        self.assertEqual(pk["0.05"][2], pk["0.05"][1])
        self.assertEqual(pk["0.1"][2], pk["0.1"][0])
        fulls = [S(p, k)["full"]["mean_ms"] for p in ("0.05", "0.1") for k in ("cudnn", "default", "auto")]
        self.assertEqual((f"{min(fulls):.2f}", f"{max(fulls):.2f}"), ("155.63", "157.20"))
        # differences quoted in the bullets
        d05, d01 = diff("0.05", "default", "cudnn"), diff("0.1", "default", "cudnn")
        a05, a01 = diff("0.05", "auto", "default"), diff("0.1", "auto", "cudnn")
        self.assertEqual((f"{abs(d05['cacheblend']):.2f}", f"{abs(d05['prophetkv']):.2f}",
                          f"{S('0.05', 'default')['cacheblend']['mean_ms']:.2f}", f"{S('0.05', 'cudnn')['cacheblend']['mean_ms']:.2f}",
                          f"{S('0.05', 'default')['cacheblend']['mean_ms'] / S('0.05', 'cudnn')['cacheblend']['mean_ms']:.2f}",
                          f"{S('0.05', 'default')['prophetkv']['mean_ms']:.2f}", f"{S('0.05', 'cudnn')['prophetkv']['mean_ms']:.2f}",
                          f"{S('0.05', 'default')['prophetkv']['mean_ms'] / S('0.05', 'cudnn')['prophetkv']['mean_ms']:.2f}"),
                         ("0.55", "1.33", "28.54", "29.09", "0.98", "37.98", "39.31", "0.97"))
        self.assertEqual((f"{d05['full']:.2f}", f"{d05['full'] / S('0.05', 'cudnn')['full']['mean_ms'] * 100:.2f}",
                          f"{d05['chunks']:.2f}", f"{d05['chunks'] / S('0.05', 'cudnn')['chunks']['mean_ms'] * 100:.2f}"),
                         ("0.07", "0.04", "1.26", "0.65"))
        self.assertEqual((f"{d01['cacheblend']:.2f}", f"{d01['prophetkv']:.2f}",
                          f"{S('0.1', 'default')['cacheblend']['mean_ms']:.2f}", f"{S('0.1', 'cudnn')['cacheblend']['mean_ms']:.2f}",
                          f"{S('0.1', 'default')['cacheblend']['mean_ms'] / S('0.1', 'cudnn')['cacheblend']['mean_ms']:.2f}",
                          f"{S('0.1', 'default')['prophetkv']['mean_ms']:.2f}", f"{S('0.1', 'cudnn')['prophetkv']['mean_ms']:.2f}",
                          f"{S('0.1', 'default')['prophetkv']['mean_ms'] / S('0.1', 'cudnn')['prophetkv']['mean_ms']:.2f}"),
                         ("4.14", "3.72", "41.60", "37.46", "1.11", "52.61", "48.89", "1.08"))
        self.assertEqual((f"{d01['full']:.2f}", f"{d01['full'] / S('0.1', 'cudnn')['full']['mean_ms'] * 100:.2f}",
                          f"{d01['chunks']:.2f}", f"{d01['chunks'] / S('0.1', 'cudnn')['chunks']['mean_ms'] * 100:.2f}"),
                         ("0.32", "0.20", "-0.32", "-0.16"))
        # R* pins
        rr = {(p, k, m): rstar(p, k, m) for p in ("0.05", "0.1") for k in ("cudnn", "default") for m in ("cacheblend", "prophetkv")}
        self.assertEqual([f"{rr[k]:.4f}" for k in (("0.05", "cudnn", "cacheblend"), ("0.05", "cudnn", "prophetkv"),
                                                   ("0.05", "default", "cacheblend"), ("0.05", "default", "prophetkv"),
                                                   ("0.1", "cudnn", "cacheblend"), ("0.1", "cudnn", "prophetkv"))],
                         ["1.5208", "1.6544", "1.5233", "1.6454", "1.6321", "1.8054"])
        self.assertEqual([f"{rr[k]:.4f}" for k in (("0.1", "default", "cacheblend"), ("0.1", "default", "prophetkv"))],
                         ["1.6834", "1.8613"])
        rd = {p: [rr[(p, "default", m)] - rr[(p, "cudnn", m)] for m in ("cacheblend", "prophetkv")] for p in ("0.05", "0.1")}
        self.assertEqual((fm(rd["0.05"][0], 3), fm(rd["0.05"][1], 3), fm(rd["0.1"][0], 3), fm(rd["0.1"][1], 3)),
                         ("+0.002", "\u22120.009", "+0.051", "+0.056"))

        b1 = ("Session: full prefill runs 155.63–157.20 ms, the loaded profile of rounds 36 and 38 (155.62–158.78 ms), not the ~115 ms of round 35 — "
              "the machine was not at normal speed in this session either (load average 6–9 on 24 cores during the runs). This is therefore a "
              "replication of the round-36 crossover in a new session with the kernel forced, not the normal-speed re-check; that re-check stays open.")
        self.assertIn(b1, norm)
        b2 = (f"At p = 0.05 (R = 345) the default kernel is again faster: by {abs(d05['cacheblend']):.2f} ms on CacheBlend "
              f"({S('0.05', 'default')['cacheblend']['mean_ms']:.2f} against {S('0.05', 'cudnn')['cacheblend']['mean_ms']:.2f} ms; "
              f"{S('0.05', 'default')['cacheblend']['mean_ms'] / S('0.05', 'cudnn')['cacheblend']['mean_ms']:.2f}x of the cuDNN time) and "
              f"{abs(d05['prophetkv']):.2f} ms on ProphetKV ({S('0.05', 'default')['prophetkv']['mean_ms']:.2f} against "
              f"{S('0.05', 'cudnn')['prophetkv']['mean_ms']:.2f} ms; {S('0.05', 'default')['prophetkv']['mean_ms'] / S('0.05', 'cudnn')['prophetkv']['mean_ms']:.2f}x); "
              f"round 36 measured 0.85 / 0.96 ms. The controls move little (full {fm(d05['full'])} ms = {fm(d05['full'] / S('0.05', 'cudnn')['full']['mean_ms'] * 100)} %, "
              f"chunks {fm(d05['chunks'])} ms = {fm(d05['chunks'] / S('0.05', 'cudnn')['chunks']['mean_ms'] * 100)} %), and the order of the pair (cudnn then "
              f"default) puts that drift against the default run, so the saving is not a drift artefact.")
        self.assertIn(b2, norm)
        b3 = (f"At p = 0.1 (R = 645) cuDNN is again faster: the default kernel is {d01['cacheblend']:.2f} ms slower on CacheBlend "
              f"({S('0.1', 'default')['cacheblend']['mean_ms']:.2f} against {S('0.1', 'cudnn')['cacheblend']['mean_ms']:.2f} ms; "
              f"{S('0.1', 'default')['cacheblend']['mean_ms'] / S('0.1', 'cudnn')['cacheblend']['mean_ms']:.2f}x the cuDNN time) and "
              f"{d01['prophetkv']:.2f} ms slower on ProphetKV ({S('0.1', 'default')['prophetkv']['mean_ms']:.2f} against "
              f"{S('0.1', 'cudnn')['prophetkv']['mean_ms']:.2f} ms; {S('0.1', 'default')['prophetkv']['mean_ms'] / S('0.1', 'cudnn')['prophetkv']['mean_ms']:.2f}x); "
              f"round 36 measured 4.32 / 3.49 ms. Controls: full {fm(d01['full'])} ms ({fm(d01['full'] / S('0.1', 'cudnn')['full']['mean_ms'] * 100)} %), "
              f"chunks {fm(d01['chunks'])} ms ({fm(d01['chunks'] / S('0.1', 'cudnn')['chunks']['mean_ms'] * 100)} %).")
        self.assertIn(b3, norm)
        b4 = (f"auto lands on the kernel the row-adaptive rule names. At p = 0.05 auto matches the default run (difference from default: CacheBlend "
              f"{fm(a05['cacheblend'])} ms, ProphetKV {fm(a05['prophetkv'])} ms; ProphetKV peak {pk['0.05'][2]:.1f} MB, the default-path value, against "
              f"{pk['0.05'][0]:.1f} MB with cuDNN forced). At p = 0.1 auto matches the cuDNN run (difference from cuDNN: CacheBlend {fm(a01['cacheblend'])} ms, "
              f"ProphetKV {fm(a01['prophetkv'])} ms; peak {pk['0.1'][2]:.1f} MB, the cuDNN value, against {pk['0.1'][1]:.1f} MB on the default path).")
        self.assertIn(b4, norm)
        # round-43 set-1 pairs: the same-session 0.5B n = 1 runs at p = 0.05 /
        # 0.1 (pre-switch auto = cuDNN path) against the default-kernel runs.
        # The "three of the four signs" claim is recomputed from those stored
        # files, not taken from round 43's prose.
        R43 = {}
        for p in ("0.05", "0.1"):
            for which, ma in (("auto", "auto"), ("default_attn", "default")):
                d43 = _load(f"timing_0.5b_n1_p{p}_{which}.json")
                self.assertEqual((d43["model"], d43["n"], d43["start"], d43["warmups"],
                                  d43["repeats"], d43["p"], d43["masked_attention"]),
                                 ("Qwen/Qwen2.5-0.5B-Instruct", 1, 0, 2, 20, float(p), ma))
                s43 = d43["summary"]
                R43[(p, which)] = {m: s43["chunks"]["mean_ms"] / (s43["full"]["mean_ms"] - s43[m]["mean_ms"])
                                   for m in ("cacheblend", "prophetkv")}
        r43d = {p: [R43[(p, "default_attn")][m] - R43[(p, "auto")][m] for m in ("cacheblend", "prophetkv")]
                for p in ("0.05", "0.1")}
        self.assertEqual([((rd[p][i] > 0) == (r43d[p][i] > 0)) for p in ("0.05", "0.1") for i in (0, 1)].count(True), 3)
        self.assertEqual([fm(r43d[p][i], 3) for p in ("0.05", "0.1") for i in (0, 1)],
                         ["\u22120.002", "\u22120.005", "+0.056", "+0.055"])
        swing = rd["0.05"][0] - r43d["0.05"][0]
        self.assertEqual(f"{swing:.3f}", "0.005")
        self.assertEqual((f"{rr[('0.05', 'default', 'cacheblend')]:.4f}", f"{rr[('0.05', 'cudnn', 'cacheblend')]:.4f}",
                          f"{R43[('0.05', 'default_attn')]['cacheblend']:.4f}", f"{R43[('0.05', 'auto')]['cacheblend']:.4f}"),
                         ("1.5233", "1.5208", "1.5248", "1.5272"))
        b5 = (f"In break-even terms (`R* = chunks / (full − mode)`): at p = 0.05 cuDNN {rstar('0.05', 'cudnn', 'cacheblend'):.2f} / "
              f"{rstar('0.05', 'cudnn', 'prophetkv'):.2f} and default {rstar('0.05', 'default', 'cacheblend'):.2f} / "
              f"{rstar('0.05', 'default', 'prophetkv'):.2f} queries (default − cuDNN {fm(rd['0.05'][0], 3)} / {fm(rd['0.05'][1], 3)}); at p = 0.1 cuDNN "
              f"{rstar('0.1', 'cudnn', 'cacheblend'):.2f} / {rstar('0.1', 'cudnn', 'prophetkv'):.2f} and default "
              f"{rstar('0.1', 'default', 'cacheblend'):.2f} / {rstar('0.1', 'default', 'prophetkv'):.2f} "
              f"({fm(rd['0.1'][0], 3)} / {fm(rd['0.1'][1], 3)}) (CacheBlend / ProphetKV). Three of the four signs match the round-43 set-1 pairs "
              f"(default − cuDNN there: {fm(r43d['0.05'][0], 3)} / {fm(r43d['0.05'][1], 3)} at p = 0.05, "
              f"{fm(r43d['0.1'][0], 3)} / {fm(r43d['0.1'][1], 3)} at p = 0.1); the fourth, p = 0.05 CacheBlend, is "
              f"{fm(rd['0.05'][0], 3)} here against {fm(r43d['0.05'][0], 3)} there "
              f"({rr[('0.05', 'default', 'cacheblend')]:.4f} against {rr[('0.05', 'cudnn', 'cacheblend')]:.4f}; "
              f"{R43[('0.05', 'default_attn')]['cacheblend']:.4f} against {R43[('0.05', 'auto')]['cacheblend']:.4f}), "
              f"a {swing:.3f}-query swing around zero.")
        self.assertIn(b5, norm)
        self.assertIn("`--masked-attention cudnn` tries the cuDNN kernel on every shape", norm)
        b6 = ("Scope: one example (Musique example 0), one GPU, 20 repeats after 2 warm-ups per mode; at each p the three runs are same-session and back "
              "to back in the order cudnn, default, auto; the session is the loaded profile (full 155.63–157.20 ms), so absolute times do not compare "
              "with round 35's ~115 ms session; `--masked-attention cudnn` is a forced kernel path added for this comparison (the engine default "
              "`auto` is unchanged). The JSONs predate the `cudnn_masked`, `timestamp` and `loadavg` fields that `bench/timing.py` now records; that "
              "the `cudnn` rows ran on the cuDNN path is shown by their times (at p = 0.1, 4.14 / 3.72 ms faster than the default row) and by the "
              "peak memory, which matches the kernel each row names (1175.1 / 1183.9 MB for `cudnn`, 1178.5 / 1190.3 MB for `default`).")
        self.assertIn(b6, norm)
        rdme = ("With the kernel forced (`--masked-attention cudnn`), another loaded-profile session (full 155.6–157.2 ms) replicates the crossover: "
                "the default kernel is faster by 0.55 / 1.33 ms at p = 0.05 (R = 345) and cuDNN is faster by 4.14 / 3.72 ms at p = 0.1 (R = 645), "
                "with `auto` matching the default run at p = 0.05 and the cuDNN run at p = 0.1; the normal-speed re-check (~115 ms session) is still "
                "open (FINDINGS §4).")
        self.assertIn(rdme, readme)
        self.assertIn("| 23 | forcing the cuDNN masked-attention kernel | not stated | `masked_attention=\"cudnn\"` tries cuDNN on CUDA at every shape, "
                      "skipping the row-adaptive default-kernel exception; `auto` and `default` are unchanged; `bench/timing.py --masked-attention cudnn` |",
                      dec)
        self.assertIn("replicated with the kernel forced in another loaded-profile session (full 155.6–157.2 ms): default faster by 0.55 / 1.33 ms at "
                      "R = 345, cuDNN faster by 4.14 / 3.72 ms at R = 645, auto on the expected kernel at both (FINDINGS §4) |", dec)

    def test_cost_vs_timing_3b_matches_json(self):
        """Analytic cost accounting vs the stored 3B GPU-time p sweep: the
        stored result JSON rebuilt from the timing files and the probe, the
        FIT values, the FINDINGS table and bullets, README."""
        from bench import cost_model as cm
        from bench.cost_vs_timing import build, fit_line
        text = (ROOT / "docs" / "FINDINGS.md").read_text()
        norm = " ".join(text.split())
        readme = " ".join((ROOT / "README.md").read_text().split())
        d = _load("cost_vs_timing_3b.json")
        res_dir = ROOT / "bench" / "results"
        probe_path = res_dir / "mask_position_musique_n30_p4.json"
        self.assertEqual(build("Qwen/Qwen2.5-3B-Instruct", res_dir, probe_path, 1), d)

        def um(s):
            return s.replace("-", "\u2212")

        L, C, Q, cl = 36, 6005, 45, 1
        ps = [0.02, 0.05, 0.1, 0.2, 0.3, 0.5]
        self.assertEqual((d["tool"], d["model"], d["dataset"], d["num_layers"], d["check_layer"],
                          d["C"], d["Q"], d["warmups"], d["repeats"], d["torch"], d["gpu"],
                          d["probe"], d["probe_example"]),
                         ("bench/cost_vs_timing.py", "Qwen/Qwen2.5-3B-Instruct",
                          "../ref/cacheblend-ref/inputs/musique_s.json", 36, 1, 6005, 45, 2, 20,
                          "2.12.1+cu130", "NVIDIA GeForce RTX 5080 Laptop GPU",
                          "bench/results/mask_position_musique_n30_p4.json", 0))
        self.assertEqual(d["files"], [f"bench/results/timing_3b_n1_p{p:g}.json" for p in ps])
        P = d["points"]
        self.assertEqual([pt["p"] for pt in P], ps)
        self.assertEqual([pt["selected"] for pt in P], [120, 300, 600, 1201, 1801, 3002])
        full = cm.full_cost(L, C, Q)
        self.assertEqual(d["full"], full)
        T = [_load(f"timing_3b_n1_p{p:g}.json")["summary"] for p in ps]
        ms = {r: [t[r]["mean_ms"] for t in T] for r in ("full", "cacheblend", "prophetkv")}
        probe = _load("mask_position_musique_n30_p4.json")
        ex0 = [e for e in probe["models"]["3B"]["examples"]
               if e["index"] == 0 and e["layout"] == "raw"][0]

        self.assertIn(
            "Analytic cost accounting vs measured GPU time at 3B: the rows and pairs counts follow the slope of the reuse call with p to about 12 %, "
            "miss its fixed part, and the rows count puts ProphetKV below CacheBlend at every p of the sweep where the GPU time puts it above**",
            norm)

        # the table rows, rebuilt from the stored points
        for i, p in enumerate(ps):
            pt = P[i]
            pos = pt.get("pairs_frac_pos")
            pc = f"{pos['cacheblend']:.4f}" if pos else "\u2013"
            pp = f"{pos['prophetkv']:.4f}" if pos else "\u2013"
            row = (f"| {p:g} | {pt['selected']:,} | {pt['rows_frac']['cacheblend']:.4f} | {pt['rows_frac']['prophetkv']:.4f} | "
                   f"{pt['pairs_frac']['cacheblend']:.4f} | {pt['pairs_frac']['prophetkv']:.4f} | {pc} | {pp} | "
                   f"{pt['time_frac']['cacheblend']:.4f} | {pt['time_frac']['prophetkv']:.4f} |")
            self.assertEqual(text.count(row + "\n"), 1, row)

        # fits recomputed from the raw timing summaries
        xs = [n / 1000.0 for n in (pt["selected"] for pt in P)]
        six = {r: fit_line(xs, ms[r]) for r in ("cacheblend", "prophetkv")}
        four = {r: fit_line(xs[2:], ms[r][2:]) for r in ("cacheblend", "prophetkv")}
        for r in ("cacheblend", "prophetkv"):
            self.assertEqual(f"{six[r]['slope']:.3f}", f"{d['fit'][r]['slope_ms_per_1000']:.3f}")
            self.assertEqual(f"{six[r]['intercept']:.3f}", f"{d['fit'][r]['intercept_ms']:.3f}")
            self.assertEqual(f"{six[r]['r2']:.5f}", f"{d['fit'][r]['r2']:.5f}")
            self.assertEqual(f"{four[r]['slope']:.3f}", f"{d['fit'][r]['slope_ms_per_1000_p10_plus']:.3f}")
            self.assertEqual(f"{four[r]['intercept']:.3f}", f"{d['fit'][r]['intercept_ms_p10_plus']:.3f}")
            self.assertEqual(f"{four[r]['r2']:.5f}", f"{d['fit'][r]['r2_p10_plus']:.5f}")
        cb, pk, cb4, pk4 = six["cacheblend"], six["prophetkv"], four["cacheblend"], four["prophetkv"]
        mean_full = sum(ms["full"]) / len(ms["full"])
        self.assertEqual(f"{mean_full:.2f}", f"{d['mean_full_ms']:.2f}")

        # analytic marginal increments and intercepts, recomputed
        rgb, rgp = (L - cl) * 1000, L * 1000
        rows_1k = {"cacheblend": rgb / full["rows"], "prophetkv": rgp / full["rows"]}
        pairs_1k = {"cacheblend": rgb * (C + 1) / 2.0 / full["pairs"],
                    "prophetkv": rgp * (C + 1) / 2.0 / full["pairs"]}
        ppk = {"cacheblend": rgb * (C + 1) / 2.0, "prophetkv": rgp * (C + 1) / 2.0}
        rows_ms = {r: rows_1k[r] * mean_full for r in rows_1k}
        pairs_ms = {r: pairs_1k[r] * mean_full for r in pairs_1k}
        m = d["marginal"]
        self.assertEqual((m["rows_per_1000"]["cacheblend"], m["rows_per_1000"]["prophetkv"]), (35000, 36000))
        self.assertEqual((f"{rows_1k['cacheblend']:.5f}", f"{rows_1k['prophetkv']:.5f}"),
                         (f"{m['rows_frac_per_1000']['cacheblend']:.5f}", f"{m['rows_frac_per_1000']['prophetkv']:.5f}"))
        self.assertEqual((f"{pairs_1k['cacheblend']:.5f}", f"{pairs_1k['prophetkv']:.5f}"),
                         (f"{m['pairs_frac_per_1000_uniform']['cacheblend']:.5f}", f"{m['pairs_frac_per_1000_uniform']['prophetkv']:.5f}"))
        self.assertEqual((f"{rows_ms['cacheblend']:.2f}", f"{rows_ms['prophetkv']:.2f}",
                          f"{pairs_ms['cacheblend']:.2f}", f"{pairs_ms['prophetkv']:.2f}"),
                         (f"{m['rows_ms_per_1000']['cacheblend']:.2f}", f"{m['rows_ms_per_1000']['prophetkv']:.2f}",
                          f"{m['pairs_ms_per_1000_uniform']['cacheblend']:.2f}", f"{m['pairs_ms_per_1000_uniform']['prophetkv']:.2f}"))
        qp = cm._query_pairs(C, Q)
        rows_n0 = {"cacheblend": cl * (C + Q) + (L - cl) * Q, "prophetkv": 2 * L * Q}
        pairs_n0 = {"cacheblend": cl * ((C + Q) * (C + Q + 1) // 2) + (L - cl) * qp,
                    "prophetkv": 2 * L * qp}
        ia = {"rows_ms": {r: rows_n0[r] / full["rows"] * mean_full for r in rows_n0},
              "pairs_ms": {r: pairs_n0[r] / full["pairs"] * mean_full for r in pairs_n0}}
        self.assertEqual(d["intercept_analytic"]["rows"], rows_n0)
        self.assertEqual(d["intercept_analytic"]["pairs"], pairs_n0)

        b1 = (f"Slope. Over the six points the measured time is linear in the selected count: least-squares slope "
              f"{cb['slope']:.3f} ms per 1,000 tokens for CacheBlend and {pk['slope']:.3f} for ProphetKV (intercept "
              f"{cb['intercept']:.3f} / {pk['intercept']:.3f} ms, R\u00b2 {cb['r2']:.5f} / {pk['r2']:.5f}); the four points at p \u2265 0.1 give "
              f"{cb4['slope']:.3f} / {pk4['slope']:.3f} ms ({cb4['intercept']:.3f} / {pk4['intercept']:.3f} ms, R\u00b2 {cb4['r2']:.5f} / {pk4['r2']:.5f}), "
              f"the fit quoted above, so the two below-0.1 points sit on the same line. The analytic increment per 1,000 selected tokens is "
              f"{rgb:,} rows for CacheBlend ({rows_1k['cacheblend'] * 100:.2f} % of the {full['rows']:,} full rows) and {rgp:,} for ProphetKV "
              f"({rows_1k['prophetkv'] * 100:.2f} %), and {ppk['cacheblend']:,.0f} / {ppk['prophetkv']:,.0f} pairs "
              f"({pairs_1k['cacheblend'] * 100:.2f} % / {pairs_1k['prophetkv'] * 100:.2f} % of full pairs). Priced at the mean full prefill of the six runs "
              f"({mean_full:.2f} ms) the rows give {rows_ms['cacheblend']:.2f} / {rows_ms['prophetkv']:.2f} ms per 1,000 tokens and the pairs "
              f"{pairs_ms['cacheblend']:.2f} / {pairs_ms['prophetkv']:.2f} ms: the measured slope is "
              f"{(cb['slope'] / rows_ms['cacheblend'] - 1) * 100:.1f} % / {(pk['slope'] / rows_ms['prophetkv'] - 1) * 100:.1f} % above the rows price and "
              f"{(cb['slope'] / pairs_ms['cacheblend'] - 1) * 100:.1f} % / {(pk['slope'] / pairs_ms['prophetkv'] - 1) * 100:.1f} % above the pairs price.")
        self.assertIn(b1, norm)

        c0 = cm.cacheblend_cost(L, C, Q, 0.02, check_layer=cl)
        p0 = cm.prophetkv_cost(L, C, Q, 0.02)
        f0 = ms["full"][0]
        sp = _load("stage_profile_3b_example0_cudnn.json")
        self.assertEqual((sp["model"], sp["index"], sp["C"], sp["Q"], sp["p"], sp["n_selected"]),
                         ("Qwen/Qwen2.5-3B-Instruct", 0, 6005, 45, 0.2, 1201))
        sp_qp, sp_pk = sp["summary"]["query_pass"]["mean_ms"], sp["summary"]["prophetkv"]["mean_ms"]
        self.assertEqual((f"{sp_qp:.1f}", f"{sp_pk:.1f}"), ("36.8", "204.7"))
        b2 = (f"Level. At every p the measured time fraction is above both analytic fractions, and the measured line has a fixed part the model lacks. "
              f"At p = 0.02 the call is {P[0]['time_frac']['cacheblend']:.4f} / {P[0]['time_frac']['prophetkv']:.4f} of full "
              f"({ms['cacheblend'][0]:.2f} / {ms['prophetkv'][0]:.2f} ms of {f0:.2f} ms) against rows {c0['rows'] / full['rows']:.4f} / "
              f"{p0['rows'] / full['rows']:.4f} ({c0['rows'] / full['rows'] * f0:.2f} / {p0['rows'] / full['rows'] * f0:.2f} ms) and pairs "
              f"{c0['pairs'] / full['pairs']:.4f} / {p0['pairs'] / full['pairs']:.4f} ({c0['pairs'] / full['pairs'] * f0:.2f} / "
              f"{p0['pairs'] / full['pairs'] * f0:.2f} ms); at p = 0.5, {P[5]['time_frac']['cacheblend']:.4f} / {P[5]['time_frac']['prophetkv']:.4f} "
              f"({ms['cacheblend'][5]:.2f} / {ms['prophetkv'][5]:.2f} ms of {ms['full'][5]:.2f} ms) against rows {P[5]['rows_frac']['cacheblend']:.4f} / "
              f"{P[5]['rows_frac']['prophetkv']:.4f}. The six-point fit's intercepts ({cb['intercept']:.3f} / {pk['intercept']:.3f} ms) are extrapolations to "
              f"n = 0, not measured fixed costs; the analytic intercepts priced the same way are {ia['rows_ms']['cacheblend']:.2f} / {ia['rows_ms']['prophetkv']:.2f} ms "
              f"(rows) and {ia['pairs_ms']['cacheblend']:.2f} / {ia['pairs_ms']['prophetkv']:.2f} ms (pairs). So the measured fixed part exceeds the pairs price by "
              f"{cb['intercept'] - ia['pairs_ms']['cacheblend']:.1f} ms (CacheBlend) and {pk['intercept'] - ia['pairs_ms']['prophetkv']:.1f} ms (ProphetKV); "
              f"the ProphetKV excess over the rows price ({pk['intercept'] - ia['rows_ms']['prophetkv']:.1f} ms) exceeds CacheBlend's "
              f"({cb['intercept'] - ia['rows_ms']['cacheblend']:.1f} ms) by {(pk['intercept'] - ia['rows_ms']['prophetkv']) - (cb['intercept'] - ia['rows_ms']['cacheblend']):.1f} ms, "
              f"about the stage profile's measured Stage I `query_pass` time at 3B ({sp_qp:.1f} ms mean in its p = 0.2 run, which puts the whole ProphetKV call at "
              f"{sp_pk:.1f} ms against {ms['prophetkv'][3]:.2f} ms here) less the {ia['rows_ms']['prophetkv'] / 2:.1f} ms the rows model already charges Stage I's {L * Q:,} rows "
              f"({L * Q / full['rows'] * 100:.2f} % of full rows; its 9.77M pairs are {L * qp / full['pairs'] * 100:.2f} % of full pairs). "
              f"Stage I reads every layer's whole KV cache with only 45 query rows \u2014 memory traffic the arithmetic counters do not see.")
        self.assertIn(b2, norm)

        def rows_at(r, n):
            return rows_n0[r] + ((L - cl) if r == "cacheblend" else L) * n

        cross_rows = rows_n0["cacheblend"] - rows_n0["prophetkv"]
        pslope = {"cacheblend": (L - cl) * (C + 1) / 2.0, "prophetkv": L * (C + 1) / 2.0}
        cross_pairs = (pairs_n0["cacheblend"] - pairs_n0["prophetkv"]) / (pslope["prophetkv"] - pslope["cacheblend"])
        self.assertEqual(f"{cross_rows:,}", "4,385")
        self.assertEqual(f"{cross_pairs:,.0f}", "2,753")
        rows_pct = (rows_at("prophetkv", 600) / rows_at("cacheblend", 600) - 1) * 100
        # uniform pairs: PKV below CB while n <= floor(cross_pairs) = 2,753,
        # i.e. p < 2754 / C = 0.4586; rows: PKV below CB for n < 4,385
        pair_n_max = int(cross_pairs)
        self.assertEqual((pair_n_max, f"{cross_rows / C:.4f}", f"{(pair_n_max + 1) / C:.4f}"),
                         (2753, "0.7302", "0.4586"))
        b3 = (f"Ranking. The rows count puts ProphetKV below CacheBlend whenever n < {cross_rows:,} (p < {cross_rows / C:.4f}); at p = 0.1 that is "
              f"{rows_at('prophetkv', 600):,} against {rows_at('cacheblend', 600):,} rows ({um(f'{rows_pct:.1f}')} %). "
              f"The uniform pairs put it below for n ≤ {pair_n_max:,} (p < {(pair_n_max + 1) / C:.4f}; {P[2]['pairs_frac']['prophetkv']:.4f} against "
              f"{P[2]['pairs_frac']['cacheblend']:.4f} at p = 0.1) and marginally above at p = 0.5 ({P[5]['pairs_frac']['prophetkv']:.4f} against "
              f"{P[5]['pairs_frac']['cacheblend']:.4f}). Measured, ProphetKV is slower than CacheBlend at every p: "
              f"+{ms['prophetkv'][0] - ms['cacheblend'][0]:.2f} ms at p = 0.02 ({ms['prophetkv'][0] / ms['cacheblend'][0]:.2f}x), "
              f"+{ms['prophetkv'][2] - ms['cacheblend'][2]:.2f} ms at p = 0.1 ({ms['prophetkv'][2] / ms['cacheblend'][2]:.2f}x) and "
              f"+{ms['prophetkv'][5] - ms['cacheblend'][5]:.2f} ms at p = 0.5 ({ms['prophetkv'][5] / ms['cacheblend'][5]:.2f}x).")
        self.assertIn(b3, norm)

        pos = {}
        for i in range(4):
            mp = {"cacheblend": ex0["picks"]["cacheblend"][f"{ps[i]:g}"]["mean_pos"],
                  "prophetkv": ex0["picks"]["prophetkv"][f"{ps[i]:g}"]["mean_pos"]}
            for rule in ("cacheblend", "prophetkv"):
                self.assertEqual(ex0["picks"][rule][f"{ps[i]:g}"]["selected"], P[i]["selected"])
            cbx = cm.cacheblend_cost(L, C, Q, ps[i], check_layer=cl, mean_pos=mp["cacheblend"])
            pkx = cm.prophetkv_cost(L, C, Q, ps[i], mean_pos=mp["prophetkv"])
            cbu = cm.cacheblend_cost(L, C, Q, ps[i], check_layer=cl)
            pku = cm.prophetkv_cost(L, C, Q, ps[i])
            self.assertEqual(f"{cbx['pairs'] / full['pairs']:.4f}", f"{P[i]['pairs_frac_pos']['cacheblend']:.4f}")
            self.assertEqual(f"{pkx['pairs'] / full['pairs']:.4f}", f"{P[i]['pairs_frac_pos']['prophetkv']:.4f}")
            self.assertEqual(f"{cbu['pairs'] / full['pairs']:.4f}", f"{P[i]['pairs_frac']['cacheblend']:.4f}")
            self.assertEqual(f"{pku['pairs'] / full['pairs']:.4f}", f"{P[i]['pairs_frac']['prophetkv']:.4f}")
            pos[i] = {"mean_pos": mp, "cacheblend": cbx["pairs"] / full["pairs"],
                      "prophetkv": pkx["pairs"] / full["pairs"],
                      "uni_cacheblend": cbu["pairs"] / full["pairs"],
                      "uni_prophetkv": pku["pairs"] / full["pairs"]}
        mpk = [pos[i]["mean_pos"]["prophetkv"] for i in range(4)]
        mcb = [pos[i]["mean_pos"]["cacheblend"] for i in range(4)]
        uni = (C + 1) / 2.0
        b4 = ("Positions. The probe's example-0 selections sit late: mean selected index "
              + " / ".join(f"{x:,.1f}" for x in mpk) + f" of {C:,} for ProphetKV at p = 0.02 / 0.05 / 0.1 / 0.2 against "
              + " / ".join(f"{x:,.1f}" for x in mcb) + f" for CacheBlend (uniform mean {(C - 1) // 2:,}), i.e. "
              + " / ".join(f"{(x + 1) / uni:.3f}x" for x in mpk) + " as many pairs per selected row as the uniform assumption for ProphetKV and "
              + " / ".join(f"{(x + 1) / uni:.3f}x" for x in mcb) + " for CacheBlend. The pair fraction becomes "
              + " / ".join(f"{pos[i]['prophetkv']:.4f}" for i in range(4)) + " for ProphetKV ("
              + " / ".join(f"{(pos[i]['prophetkv'] / pos[i]['uni_prophetkv'] - 1) * 100:+.1f} %" for i in range(4))
              + ") and " + " / ".join(f"{pos[i]['cacheblend']:.4f}" for i in range(4)) + " for CacheBlend ("
              + " / ".join(f"{(pos[i]['cacheblend'] / pos[i]['uni_cacheblend'] - 1) * 100:+.1f} %" for i in range(4))
              + f"); with these positions the pair count puts ProphetKV above CacheBlend at p = 0.1 and 0.2 ({pos[2]['prophetkv']:.4f} against "
              f"{pos[2]['cacheblend']:.4f}; {pos[3]['prophetkv']:.4f} against {pos[3]['cacheblend']:.4f}) but not at "
              f"p = 0.02 and 0.05 ({pos[0]['prophetkv']:.4f} against {pos[0]['cacheblend']:.4f}; "
              f"{pos[1]['prophetkv']:.4f} against {pos[1]['cacheblend']:.4f}), and it stays below the measured time fraction at all four p. "
              f"The row count does not depend on positions.")
        self.assertIn(b4, norm)

        b5 = (f"Scope: one example (Musique example 0), one GPU, the six stored 3B p-sweep runs (full prefill {min(ms['full']):.2f}\u2013{max(ms['full']):.2f} ms) "
              f"and the probe's example-0 positions (`mask_position_musique_n30_p4.json`, 3B raw); no new GPU run. The probe and the six timing files are "
              f"separate stored runs: p = 0.02 and 0.05 come from one session, p = 0.1\u20130.5 from another, the positions from a third run. Pairs from the probe "
              f"use the stored 1-decimal `mean_pos`; the analytic ms figures price rows / pairs at the mean full prefill ({mean_full:.2f} ms) or the run's own "
              f"full; all of it is arithmetic, not a latency model.")
        self.assertIn(b5, norm)

        rdme = (f"Compared with the stored 3B GPU-time p sweep (`bench/cost_vs_timing.py`, `bench/results/cost_vs_timing_3b.json`, Musique example 0; "
                f"FINDINGS \u00a74), the analytic counts follow the slope of the reuse call with p (measured {cb['slope']:.2f} / {pk['slope']:.2f} ms per 1,000 "
                f"selected tokens against {rows_ms['cacheblend']:.2f} / {rows_ms['prophetkv']:.2f} ms priced from the rows and "
                f"{pairs_ms['cacheblend']:.2f} / {pairs_ms['prophetkv']:.2f} ms from the pairs) but not its level (measured fit intercepts "
                f"{cb['intercept']:.2f} / {pk['intercept']:.2f} ms against {ia['rows_ms']['cacheblend']:.2f} / {ia['rows_ms']['prophetkv']:.2f} ms rows and "
                f"{ia['pairs_ms']['cacheblend']:.2f} / {ia['pairs_ms']['prophetkv']:.2f} ms pairs), and the rows count ranks ProphetKV below CacheBlend at "
                f"every p of the sweep where the measured GPU time ranks it above.")
        self.assertIn(rdme, readme)

    def test_masked_attn_kernel_pairs_n3_p02_match_json(self):
        """Same-session default / cuDNN pairs at p = 0.2, n = 3: metadata
        (incl. cudnn_masked, timestamp, loadavg), samples vs summary, the
        table rows, diffs, ratios, R*, peaks, the comparison with the
        cross-run set-2 pairs, the bullets and README."""
        from bench.timing import sample_stats
        from prophetkv.scoring import top_p_count
        text = (ROOT / "docs" / "FINDINGS.md").read_text()
        norm = " ".join(text.split())
        readme = " ".join((ROOT / "README.md").read_text().split())
        ids = {"0.5b": "Qwen/Qwen2.5-0.5B-Instruct", "1.5b": "Qwen/Qwen2.5-1.5B-Instruct",
               "3b": "Qwen/Qwen2.5-3B-Instruct"}
        disp = {"0.5b": "Qwen2.5-0.5B", "1.5b": "Qwen2.5-1.5B", "3b": "Qwen2.5-3B"}
        TAGS = ("0.5b", "1.5b", "3b")
        SHAPES = [(0, 6005, 45), (1, 5823, 41), (2, 5938, 42)]
        S, stamps, load0 = {}, [], []
        for tag in TAGS:
            for k in ("cudnn", "default"):
                name = f"timing_{tag}_n3_p0.2_kernel_{k}.json"
                d = _load(name)
                self.assertEqual((d["model"], d["n"], d["start"], d["warmups"], d["repeats"], d["p"],
                                  d["masked_attention"], d["cudnn_masked"], d["layout"], d["softmax_domain"],
                                  d["dataset"], d["check_layer"], d["torch"], d["gpu"]),
                                 (ids[tag], 3, 0, 2, 20, 0.2, k, True if k == "cudnn" else None, "raw",
                                  "context", "../ref/cacheblend-ref/inputs/musique_s.json", 1,
                                  "2.12.1+cu130", "NVIDIA GeForce RTX 5080 Laptop GPU"), name)
                self.assertEqual([(e["index"], e["C"], e["Q"]) for e in d["examples"]], SHAPES, name)
                self.assertEqual(len(d["loadavg"]), 3)
                self.assertTrue(all(0.0 <= x < 24.0 for x in d["loadavg"]), name)
                stamps.append(d["timestamp"])
                load0.append(d["loadavg"][0])
                pooled = {"full": [], "cacheblend": [], "prophetkv": [], "chunks": []}
                for e in d["examples"]:
                    for m in ("full", "cacheblend", "prophetkv"):
                        self.assertEqual(len(e["modes"][m]["samples_ms"]), 20, (name, m))
                        pooled[m] += e["modes"][m]["samples_ms"]
                    self.assertEqual(len(e["chunks_samples_ms"]), 20, name)
                    pooled["chunks"] += e["chunks_samples_ms"]
                for m, xs in pooled.items():
                    self.assertEqual(len(xs), 60, (name, m))
                    self.assertEqual(d["summary"][m]["n_samples"], 60, (name, m))
                    self.assertEqual(d["summary"][m]["mean_ms"], round(sample_stats(xs)["mean"], 2), (name, m))
                for m in ("full", "cacheblend", "prophetkv"):
                    self.assertEqual(d["summary"][m]["mean_peak_mb"],
                                     round(sum(e["modes"][m]["peak_mb"] for e in d["examples"]) / 3, 1), (name, m))
                S[(tag, k)] = d["summary"]
        self.assertEqual(stamps, sorted(stamps))  # cudnn then default, 0.5b -> 1.5b -> 3b
        self.assertIn(
            "Same-session default / cuDNN pairs at p = 0.2, n = 3 (0.5B, 1.5B, 3B): the default kernel raises R* at every size, "
            "as the cross-run set-2 pairs said**", norm)

        def um(s):
            return s.replace("-", "\u2212")

        def rs(s, m):
            return s["chunks"]["mean_ms"] / (s["full"]["mean_ms"] - s[m]["mean_ms"])

        for tag in TAGS:
            for k in ("cudnn", "default"):
                s = S[(tag, k)]
                row = (f"| {disp[tag]} | `--masked-attention {k}` | {s['full']['mean_ms']:.2f} | {s['cacheblend']['mean_ms']:.2f} | "
                       f"{s['prophetkv']['mean_ms']:.2f} | {s['chunks']['mean_ms']:.2f} | {rs(s, 'cacheblend'):.2f} | "
                       f"{rs(s, 'prophetkv'):.2f} | {s['prophetkv']['mean_peak_mb']:.1f} |")
                self.assertEqual(text.count(row + "\n"), 1, row)

        def diff(tag, m):
            return S[(tag, "default")][m]["mean_ms"] - S[(tag, "cudnn")][m]["mean_ms"]

        self.assertEqual({tag: [round(diff(tag, m), 2) for m in ("full", "cacheblend", "prophetkv", "chunks")]
                          for tag in TAGS},
                         {"0.5b": [1.42, 13.51, 14.52, 2.03], "1.5b": [3.93, 32.0, 32.56, 8.84],
                          "3b": [3.48, 59.09, 62.15, 5.37]})
        rr = {(tag, k, m): rs(S[(tag, k)], m) for tag in TAGS for k in ("cudnn", "default")
              for m in ("cacheblend", "prophetkv")}
        self.assertEqual([f"{rr[('0.5b', k, m)]:.4f}" for k in ("cudnn", "default") for m in ("cacheblend", "prophetkv")],
                         ["1.9758", "2.1811", "2.2854", "2.5965"])
        self.assertEqual([f"{rr[('1.5b', k, m)]:.4f}" for k in ("cudnn", "default") for m in ("cacheblend", "prophetkv")],
                         ["1.6259", "1.7225", "1.8219", "1.9460"])
        self.assertEqual([f"{rr[('3b', k, m)]:.4f}" for k in ("cudnn", "default") for m in ("cacheblend", "prophetkv")],
                         ["1.5986", "1.6815", "1.7636", "1.8751"])
        dR = {tag: [rr[(tag, "default", m)] - rr[(tag, "cudnn", m)] for m in ("cacheblend", "prophetkv")]
              for tag in TAGS}
        self.assertEqual([f"{dR[t][i]:+.3f}" for t in TAGS for i in (0, 1)],
                         ["+0.310", "+0.415", "+0.196", "+0.224", "+0.165", "+0.194"])

        # the cross-run set-2 pairs recomputed from their stored files
        S2 = {"0.5b": (_load("timing_0.5b_n3_cudnn_r20.json")["summary"],
                       _load("timing_0.5b_n3_default_attn.json")["summary"]),
              "1.5b": (_load("timing_1.5b_n3_cudnn.json")["summary"],
                       _load("timing_1.5b_n3_default_attn.json")["summary"]),
              "3b": (_load("timing_3b_n3_cudnn.json")["summary"],
                     _load("timing_3b_n3_default_attn.json")["summary"])}
        d2 = {tag: [rs(S2[tag][1], m) - rs(S2[tag][0], m) for m in ("cacheblend", "prophetkv")] for tag in TAGS}
        self.assertEqual([f"{d2[t][i]:+.3f}" for t in TAGS for i in (0, 1)],
                         ["+0.373", "+0.469", "+0.200", "+0.236", "+0.196", "+0.219"])
        self.assertEqual([(dR[t][i] > 0) == (d2[t][i] > 0) for t in TAGS for i in (0, 1)], [True] * 6)
        dm = {tag: [dR[tag][i] - d2[tag][i] for i in (0, 1)] for tag in TAGS}
        self.assertEqual([um(f"{dm[t][i]:+.3f}") for t in TAGS for i in (0, 1)],
                         ["\u22120.063", "\u22120.053", "\u22120.004", "\u22120.013", "\u22120.031", "\u22120.025"])
        self.assertEqual((f"{min(abs(x) for v in dm.values() for x in v):.3f}",
                          f"{max(abs(x) for v in dm.values() for x in v):.3f}"), ("0.004", "0.063"))

        # bullets
        fulls = [S[(t, k)]["full"]["mean_ms"] for t in TAGS for k in ("cudnn", "default")]
        chs = [S[(t, k)]["chunks"]["mean_ms"] for t in TAGS for k in ("cudnn", "default")]
        s2full = [s["full"]["mean_ms"] for t in TAGS for s in S2[t]]
        s2ch = [s["chunks"]["mean_ms"] for t in TAGS for s in S2[t]]
        self.assertEqual((f"{min(fulls):.2f}", f"{max(fulls):.2f}", f"{min(chs):.2f}", f"{max(chs):.2f}"),
                         ("146.30", "881.55", "189.28", "1007.60"))
        self.assertEqual((f"{min(s2full):.2f}", f"{max(s2full):.2f}", f"{min(s2ch):.2f}", f"{max(s2ch):.2f}"),
                         ("109.56", "659.71", "141.45", "731.38"))
        self.assertEqual((f"{min(load0):.1f}", f"{max(load0):.1f}"), ("5.3", "13.0"))
        b1 = (f"Session: the six runs are the slow loaded profile \u2014 full prefill {min(fulls):.2f}\u2013{max(fulls):.2f} ms and chunk prefill "
              f"{min(chs):.2f}\u2013{max(chs):,.2f} ms against {min(s2full):.2f}\u2013{max(s2full):.2f} and "
              f"{min(s2ch):.2f}\u2013{max(s2ch):.2f} ms in the set-2 runs above (load average {min(load0):.1f}\u2013{max(load0):.1f} on 24 cores at the "
              f"run starts, from the JSON `loadavg`). The default run of each size came second and its controls are higher (full "
              f"+" + " / +".join(f"{diff(t, 'full'):.2f}" for t in TAGS) + " ms = +"
              + " % / +".join(f"{diff(t, 'full') / S[(t, 'cudnn')]['full']['mean_ms'] * 100:.2f}" for t in TAGS) + " %; chunks +"
              + " / +".join(f"{diff(t, 'chunks'):.2f}" for t in TAGS) + " ms = +"
              + " % / +".join(f"{diff(t, 'chunks') / S[(t, 'cudnn')]['chunks']['mean_ms'] * 100:.2f}" for t in TAGS) + " %), so the absolute gaps "
              f"(default \u2212 cuDNN) are, if anything, slightly inflated by drift, while R* is invariant to a common scaling; absolute times do "
              f"not compare with the set-2 runs, the within-pair differences do.")
        self.assertIn(b1, norm)

        parts = []
        for t in TAGS:
            parts.append(f"{disp[t].replace('Qwen2.5-', '')} {dR[t][0]:+.3f} / {dR[t][1]:+.3f} "
                         + ("queries " if t == "0.5b" else "")
                         + f"({rr[(t, 'cudnn', 'cacheblend')]:.2f} \u2192 {rr[(t, 'default', 'cacheblend')]:.2f}, "
                         f"{rr[(t, 'cudnn', 'prophetkv')]:.2f} \u2192 {rr[(t, 'default', 'prophetkv')]:.2f}; "
                         f"{dR[t][0] / rr[(t, 'cudnn', 'cacheblend')] * 100:+.1f} % / {dR[t][1] / rr[(t, 'cudnn', 'prophetkv')] * 100:+.1f} %)")
        b2 = ("In break-even terms (`R* = chunks / (full \u2212 mode)`) the default kernel raises R* at every size and for both rules: "
              + ", ".join(parts[:2]) + " and " + parts[2] + " (CacheBlend / ProphetKV). The cross-run set-2 pairs gave "
              + ", ".join(f"{d2[t][0]:+.3f} / {d2[t][1]:+.3f}" for t in TAGS[:2]) + " and "
              + f"{d2['3b'][0]:+.3f} / {d2['3b'][1]:+.3f} (the set-2 cuDNN side is an `auto` run, not a forced kernel; at these shapes "
              + "`auto` takes cuDNN): the same sign in all six cells and within "
              + f"{min(abs(x) for v in dm.values() for x in v):.3f}\u2013{max(abs(x) for v in dm.values() for x in v):.3f} queries of the set-2 values (0.5B "
              + " / ".join(um(f"{dm['0.5b'][i]:+.3f}") for i in (0, 1)) + ", 1.5B "
              + " / ".join(um(f"{dm['1.5b'][i]:+.3f}") for i in (0, 1)) + ", 3B "
              + " / ".join(um(f"{dm['3b'][i]:+.3f}") for i in (0, 1)) + ", same-session minus set 2).")
        self.assertIn(b2, norm)

        b3 = ("The kernel gap in absolute terms (default \u2212 cuDNN): "
              + " / ".join(f"{diff('0.5b', m):+.2f}" for m in ("cacheblend", "prophetkv")) + " ms on CacheBlend / ProphetKV at 0.5B ("
              + " / ".join(f"{S[('0.5b', 'default')][m]['mean_ms'] / S[('0.5b', 'cudnn')][m]['mean_ms']:.2f}x" for m in ("cacheblend", "prophetkv"))
              + " the cuDNN time), " + " / ".join(f"{diff('1.5b', m):+.2f}" for m in ("cacheblend", "prophetkv")) + " ms at 1.5B ("
              + " / ".join(f"{S[('1.5b', 'default')][m]['mean_ms'] / S[('1.5b', 'cudnn')][m]['mean_ms']:.2f}x" for m in ("cacheblend", "prophetkv"))
              + ") and " + " / ".join(f"{diff('3b', m):+.2f}" for m in ("cacheblend", "prophetkv")) + " ms at 3B ("
              + " / ".join(f"{S[('3b', 'default')][m]['mean_ms'] / S[('3b', 'cudnn')][m]['mean_ms']:.2f}x" for m in ("cacheblend", "prophetkv"))
              + ").")
        self.assertIn(b3, norm)

        pk_lo = S[("0.5b", "default")]["prophetkv"]["mean_peak_mb"] - S[("0.5b", "cudnn")]["prophetkv"]["mean_peak_mb"]
        pk_mid = S[("1.5b", "default")]["prophetkv"]["mean_peak_mb"] - S[("1.5b", "cudnn")]["prophetkv"]["mean_peak_mb"]
        pk_hi = S[("3b", "default")]["prophetkv"]["mean_peak_mb"] - S[("3b", "cudnn")]["prophetkv"]["mean_peak_mb"]
        self.assertEqual((f"{pk_lo:.1f}", f"{pk_mid:.1f}", f"{pk_hi:.1f}"), ("9.9", "0.8", "0.0"))
        b4 = (f"Which kernel ran is recorded in the JSONs (round-45 metadata): all three `cudnn` files have `cudnn_masked` true and all three "
              f"`default` files have it null. The ProphetKV peak memory is {pk_lo:.1f} MB lower with cuDNN at 0.5B "
              f"({S[('0.5b', 'cudnn')]['prophetkv']['mean_peak_mb']:.1f} against {S[('0.5b', 'default')]['prophetkv']['mean_peak_mb']:.1f} MB), "
              f"{pk_mid:.1f} MB lower at 1.5B ({S[('1.5b', 'cudnn')]['prophetkv']['mean_peak_mb']:.1f} against "
              f"{S[('1.5b', 'default')]['prophetkv']['mean_peak_mb']:.1f}) and the same to 0.1 MB at 3B ({S[('3b', 'cudnn')]['prophetkv']['mean_peak_mb']:.1f} MB).")
        self.assertIn(b4, norm)

        Rrows = [top_p_count(C, 0.2) + Q for _, C, Q in SHAPES]
        self.assertEqual(Rrows, [1246, 1205, 1229])
        b5 = ("Scope: Musique examples 0\u20132 (C / Q = 6,005 / 45, 5,823 / 41, 5,938 / 42; R = " + " / ".join(f"{r:,}" for r in Rrows)
              + " rows = selected + query), one GPU, 20 repeats after 2 warm-ups per mode, 60 samples per mode; at each size the `cudnn` and "
              f"`default` runs are same-session and back to back (cudnn then default) in the loaded profile (full {min(fulls):.2f}\u2013{max(fulls):.2f} ms); "
              "both are forced kernel paths on the current engine (`--masked-attention cudnn` / `default`); at R > 400 rows the default `auto` "
              "behaves as the `cudnn` run.")
        self.assertIn(b5, norm)

        rdme = ("Three same-session default / cuDNN pairs at p = 0.2 (n = 3, all three sizes; "
                "`bench/results/timing_{0.5b,1.5b,3b}_n3_p0.2_kernel_{cudnn,default}.json`) confirm the direction of the cross-run set-2 pairs in the loaded profile: "
                "the default kernel raises R* at every size by "
                + " / ".join(f"{dR[t][0]:.3f} / {dR[t][1]:.3f}" for t in TAGS[:1]) + " (0.5B), "
                + " / ".join(f"{dR[t][0]:.3f} / {dR[t][1]:.3f}" for t in TAGS[1:2]) + " (1.5B) and "
                + " / ".join(f"{dR[t][0]:.3f} / {dR[t][1]:.3f}" for t in TAGS[2:]) + " (3B) queries (CacheBlend / ProphetKV) (FINDINGS \u00a74).")
        self.assertIn(rdme, readme)

    def test_cost_vs_timing_0p5b_1p5b_match_json(self):
        """Analytic cost accounting vs the stored 0.5B / 1.5B GPU-time p
        sweeps: both stored result JSONs rebuilt from the timing files and
        the probe, the tables, the bullets and README."""
        from bench import cost_model as cm
        from bench.cost_vs_timing import build, fit_line
        text = (ROOT / "docs" / "FINDINGS.md").read_text()
        norm = " ".join(text.split())
        readme = " ".join((ROOT / "README.md").read_text().split())
        res_dir = ROOT / "bench" / "results"
        probe_path = res_dir / "mask_position_musique_n30_p4.json"
        ids = {"0.5b": "Qwen/Qwen2.5-0.5B-Instruct", "1.5b": "Qwen/Qwen2.5-1.5B-Instruct"}
        disp = {"0.5b": "Qwen2.5-0.5B", "1.5b": "Qwen2.5-1.5B"}
        Ls = {"0.5b": 24, "1.5b": 28}
        TAGS = ("0.5b", "1.5b")
        ps = [0.02, 0.05, 0.1, 0.2, 0.3, 0.5]
        NS = [120, 300, 600, 1201, 1801, 3002]
        C, Q, cl = 6005, 45, 1
        D = {tag: _load(f"cost_vs_timing_{tag}.json") for tag in TAGS}
        for tag in TAGS:
            self.assertEqual(build(ids[tag], res_dir, probe_path, 1), D[tag])
        probe = _load("mask_position_musique_n30_p4.json")

        def um(s):
            return s.replace("-", "\u2212")

        F, R = {}, {}
        for tag in TAGS:
            L = Ls[tag]
            d = D[tag]
            full = cm.full_cost(L, C, Q)
            self.assertEqual(d["full"], full)
            self.assertEqual((d["tool"], d["model"], d["dataset"], d["num_layers"], d["check_layer"],
                              d["C"], d["Q"], d["warmups"], d["repeats"], d["torch"], d["gpu"],
                              d["probe"], d["probe_example"]),
                             ("bench/cost_vs_timing.py", ids[tag],
                              "../ref/cacheblend-ref/inputs/musique_s.json", L, 1, C, Q, 2, 20,
                              "2.12.1+cu130", "NVIDIA GeForce RTX 5080 Laptop GPU",
                              "bench/results/mask_position_musique_n30_p4.json", 0))
            self.assertEqual(d["files"], [f"bench/results/timing_{tag}_n1_p{p:g}.json" for p in ps])
            T = [_load(f"timing_{tag}_n1_p{p:g}.json")["summary"] for p in ps]
            ex0 = [e for e in probe["models"][tag.upper()]["examples"]
                   if e["index"] == 0 and e["layout"] == "raw"][0]
            pts = []
            for i, p in enumerate(ps):
                n = NS[i]
                self.assertEqual(cm.top_p_count(C, p), n)
                cb = cm.cacheblend_cost(L, C, Q, p, check_layer=cl)
                pk = cm.prophetkv_cost(L, C, Q, p)
                pt = {"p": p, "selected": n,
                      "full_ms": T[i]["full"]["mean_ms"], "cacheblend_ms": T[i]["cacheblend"]["mean_ms"],
                      "prophetkv_ms": T[i]["prophetkv"]["mean_ms"],
                      "rows_frac": {"cacheblend": round(cb["rows"] / full["rows"], 4),
                                    "prophetkv": round(pk["rows"] / full["rows"], 4)},
                      "pairs_frac": {"cacheblend": round(cb["pairs"] / full["pairs"], 4),
                                     "prophetkv": round(pk["pairs"] / full["pairs"], 4)},
                      "time_frac": {"cacheblend": round(T[i]["cacheblend"]["mean_ms"] / T[i]["full"]["mean_ms"], 4),
                                    "prophetkv": round(T[i]["prophetkv"]["mean_ms"] / T[i]["full"]["mean_ms"], 4)}}
                rec_cb = ex0["picks"]["cacheblend"].get(f"{p:g}")
                rec_pk = ex0["picks"]["prophetkv"].get(f"{p:g}")
                if rec_cb is not None:
                    self.assertEqual((rec_cb["selected"], rec_pk["selected"]), (n, n))
                    mp = {"cacheblend": rec_cb["mean_pos"], "prophetkv": rec_pk["mean_pos"]}
                    cbp = cm.cacheblend_cost(L, C, Q, p, check_layer=cl, mean_pos=mp["cacheblend"])
                    pkp = cm.prophetkv_cost(L, C, Q, p, mean_pos=mp["prophetkv"])
                    pt["mean_pos"] = mp
                    pt["pairs_frac_pos"] = {"cacheblend": round(cbp["pairs"] / full["pairs"], 4),
                                            "prophetkv": round(pkp["pairs"] / full["pairs"], 4)}
                pts.append(pt)
            self.assertEqual(pts, d["points"])
            xs = [n / 1000.0 for n in NS]
            F[tag] = {}
            for r, k in (("cacheblend", "cacheblend_ms"), ("prophetkv", "prophetkv_ms")):
                ys = [pt[k] for pt in pts]
                f6, f4 = fit_line(xs, ys), fit_line(xs[2:], ys[2:])
                got = d["fit"][r]
                self.assertEqual((f"{f6['slope']:.3f}", f"{f6['intercept']:.3f}", f"{f6['r2']:.5f}",
                                  f"{f4['slope']:.3f}", f"{f4['intercept']:.3f}", f"{f4['r2']:.5f}"),
                                 (f"{got['slope_ms_per_1000']:.3f}", f"{got['intercept_ms']:.3f}", f"{got['r2']:.5f}",
                                  f"{got['slope_ms_per_1000_p10_plus']:.3f}", f"{got['intercept_ms_p10_plus']:.3f}",
                                  f"{got['r2_p10_plus']:.5f}"), (tag, r))
                F[tag][r] = {"6": f6, "4": f4}
            mean_full = sum(t["full"]["mean_ms"] for t in T) / 6
            self.assertEqual(f"{mean_full:.2f}", f"{d['mean_full_ms']:.2f}")
            rows_1k = {"cacheblend": (L - cl) * 1000 / full["rows"], "prophetkv": L * 1000 / full["rows"]}
            pairs_1k = {"cacheblend": (L - cl) * 1000 * (C + 1) / 2.0 / full["pairs"],
                        "prophetkv": L * 1000 * (C + 1) / 2.0 / full["pairs"]}
            qp = cm._query_pairs(C, Q)
            rows_n0 = {"cacheblend": cl * (C + Q) + (L - cl) * Q, "prophetkv": 2 * L * Q}
            pairs_n0 = {"cacheblend": cl * ((C + Q) * (C + Q + 1) // 2) + (L - cl) * qp,
                        "prophetkv": 2 * L * qp}
            rows_ms = {r: rows_1k[r] * mean_full for r in rows_1k}
            pairs_ms = {r: pairs_1k[r] * mean_full for r in pairs_1k}
            ia_rows = {r: rows_n0[r] / full["rows"] * mean_full for r in rows_n0}
            ia_pairs = {r: pairs_n0[r] / full["pairs"] * mean_full for r in pairs_n0}
            M, IA = d["marginal"], d["intercept_analytic"]
            self.assertEqual((M["rows_per_1000"], M["pairs_per_1000_uniform"]),
                             ({"cacheblend": (L - cl) * 1000, "prophetkv": L * 1000},
                              {"cacheblend": round((L - cl) * 1000 * (C + 1) / 2.0, 1),
                               "prophetkv": round(L * 1000 * (C + 1) / 2.0, 1)}))
            self.assertEqual((f"{rows_1k['cacheblend']:.5f}", f"{rows_1k['prophetkv']:.5f}",
                              f"{pairs_1k['cacheblend']:.5f}", f"{pairs_1k['prophetkv']:.5f}"),
                             (f"{M['rows_frac_per_1000']['cacheblend']:.5f}", f"{M['rows_frac_per_1000']['prophetkv']:.5f}",
                              f"{M['pairs_frac_per_1000_uniform']['cacheblend']:.5f}", f"{M['pairs_frac_per_1000_uniform']['prophetkv']:.5f}"))
            self.assertEqual((f"{rows_ms['cacheblend']:.2f}", f"{rows_ms['prophetkv']:.2f}",
                              f"{pairs_ms['cacheblend']:.2f}", f"{pairs_ms['prophetkv']:.2f}"),
                             (f"{M['rows_ms_per_1000']['cacheblend']:.2f}", f"{M['rows_ms_per_1000']['prophetkv']:.2f}",
                              f"{M['pairs_ms_per_1000_uniform']['cacheblend']:.2f}", f"{M['pairs_ms_per_1000_uniform']['prophetkv']:.2f}"))
            self.assertEqual((IA["rows"], IA["pairs"]), (rows_n0, pairs_n0))
            self.assertEqual((f"{ia_rows['cacheblend']:.2f}", f"{ia_rows['prophetkv']:.2f}",
                              f"{ia_pairs['cacheblend']:.2f}", f"{ia_pairs['prophetkv']:.2f}"),
                             (f"{IA['rows_ms']['cacheblend']:.2f}", f"{IA['rows_ms']['prophetkv']:.2f}",
                              f"{IA['pairs_ms']['cacheblend']:.2f}", f"{IA['pairs_ms']['prophetkv']:.2f}"))
            R[tag] = {"pts": pts, "full": full, "mean_full": mean_full, "rows_1k": rows_1k, "pairs_1k": pairs_1k,
                      "rows_ms": rows_ms, "pairs_ms": pairs_ms, "rows_n0": rows_n0, "pairs_n0": pairs_n0,
                      "ia_rows": ia_rows, "ia_pairs": ia_pairs, "L": L,
                      "rows_1k_n": {"cacheblend": (L - cl) * 1000, "prophetkv": L * 1000},
                      "pairs_1k_n": {"cacheblend": (L - cl) * 1000 * (C + 1) / 2.0, "prophetkv": L * 1000 * (C + 1) / 2.0}}

        for tag in TAGS:
            for pt in D[tag]["points"]:
                pos = pt.get("pairs_frac_pos")
                pc = f"{pos['cacheblend']:.4f}" if pos else "\u2013"
                pp = f"{pos['prophetkv']:.4f}" if pos else "\u2013"
                row = (f"| {disp[tag]} | {pt['p']:g} | {pt['selected']:,} | {pt['rows_frac']['cacheblend']:.4f} | {pt['rows_frac']['prophetkv']:.4f} | "
                       f"{pt['pairs_frac']['cacheblend']:.4f} | {pt['pairs_frac']['prophetkv']:.4f} | {pc} | {pp} | "
                       f"{pt['time_frac']['cacheblend']:.4f} | {pt['time_frac']['prophetkv']:.4f} |")
                self.assertEqual(text.count(row + "\n"), 1, row)
        self.assertIn(
            "Analytic cost accounting vs measured GPU time at 0.5B and 1.5B: the same picture as at 3B \u2014 the counts follow the slope to 5\u201318 %, "
            "miss the fixed part, and the rows count puts ProphetKV below CacheBlend at every p of the sweeps**", norm)

        a, b = R["0.5b"], R["1.5b"]
        fa, fb = F["0.5b"], F["1.5b"]
        xs6 = [n / 1000.0 for n in NS]
        for tag in TAGS:
            for rule, k in (("cacheblend", "cacheblend_ms"), ("prophetkv", "prophetkv_ms")):
                ys = [pt[k] for pt in R[tag]["pts"]]
                f4, f6 = F[tag][rule]["4"], F[tag][rule]["6"]
                res = [ys[i] - (f4["intercept"] + f4["slope"] * xs6[i]) for i in (0, 1)]
                self.assertGreater(res[0], 0.0, (tag, rule))  # low-p points sit above the four-point line
                self.assertGreater(res[1], 0.0, (tag, rule))
                self.assertLess(f6["slope"], f4["slope"], (tag, rule))
                if tag == "0.5b":
                    self.assertGreater(res[1], 4.0, (tag, rule))
        b1 = (f"Slope. Over the six points the measured slope is {F['0.5b']['cacheblend']['6']['slope']:.3f} ms per 1,000 selected tokens for CacheBlend and "
              f"{F['0.5b']['prophetkv']['6']['slope']:.3f} for ProphetKV at 0.5B (intercept {F['0.5b']['cacheblend']['6']['intercept']:.3f} / "
              f"{F['0.5b']['prophetkv']['6']['intercept']:.3f} ms, R\u00b2 {F['0.5b']['cacheblend']['6']['r2']:.5f} / {F['0.5b']['prophetkv']['6']['r2']:.5f}) and "
              f"{F['1.5b']['cacheblend']['6']['slope']:.3f} / {F['1.5b']['prophetkv']['6']['slope']:.3f} at 1.5B "
              f"({F['1.5b']['cacheblend']['6']['intercept']:.3f} / {F['1.5b']['prophetkv']['6']['intercept']:.3f} ms, R\u00b2 "
              f"{F['1.5b']['cacheblend']['6']['r2']:.5f} / {F['1.5b']['prophetkv']['6']['r2']:.5f}); the four points at p \u2265 0.1 give "
              f"{F['0.5b']['cacheblend']['4']['slope']:.3f} / {F['0.5b']['prophetkv']['4']['slope']:.3f} ms at 0.5B "
              f"({F['0.5b']['cacheblend']['4']['intercept']:.3f} / {F['0.5b']['prophetkv']['4']['intercept']:.3f} ms, R\u00b2 "
              f"{F['0.5b']['cacheblend']['4']['r2']:.5f} / {F['0.5b']['prophetkv']['4']['r2']:.5f}) and "
              f"{F['1.5b']['cacheblend']['4']['slope']:.3f} / {F['1.5b']['prophetkv']['4']['slope']:.3f} ms at 1.5B "
              f"({F['1.5b']['cacheblend']['4']['intercept']:.3f} / {F['1.5b']['prophetkv']['4']['intercept']:.3f} ms, R\u00b2 "
              f"{F['1.5b']['cacheblend']['4']['r2']:.5f} / {F['1.5b']['prophetkv']['4']['r2']:.5f}), the fits quoted in the p-sweep sections above "
              f"(at 0.5B the two cuDNN low-p points sit above the four-point line, so the six-point slope is the smaller). The analytic increment per 1,000 "
              f"selected tokens is {a['rows_1k_n']['cacheblend']:,} rows for CacheBlend ({a['rows_1k']['cacheblend'] * 100:.2f} % of the {a['full']['rows']:,} "
              f"full rows) and {a['rows_1k_n']['prophetkv']:,} for ProphetKV ({a['rows_1k']['prophetkv'] * 100:.2f} %), and {a['pairs_1k_n']['cacheblend']:,.0f} / "
              f"{a['pairs_1k_n']['prophetkv']:,.0f} pairs ({a['pairs_1k']['cacheblend'] * 100:.2f} % / {a['pairs_1k']['prophetkv'] * 100:.2f} %) at 0.5B; "
              f"{b['rows_1k_n']['cacheblend']:,} / {b['rows_1k_n']['prophetkv']:,} rows ({b['rows_1k']['cacheblend'] * 100:.2f} % / "
              f"{b['rows_1k']['prophetkv'] * 100:.2f} % of {b['full']['rows']:,}) and {b['pairs_1k_n']['cacheblend']:,.0f} / {b['pairs_1k_n']['prophetkv']:,.0f} "
              f"pairs ({b['pairs_1k']['cacheblend'] * 100:.2f} % / {b['pairs_1k']['prophetkv'] * 100:.2f} %) at 1.5B. Priced at the mean full prefill "
              f"({a['mean_full']:.2f} / {b['mean_full']:.2f} ms) the rows give {a['rows_ms']['cacheblend']:.2f} / {a['rows_ms']['prophetkv']:.2f} ms at 0.5B "
              f"and {b['rows_ms']['cacheblend']:.2f} / {b['rows_ms']['prophetkv']:.2f} ms at 1.5B: the four-point measured slope is "
              f"{(F['0.5b']['cacheblend']['4']['slope'] / a['rows_ms']['cacheblend'] - 1) * 100:.1f} % / {(F['0.5b']['prophetkv']['4']['slope'] / a['rows_ms']['prophetkv'] - 1) * 100:.1f} % "
              f"above them at 0.5B and {(F['1.5b']['cacheblend']['4']['slope'] / b['rows_ms']['cacheblend'] - 1) * 100:.1f} % / "
              f"{(F['1.5b']['prophetkv']['4']['slope'] / b['rows_ms']['prophetkv'] - 1) * 100:.1f} % at 1.5B (six-point: "
              f"{(F['0.5b']['cacheblend']['6']['slope'] / a['rows_ms']['cacheblend'] - 1) * 100:.1f} % / {(F['0.5b']['prophetkv']['6']['slope'] / a['rows_ms']['prophetkv'] - 1) * 100:.1f} % and "
              f"{(F['1.5b']['cacheblend']['6']['slope'] / b['rows_ms']['cacheblend'] - 1) * 100:.1f} % / {(F['1.5b']['prophetkv']['6']['slope'] / b['rows_ms']['prophetkv'] - 1) * 100:.1f} %). "
              f"Against the pairs price the four-point slope is "
              f"{(F['0.5b']['cacheblend']['4']['slope'] / a['pairs_ms']['cacheblend'] - 1) * 100:.1f} % / {(F['0.5b']['prophetkv']['4']['slope'] / a['pairs_ms']['prophetkv'] - 1) * 100:.1f} % "
              f"(0.5B) and {(F['1.5b']['cacheblend']['4']['slope'] / b['pairs_ms']['cacheblend'] - 1) * 100:.1f} % / "
              f"{(F['1.5b']['prophetkv']['4']['slope'] / b['pairs_ms']['prophetkv'] - 1) * 100:.1f} % (1.5B) above it (six-point: "
              f"{(F['0.5b']['cacheblend']['6']['slope'] / a['pairs_ms']['cacheblend'] - 1) * 100:.1f} % / {(F['0.5b']['prophetkv']['6']['slope'] / a['pairs_ms']['prophetkv'] - 1) * 100:.1f} % and "
              f"{(F['1.5b']['cacheblend']['6']['slope'] / b['pairs_ms']['cacheblend'] - 1) * 100:.1f} % / {(F['1.5b']['prophetkv']['6']['slope'] / b['pairs_ms']['prophetkv'] - 1) * 100:.1f} %).")
        self.assertIn(b1, norm)

        # Level
        for tag in TAGS:
            for pt in R[tag]["pts"]:
                for rule in ("cacheblend", "prophetkv"):
                    self.assertGreater(pt["time_frac"][rule], pt["rows_frac"][rule], (tag, pt["p"], rule))
                    self.assertGreater(pt["time_frac"][rule], pt["pairs_frac"][rule], (tag, pt["p"], rule))
        sp = {tag: _load(f"stage_profile_{tag}_example0_cudnn.json") for tag in TAGS}
        for tag in TAGS:
            self.assertEqual((sp[tag]["model"], sp[tag]["C"], sp[tag]["Q"], sp[tag]["p"], sp[tag]["n_selected"]),
                             (ids[tag], C, Q, 0.2, 1201))
        sp3 = _load("stage_profile_3b_example0_cudnn.json")
        d3 = _load("cost_vs_timing_3b.json")
        qp = {tag: sp[tag]["summary"]["query_pass"]["mean_ms"] for tag in TAGS}
        qp3 = sp3["summary"]["query_pass"]["mean_ms"]
        stage_rows = {tag: Ls[tag] * Q / R[tag]["full"]["rows"] * R[tag]["mean_full"] for tag in TAGS}
        stage_rows3 = 36 * Q / d3["full"]["rows"] * d3["mean_full_ms"]
        self.assertEqual((f"{qp['0.5b']:.2f}", f"{qp['1.5b']:.2f}", f"{qp3:.1f}"), ("12.86", "21.41", "36.8"))
        self.assertEqual((f"{stage_rows['0.5b']:.2f}", f"{stage_rows['1.5b']:.2f}", f"{stage_rows3:.1f}"), ("0.85", "2.45", "5.0"))
        ex = {tag: {r: D[tag]["fit"][r]["intercept_ms"] - R[tag]["ia_rows"][r] for r in ("cacheblend", "prophetkv")} for tag in TAGS}
        exd = {tag: ex[tag]["prophetkv"] - ex[tag]["cacheblend"] for tag in TAGS}
        ex3 = {r: d3["fit"][r]["intercept_ms"] - d3["intercept_analytic"]["rows_ms"][r] for r in ("cacheblend", "prophetkv")}
        exd3 = ex3["prophetkv"] - ex3["cacheblend"]
        self.assertEqual((f"{exd['0.5b']:.1f}", f"{exd['1.5b']:.1f}", f"{exd3:.1f}"), ("9.8", "18.5", "30.6"))
        stage_net3 = float(f"{qp3:.1f}") - float(f"{stage_rows3:.1f}")
        self.assertEqual(f"{stage_net3:.1f}", "31.8")
        c0 = {tag: cm.cacheblend_cost(Ls[tag], C, Q, 0.02, check_layer=cl) for tag in TAGS}
        p0 = {tag: cm.prophetkv_cost(Ls[tag], C, Q, 0.02) for tag in TAGS}

        def lvl(tag):
            r, P = R[tag], R[tag]["pts"]
            full = r["full"]
            f0, f5 = P[0]["full_ms"], P[5]["full_ms"]
            c, p = c0[tag], p0[tag]
            return (f"{P[0]['time_frac']['cacheblend']:.4f} / {P[0]['time_frac']['prophetkv']:.4f}"
                    + (" of full " if tag == "0.5b" else " ")
                    + f"({P[0]['cacheblend_ms']:.2f} / {P[0]['prophetkv_ms']:.2f} ms of {f0:.2f} ms) against rows "
                    f"{c['rows'] / full['rows']:.4f} / {p['rows'] / full['rows']:.4f} ({c['rows'] / full['rows'] * f0:.2f} / "
                    f"{p['rows'] / full['rows'] * f0:.2f} ms) and pairs {c['pairs'] / full['pairs']:.4f} / {p['pairs'] / full['pairs']:.4f} "
                    f"({c['pairs'] / full['pairs'] * f0:.2f} / {p['pairs'] / full['pairs'] * f0:.2f} ms); at p = 0.5, "
                    f"{P[5]['time_frac']['cacheblend']:.4f} / {P[5]['time_frac']['prophetkv']:.4f} "
                    f"({P[5]['cacheblend_ms']:.2f} / {P[5]['prophetkv_ms']:.2f} ms of {f5:.2f} ms) against rows "
                    f"{P[5]['rows_frac']['cacheblend']:.4f} / {P[5]['rows_frac']['prophetkv']:.4f}")

        b2 = (f"Level. At every p the measured time fraction is above both analytic fractions. At 0.5B p = 0.02 the call is {lvl('0.5b')}. "
              f"At 1.5B p = 0.02: {lvl('1.5b')}. The six-point intercepts ({fa['cacheblend']['6']['intercept']:.3f} / "
              f"{fa['prophetkv']['6']['intercept']:.3f} ms at 0.5B, {fb['cacheblend']['6']['intercept']:.3f} / "
              f"{fb['prophetkv']['6']['intercept']:.3f} ms at 1.5B; extrapolations to n = 0, not measured fixed costs) exceed the analytic "
              f"n = 0 intercepts: rows {a['ia_rows']['cacheblend']:.2f} / {a['ia_rows']['prophetkv']:.2f} and "
              f"{b['ia_rows']['cacheblend']:.2f} / {b['ia_rows']['prophetkv']:.2f} ms, pairs {a['ia_pairs']['cacheblend']:.2f} / "
              f"{a['ia_pairs']['prophetkv']:.2f} and {b['ia_pairs']['cacheblend']:.2f} / {b['ia_pairs']['prophetkv']:.2f} ms. "
              f"The ProphetKV excess over the rows price ({ex['0.5b']['prophetkv']:.1f} / {ex['1.5b']['prophetkv']:.1f} ms) exceeds "
              f"CacheBlend's ({ex['0.5b']['cacheblend']:.1f} / {ex['1.5b']['cacheblend']:.1f} ms) by {exd['0.5b']:.1f} ms at 0.5B and "
              f"{exd['1.5b']:.1f} ms at 1.5B, about the stage profile's measured Stage I `query_pass` time ({qp['0.5b']:.2f} / "
              f"{qp['1.5b']:.2f} ms) less the rows price of the L \u00d7 Q Stage I rows ({stage_rows['0.5b']:.2f} / {stage_rows['1.5b']:.2f} ms): "
              f"{qp['0.5b'] - stage_rows['0.5b']:.1f} / {qp['1.5b'] - stage_rows['1.5b']:.1f} ms (at 3B: {exd3:.1f} against {stage_net3:.1f} ms).")
        self.assertIn(b2, norm)

        cross_rows = {tag: R[tag]["rows_n0"]["cacheblend"] - R[tag]["rows_n0"]["prophetkv"] for tag in TAGS}
        pslope = {tag: {"cacheblend": (Ls[tag] - cl) * (C + 1) / 2.0, "prophetkv": Ls[tag] * (C + 1) / 2.0} for tag in TAGS}
        cross_pairs = {tag: (R[tag]["pairs_n0"]["cacheblend"] - R[tag]["pairs_n0"]["prophetkv"])
                       / (pslope[tag]["prophetkv"] - pslope[tag]["cacheblend"]) for tag in TAGS}
        pair_n_max = {tag: int(cross_pairs[tag]) for tag in TAGS}
        self.assertEqual((cross_rows["0.5b"], cross_rows["1.5b"], pair_n_max["0.5b"], pair_n_max["1.5b"]),
                         (4925, 4745, 3837, 3475))
        self.assertGreater(float(cross_pairs["0.5b"]), pair_n_max["0.5b"])
        self.assertGreater(float(cross_pairs["1.5b"]), pair_n_max["1.5b"])

        def rows_at(tag, rule, n):
            L = Ls[tag]
            return R[tag]["rows_n0"][rule] + ((L - cl) if rule == "cacheblend" else L) * n

        for tag in TAGS:
            for pt in R[tag]["pts"]:
                self.assertLess(pt["selected"], pair_n_max[tag])
                self.assertLess(rows_at(tag, "prophetkv", pt["selected"]), rows_at(tag, "cacheblend", pt["selected"]))
                self.assertLess(pt["pairs_frac"]["prophetkv"], pt["pairs_frac"]["cacheblend"])
                self.assertGreater(pt["time_frac"]["prophetkv"], pt["time_frac"]["cacheblend"])
        L3 = 36
        qp3_ = cm._query_pairs(C, Q)
        pn3 = {"cacheblend": (C + Q) * (C + Q + 1) // 2 + (L3 - 1) * qp3_, "prophetkv": 2 * L3 * qp3_}
        cross_pairs3 = (pn3["cacheblend"] - pn3["prophetkv"]) / ((C + 1) / 2.0)
        self.assertEqual(int(cross_pairs3), 2753)

        def dif(tag, i):
            P = R[tag]["pts"]
            return P[i]["prophetkv_ms"] - P[i]["cacheblend_ms"]

        def rat(tag, i):
            P = R[tag]["pts"]
            return P[i]["prophetkv_ms"] / P[i]["cacheblend_ms"]

        self.assertEqual((min(range(6), key=lambda i: dif("0.5b", i)), max(range(6), key=lambda i: dif("0.5b", i))), (0, 5))
        self.assertEqual((min(range(6), key=lambda i: dif("1.5b", i)), max(range(6), key=lambda i: dif("1.5b", i))), (1, 5))
        self.assertEqual(max(range(6), key=lambda i: rat("1.5b", i)), 0)
        b3 = (f"Ranking. The rows count puts ProphetKV below CacheBlend for n < {cross_rows['0.5b']:,} at 0.5B and n < {cross_rows['1.5b']:,} at 1.5B, "
              f"the uniform pairs for n \u2264 {pair_n_max['0.5b']:,} and n \u2264 {pair_n_max['1.5b']:,} \u2014 below at every p of both sweeps "
              f"(the sweep's largest n is {NS[5]:,}; at 3B the uniform pairs put it below for n \u2264 {int(cross_pairs3):,}). Measured, ProphetKV is slower "
              f"than CacheBlend at every p: at 0.5B from +{dif('0.5b', 0):.2f} ms at p = 0.02 ({rat('0.5b', 0):.2f}x) to +{dif('0.5b', 5):.2f} ms at "
              f"p = 0.5 ({rat('0.5b', 5):.2f}x), at 1.5B from +{dif('1.5b', 1):.2f} ms at p = 0.05 ({rat('1.5b', 1):.2f}x) to +{dif('1.5b', 5):.2f} ms "
              f"at p = 0.5 ({rat('1.5b', 5):.2f}x) (the largest 1.5B ratio is {rat('1.5b', 0):.2f}x at p = 0.02, +{dif('1.5b', 0):.2f} ms).")
        self.assertIn(b3, norm)

        pos = {}
        for tag in TAGS:
            L = Ls[tag]
            ex0 = [e for e in probe["models"][tag.upper()]["examples"] if e["index"] == 0 and e["layout"] == "raw"][0]
            pos[tag] = []
            for i in range(4):
                mp = {"cacheblend": ex0["picks"]["cacheblend"][f"{ps[i]:g}"]["mean_pos"],
                      "prophetkv": ex0["picks"]["prophetkv"][f"{ps[i]:g}"]["mean_pos"]}
                for rule in ("cacheblend", "prophetkv"):
                    self.assertEqual(ex0["picks"][rule][f"{ps[i]:g}"]["selected"], NS[i])
                cbx = cm.cacheblend_cost(L, C, Q, ps[i], check_layer=cl, mean_pos=mp["cacheblend"])
                pkx = cm.prophetkv_cost(L, C, Q, ps[i], mean_pos=mp["prophetkv"])
                cbu = cm.cacheblend_cost(L, C, Q, ps[i], check_layer=cl)
                pku = cm.prophetkv_cost(L, C, Q, ps[i])
                self.assertEqual(f"{pkx['pairs'] / R[tag]['full']['pairs']:.4f}", f"{D[tag]['points'][i]['pairs_frac_pos']['prophetkv']:.4f}")
                self.assertEqual(f"{cbx['pairs'] / R[tag]['full']['pairs']:.4f}", f"{D[tag]['points'][i]['pairs_frac_pos']['cacheblend']:.4f}")
                pos[tag].append({"mean_pos": mp, "cacheblend": cbx["pairs"] / R[tag]["full"]["pairs"],
                                 "prophetkv": pkx["pairs"] / R[tag]["full"]["pairs"],
                                 "uni_cacheblend": cbu["pairs"] / R[tag]["full"]["pairs"],
                                 "uni_prophetkv": pku["pairs"] / R[tag]["full"]["pairs"]})
        for tag in TAGS:
            for i in range(4):
                self.assertEqual(f"{pos[tag][i]['mean_pos']['prophetkv']:.1f}", f"{D[tag]['points'][i]['mean_pos']['prophetkv']:.1f}")
                self.assertGreater(pos[tag][i]["mean_pos"]["prophetkv"], (C - 1) // 2)
        for i in (0, 1):
            self.assertLess(pos["0.5b"][i]["mean_pos"]["cacheblend"], (C - 1) // 2)
        uni = (C + 1) / 2.0
        ab = {tag: [i for i in range(4) if pos[tag][i]["prophetkv"] > pos[tag][i]["cacheblend"]] for tag in TAGS}
        self.assertEqual((ab["0.5b"], ab["1.5b"]), ([1, 2, 3], [2, 3]))
        for tag in TAGS:
            for i in range(4):
                self.assertLess(pos[tag][i]["prophetkv"], D[tag]["points"][i]["time_frac"]["prophetkv"])
                self.assertLess(pos[tag][i]["cacheblend"], D[tag]["points"][i]["time_frac"]["cacheblend"])

        def xpos(tag, key):
            return " / ".join(f"{x['mean_pos'][key]:,.1f}" for x in pos[tag])

        def xrat(tag, key):
            return " / ".join(f"{(x['mean_pos'][key] + 1) / uni:.3f}x" for x in pos[tag])

        def xfrac(tag, key):
            return " / ".join(f"{x[key]:.4f}" for x in pos[tag])

        def xpct(tag, rule):
            return " / ".join(um(f"{(x[rule] / x['uni_' + rule] - 1) * 100:+.1f} %") for x in pos[tag])

        b4 = ("Positions. The probe's example-0 selections lean late for ProphetKV at 0.5B: mean selected index "
              + xpos("0.5b", "prophetkv") + f" of {C:,} at p = 0.02 / 0.05 / 0.1 / 0.2 (" + xrat("0.5b", "prophetkv")
              + " the uniform pairs per row) against CacheBlend " + xpos("0.5b", "cacheblend") + " (" + xrat("0.5b", "cacheblend")
              + " \u2014 slightly early at p = 0.02 / 0.05); at 1.5B " + xpos("1.5b", "prophetkv") + " (" + xrat("1.5b", "prophetkv")
              + ") against " + xpos("1.5b", "cacheblend") + " (" + xrat("1.5b", "cacheblend") + f") (uniform mean {(C - 1) // 2:,}). "
              + "The pair fraction becomes " + xfrac("0.5b", "prophetkv") + " for ProphetKV (" + xpct("0.5b", "prophetkv") + ") and "
              + xfrac("0.5b", "cacheblend") + " for CacheBlend (" + xpct("0.5b", "cacheblend") + ") at 0.5B, and "
              + xfrac("1.5b", "prophetkv") + " (" + xpct("1.5b", "prophetkv") + ") and " + xfrac("1.5b", "cacheblend")
              + " (" + xpct("1.5b", "cacheblend") + ") at 1.5B. With these positions the pair count puts ProphetKV above CacheBlend at 0.5B p = "
              + " / ".join(f"{ps[i]:g}" for i in ab["0.5b"]) + " ("
              + "; ".join(f"{pos['0.5b'][i]['prophetkv']:.4f} against {pos['0.5b'][i]['cacheblend']:.4f}" for i in ab["0.5b"])
              + ") but not at p = 0.02, and at 1.5B p = " + " / ".join(f"{ps[i]:g}" for i in ab["1.5b"]) + " ("
              + "; ".join(f"{pos['1.5b'][i]['prophetkv']:.4f} against {pos['1.5b'][i]['cacheblend']:.4f}" for i in ab["1.5b"])
              + ") but not at p = 0.02 / 0.05; it stays below the measured time fraction at all four p at both sizes.")
        self.assertIn(b4, norm)

        from prophetkv.hf_engine import DEFAULT_KERNEL_HEADS, DEFAULT_KERNEL_ROWS_MAX, prefer_default_kernel
        Rq = [n + Q for n in NS]
        self.assertEqual(Rq, [165, 345, 645, 1246, 1846, 3047])
        self.assertEqual((DEFAULT_KERNEL_HEADS, DEFAULT_KERNEL_ROWS_MAX), ((14, 2, 64), 400))
        self.assertEqual([prefer_default_kernel(*DEFAULT_KERNEL_HEADS, n) for n in Rq],
                         [True, True, False, False, False, False])
        self.assertEqual([prefer_default_kernel(12, 2, 128, n) for n in Rq], [False] * 6)  # 1.5B head shape
        rng = {tag: (min(pt["full_ms"] for pt in R[tag]["pts"]), max(pt["full_ms"] for pt in R[tag]["pts"])) for tag in TAGS}
        self.assertEqual((f"{rng['0.5b'][0]:.2f}", f"{rng['0.5b'][1]:.2f}", f"{rng['1.5b'][0]:.2f}", f"{rng['1.5b'][1]:.2f}"),
                         ("113.29", "115.14", "326.27", "331.69"))
        b5 = (f"Scope: 0.5B and 1.5B Musique example 0 (C = {C:,}, Q = {Q}), one GPU, the six stored p-sweep runs per size "
              f"(full prefill {rng['0.5b'][0]:.2f}\u2013{rng['0.5b'][1]:.2f} ms at 0.5B and {rng['1.5b'][0]:.2f}\u2013{rng['1.5b'][1]:.2f} ms at 1.5B) "
              f"and the probe's example-0 positions (`mask_position_musique_n30_p4.json`); the probe and the timing files are separate stored runs. "
              f"The sweep rows are the cuDNN-path numbers: at 0.5B p = 0.02 / 0.05 the runs predate the row-adaptive switch (`auto` was cuDNN then; "
              f"on the current engine `auto` takes the default kernel at those two shapes, R = {Rq[0]} / {Rq[1]} \u2264 {DEFAULT_KERNEL_ROWS_MAX}), "
              f"while p \u2265 0.1 (R = {Rq[2]}\u2013{Rq[5]:,} rows) and every 1.5B shape take cuDNN on the current engine too. Pairs from the probe use "
              f"the stored 1-decimal `mean_pos`; the analytic ms figures price rows / pairs at the mean full prefill ({a['mean_full']:.2f} / "
              f"{b['mean_full']:.2f} ms) or the run's own full; all of it is arithmetic, not a latency model.")
        self.assertIn(b5, norm)

        rdme = (f"At 0.5B and 1.5B (`cost_vs_timing_0.5b.json`, `cost_vs_timing_1.5b.json`) the picture is the same: the four-point measured slopes are "
                f"{(fa['cacheblend']['4']['slope'] / a['rows_ms']['cacheblend'] - 1) * 100:.1f} % / {(fa['prophetkv']['4']['slope'] / a['rows_ms']['prophetkv'] - 1) * 100:.1f} % (0.5B) and "
                f"{(fb['cacheblend']['4']['slope'] / b['rows_ms']['cacheblend'] - 1) * 100:.1f} % / {(fb['prophetkv']['4']['slope'] / b['rows_ms']['prophetkv'] - 1) * 100:.1f} % (1.5B) above the rows price, "
                f"the measured intercepts {fa['cacheblend']['6']['intercept']:.2f} / {fa['prophetkv']['6']['intercept']:.2f} and {fb['cacheblend']['6']['intercept']:.2f} / {fb['prophetkv']['6']['intercept']:.2f} ms "
                f"against analytic {a['ia_rows']['cacheblend']:.2f} / {a['ia_rows']['prophetkv']:.2f} and {b['ia_rows']['cacheblend']:.2f} / {b['ia_rows']['prophetkv']:.2f} ms (rows), "
                f"and the rows count ranks ProphetKV below CacheBlend at every p of both sweeps where the GPU time ranks it above.")
        self.assertIn(rdme, readme)

    def test_micro_optimisation_results_match_findings(self):
        """The lm_head and cuDNN before/after tables, the peak drops, the
        baseline sentence and the GQA trial sentences, recomputed from
        timing_0.5b_n3{,_before_lmhead,_lmhead,_cudnn,_after,_gqa}.json."""
        text = (ROOT / "docs" / "FINDINGS.md").read_text()
        norm = " ".join(text.split())

        def um(s):
            return s.replace("-", "\u2212")

        B = {}
        for name in ("timing_0.5b_n3.json", "timing_0.5b_n3_before_lmhead.json",
                     "timing_0.5b_n3_lmhead.json", "timing_0.5b_n3_cudnn.json",
                     "timing_0.5b_n3_after.json", "timing_0.5b_n3_gqa.json"):
            d = _load(name)
            self.assertEqual((d["model"], d["dataset"], d["n"], d["start"], d["p"], d["check_layer"]),
                             ("Qwen/Qwen2.5-0.5B-Instruct", "../ref/cacheblend-ref/inputs/musique_s.json",
                              3, 0, 0.2, 1), name)
            self.assertEqual([e["index"] for e in d["examples"]], [0, 1, 2], name)
            self.assertLessEqual({"full", "naive", "cacheblend", "prophetkv"}, set(d["summary"]), name)
            B[name] = d["summary"]
        before, after = B["timing_0.5b_n3_before_lmhead.json"], B["timing_0.5b_n3_lmhead.json"]
        self.assertIn("| mode | before ms | after ms | change | before peak MB | after peak MB |\n"
                      "|---|---:|---:|---:|---:|---:|", text)
        rows = {}
        for mode, label in (("full", "full prefill (control)"), ("naive", "naive reuse (control)"),
                            ("cacheblend", "CacheBlend"), ("prophetkv", "ProphetKV")):
            b, a = before[mode]["mean_ms"], after[mode]["mean_ms"]
            ch = a - b
            rows[mode] = (f"| {label} | {b:.2f} | {a:.2f} | {um(f'{ch:+.2f}')} ms ({um(f'{ch / b * 100:+.1f}')} %) | "
                          f"{before[mode]['mean_peak_mb']:.1f} | {after[mode]['mean_peak_mb']:.1f} |")
            self.assertEqual(text.count(rows[mode] + "\n"), 1, rows[mode])
        self.assertEqual(rows["full"], "| full prefill (control) | 108.99 | 109.30 | +0.31 ms (+0.3 %) | 1336.7 | 1336.7 |")
        self.assertEqual(rows["naive"], "| naive reuse (control) | 13.09 | 13.12 | +0.03 ms (+0.2 %) | 1141.7 | 1141.7 |")
        self.assertEqual(rows["cacheblend"], "| CacheBlend | 54.58 | 49.71 | \u22124.87 ms (\u22128.9 %) | 1587.8 | 1307.9 |")
        self.assertEqual(rows["prophetkv"], "| ProphetKV | 63.56 | 59.25 | \u22124.31 ms (\u22126.8 %) | 1522.3 | 1210.7 |")
        for mode in ("full", "naive"):
            self.assertLess(abs(after[mode]["mean_ms"] - before[mode]["mean_ms"]), 0.5, mode)  # unchanged within noise
        for mode in ("cacheblend", "prophetkv"):
            self.assertGreater(abs(after[mode]["mean_ms"] - before[mode]["mean_ms"]), 4.0, mode)
        drops = [before[m]["mean_peak_mb"] - after[m]["mean_peak_mb"] for m in ("cacheblend", "prophetkv")]
        self.assertEqual([f"{x:.1f}" for x in drops], ["279.9", "311.6"])
        self.assertIn("Peak memory drops by ~300 MB because the `[R, vocab]` logits tensor is no longer materialised.", norm)
        self.assertIn("The two controls run the same code path before and after (unchanged within noise).", norm)

        # the adjacent cuDNN table (before = lmhead run, after = cuDNN run),
        # integer-percent change column
        cudnn = B["timing_0.5b_n3_cudnn.json"]
        crows = {}
        for mode, label in (("full", "full prefill (control)"), ("naive", "naive reuse (control)"),
                            ("cacheblend", "CacheBlend"), ("prophetkv", "ProphetKV")):
            b, a = after[mode]["mean_ms"], cudnn[mode]["mean_ms"]
            ch = a - b
            crows[mode] = (f"| {label} | {b:.2f} | {a:.2f} | {um(f'{ch:+.2f}')} ms ({um(f'{ch / b * 100:+.0f}')} %) | "
                           f"{after[mode]['mean_peak_mb']:.1f} | {cudnn[mode]['mean_peak_mb']:.1f} |")
            self.assertEqual(text.count(crows[mode] + "\n"), 1, crows[mode])
        self.assertEqual(crows["full"], "| full prefill (control) | 109.30 | 110.81 | +1.51 ms (+1 %) | 1336.7 | 1336.7 |")
        self.assertEqual(crows["naive"], "| naive reuse (control) | 13.12 | 12.68 | \u22120.44 ms (\u22123 %) | 1141.7 | 1141.9 |")
        self.assertEqual(crows["cacheblend"], "| CacheBlend | 49.71 | 39.21 | \u221210.50 ms (\u221221 %) | 1307.9 | 1308.1 |")
        self.assertEqual(crows["prophetkv"], "| ProphetKV | 59.25 | 47.70 | \u221211.55 ms (\u221219 %) | 1210.7 | 1202.9 |")

        base, aft, gqa = B["timing_0.5b_n3.json"], B["timing_0.5b_n3_after.json"], B["timing_0.5b_n3_gqa.json"]
        self.assertIn(f"(`bench/results/timing_0.5b_n3_after.json`) \u2192 {aft['prophetkv']['mean_ms']:.1f} ms mean "
                      f"vs {base['prophetkv']['mean_ms']:.1f} ms before: no speedup, reverted.", norm)
        self.assertIn(f"(`bench/results/timing_0.5b_n3_gqa.json`) \u2192 CacheBlend {gqa['cacheblend']['mean_ms']:.1f} ms / "
                      f"ProphetKV {gqa['prophetkv']['mean_ms']:.1f} ms mean vs {base['cacheblend']['mean_ms']:.1f} / "
                      f"{base['prophetkv']['mean_ms']:.1f} ms before, peak +~600 MB, while full ({gqa['full']['mean_ms']:.1f}) "
                      f"and naive ({gqa['naive']['mean_ms']:.1f}) were unchanged", norm)
        for mode in ("cacheblend", "prophetkv"):
            dp = gqa[mode]["mean_peak_mb"] - base[mode]["mean_peak_mb"]
            self.assertTrue(550 < dp < 650, (mode, dp))  # "+~600 MB"
        for mode, lim in (("full", 1.5), ("naive", 1.0)):
            self.assertLess(abs(gqa[mode]["mean_ms"] - base[mode]["mean_ms"]), lim, mode)  # unchanged
        self.assertGreater(aft["prophetkv"]["mean_ms"], base["prophetkv"]["mean_ms"])
        bcb = (cudnn["cacheblend"]["mean_ms"] / base["cacheblend"]["mean_ms"] - 1) * 100
        bpk = (cudnn["prophetkv"]["mean_ms"] / base["prophetkv"]["mean_ms"] - 1) * 100
        self.assertEqual((um(f"{bcb:.0f}"), um(f"{bpk:.0f}")), ("\u221228", "\u221225"))
        self.assertIn(f"Against the original baseline (`bench/results/timing_0.5b_n3.json`: CacheBlend {base['cacheblend']['mean_ms']:.1f} ms, "
                      f"ProphetKV {base['prophetkv']['mean_ms']:.1f} ms) the two changes together give {um(f'{bcb:.0f}')} % and {um(f'{bpk:.0f}')} %.", norm)

    def test_early_runs_and_n20_sweep_match_findings(self):
        """The n = 20 ratio sweep table and p = 1.0 identity, the 3B
        ratio-check files and the first-run provenance numbers, recomputed
        from the stored per-example values with one rounding."""
        text = (ROOT / "docs" / "FINDINGS.md").read_text()
        norm = " ".join(text.split())
        ref = _load("musique_0.5b_n150_p02.json")
        rex = {e["index"]: e for e in ref["examples"]}
        self.assertEqual((ref["model"], ref["dataset"], ref["n"], ref["start"], ref["p"], ref["modes"]),
                         ("Qwen/Qwen2.5-0.5B-Instruct", "../ref/cacheblend-ref/inputs/musique_s.json", 150, 0, 0.2,
                          ["full", "naive", "cacheblend", "prophetkv"]))

        def meanf(d, mode, key):
            return sum(e["modes"][mode][key] for e in d["examples"]) / len(d["examples"])
        S = {}
        for p in ("0.1", "0.2", "0.3", "0.5", "1.0"):
            d = _load(f"musique_0.5b_n20_sweep_p{p}.json")
            self.assertEqual((d["model"], d["dataset"], d["n"], d["start"], d["p"], d["modes"], d["check_layer"]),
                             ("Qwen/Qwen2.5-0.5B-Instruct", "../ref/cacheblend-ref/inputs/musique_s.json",
                              20, 0, float(p), ["prophetkv"], 1), p)
            self.assertEqual([e["index"] for e in d["examples"]], list(range(20)), p)
            ex = d["examples"]
            f1 = sum(e["modes"]["prophetkv"]["f1"] for e in ex) / 20
            em = sum(e["modes"]["prophetkv"]["em"] for e in ex) / 20
            sel = sum(e["modes"]["prophetkv"]["selected"] for e in ex) / 20
            row = f"| {p} | {round(sel):,} | {f1:.3f} | {em:.3f} |"  # round() as in the stored mean_selected (5918.5 -> 5918)
            self.assertEqual(text.count(row + "\n"), 1, row)
            S[p] = d
        self.assertEqual([f"{sum(e['modes']['prophetkv']['f1'] for e in S[p]['examples']) / 20:.3f}"
                          for p in ("0.1", "0.2", "0.3", "0.5", "1.0")],
                         ["0.184", "0.191", "0.180", "0.225", "0.128"])
        same = sum(1 for e in S["1.0"]["examples"]
                   if e["modes"]["prophetkv"]["text"] == rex[e["index"]]["modes"]["full"]["text"])
        same_f1 = sum(1 for e in S["1.0"]["examples"]
                      if e["modes"]["prophetkv"]["f1"] == rex[e["index"]]["modes"]["full"]["f1"])
        self.assertEqual((same, same_f1), (20, 20))
        self.assertIn("At p = 1.0 the outputs equal the full prefill on all 20 examples (F1 0.128), as the invariant requires.", norm)
        m = {mode: sum(rex[i]["modes"][mode]["f1"] for i in range(20)) / 20
             for mode in ("full", "naive", "cacheblend", "prophetkv")}
        self.assertEqual((f"{m['full']:.3f}", f"{m['naive']:.3f}", f"{m['cacheblend']:.3f}", f"{m['prophetkv']:.3f}"),
                         ("0.128", "0.131", "0.185", "0.191"))
        self.assertIn("On the same 20 examples the post-fix full-pipeline run gives full 0.128, naive 0.131, "
                      "CacheBlend 0.185, ProphetKV (p = 0.2) 0.191.", norm)
        self.assertIn("The F1 column at n = 20 is noise (0.128\u20130.225); the sweep's point is the selected-count "
                      "column (591 \u2192 5,918) and the p = 1.0 identity.", norm)

        d50 = _load("musique_3b_n50_p1.0.json")
        self.assertEqual((d50["model"], d50["n"], d50["start"], d50["p"], d50["check_layer"], d50["modes"]),
                         ("Qwen/Qwen2.5-3B-Instruct", 50, 0, 1.0, 1, ["full", "prophetkv"]))
        for mode in ("full", "prophetkv"):
            self.assertEqual(f"{d50['summary'][mode]['f1']:.4f}", f"{round(meanf(d50, mode, 'f1'), 4):.4f}", mode)
            self.assertEqual((f"{meanf(d50, mode, 'f1'):.4f}", f"{meanf(d50, mode, 'em'):.2f}"), ("0.2918", "0.16"), mode)
        self.assertEqual(sum(1 for e in d50["examples"] if e["modes"]["full"]["text"] == e["modes"]["prophetkv"]["text"]), 50)
        self.assertIn("`bench/results/musique_3b_n50_p1.0.json`: both F1 0.2918, EM 0.16", norm)

        for name, p, pk in (("musique_3b_n30_start50_p0.5.json", 0.5, "0.228"),
                            ("musique_3b_n30_start50_p0.1.json", 0.1, "0.266")):
            d = _load(name)
            self.assertEqual((d["model"], d["n"], d["start"], d["p"], d["modes"]),
                             ("Qwen/Qwen2.5-3B-Instruct", 30, 50, p, ["full", "prophetkv"]), name)
            self.assertEqual([e["index"] for e in d["examples"]], list(range(50, 80)), name)
            self.assertEqual((f"{d['summary']['full']['f1']:.3f}", f"{d['summary']['prophetkv']['f1']:.3f}"),
                             (f"{round(meanf(d, 'full', 'f1'), 4):.3f}", f"{round(meanf(d, 'prophetkv', 'f1'), 4):.3f}"), name)
            self.assertEqual((f"{meanf(d, 'full', 'f1'):.3f}", f"{meanf(d, 'prophetkv', 'f1'):.3f}"),
                             ("0.246", pk), name)
        self.assertIn("on examples 50\u201379, `p = 0.5` (more recompute than the reuse setting; "
                      "`bench/results/musique_3b_n30_start50_p0.5.json`) scored ProphetKV F1 0.228 vs full 0.246, "
                      "`p = 0.2` (pre-fix n150 file) scored 0.303, and `p = 0.1` (`musique_3b_n30_start50_p0.1.json`) "
                      "scored 0.266 \u2014 non-monotone, consistent with noise at this sample size.", norm)

        old = _load("musique_n150_p02.json")
        self.assertEqual((old["model"], old["dataset"], old["n"], old["start"], old["p"], old["modes"]),
                         ("Qwen/Qwen2.5-0.5B-Instruct", "../ref/cacheblend-ref/inputs/musique_s.json", 150, 0, 0.2,
                          ["full", "naive", "cacheblend", "prophetkv"]))
        s = old["summary"]
        self.assertEqual((f"{s['naive']['f1']:.3f}", f"{s['cacheblend']['f1']:.3f}", f"{s['prophetkv']['f1']:.3f}"),
                         ("0.121", "0.153", "0.147"))
        for mode in ("naive", "cacheblend", "prophetkv"):
            self.assertEqual(f"{s[mode]['f1']:.4f}", f"{round(meanf(old, mode, 'f1'), 4):.4f}", mode)
            self.assertEqual(f"{meanf(old, mode, 'f1'):.3f}", {"naive": "0.121", "cacheblend": "0.153", "prophetkv": "0.147"}[mode], mode)
        oldex = {e["index"]: e for e in old["examples"]}
        self.assertEqual(sorted(oldex), list(range(150)))
        self.assertEqual(sum(1 for i in oldex if oldex[i]["modes"]["full"]["text"] == rex[i]["modes"]["full"]["text"]), 150)
        self.assertIn("`full` outputs identical to the old run 150/150, the reuse paths shifted: old naive 0.121, "
                      "CacheBlend 0.153, ProphetKV 0.147", norm)

    def test_fit_basis_sample_vs_summary_means(self):
        """The cost-vs-timing fits and gaps (stored 2-dp summary means) vs
        the p-sweep fits and residuals (unrounded per-sample means): the
        two bases agree to the bounds quoted in the Basis bullet."""
        import statistics
        from bench.cost_vs_timing import fit_line
        text = (ROOT / "docs" / "FINDINGS.md").read_text()
        norm = " ".join(text.split())
        tags = ("0.5b", "1.5b", "3b")
        NS = [120, 300, 600, 1201, 1801, 3002]
        ps = ["0.02", "0.05", "0.1", "0.2", "0.3", "0.5"]
        S, M = {}, {}
        for tag in tags:
            S[tag], M[tag] = {}, {}
            for p in ps:
                d = _load(f"timing_{tag}_n1_p{p}.json")
                ex = d["examples"][0]
                S[tag][p] = {m: d["summary"][m]["mean_ms"] for m in ("cacheblend", "prophetkv")}
                M[tag][p] = {m: statistics.fmean(ex["modes"][m]["samples_ms"]) for m in ("cacheblend", "prophetkv")}
                for m in ("cacheblend", "prophetkv"):
                    self.assertEqual(d["summary"][m]["mean_ms"], round(M[tag][p][m], 2), (tag, p, m))
        fits = {}
        for tag in tags:
            xs = [n / 1000.0 for n in NS]
            for rule in ("cacheblend", "prophetkv"):
                for name, sl in (("6", slice(0, 6)), ("4", slice(2, 6))):
                    fs = fit_line(xs[sl], [S[tag][p][rule] for p in ps[sl]])
                    fm = fit_line(xs[sl], [M[tag][p][rule] for p in ps[sl]])
                    fits[(tag, rule, name)] = (fs, fm)
        ds = max(abs(fm["slope"] - fs["slope"]) for fs, fm in fits.values())
        di = max(abs(fm["intercept"] - fs["intercept"]) for fs, fm in fits.values())
        dr = max(abs(fm["r2"] - fs["r2"]) for fs, fm in fits.values())
        self.assertEqual((f"{ds:.4f}", f"{di:.4f}", f"{dr:.6f}"), ("0.0036", "0.0076", "0.000009"))
        fs3, fm3 = fits[("3b", "prophetkv", "4")]
        self.assertEqual((f"{fs3['slope']:.3f}", f"{fm3['slope']:.3f}"), ("124.050", "124.054"))
        self.assertEqual((f"{fs3['intercept']:.3f}", f"{fm3['intercept']:.3f}"), ("60.293", "60.285"))

        gaps = {}
        for tag in tags:
            for p in ps:
                gs = S[tag][p]["prophetkv"] - S[tag][p]["cacheblend"]
                gm = M[tag][p]["prophetkv"] - M[tag][p]["cacheblend"]
                gaps[(tag, p)] = (gs, gm)
        self.assertEqual(len(gaps), 18)
        dg = max(abs(gm - gs) for gs, gm in gaps.values())
        self.assertEqual(f"{dg:.3f}", "0.008")
        g3s, g3m = gaps[("3b", "0.2")]
        self.assertEqual((f"{g3s:+.2f}", f"{g3m:+.2f}"), ("+20.67", "+20.66"))

        def line(f, n):
            return f["intercept"] + f["slope"] * n / 1000.0
        fs05, fm05 = fits[("0.5b", "cacheblend", "4")]
        fp02, fp02m = fits[("0.5b", "prophetkv", "4")]
        self.assertEqual((f"{line(fm05, 300):.2f}", f"{line(fs05, 300):.2f}"), ("21.02", "21.03"))
        self.assertEqual((f"{line(fm05, 120):.2f}", f"{line(fs05, 120):.2f}"), ("17.32", "17.32"))
        r05s = M["0.5b"]["0.05"]["cacheblend"] - line(fm05, 300)
        r05f = S["0.5b"]["0.05"]["cacheblend"] - line(fs05, 300)
        r02 = M["0.5b"]["0.02"]["cacheblend"] - line(fm05, 120)
        r02p = M["0.5b"]["0.02"]["prophetkv"] - line(fp02m, 120)
        self.assertEqual((f"{r05s:.2f}", f"{r05f:.2f}", f"{r02:.2f}", f"{r02p:.2f}"), ("4.40", "4.39", "5.16", "5.20"))
        self.assertEqual((f"{S['0.5b']['0.02']['cacheblend'] - line(fs05, 120):.2f}",
                          f"{S['0.5b']['0.02']['prophetkv'] - line(fp02, 120):.2f}"), ("5.16", "5.20"))

        drk = max(fits, key=lambda k: abs(fits[k][1]["r2"] - fits[k][0]["r2"]))
        self.assertEqual(drk, ("0.5b", "cacheblend", "4"))

        b = (f"Basis. The fits (slopes, intercepts, R\u00b2), the gaps and the table time fractions quoted in this section and the 3B section above use "
             f"the stored 2-dp summary `mean_ms` of each run, as `bench/cost_vs_timing.py` reads it; in the p-sweep sections the fit prose, the "
             f"residuals (\"measured sample mean minus line\") and the gap column use the unrounded per-sample means (the mean of the per-call "
             f"`samples_ms`, not the rounded summary). Across the three sizes the two bases differ in the four- and six-point fits by at most {ds:.4f} ms "
             f"per 1,000 in slope (3B ProphetKV four-point: {fs3['slope']:.3f} here against {fm3['slope']:.3f}), {di:.4f} ms in intercept "
             f"({fs3['intercept']:.3f} against {fm3['intercept']:.3f}) and {dr:.6f} in R\u00b2 (0.5B CacheBlend four-point), and in the 18 gaps by at "
             f"most {dg:.3f} ms (3B p = 0.2: {g3s:+.2f} against {g3m:+.2f}). At 0.5B the four-point line gives {line(fm05, 300):.2f} ms at "
             f"p = 0.05 on the sample-mean fit (residual +{r05s:.2f}) and {line(fs05, 300):.2f} ms on the summary fit (+{r05f:.2f}); at p = 0.02 it is "
             f"17.32 on both, residuals +{r02:.2f} / +{r02p:.2f} either way.")
        self.assertIn(b, norm)

    def test_kernel_slope_0p5b_match_findings(self):
        """Forcing the 0.5B masked-attention kernel: the kernel_slope JSON
        recomputed from the eight timing files and the kernel probe, and
        the FINDINGS section that quotes it."""
        from bench.cost_vs_timing import fit_line
        from bench import cost_model as cm
        res = _load("kernel_slope_0.5b.json")
        text = (ROOT / "docs" / "FINDINGS.md").read_text()
        norm = " ".join(text.split())
        self.assertEqual(res["tool"], "bench/kernel_slope.py")
        self.assertEqual((res["model"], res["num_layers"], res["check_layer"], res["C"], res["Q"]),
                         ("Qwen/Qwen2.5-0.5B-Instruct", 24, 1, 6005, 45))
        self.assertEqual(res["full"]["rows"], 145200)
        self.assertEqual((res["warmups"], res["repeats"]), (2, 20))
        self.assertEqual(len(res["files"]), 8)

        def um(s):
            return s.replace("-", "\u2212")

        def sg(x, nd=2):
            return um(f"{x:+.{nd}f}")

        ps = (0.1, 0.2, 0.3, 0.5)
        pts = {}
        for k in ("cudnn", "default"):
            rows = []
            for p in ps:
                d = _load(f"timing_0.5b_n1_p{p:g}_kernelsweep_{k}.json")
                self.assertEqual((d["masked_attention"], d["cudnn_masked"], d["p"]),
                                 (k, True if k == "cudnn" else None, p))
                self.assertEqual((d["model"], d["n"], d["layout"], d["softmax_domain"]),
                                 (res["model"], 1, "raw", "context"))
                self.assertEqual(d["examples"][0]["C"], 6005)
                s = d["summary"]
                rows.append((p, cm.top_p_count(6005, p), s["full"]["mean_ms"],
                             s["cacheblend"]["mean_ms"], s["prophetkv"]["mean_ms"],
                             d["timestamp"], d["loadavg"]))
            pts[k] = rows
        self.assertEqual([pt["kernel"] for pt in res["points"]], ["cudnn"] * 4 + ["default"] * 4)
        for k in ("cudnn", "default"):
            rp = [pt for pt in res["points"] if pt["kernel"] == k]
            for r, pt in zip(pts[k], rp):
                self.assertEqual((pt["p"], pt["selected"], pt["full_ms"], pt["cacheblend_ms"],
                                  pt["prophetkv_ms"], pt["timestamp"], pt["loadavg"]),
                                 (r[0], r[1], r[2], r[3], r[4], r[5], r[6]))

        # Per-kernel fits, rows price and ratio recomputed from the files.
        for k in ("cudnn", "default"):
            xs = [r[1] / 1000.0 for r in pts[k]]
            for rule, idx in (("cacheblend", 3), ("prophetkv", 4)):
                f = fit_line(xs, [r[idx] for r in pts[k]])
                got = res["kernels"][k]["fit"][rule]
                self.assertEqual((f"{f['slope']:.3f}", f"{f['intercept']:.3f}", f"{f['r2']:.5f}"),
                                 (f"{got['slope_ms_per_1000']:.3f}", f"{got['intercept_ms']:.3f}",
                                  f"{got['r2']:.5f}"))
            mean_full = sum(r[2] for r in pts[k]) / 4.0
            self.assertEqual(f"{mean_full:.2f}", f"{res['kernels'][k]['mean_full_ms']:.2f}")
            for rule, layers, idx in (("cacheblend", 23, 3), ("prophetkv", 24, 4)):
                rows_ms = layers * 1000 / res["full"]["rows"] * mean_full
                self.assertEqual(f"{rows_ms:.2f}", f"{res['kernels'][k]['rows_ms_per_1000'][rule]:.2f}")
                slope = fit_line(xs, [r[idx] for r in pts[k]])["slope"]
                self.assertEqual(f"{slope / rows_ms:.4f}",
                                 f"{res['kernels'][k]['slope_ratio_to_rows'][rule]:.4f}")

        # Paired default - cuDNN differences and their line.
        dsel = {rule: [b[idx] - a[idx] for a, b in zip(pts["cudnn"], pts["default"])]
                for rule, idx in (("cacheblend", 3), ("prophetkv", 4))}
        dpts = [pt for pt in res["points"] if pt["kernel"] == "default"]
        self.assertEqual([pt["p"] for pt in dpts], list(ps))
        for i, pt in enumerate(dpts):
            for rule in ("cacheblend", "prophetkv"):
                self.assertEqual(f"{pt['difference_ms'][rule]:.2f}", f"{dsel[rule][i]:.2f}")
        xs = [r[1] / 1000.0 for r in pts["default"]]
        for rule in ("cacheblend", "prophetkv"):
            f = fit_line(xs, dsel[rule])
            got = res["difference"]["fit"][rule]
            self.assertEqual((f"{f['slope']:.3f}", f"{f['intercept']:.3f}", f"{f['r2']:.5f}"),
                             (f"{got['slope_ms_per_1000']:.3f}", f"{got['intercept_ms']:.3f}",
                              f"{got['r2']:.5f}"))
        # Difference of slopes and of the ratios, from the unrounded fits.
        for rule, layers, idx in (("cacheblend", 23, 3), ("prophetkv", 24, 4)):
            sc = fit_line(xs, [r[idx] for r in pts["cudnn"]])["slope"]
            sd = fit_line(xs, [r[idx] for r in pts["default"]])["slope"]
            rc0 = sc / (layers * 1000 / res["full"]["rows"] * sum(r[2] for r in pts["cudnn"]) / 4.0)
            rd0 = sd / (layers * 1000 / res["full"]["rows"] * sum(r[2] for r in pts["default"]) / 4.0)
            self.assertEqual(f"{res['difference']['slope_ms_per_1000'][rule]:.3f}", f"{sd - sc:.3f}")
            self.assertEqual(f"{res['difference']['slope_ratio_to_rows'][rule]:.4f}", f"{rd0 - rc0:.4f}")

        # Kernel probe: per-layer lines x 24 layers.
        probe = _load("masked_attn_scaling.json")
        m = probe["models"]["0.5B"]
        self.assertEqual(m["model"], res["model"])
        shs = {sh["rows"]: sh for sh in m["shapes"] if sh["C"] == 6005}
        pf = res["probe_fit"]
        pslopes = {}
        for k in ("cudnn", "default"):
            f = fit_line([r / 1000.0 for r in (600, 1246, 3047)],
                         [shs[r][k]["mean_ms"] for r in (600, 1246, 3047)])
            pslopes[k] = f["slope"]
            self.assertEqual(f"{f['slope']:.4f}", f"{pf['per_layer_slope_ms_per_1000'][k]:.4f}")
            self.assertEqual(f"{f['slope'] * 24:.2f}", f"{pf['attention_slope_ms_per_1000'][k]:.2f}")
        pred = (pslopes["default"] - pslopes["cudnn"]) * 24
        self.assertEqual(f"{pred:.2f}", f"{pf['predicted_difference_ms_per_1000']:.2f}")
        self.assertEqual(f"{pred:.2f}", "10.97")

        # FINDINGS: heading, table, metadata, bullets.
        self.assertIn("Forcing the masked-attention kernel at 0.5B: the default kernel adds 13.5 ms per 1,000 "
                      "selected tokens over cuDNN, but cuDNN alone is still 13–17 % above the rows price (loaded session)", norm)
        self.assertIn("| kernel | rule | slope ms/1k | intercept ms | R² | rows price ms/1k | slope / rows |", norm)
        self.assertIn("|---|---|---:|---:|---:|---:|---:|", norm)
        for k in ("cudnn", "default"):
            klabel = "cuDNN" if k == "cudnn" else k
            for rule, name in (("cacheblend", "CacheBlend"), ("prophetkv", "ProphetKV")):
                f = res["kernels"][k]["fit"][rule]
                row = (f"| {klabel} | {name} | {f['slope_ms_per_1000']:.3f} | {f['intercept_ms']:.3f} | "
                       f"{f['r2']:.5f} | {res['kernels'][k]['rows_ms_per_1000'][rule]:.2f} | "
                       f"{res['kernels'][k]['slope_ratio_to_rows'][rule]:.4f} |")
                self.assertIn(row, norm)
        ts = sorted(pt["timestamp"] for pt in res["points"])
        t0, t1 = ts[0][11:19], ts[-1][11:19]
        self.assertEqual((t0, t1), ("00:53:55", "00:56:15"))
        las = [pt["loadavg"][0] for pt in res["points"]]
        self.assertEqual((f"{min(las):.2f}", f"{max(las):.2f}"), ("10.43", "14.95"))
        self.assertIn(f"eight runs {t0}–{t1} on 30 Dec 2026 (stored timestamps), 1-minute load average "
                      f"{min(las):.2f}–{max(las):.2f} (stored `loadavg`)", norm)
        fms = [pt["full_ms"] for pt in res["points"]]
        self.assertEqual((f"{min(fms):.2f}", f"{max(fms):.2f}"), ("155.57", "158.00"))
        self.assertIn(f"Full prefill was {min(fms):.2f}–{max(fms):.2f} ms in every run (mean "
                      f"{res['kernels']['cudnn']['mean_full_ms']:.2f} ms cuDNN, "
                      f"{res['kernels']['default']['mean_full_ms']:.2f} ms default)", norm)

        kc, kd = res["kernels"]["cudnn"]["fit"], res["kernels"]["default"]["fit"]
        dcb = kd["cacheblend"]["slope_ms_per_1000"] - kc["cacheblend"]["slope_ms_per_1000"]
        dpk = kd["prophetkv"]["slope_ms_per_1000"] - kc["prophetkv"]["slope_ms_per_1000"]
        self.assertEqual((f"{dcb:.3f}", f"{dpk:.3f}"), ("13.518", "13.626"))
        pairs = ", ".join(sg(a) + " / " + sg(b)
                          for a, b in zip(dsel["cacheblend"], dsel["prophetkv"]))
        self.assertEqual(pairs, "+2.66 / +4.33, +12.71 / +13.38, +20.26 / +23.45, +35.62 / +37.04")
        self.assertIn(f"Default minus cuDNN: {sg(dcb, 3)} ms/1k (CacheBlend) and {sg(dpk, 3)} ms/1k "
                      f"(ProphetKV); paired at each p: {pairs} ms at p = 0.1 / 0.2 / 0.3 / 0.5 "
                      f"(CacheBlend / ProphetKV).", norm)
        df = res["difference"]["fit"]
        ic, ip = um(f"{df['cacheblend']['intercept_ms']:.3f}"), um(f"{df['prophetkv']['intercept_ms']:.3f}")
        self.assertEqual((ic, ip), ("\u22124.506", "\u22122.946"))
        self.assertIn(f"The paired difference line is {df['cacheblend']['slope_ms_per_1000']:.3f} ms/1k with intercept "
                      f"{ic} ms (R² {df['cacheblend']['r2']:.5f}) for CacheBlend and "
                      f"{df['prophetkv']['slope_ms_per_1000']:.3f} with {ip} ms ({df['prophetkv']['r2']:.5f}) "
                      f"for ProphetKV.", norm)

        self.assertIn(f"per-layer mean ms cuDNN {shs[600]['cudnn']['mean_ms']:.2f} / "
                      f"{shs[1246]['cudnn']['mean_ms']:.2f} / {shs[3047]['cudnn']['mean_ms']:.2f} against default "
                      f"{shs[600]['default']['mean_ms']:.2f} / {shs[1246]['default']['mean_ms']:.2f} / "
                      f"{shs[3047]['default']['mean_ms']:.2f}; the per-layer line slope is "
                      f"{pf['per_layer_slope_ms_per_1000']['cudnn']:.4f} against "
                      f"{pf['per_layer_slope_ms_per_1000']['default']:.4f} ms per 1,000 rows, × 24 layers = "
                      f"{pf['attention_slope_ms_per_1000']['cudnn']:.2f} against "
                      f"{pf['attention_slope_ms_per_1000']['default']:.2f} ms/1k, a predicted difference of "
                      f"{sg(pf['predicted_difference_ms_per_1000'])} ms/1k.", norm)
        predv = pf["predicted_difference_ms_per_1000"]
        # Normal-speed 0.5B sweep, recomputed from the six p-sweep files.
        ps6 = ("0.02", "0.05", "0.1", "0.2", "0.3", "0.5")
        nf, ncb_s, npk_s = [], [], []
        for p6 in ps6:
            s6 = _load(f"timing_0.5b_n1_p{p6}.json")["summary"]
            nf.append(s6["full"]["mean_ms"])
            ncb_s.append(s6["cacheblend"]["mean_ms"])
            npk_s.append(s6["prophetkv"]["mean_ms"])
        full_norm = sum(nf) / 6.0
        xs6 = [cm.top_p_count(6005, float(p6)) / 1000.0 for p6 in ps6[2:]]
        ncb = fit_line(xs6, ncb_s[2:])["slope"] / (23 * 1000 / res["full"]["rows"] * full_norm)
        npk = fit_line(xs6, npk_s[2:])["slope"] / (24 * 1000 / res["full"]["rows"] * full_norm)
        self.assertEqual((f"{full_norm:.2f}", f"{ncb:.3f}", f"{npk:.3f}"), ("114.35", "1.138", "1.173"))
        allfull = sum(pt["full_ms"] for pt in res["points"]) / 8.0
        infl = allfull / full_norm
        self.assertEqual((f"{allfull:.2f}", f"{infl:.2f}"), ("157.12", "1.37"))
        spred = predv * infl
        self.assertEqual(f"{spred:.2f}", "15.07")
        self.assertEqual((f"{dcb / predv:.2f}", f"{dpk / predv:.2f}"), ("1.23", "1.24"))
        self.assertEqual((f"{dcb / spred:.2f}", f"{dpk / spred:.2f}"), ("0.90", "0.90"))
        self.assertIn(f"The measured {sg(dcb)} / {sg(dpk)} is {dcb / predv:.2f} / {dpk / predv:.2f}× the unscaled "
                      f"prediction; scaled by the session's full-prefill inflation as if the probe ran at normal "
                      f"speed ({allfull:.2f} / {full_norm:.2f} = {infl:.2f}, the mean full over the eight runs) the "
                      f"prediction is {spred:.2f} ms/1k and the measured difference {dcb / spred:.2f}× of it for both "
                      f"rules.", norm)

        rows5 = (45, 165, 600, 1246, 3047)
        d5 = [shs[r]["default"]["mean_ms"] - shs[r]["cudnn"]["mean_ms"] for r in rows5]
        self.assertEqual([sg(x) for x in d5], ["\u22120.09", "\u22120.16", "+0.07", "+0.48", "+1.22"])
        self.assertEqual([sg(x * 24) for x in d5],
                         ["\u22122.16", "\u22123.84", "+1.68", "+11.52", "+29.28"])
        self.assertIn("Its per-layer difference (default − cuDNN) at rows " + " / ".join(f"{r:,}" for r in rows5)
                      + " is " + " / ".join(sg(x) for x in d5) + " ms (× 24 = "
                      + " / ".join(sg(x * 24) for x in d5) + " ms): default is the cheaper kernel at rows 45 and "
                      "165, the direction of the difference line's negative intercept.", norm)

        rc = res["kernels"]["cudnn"]["slope_ratio_to_rows"]
        rp = res["kernels"]["default"]["slope_ratio_to_rows"]
        above_c = f"{(rc['cacheblend'] - 1) * 100:.1f}"
        above_p = f"{(rc['prophetkv'] - 1) * 100:.1f}"
        self.assertEqual((above_c, above_p), ("17.1", "13.3"))
        self.assertEqual((f"{(ncb - 1) * 100:.1f}", f"{(npk - 1) * 100:.1f}"), ("13.8", "17.3"))
        self.assertIn(f"With cuDNN forced the slope is still {rc['cacheblend']:.4f} / {rc['prophetkv']:.4f}× the "
                      f"rows price, {above_c} % / {above_p} % above — the same band as the normal-speed four-point "
                      f"fits ({ncb:.3f} / {npk:.3f}, {(ncb - 1) * 100:.1f} % / {(npk - 1) * 100:.1f} % above; the two "
                      f"rules swap places between the sessions) — so the 12–17 % excess over the rows price is not "
                      f"the default kernel: it persists with cuDNN forced. Forcing default raises the slope to "
                      f"{rp['cacheblend']:.2f} / {rp['prophetkv']:.2f}× the rows price.", norm)

        # The earlier whole-call checks at p = 0.02 / 0.05 (default faster).
        earlier = {}
        for p in ("0.02", "0.05"):
            a = _load(f"timing_0.5b_n1_p{p}_auto.json")["summary"]
            d = _load(f"timing_0.5b_n1_p{p}_default_attn.json")["summary"]
            earlier[p] = (a["cacheblend"]["mean_ms"] - d["cacheblend"]["mean_ms"],
                          a["prophetkv"]["mean_ms"] - d["prophetkv"]["mean_ms"])
        self.assertEqual(tuple(f"{x:.2f}" for x in earlier["0.02"]), ("3.46", "3.70"))
        self.assertEqual(tuple(f"{x:.2f}" for x in earlier["0.05"]), ("0.85", "0.96"))
        ex = {r: [um(f"{df[r]['slope_ms_per_1000'] * n / 1000.0 + df[r]['intercept_ms']:+.2f}")
                  for n in (120, 300)] for r in ("cacheblend", "prophetkv")}
        self.assertEqual(ex["cacheblend"], ["\u22122.88", "\u22120.45"])
        self.assertEqual(ex["prophetkv"], ["\u22121.31", "+1.14"])
        e02c, e02p = earlier["0.02"]
        e05c, e05p = earlier["0.05"]
        checks = f"{um(f'{-e02c:.2f}')} / {um(f'{-e05c:.2f}')} and {um(f'{-e02p:.2f}')} / {um(f'{-e05p:.2f}')} ms"
        self.assertEqual(checks, "\u22123.46 / \u22120.85 and \u22123.70 / \u22120.96 ms")
        self.assertIn("probe puts default below cuDNN at rows 45 and 165 and the difference line has a negative "
                      "intercept; the earlier whole-call checks at p = 0.02 and p = 0.05 put default ahead too "
                      f"(faster by {e02c:.2f} / {e02p:.2f} ms and {e05c:.2f} / {e05p:.2f} ms; sections above, "
                      "separate sessions). The four points here start at p = 0.1, so the difference line is not "
                      f"fitted below it; extrapolated to p = 0.02 and p = 0.05 it gives {ex['cacheblend'][0]} / "
                      f"{ex['cacheblend'][1]} ms (CacheBlend) and {ex['prophetkv'][0]} / {ex['prophetkv'][1]} ms "
                      f"(ProphetKV), against those checks' {checks} — the same sign in three of the four cells; the "
                      "cause of the remaining cuDNN excess stays open.", norm)

        readme = " ".join((ROOT / "README.md").read_text().split())
        self.assertIn("With the masked-attention kernel forced at 0.5B (`bench/kernel_slope.py`, `kernel_slope_0.5b.json`; "
                      "a loaded session, full ≈ 157 ms), ", readme)
        self.assertIn(f"the default kernel adds {dcb:.1f} / {dpk:.1f} ms per 1,000 selected tokens over cuDNN "
                      f"({kd['cacheblend']['slope_ms_per_1000']:.2f} / {kd['prophetkv']['slope_ms_per_1000']:.2f} against "
                      f"{kc['cacheblend']['slope_ms_per_1000']:.2f} / {kc['prophetkv']['slope_ms_per_1000']:.2f} ms/1k; "
                      f"the kernel probe predicts +{predv:.2f}), while cuDNN alone stays {above_c} % / {above_p} % above "
                      f"the rows price: the excess is not the kernel choice.", readme)

    def test_slope_decomp_match_findings(self):
        """Same-session Stage II breakdown sweep at p = 0.02 / 0.2 / 0.5:
        slope_decomp.json recomputed from the nine breakdown runs, the nine
        session timing runs, the six normal-speed timing files and the kernel
        probe; the FINDINGS section and README sentence that quote it."""
        import math
        import statistics
        res = _load("slope_decomp.json")
        text = (ROOT / "docs" / "FINDINGS.md").read_text()
        norm = " ".join(text.split())
        readme = " ".join((ROOT / "README.md").read_text().split())
        self.assertEqual(res["tool"], "bench/slope_decomp.py")
        self.assertEqual((res["C"], res["Q"]), (6005, 45))
        self.assertEqual(res["ranges"], {"low": [0.02, 0.2], "high": [0.2, 0.5]})
        probe = _load("masked_attn_scaling.json")
        self.assertEqual(probe["query"], res["Q"])
        from bench.slope_decomp import build
        self.assertEqual(build(RES, RES / "masked_attn_scaling.json"), res)  # script and stored JSON agree

        def um(s):
            return s.replace("-", "\u2212")

        def sg(x, nd=2):
            return um(f"{x:+.{nd}f}")

        def se_mean(xs):
            return statistics.stdev(xs) / math.sqrt(len(xs))

        tags = {"0.5B": "0.5b", "1.5B": "1.5b", "3B": "3b"}
        ranges = {"low": ("0.02", "0.2"), "high": ("0.2", "0.5")}
        segs = ("setup", "qkv_rope", "kv_scatter", "attention", "o_proj", "mlp", "lm_head")
        for label, tag in tags.items():
            m = res["models"][label]
            model = f"Qwen/Qwen2.5-{label}-Instruct"
            bd = {}
            for p6 in ("0.02", "0.2", "0.5"):
                d = _load(f"stage2_breakdown_{tag}_example0_p{p6}_cudnn_sweep.json")
                self.assertEqual((d["model"], d["masked_attention"], d["warmups"], d["repeats"]),
                                 (model, "cudnn", 2, 10))
                self.assertEqual(d["p"], float(p6))
                self.assertTrue(d["replica_logits_equal"])
                self.assertEqual(d["replica_max_abs_diff"], 0.0)
                bd[p6] = d
            sel = {p6: bd[p6]["n_selected"] for p6 in ("0.02", "0.2", "0.5")}
            self.assertEqual(sel, {"0.02": 120, "0.2": 1201, "0.5": 3002})
            dn = {"low": (sel["0.2"] - sel["0.02"]) / 1000, "high": (sel["0.5"] - sel["0.2"]) / 1000}
            self.assertEqual([pt["p"] for pt in m["breakdown"]["points"]], [0.02, 0.2, 0.5])
            for pt, p6 in zip(m["breakdown"]["points"], ("0.02", "0.2", "0.5")):
                d = bd[p6]
                self.assertEqual(pt["selected"], d["n_selected"])
                self.assertEqual(pt["replica_total_ms"], d["replica_total"]["mean_ms"])
                self.assertEqual(pt["engine_partial_ms"], d["engine_partial"]["mean_ms"])
                self.assertEqual(pt["segments"], {s: d["summary"][s]["mean_ms"] for s in segs})

            def raw_bd(s, k):
                a, b = ranges[k]
                if s == "replica_total":
                    return (bd[b]["replica_total"]["mean_ms"] - bd[a]["replica_total"]["mean_ms"]) / dn[k]
                if s == "engine_partial":
                    return (bd[b]["engine_partial"]["mean_ms"] - bd[a]["engine_partial"]["mean_ms"]) / dn[k]
                return (bd[b]["summary"][s]["mean_ms"] - bd[a]["summary"][s]["mean_ms"]) / dn[k]

            for k in ranges:
                for s in ("replica_total", "engine_partial") + segs:
                    self.assertEqual(f"{m['breakdown']['slopes'][k][s]:.2f}", f"{raw_bd(s, k):.2f}",
                                     (label, k, s))
                    a, b = ranges[k]
                    if s == "replica_total":
                        sa, sb = bd[a]["replica_total_samples_ms"], bd[b]["replica_total_samples_ms"]
                    elif s == "engine_partial":
                        continue
                    else:
                        sa, sb = bd[a]["samples_ms"][s], bd[b]["samples_ms"][s]
                    v = math.sqrt(se_mean(sa) ** 2 + se_mean(sb) ** 2) / dn[k]
                    self.assertEqual(f"{m['breakdown']['slope_se'][k][s]:.2f}", f"{v:.2f}", (label, k, s))
            for s in ("replica_total", "attention", "mlp", "qkv_rope", "o_proj"):
                jv = raw_bd(s, "high") - raw_bd(s, "low")
                self.assertEqual(f"{m['jumps_high_minus_low'][s]:.2f}", f"{jv:.2f}", (label, s))

                # A jump uses all three runs: the p = 0.2 run appears in both range
                # slopes with the combined weight 1/dn_low + 1/dn_high, so its
                # variance enters once (independent-range SEs understate it).
                def raw_run_se(sk, p6):
                    xs = (bd[p6]["replica_total_samples_ms"] if sk == "replica_total"
                          else bd[p6]["samples_ms"][sk])
                    return se_mean(xs)
                jse = math.sqrt((raw_run_se(s, "0.02") / dn["low"]) ** 2
                                + (raw_run_se(s, "0.2") * (1 / dn["low"] + 1 / dn["high"])) ** 2
                                + (raw_run_se(s, "0.5") / dn["high"]) ** 2)
                self.assertEqual(f"{m['jump_se'][s]:.2f}", f"{jse:.2f}", (label, s))

            st = {}
            for p6 in ("0.02", "0.2", "0.5"):
                d = _load(f"timing_{tag}_n1_p{p6}_cudnn_sweep.json")
                self.assertEqual((d["model"], d["n"], d["start"], d["layout"], d["softmax_domain"],
                                  d["masked_attention"], d["check_layer"], d["cudnn_masked"]),
                                 (model, 1, 0, "raw", "context", "cudnn", 1, True))
                st[p6] = d
            for pt, p6 in zip(m["session_timing"]["points"], ("0.02", "0.2", "0.5")):
                s = st[p6]["summary"]
                self.assertEqual((pt["p"], pt["full_ms"], pt["cacheblend_ms"], pt["prophetkv_ms"],
                                  pt["timestamp"], pt["loadavg"]),
                                 (float(p6), s["full"]["mean_ms"], s["cacheblend"]["mean_ms"],
                                  s["prophetkv"]["mean_ms"], st[p6]["timestamp"], st[p6]["loadavg"]))

            def raw_sess(r, k):
                a, b = ranges[k]
                return (st[b]["summary"][r]["mean_ms"] - st[a]["summary"][r]["mean_ms"]) / dn[k]

            for k in ranges:
                for r in ("cacheblend", "prophetkv"):
                    self.assertEqual(f"{m['session_timing']['slopes'][k][r]:.2f}", f"{raw_sess(r, k):.2f}")
                    self.assertEqual(f"{m['session_minus_breakdown'][k][r]:.2f}",
                                     f"{raw_sess(r, k) - raw_bd('replica_total', k):.2f}")

            tm = {}
            for p6 in ("0.02", "0.05", "0.1", "0.2", "0.3", "0.5"):
                d = _load(f"timing_{tag}_n1_p{p6}.json")
                self.assertEqual((d["model"], d["n"], d["masked_attention"], d["layout"]),
                                 (model, 1, "auto", "raw"))
                tm[p6] = d["summary"]
            mean_full = sum(tm[p6]["full"]["mean_ms"] for p6 in ("0.02", "0.05", "0.1", "0.2", "0.3", "0.5")) / 6.0
            self.assertEqual(f"{m['timing']['mean_full_ms']:.2f}", f"{mean_full:.2f}")
            L = m["layers"]
            rows = m["timing"]["full_rows"]
            self.assertEqual(rows, L * (6005 + 45))
            pm = probe["models"][label]
            self.assertEqual(pm["num_layers"], L)
            # probe rows derived from the selected counts (n_selected), not hard-coded
            by_n = {sh["n_selected"]: sh for sh in pm["shapes"] if sh["C"] == 6005}
            prows = [by_n[sel[p6]]["rows"] for p6 in ("0.02", "0.2", "0.5")]
            self.assertEqual(prows, [165, 1246, 3047])
            pr = {sh["rows"]: sh["cudnn"]["mean_ms"] for sh in by_n.values()}
            self.assertEqual(m["probe_attention"]["rows"], prows)
            self.assertEqual(m["probe_attention"]["per_layer_ms"], [pr[r] for r in prows])
            for r, layers in (("cacheblend", L - 1), ("prophetkv", L)):
                rp = layers * 1000 / rows * mean_full
                self.assertEqual(f"{m['timing']['rows_price_ms_per_1000'][r]:.2f}", f"{rp:.2f}")
                pvs = []
                for k, (lo, hi) in (("low", (prows[0], prows[1])), ("high", (prows[1], prows[2]))):
                    tv = (tm[ranges[k][1]][r]["mean_ms"] - tm[ranges[k][0]][r]["mean_ms"]) / dn[k]
                    self.assertEqual(f"{m['timing']['slopes'][k][r]:.2f}", f"{tv:.2f}")
                    pv = (pr[hi] - pr[lo]) * layers / dn[k]
                    pvs.append(pv)
                    self.assertEqual(f"{m['probe_attention']['marginal_ms_per_1000'][k][r]:.2f}", f"{pv:.2f}")
                    self.assertEqual(f"{m['base'][k][r]:.2f}", f"{tv - pv:.2f}")
                    self.assertEqual(f"{m['base_over_rows_price'][k][r]:.4f}", f"{(tv - pv) / rp:.4f}")
                self.assertEqual(f"{m['jumps_high_minus_low']['probe_' + r]:.2f}", f"{pvs[1] - pvs[0]:.2f}")

        M = res["models"]
        self.assertIn("Where the excess slope sits: the masked-attention segment (same-session Stage II breakdown at "
                      "p = 0.02 / 0.2 / 0.5; 0.5B and 1.5B, 3B mixed; loaded session)", norm)
        self.assertIn("| stage | 0.5B low | 0.5B high | 1.5B low | 1.5B high | 3B low | 3B high |", norm)
        sep = "|---|---:|---:|---:|---:|---:|---:|"
        self.assertGreaterEqual(norm.count(sep), 2)
        self.assertIn("| model | CacheBlend low | CacheBlend high | ProphetKV low | ProphetKV high | "
                      "replica total low | replica total high |", norm)
        order = [(l, k) for l in ("0.5B", "1.5B", "3B") for k in ("low", "high")]
        for s, name in (("attention", "attention (`_attend`, cuDNN masked)"),
                        ("mlp", "MLP + post-attention norm + residual"),
                        ("qkv_rope", "q/k/v projections + input norm + RoPE"),
                        ("o_proj", "o_proj + residual"),
                        ("replica_total", "replica total")):
            vals = " | ".join(f"{M[l]['breakdown']['slopes'][k][s]:.2f}" for l, k in order)
            self.assertIn(f"| {name} | {vals} |", norm)
        kv = " | ".join(f"{M[l]['breakdown']['slopes'][k]['kv_scatter'] + M[l]['breakdown']['slopes'][k]['setup'] + M[l]['breakdown']['slopes'][k]['lm_head']:.2f}"
                        for l, k in order)
        self.assertEqual(kv, "0.37 | 0.02 | 0.42 | 0.21 | 0.13 | 0.21")
        self.assertIn(f"| KV scatter + setup + lm_head | {kv} |", norm)
        for l in ("0.5B", "1.5B", "3B"):
            row = (f"| {l} | {M[l]['session_timing']['slopes']['low']['cacheblend']:.2f} | "
                   f"{M[l]['session_timing']['slopes']['high']['cacheblend']:.2f} | "
                   f"{M[l]['session_timing']['slopes']['low']['prophetkv']:.2f} | "
                   f"{M[l]['session_timing']['slopes']['high']['prophetkv']:.2f} | "
                   f"{M[l]['breakdown']['slopes']['low']['replica_total']:.2f} | "
                   f"{M[l]['breakdown']['slopes']['high']['replica_total']:.2f} |")
            self.assertIn(row, norm)

        # Metadata paragraph.
        fparts = []
        ratios = []
        for l in ("0.5B", "1.5B", "3B"):
            fs = [pt["full_ms"] for pt in M[l]["session_timing"]["points"]]
            fparts.append(f"{min(fs):.2f}–{max(fs):.2f} ms at {l}")
            ratios.extend(f / M[l]["timing"]["mean_full_ms"] for f in fs)
        self.assertEqual((f"{min(ratios):.2f}", f"{max(ratios):.2f}"), ("1.32", "1.36"))
        self.assertIn("full prefill " + ", ".join(fparts) + " against the normal-speed "
                      + " / ".join(f"{M[l]['timing']['mean_full_ms']:.2f}" for l in ("0.5B", "1.5B", "3B"))
                      + " ms (1.32–1.36×)", norm)
        las = [pt["loadavg"][0] for l in ("0.5B", "1.5B", "3B") for pt in M[l]["session_timing"]["points"]]
        self.assertEqual((f"{min(las):.2f}", f"{max(las):.2f}"), ("6.15", "8.99"))
        self.assertIn(f"the stored timing runs' 1-minute load average {min(las):.2f}–{max(las):.2f}", norm)
        ts = sorted(pt["timestamp"] for l in ("0.5B", "1.5B", "3B") for pt in M[l]["session_timing"]["points"])
        self.assertEqual((ts[0][11:19], ts[-1][11:19]), ("01:47:02", "01:51:53"))
        self.assertIn("the breakdown files carry no timestamp or load; those times are from the round's launcher "
                      "log, not stored in the repo, while the timing files' stored timestamps are "
                      f"{ts[0][11:19]}–{ts[-1][11:19]}", norm)
        self.assertIn("(jumps, bases and ratios below use the unrounded slopes, so a jump can differ by 0.01 from "
                      "the difference of two rounded table values)", norm)
        self.assertIn("`masked_attention=\"cudnn\"` (`cudnn_masked` true) in every run", norm)

        # Reading bullets.
        j = {l: M[l]["jumps_high_minus_low"] for l in ("0.5B", "1.5B", "3B")}
        rd = {l: {r: j[l][f"session_{r}"] - j[l]["replica_total"] for r in ("cacheblend", "prophetkv")}
              for l in ("0.5B", "1.5B")}
        self.assertEqual([f"{rd[l][r]:.2f}" for l in ("0.5B", "1.5B") for r in ("cacheblend", "prophetkv")],
                         ["-1.75", "-0.09", "3.97", "2.49"])
        self.assertIn(f"At 0.5B and 1.5B the whole-call slope rises from the low to the high range: CacheBlend "
                      f"{sg(j['0.5B']['session_cacheblend'])} / {sg(j['1.5B']['session_cacheblend'])} ms/1k, ProphetKV "
                      f"{sg(j['0.5B']['session_prophetkv'])} / {sg(j['1.5B']['session_prophetkv'])}, and the replica total "
                      f"by nearly the same amounts ({sg(j['0.5B']['replica_total'])} / {sg(j['1.5B']['replica_total'])}; "
                      f"the whole-call rise minus the replica-total rise is {sg(rd['0.5B']['cacheblend'])} and "
                      f"{sg(rd['0.5B']['prophetkv'])} ms/1k at 0.5B, {sg(rd['1.5B']['cacheblend'])} and "
                      f"{sg(rd['1.5B']['prophetkv'])} at 1.5B, CacheBlend and ProphetKV).", norm)
        e3, sc3, sp3 = (um(f"{j['3B']['engine_partial']:.2f}"), um(f"{j['3B']['session_cacheblend']:.2f}"),
                        um(f"{j['3B']['session_prophetkv']:.2f}"))
        self.assertEqual((e3, sc3, sp3), ("\u221211.81", "\u22125.50", "\u22124.43"))
        self.assertIn(f"At 3B the same-session measures disagree — replica total {sg(j['3B']['replica_total'])} ± "
                      f"{M['3B']['jump_se']['replica_total']:.2f}, the engine's own `_partial_forward` recorded in the "
                      f"same breakdown runs {e3}, whole-call timing {sc3} / {sp3} — and the normal-speed sweep's 3B rise "
                      f"is {sg(j['3B']['timing_cacheblend'])} / {sg(j['3B']['timing_prophetkv'])}, so no attribution is "
                      f"made at 3B.", norm)

        lo05, hi05 = (M["0.5B"]["breakdown"]["slopes"][k]["attention"] for k in ("low", "high"))
        lo15, hi15 = (M["1.5B"]["breakdown"]["slopes"][k]["attention"] for k in ("low", "high"))
        aj05, aj15 = j["0.5B"]["attention"], j["1.5B"]["attention"]
        ase05, ase15 = M["0.5B"]["jump_se"]["attention"], M["1.5B"]["jump_se"]["attention"]
        tj05, tj15 = j["0.5B"]["replica_total"], j["1.5B"]["replica_total"]
        tse05, tse15 = M["0.5B"]["jump_se"]["replica_total"], M["1.5B"]["jump_se"]["replica_total"]
        # Shares from the unrounded jumps (the section's rounding note): from the
        # rounded jumps 8.85 / 12.74 gives 69.47 -> 69 %, unrounded gives 69.506 -> 70 %.
        def raw_jump(tag, seg):
            xs = {p6: _load(f"stage2_breakdown_{tag}_example0_p{p6}_cudnn_sweep.json")
                  for p6 in ("0.02", "0.2", "0.5")}
            dns = {"low": (xs["0.2"]["n_selected"] - xs["0.02"]["n_selected"]) / 1000,
                   "high": (xs["0.5"]["n_selected"] - xs["0.2"]["n_selected"]) / 1000}

            def sl(k, a, b):
                if seg == "replica_total":
                    return (xs[b]["replica_total"]["mean_ms"] - xs[a]["replica_total"]["mean_ms"]) / dns[k]
                return (xs[b]["summary"][seg]["mean_ms"] - xs[a]["summary"][seg]["mean_ms"]) / dns[k]
            return sl("high", "0.2", "0.5") - sl("low", "0.02", "0.2")
        sh05 = raw_jump("0.5b", "attention") / raw_jump("0.5b", "replica_total") * 100
        sh15 = raw_jump("1.5b", "attention") / raw_jump("1.5b", "replica_total") * 100
        self.assertEqual((f"{sh05:.0f}", f"{sh15:.0f}"), ("88", "70"))
        self.assertIn(f"Low to high, the attention slope goes {lo05:.2f} → {hi05:.2f} ms/1k at 0.5B "
                      f"({sg(aj05)} ± {ase05:.2f}, t {aj05 / ase05:.1f}) and {lo15:.2f} → {hi15:.2f} at 1.5B "
                      f"({sg(aj15)} ± {ase15:.2f}, t {aj15 / ase15:.1f}): {sh05:.0f} % and {sh15:.0f} % of the "
                      f"replica-total rise ({sg(tj05)} ± {tse05:.2f}, {sg(tj15)} ± {tse15:.2f}).", norm)
        mj05, mj15 = j["0.5B"]["mlp"], j["1.5B"]["mlp"]
        mse05, mse15 = M["0.5B"]["jump_se"]["mlp"], M["1.5B"]["jump_se"]["mlp"]
        qj05, qj15 = j["0.5B"]["qkv_rope"], j["1.5B"]["qkv_rope"]
        qse05, qse15 = M["0.5B"]["jump_se"]["qkv_rope"], M["1.5B"]["jump_se"]["qkv_rope"]
        oj05, oj15 = j["0.5B"]["o_proj"], j["1.5B"]["o_proj"]
        ose05, ose15 = M["0.5B"]["jump_se"]["o_proj"], M["1.5B"]["jump_se"]["o_proj"]
        self.assertIn(f"The MLP slope rises {sg(mj05)} ± {mse05:.2f} and {sg(mj15)} ± {mse15:.2f} "
                      f"(t {mj05 / mse05:.1f}, {mj15 / mse15:.1f}); q/k/v {sg(qj05)} ± {qse05:.2f} and "
                      f"{sg(qj15)} ± {qse15:.2f}; o_proj {sg(oj05)} ± {ose05:.2f} and {sg(oj15)} ± {ose15:.2f}.", norm)
        bd05 = _load("stage2_breakdown_0.5b_example0_p0.02_cudnn_sweep.json")["replica_total_samples_ms"]
        bd3 = _load("stage2_breakdown_3b_example0_p0.2_cudnn_sweep.json")["replica_total_samples_ms"]
        self.assertEqual((f"{min(bd05[:4]):.2f}", f"{max(bd05[:4]):.2f}", f"{min(bd05[4:]):.2f}",
                          f"{max(bd05[4:]):.2f}", f"{min(bd3):.2f}", f"{max(bd3):.2f}"),
                         ("22.39", "23.28", "18.93", "19.47", "207.37", "247.52"))
        self.assertIn(f"the 0.5B p = 0.02 replica total is {min(bd05[:4]):.2f}–{max(bd05[:4]):.2f} ms in its first "
                      f"four repeats against {min(bd05[4:]):.2f}–{max(bd05[4:]):.2f} in the last six, and 3B p = 0.2 "
                      f"alternates {min(bd3):.2f}–{max(bd3):.2f} ms", norm)

        pm05l = M["0.5B"]["probe_attention"]["marginal_ms_per_1000"]["low"]["prophetkv"]
        pm05h = M["0.5B"]["probe_attention"]["marginal_ms_per_1000"]["high"]["prophetkv"]
        pm15l = M["1.5B"]["probe_attention"]["marginal_ms_per_1000"]["low"]["prophetkv"]
        pm15h = M["1.5B"]["probe_attention"]["marginal_ms_per_1000"]["high"]["prophetkv"]
        self.assertIn(f"gives the attention marginal {pm05l:.2f} → {pm05h:.2f} ms/1k (0.5B) and {pm15l:.2f} → "
                      f"{pm15h:.2f} (1.5B), a rise of {sg(j['0.5B']['probe_prophetkv'])} / "
                      f"{sg(j['1.5B']['probe_prophetkv'])}: the same order as the attention segment's {sg(aj05)} / "
                      f"{sg(aj15)}.", norm)
        self.assertIn(f"(a separate normal-speed session measuring the bare op: {pm05l:.2f} against {lo05:.2f} at "
                      f"the low shape)", norm)

        T = {l: M[l]["timing"]["slopes"] for l in ("0.5B", "1.5B", "3B")}
        self.assertIn(f"On the six normal-speed timing files the same two ranges give {T['0.5B']['low']['prophetkv']:.2f} → "
                      f"{T['0.5B']['high']['prophetkv']:.2f} ms/1k (0.5B ProphetKV), {T['1.5B']['low']['prophetkv']:.2f} → "
                      f"{T['1.5B']['high']['prophetkv']:.2f} (1.5B), {T['3B']['low']['prophetkv']:.2f} → "
                      f"{T['3B']['high']['prophetkv']:.2f} (3B); CacheBlend {T['0.5B']['low']['cacheblend']:.2f} → "
                      f"{T['0.5B']['high']['cacheblend']:.2f}, {T['1.5B']['low']['cacheblend']:.2f} → "
                      f"{T['1.5B']['high']['cacheblend']:.2f}, {T['3B']['low']['cacheblend']:.2f} → "
                      f"{T['3B']['high']['cacheblend']:.2f}.", norm)
        PM = M
        s_ = ("Subtracting the probe's attention marginal (ProphetKV "
              + ", ".join(f"{PM[l]['probe_attention']['marginal_ms_per_1000']['low']['prophetkv']:.2f} → "
                          f"{PM[l]['probe_attention']['marginal_ms_per_1000']['high']['prophetkv']:.2f}"
                          for l in ("0.5B", "1.5B", "3B")) + "; CacheBlend "
              + ", ".join(f"{PM[l]['probe_attention']['marginal_ms_per_1000']['low']['cacheblend']:.2f} → "
                          f"{PM[l]['probe_attention']['marginal_ms_per_1000']['high']['cacheblend']:.2f}"
                          for l in ("0.5B", "1.5B", "3B")) + ") leaves "
              + ", ".join(f"{PM[l]['base']['low']['prophetkv']:.2f} → {PM[l]['base']['high']['prophetkv']:.2f}"
                          for l in ("0.5B", "1.5B", "3B")) + " (ProphetKV) and "
              + ", ".join(f"{PM[l]['base']['low']['cacheblend']:.2f} → {PM[l]['base']['high']['cacheblend']:.2f}"
                          for l in ("0.5B", "1.5B", "3B")) + " (CacheBlend): ")
        br = [PM[l]["base_over_rows_price"][k][r] for l in ("0.5B", "1.5B", "3B")
              for k in ("low", "high") for r in ("cacheblend", "prophetkv")]
        self.assertEqual((f"{min(br):.2f}", f"{max(br):.2f}"), ("0.72", "0.90"))
        s_ += (f"{min(br):.2f}–{max(br):.2f} of the rows price ("
               + " / ".join(f"{PM[l]['timing']['rows_price_ms_per_1000']['prophetkv']:.2f}" for l in ("0.5B", "1.5B", "3B"))
               + " and "
               + " / ".join(f"{PM[l]['timing']['rows_price_ms_per_1000']['cacheblend']:.2f}" for l in ("0.5B", "1.5B", "3B"))
               + ") in all twelve cells.")
        self.assertIn(s_, norm)
        gaps = []
        for l in ("0.5B", "1.5B"):
            att = M[l]["breakdown"]["slopes"]
            pm_ = M[l]["probe_attention"]["marginal_ms_per_1000"]
            gaps.append((att["low"]["attention"] - pm_["low"]["prophetkv"],
                         att["high"]["attention"] - pm_["high"]["prophetkv"]))
        self.assertEqual([f"{x:.2f}" for gp in gaps for x in gp], ["5.16", "4.39", "7.42", "9.63"])
        # Rescaled view: the breakdown segment is loaded-session; divide by the
        # session's own full-prefill factor (mean session full / normal mean_full).
        facs = {}
        for l in ("0.5B", "1.5B"):
            fs = [pt["full_ms"] for pt in M[l]["session_timing"]["points"]]
            facs[l] = round(sum(fs) / len(fs) / M[l]["timing"]["mean_full_ms"], 2)
        self.assertEqual(facs, {"0.5B": 1.36, "1.5B": 1.32})
        sc_seg, sc_res = {}, {}
        for l in ("0.5B", "1.5B"):
            att = M[l]["breakdown"]["slopes"]
            pm_ = M[l]["probe_attention"]["marginal_ms_per_1000"]
            sc_seg[l] = (att["low"]["attention"] / facs[l], att["high"]["attention"] / facs[l])
            sc_res[l] = (sc_seg[l][0] - pm_["low"]["prophetkv"], sc_seg[l][1] - pm_["high"]["prophetkv"])
        self.assertEqual([f"{x:.1f}" for l in ("0.5B", "1.5B") for x in sc_seg[l]],
                         ["4.3", "8.9", "13.7", "20.4"])
        self.assertEqual([f"{x:.1f}" for l in ("0.5B", "1.5B") for x in sc_res[l]],
                         ["3.6", "1.2", "3.0", "3.1"])
        self.assertIn(f"The subtraction removes only the bare masked-attention op: the breakdown's attention segment "
                      f"(a separate, loaded session) is {lo05:.2f} → {hi05:.2f} ms/1k (0.5B) and {lo15:.2f} → "
                      f"{hi15:.2f} (1.5B), against the probe's {pm05l:.2f} → {pm05h:.2f} and {pm15l:.2f} → "
                      f"{pm15h:.2f}. Taking the loaded-session segment as measured leaves {gaps[0][0]:.1f} → "
                      f"{gaps[0][1]:.1f} (0.5B) and {gaps[1][0]:.1f} → {gaps[1][1]:.1f} (1.5B) ms/1k above the probe's "
                      f"level; divided by the session's full-prefill factor ({facs['0.5B']:.2f} / "
                      f"{facs['1.5B']:.2f}) the segment would be about {sc_seg['0.5B'][0]:.1f} → "
                      f"{sc_seg['0.5B'][1]:.1f} and {sc_seg['1.5B'][0]:.1f} → {sc_seg['1.5B'][1]:.1f}, leaving roughly "
                      f"{sc_res['0.5B'][0]:.1f} → {sc_res['0.5B'][1]:.1f} (0.5B) and {sc_res['1.5B'][0]:.1f} → "
                      f"{sc_res['1.5B'][1]:.1f} (1.5B) ms/1k — a scaled estimate, not a same-session difference (the "
                      f"probe's level is not comparable across sessions).", norm)
        b3 = [M["3B"]["base_over_rows_price"][k][r] for k in ("low", "high") for r in ("cacheblend", "prophetkv")]
        self.assertEqual((f"{min(b3):.2f}", f"{max(b3):.2f}"), ("0.86", "0.89"))
        self.assertIn("On this accounting at 0.5B and 1.5B the base under the slope is nearly constant across the two "
                      "ranges and below the rows price, while the masked-attention marginal is the part that rises with "
                      "selected tokens; at 3B the ratio is of the same order "
                      f"({min(b3):.2f}–{max(b3):.2f}) but the same-session measures do not support attributing the rise "
                      "there. The four-point fits of the cost-vs-timing section (p ≥ 0.1) sit mostly in the range where "
                      "that marginal is large.", norm)
        self.assertIn("Loaded session (full 1.32–1.36× normal); breakdown runs (01:43–01:46) and timing runs "
                      "(01:47–01:53) are two sessions minutes apart; 10 (breakdown) and 20 (timing) repeats, no repeat "
                      "runs; within-run SEs only; the probe is a separate normal-speed session whose load is not "
                      "recorded; per-repeat samples drift inside some runs (above); the 3B endpoints disagree.", norm)

        self.assertIn(f"A same-session Stage II breakdown at p = 0.02 / 0.2 / 0.5 (`bench/slope_decomp.py`, "
                      f"`slope_decomp.json`; loaded session) puts the rise of the slope from the low to the high range at "
                      f"0.5B and 1.5B in the masked-attention segment ({sg(aj05)} ± {ase05:.2f} and {sg(aj15)} ± "
                      f"{ase15:.2f} ms/1k, {sh05:.0f} % and {sh15:.0f} % of the replica-total rise {sg(tj05)} / "
                      f"{sg(tj15)}; the kernel probe's attention marginal rises {sg(j['0.5B']['probe_prophetkv'])} / "
                      f"{sg(j['1.5B']['probe_prophetkv'])} ms/1k), and subtracting the probe's level marginal "
                      f"(ProphetKV {pm05l:.2f} → {pm05h:.2f} and {pm15l:.2f} → {pm15h:.2f}; CacheBlend "
                      f"{PM['0.5B']['probe_attention']['marginal_ms_per_1000']['low']['cacheblend']:.2f} → "
                      f"{PM['0.5B']['probe_attention']['marginal_ms_per_1000']['high']['cacheblend']:.2f} and "
                      f"{PM['1.5B']['probe_attention']['marginal_ms_per_1000']['low']['cacheblend']:.2f} → "
                      f"{PM['1.5B']['probe_attention']['marginal_ms_per_1000']['high']['cacheblend']:.2f} ms/1k) from "
                      f"the normal-speed slopes leaves a base of {min(br):.2f}–{max(br):.2f} of the rows price in all "
                      f"twelve cells; at 3B the same-session measures disagree.", readme)

    def test_slope_3b_redo_match_findings(self):
        """3B redo of the same-session breakdown sweep: slope_3b_redo.json
        recomputed from the nine 3B breakdown files (sweep, redo, r20); the
        FINDINGS section and README sentence that quote it."""
        import statistics
        from bench.cost_model import top_p_count
        from bench.slope_3b_redo import build
        res = _load("slope_3b_redo.json")
        self.assertEqual(build(RES), res)  # script and stored JSON agree
        self.assertEqual((res["model"], res["index"], res["layers"], res["C"], res["Q"]),
                         ("Qwen/Qwen2.5-3B-Instruct", 0, 36, 6005, 45))
        self.assertEqual(res["ranges"], {"low": [0.02, 0.2], "high": [0.2, 0.5]})
        S = res["series"]
        self.assertEqual(list(S), ["sweep", "redo", "r20"])
        text = (ROOT / "docs" / "FINDINGS.md").read_text()
        norm = " ".join(text.split())
        readme = " ".join((ROOT / "README.md").read_text().split())

        def um(s):
            return s.replace("-", "\u2212")

        def sg(x, nd=2):
            return um(f"{x:+.{nd}f}")

        def se_mean(xs):
            return statistics.stdev(xs) / math.sqrt(len(xs))

        segs = ("setup", "qkv_rope", "kv_scatter", "attention", "o_proj", "mlp", "lm_head")
        suffixes = {"sweep": "cudnn_sweep", "redo": "cudnn_redo", "r20": "cudnn_r20"}
        wr = {"sweep": (2, 10), "redo": (2, 10), "r20": (4, 20)}
        ranges = {"low": ("0.02", "0.2"), "high": ("0.2", "0.5")}
        keys = ("replica_total", "engine_partial") + segs
        for name, suf in suffixes.items():
            s = S[name]
            self.assertEqual((s["warmups"], s["repeats"]), wr[name])
            bd = {}
            for p6 in ("0.02", "0.2", "0.5"):
                d = _load(f"stage2_breakdown_3b_example0_p{p6}_{suf}.json")
                self.assertEqual((d["model"], d["masked_attention"], d["warmups"], d["repeats"],
                                  d["n_layers"], d["C"], d["Q"]),
                                 ("Qwen/Qwen2.5-3B-Instruct", "cudnn", *wr[name], 36, 6005, 45))
                self.assertEqual(d["p"], float(p6))
                self.assertTrue(d["replica_logits_equal"])
                self.assertEqual(d["replica_max_abs_diff"], 0.0)
                self.assertEqual(d["n_selected"], top_p_count(6005, d["p"]))
                bd[p6] = d
            sel = {p6: bd[p6]["n_selected"] for p6 in ("0.02", "0.2", "0.5")}
            self.assertEqual(sel, {"0.02": 120, "0.2": 1201, "0.5": 3002})
            dn = {"low": (sel["0.2"] - sel["0.02"]) / 1000, "high": (sel["0.5"] - sel["0.2"]) / 1000}
            for pt, p6 in zip(s["points"], ("0.02", "0.2", "0.5")):
                self.assertEqual((pt["p"], pt["selected"]), (float(p6), bd[p6]["n_selected"]))
                self.assertEqual(pt["replica_total_ms"], bd[p6]["replica_total"]["mean_ms"])
                self.assertEqual(pt["engine_partial_ms"], bd[p6]["engine_partial"]["mean_ms"])
                self.assertEqual(pt["segments"], {g: bd[p6]["summary"][g]["mean_ms"] for g in segs})

            def mean(p6, k):
                if k == "replica_total":
                    return bd[p6]["replica_total"]["mean_ms"]
                if k == "engine_partial":
                    return bd[p6]["engine_partial"]["mean_ms"]
                return bd[p6]["summary"][k]["mean_ms"]

            def median(p6, k):
                if k == "replica_total":
                    return bd[p6]["replica_total"]["median_ms"]
                if k == "engine_partial":
                    return bd[p6]["engine_partial"]["median_ms"]
                return bd[p6]["summary"][k]["median_ms"]

            def samples(p6, k):
                if k == "replica_total":
                    return bd[p6]["replica_total_samples_ms"]
                if k == "engine_partial":
                    return bd[p6]["engine_partial_samples_ms"]
                return bd[p6]["samples_ms"][k]

            for k, (a, b) in ranges.items():
                for key in keys:
                    sl = (mean(b, key) - mean(a, key)) / dn[k]
                    self.assertEqual(f"{s['slopes'][k][key]:.2f}", f"{sl:.2f}", (name, k, key))
                    se = math.sqrt(se_mean(samples(a, key)) ** 2 + se_mean(samples(b, key)) ** 2) / dn[k]
                    self.assertEqual(f"{s['slope_se'][k][key]:.2f}", f"{se:.2f}", (name, k, key))
                    msl = (median(b, key) - median(a, key)) / dn[k]
                    self.assertEqual(f"{s['median_slopes'][k][key]:.2f}", f"{msl:.2f}", (name, k, key))
            for key in keys:
                j = ((mean("0.5", key) - mean("0.2", key)) / dn["high"]
                     - (mean("0.2", key) - mean("0.02", key)) / dn["low"])
                self.assertEqual(f"{s['jumps_high_minus_low'][key]:.2f}", f"{j:.2f}", (name, key))
                mj = ((median("0.5", key) - median("0.2", key)) / dn["high"]
                      - (median("0.2", key) - median("0.02", key)) / dn["low"])
                self.assertEqual(f"{s['median_jumps_high_minus_low'][key]:.2f}", f"{mj:.2f}", (name, key))
                if key in ("replica_total", "engine_partial", "attention", "mlp", "qkv_rope", "o_proj"):
                    jse = math.sqrt((se_mean(samples("0.02", key)) / dn["low"]) ** 2
                                    + (se_mean(samples("0.2", key))
                                       * (1 / dn["low"] + 1 / dn["high"])) ** 2
                                    + (se_mean(samples("0.5", key)) / dn["high"]) ** 2)
                    self.assertEqual(f"{s['jump_se'][key]:.2f}", f"{jse:.2f}", (name, key))
            for p6 in ("0.02", "0.2", "0.5"):
                for key, xs in (("replica_total", bd[p6]["replica_total_samples_ms"]),
                                ("engine_partial", bd[p6]["engine_partial_samples_ms"])):
                    h = len(xs) // 2
                    dr = s["drift"][f"{float(p6):g}"][key]
                    self.assertEqual(dr["first_half_mean_ms"], round(statistics.fmean(xs[:h]), 2))
                    self.assertEqual(dr["second_half_mean_ms"], round(statistics.fmean(xs[h:]), 2))
                    self.assertEqual(dr["max_ms"], max(xs))

        # The sweep series is the round-52 3B breakdown: same numbers as slope_decomp.json.
        sd = _load("slope_decomp.json")["models"]["3B"]
        for key in ("replica_total", "engine_partial", "attention", "mlp", "qkv_rope", "o_proj"):
            self.assertEqual(S["sweep"]["jumps_high_minus_low"][key], sd["jumps_high_minus_low"][key])
        for key in sd["jump_se"]:
            self.assertEqual(S["sweep"]["jump_se"][key], sd["jump_se"][key])
        for k in ("low", "high"):
            for key in keys:
                self.assertEqual(S["sweep"]["slopes"][k][key], sd["breakdown"]["slopes"][k][key])

        # FINDINGS section.
        self.assertIn("3B redo of the same-session breakdown sweep: the disagreement does not settle (two more "
                      "series; rising load)", norm)
        self.assertIn("| series (warm-ups, repeats) | replica total | engine `_partial_forward` | attention | MLP | "
                      "q/k/v |", norm)
        for name, lab in (("sweep", "sweep (2, 10)"), ("redo", "redo (2, 10)"), ("r20", "r20 (4, 20)")):
            j = S[name]["jumps_high_minus_low"]
            e = S[name]["jump_se"]
            self.assertIn(f"| {lab} | {sg(j['replica_total'])} ± {e['replica_total']:.2f} | "
                          f"{sg(j['engine_partial'])} ± {e['engine_partial']:.2f} | "
                          f"{sg(j['attention'])} ± {e['attention']:.2f} | {sg(j['mlp'])} ± {e['mlp']:.2f} | "
                          f"{sg(j['qkv_rope'])} ± {e['qkv_rope']:.2f} |", norm)
            mj = S[name]["median_jumps_high_minus_low"]
            self.assertIn(f"| {name}, medians | {sg(mj['replica_total'])} | {sg(mj['engine_partial'])} | "
                          f"{sg(mj['attention'])} | {sg(mj['mlp'])} | {sg(mj['qkv_rope'])} |", norm)
        oj = {n: S[n]["jumps_high_minus_low"]["o_proj"] for n in ("sweep", "redo", "r20")}
        oe = {n: S[n]["jump_se"]["o_proj"] for n in ("sweep", "redo", "r20")}
        om = {n: S[n]["median_jumps_high_minus_low"]["o_proj"] for n in ("sweep", "redo", "r20")}
        self.assertIn(f"Reading (o_proj jumps, mean-based: {sg(oj['sweep'])} ± {oe['sweep']:.2f}, "
                      f"{sg(oj['redo'])} ± {oe['redo']:.2f}, {sg(oj['r20'])} ± {oe['r20']:.2f}; median-based: "
                      f"{sg(om['sweep'])}, {sg(om['redo'])}, {sg(om['r20'])} ms/1k):", norm)
        names = ("sweep", "redo", "r20")
        jt = [S[n]["jumps_high_minus_low"]["replica_total"] for n in names]
        et = [S[n]["jump_se"]["replica_total"] for n in names]
        mt = [S[n]["median_jumps_high_minus_low"]["replica_total"] for n in names]
        self.assertEqual((f"{jt[0]:.2f}", f"{jt[1]:.2f}", f"{jt[2]:.2f}"), ("12.45", "11.40", "-11.80"))
        self.assertEqual((f"{mt[0]:.2f}", f"{mt[1]:.2f}", f"{mt[2]:.2f}"), ("8.24", "-1.17", "-7.22"))
        self.assertIn(f"The replica-total jump does not replicate across the three series: {sg(jt[0])} ± "
                      f"{et[0]:.2f}, {sg(jt[1])} ± {et[1]:.2f} and {sg(jt[2])} ± {et[2]:.2f} (means), {sg(mt[0])}, "
                      f"{sg(mt[1])} and {sg(mt[2])} (medians).", norm)
        ja = [S[n]["jumps_high_minus_low"]["attention"] for n in names]
        ea = [S[n]["jump_se"]["attention"] for n in names]
        ma = [S[n]["median_jumps_high_minus_low"]["attention"] for n in names]
        self.assertIn(f"The attention-segment jump is {sg(ja[0])} ± {ea[0]:.2f} (sweep), {sg(ja[1])} ± "
                      f"{ea[1]:.2f} (redo) and {sg(ja[2])} ± {ea[2]:.2f} (r20); from the medians {sg(ma[0])}, "
                      f"{sg(ma[1])} and {sg(ma[2])}.", norm)
        # Spikes quoted in the Spikes bullet (raw samples).
        r20_02 = _load("stage2_breakdown_3b_example0_p0.2_cudnn_r20.json")
        q = r20_02["samples_ms"]["qkv_rope"]
        t = r20_02["replica_total_samples_ms"]
        iq = q.index(max(q))
        self.assertEqual(iq, 10)
        self.assertIn(f"r20 p = 0.2 repeat {iq + 1} has qkv_rope {q[iq]:.2f} ms against its "
                      f"{r20_02['summary']['qkv_rope']['median_ms']:.2f} ms median (total {t[iq]:.2f} against "
                      f"{r20_02['replica_total']['median_ms']:.2f})", norm)
        r20_002 = _load("stage2_breakdown_3b_example0_p0.02_cudnn_r20.json")
        t = r20_002["replica_total_samples_ms"]
        self.assertIn(f"r20 p = 0.02 repeat {t.index(max(t)) + 1} has total {max(t):.2f} against "
                      f"{r20_002['replica_total']['median_ms']:.2f}", norm)
        r20_05 = _load("stage2_breakdown_3b_example0_p0.5_cudnn_r20.json")
        su = r20_05["samples_ms"]["setup"]
        t5 = r20_05["replica_total_samples_ms"]
        self.assertEqual(su.index(max(su)), 9)
        self.assertIn(f"r20 p = 0.5 repeat {su.index(max(su)) + 1} has setup {max(su):.2f} ms against "
                      f"{r20_05['summary']['setup']['median_ms']:.2f} (repeat 1 total {t5[0]:.2f} against "
                      f"{r20_05['replica_total']['median_ms']:.2f})", norm)
        sw002 = _load("stage2_breakdown_3b_example0_p0.02_cudnn_sweep.json")
        tr = sw002["replica_total_samples_ms"]
        self.assertIn(f"3B p = 0.02 the replica total itself moves {min(tr):.1f}–{max(tr):.1f} ms across repeats "
                      f"(max {max(tr):.2f}; the engine's own samples reach "
                      f"{max(sw002['engine_partial_samples_ms']):.2f})", norm)
        # Replacing just the 87.96 ms repeat by the segment median moves the r20 qkv jump.
        q2 = list(q)
        q2[iq] = r20_02["summary"]["qkv_rope"]["median_ms"]
        m0 = statistics.fmean(q2)
        m02 = r20_002["summary"]["qkv_rope"]["mean_ms"]
        m05 = r20_05["summary"]["qkv_rope"]["mean_ms"]
        jr = (m05 - m0) / 1.801 - (m0 - m02) / 1.081
        self.assertEqual(f"{jr:.2f}", "-4.16")
        med_q = r20_02["summary"]["qkv_rope"]["median_ms"]
        self.assertIn(f"replacing just the {max(q):.2f} ms repeat by the {med_q:.2f} ms median moves it to "
                      f"{um(f'{jr:.2f}')}", norm)
        tail = sorted(q)[-4:-1][::-1]
        self.assertEqual([f"{x:.2f}" for x in tail], ["43.56", "29.88", "24.67"])
        self.assertIn("(the samples also have a right tail: " + ", ".join(f"{x:.2f}" for x in tail)
                      + f" ms), and the median-based value is {sg(S['r20']['median_jumps_high_minus_low']['qkv_rope'])}",
                      norm)
        self.assertIn("Across three series and two estimators the 3B replica-total jumps change sign and size; "
                      "the round-52 verdict stands — the 3B same-session breakdown does not resolve whether the "
                      "slope rises with p on this loaded machine.", norm)
        # Provenance pieces (launcher-log values, not in the JSONs).
        self.assertIn("The launcher log's 1-minute load average at run start rose 13.24 → 32.42 across the six "
                      "runs", norm)
        self.assertIn("runs 03:45:28–03:46:57", norm)
        self.assertIn("runs 03:47:11–03:48:36", norm)

        self.assertIn(f"A 3B redo (`bench/slope_3b_redo.py`, `slope_3b_redo.json`: the round-52 sweep recomputed, "
                      f"the same settings with the p order reversed, and a 20-repeat series under rising load) "
                      f"gives replica-total jumps {sg(jt[0])} ± {et[0]:.2f}, {sg(jt[1])} ± {et[1]:.2f} and "
                      f"{sg(jt[2])} ± {et[2]:.2f} ms/1k (sweep, redo, r20; per-repeat medians {sg(mt[0])}, "
                      f"{sg(mt[1])}, {sg(mt[2])}) and attention jumps {sg(ja[0])} ± {ea[0]:.2f}, {sg(ja[1])} ± "
                      f"{ea[1]:.2f} and {sg(ja[2])} ± {ea[2]:.2f}, so 3B stays unattributed.", readme)

    def test_slope_3b_normal_match_findings(self):
        """3B same-session breakdown sweep in a normal-speed quiet session:
        slope_3b_normal.json recomputed from the three breakdown and three
        timing files; the FINDINGS table, reading and README sentence."""
        import statistics
        from bench.cost_model import top_p_count
        from bench.slope_3b_normal import build
        res = _load("slope_3b_normal.json")
        self.assertEqual(build(RES), res)
        self.assertEqual((res["model"], res["index"], res["layers"], res["C"], res["Q"]),
                         ("Qwen/Qwen2.5-3B-Instruct", 0, 36, 6005, 45))
        text = (ROOT / "docs" / "FINDINGS.md").read_text()
        norm = " ".join(text.split())
        readme = " ".join((ROOT / "README.md").read_text().split())

        def um(s):
            return s.replace("-", "\u2212")

        def sg(x, nd=2):
            return um(f"{x:+.{nd}f}")

        self.assertIn(
            "3B same-session breakdown sweep in a normal-speed quiet session: the replica-total point "
            "estimate is a small rise (" + sg(res["normal"]["jumps_high_minus_low"]["replica_total"]) + " "
            "\u00b1 " + f"{res['normal']['jump_se']['replica_total']:.2f} ms/1k), no rise of the 0.5B/1.5B size "
            "(~8\u201310 ms/1k) is resolved, and the breakdown and whole-call timing agree as point estimates**",
            norm)

        P6 = ("0.02", "0.2", "0.5")
        segs = ("setup", "qkv_rope", "kv_scatter", "attention", "o_proj", "mlp", "lm_head")
        bd = {}
        for p6 in P6:
            d = _load(f"stage2_breakdown_3b_example0_p{p6}_cudnn_normal.json")
            self.assertEqual((d["model"], d["masked_attention"], d["warmups"], d["repeats"],
                              d["n_layers"], d["C"], d["Q"]),
                             ("Qwen/Qwen2.5-3B-Instruct", "cudnn", 2, 20, 36, 6005, 45))
            self.assertTrue(d["replica_logits_equal"])
            self.assertEqual(d["replica_max_abs_diff"], 0.0)
            self.assertEqual(d["n_selected"], top_p_count(6005, d["p"]))
            self.assertIsNotNone(d.get("timestamp"))
            self.assertEqual(len(d["loadavg"]), 3)
            bd[p6] = d
        sel = {p6: bd[p6]["n_selected"] for p6 in P6}
        self.assertEqual(sel, {"0.02": 120, "0.2": 1201, "0.5": 3002})
        dn = {"low": (sel["0.2"] - sel["0.02"]) / 1000, "high": (sel["0.5"] - sel["0.2"]) / 1000}
        ranges = {"low": ("0.02", "0.2"), "high": ("0.2", "0.5")}

        def mean(p6, k):
            if k == "replica_total":
                return bd[p6]["replica_total"]["mean_ms"]
            if k == "engine_partial":
                return bd[p6]["engine_partial"]["mean_ms"]
            return bd[p6]["summary"][k]["mean_ms"]

        def samples(p6, k):
            if k == "replica_total":
                return bd[p6]["replica_total_samples_ms"]
            if k == "engine_partial":
                return bd[p6]["engine_partial_samples_ms"]
            return bd[p6]["samples_ms"][k]

        def sem(xs):
            return statistics.stdev(xs) / math.sqrt(len(xs))

        keys = ("replica_total", "engine_partial") + segs
        slopes = {k: {key: (mean(b, key) - mean(a, key)) / dn[k] for key in keys}
                  for k, (a, b) in ranges.items()}
        jumps = {key: slopes["high"][key] - slopes["low"][key] for key in keys}
        jump_se = {}
        for key in ("replica_total", "engine_partial", "attention", "mlp", "qkv_rope", "o_proj"):
            jump_se[key] = math.sqrt(
                (sem(samples("0.02", key)) / dn["low"]) ** 2
                + (sem(samples("0.2", key)) * (1.0 / dn["low"] + 1.0 / dn["high"])) ** 2
                + (sem(samples("0.5", key)) / dn["high"]) ** 2)
        n = res["normal"]
        for k in ("low", "high"):
            for key in keys:
                self.assertEqual(f"{n['slopes'][k][key]:.2f}", f"{slopes[k][key]:.2f}", (k, key))
        for key in keys:
            self.assertEqual(f"{n['jumps_high_minus_low'][key]:.2f}", f"{jumps[key]:.2f}", key)
        for key, se in jump_se.items():
            self.assertEqual(f"{n['jump_se'][key]:.2f}", f"{se:.2f}", key)

        rows = [
            ("attention (`_attend`, cuDNN masked)", "attention"),
            ("MLP + post-attention norm + residual", "mlp"),
            ("q/k/v projections + input norm + RoPE", "qkv_rope"),
            ("o_proj + residual", "o_proj"),
            ("replica total", "replica_total"),
            ("engine `_partial_forward` (event pair, same runs)", "engine_partial"),
        ]
        for label, key in rows:
            row = (f"| {label} | {slopes['low'][key]:.2f} | {slopes['high'][key]:.2f} | "
                   f"{sg(jumps[key])} \u00b1 {jump_se[key]:.2f} |")
            self.assertEqual(text.count(row), 1, row)
        kv3 = ("kv_scatter", "setup", "lm_head")
        lo3 = sum(slopes["low"][x] for x in kv3)
        hi3 = sum(slopes["high"][x] for x in kv3)
        j3 = sum(jumps[x] for x in kv3)
        row = f"| KV scatter + setup + lm_head | {lo3:.2f} | {hi3:.2f} | {sg(j3)} |"
        self.assertEqual(row, "| KV scatter + setup + lm_head | 0.26 | 0.13 | \u22120.13 |")
        self.assertEqual(text.count(row), 1, row)

        tm = {}
        for p6 in P6:
            d = _load(f"timing_3b_n1_p{p6}_cudnn_normal.json")
            self.assertEqual((d["model"], d["n"], d["start"], d["layout"], d["softmax_domain"],
                              d["masked_attention"], d["check_layer"], d["warmups"], d["repeats"],
                              d["cudnn_masked"]),
                             ("Qwen/Qwen2.5-3B-Instruct", 1, 0, "raw", "context", "cudnn", 1, 2, 20, True))
            self.assertEqual((d["examples"][0]["C"], d["examples"][0]["Q"]), (6005, 45))
            tm[p6] = d
        tsl = {k: {r: (tm[b]["summary"][r]["mean_ms"] - tm[a]["summary"][r]["mean_ms"]) / dn[k]
                   for r in ("cacheblend", "prophetkv")} for k, (a, b) in ranges.items()}
        tj = {r: tsl["high"][r] - tsl["low"][r] for r in ("cacheblend", "prophetkv")}
        row = (f"| 3B | {tsl['low']['cacheblend']:.2f} | {tsl['high']['cacheblend']:.2f} | "
               f"{tsl['low']['prophetkv']:.2f} | {tsl['high']['prophetkv']:.2f} | "
               f"{slopes['low']['replica_total']:.2f} | {slopes['high']['replica_total']:.2f} |")
        self.assertEqual(row, "| 3B | 118.55 | 119.24 | 122.36 | 123.03 | 118.01 | 118.75 |")
        self.assertEqual(text.count(row), 1, row)
        self.assertEqual(sg(tj["cacheblend"]), "+0.70")
        self.assertEqual(sg(tj["prophetkv"]), "+0.67")
        # whole-call timing jump SEs from the per-repeat mode samples
        tsamp = {p6: {r: tm[p6]["examples"][0]["modes"][r]["samples_ms"] for r in ("cacheblend", "prophetkv")}
                 for p6 in P6}
        tj_se_raw = {r: math.sqrt(
            (sem(tsamp["0.02"][r]) / dn["low"]) ** 2
            + (sem(tsamp["0.2"][r]) * (1.0 / dn["low"] + 1.0 / dn["high"])) ** 2
            + (sem(tsamp["0.5"][r]) / dn["high"]) ** 2) for r in ("cacheblend", "prophetkv")}
        self.assertEqual((f"{tj_se_raw['cacheblend']:.2f}", f"{tj_se_raw['prophetkv']:.2f}"), ("4.07", "4.10"))
        self.assertEqual(res["timing"]["jump_se"], {"cacheblend": 4.07, "prophetkv": 4.1})
        tj_se = res["timing"]["jump_se"]
        tdiff_se = res["timing_jump_minus_breakdown_jump_se"]
        self.assertEqual(tdiff_se, {r: round(math.sqrt(tj_se_raw[r] ** 2 + jump_se["replica_total"] ** 2), 2)
                                    for r in ("cacheblend", "prophetkv")})
        self.assertEqual(tdiff_se, {"cacheblend": 5.34, "prophetkv": 5.37})
        self.assertEqual(f"{math.sqrt(tj_se_raw['cacheblend'] ** 2 + jump_se['replica_total'] ** 2):.4f}", "5.3435")

        # session facts: timestamps, load average, full prefill against the sweep
        prov = res["breakdown_provenance"]
        pts = res["timing"]["points"]
        self.assertEqual((prov[0]["timestamp"][11:19], prov[-1]["timestamp"][11:19]),
                         ("03:16:35", "03:17:05"))
        self.assertEqual((pts[0]["timestamp"][11:19], pts[-1]["timestamp"][11:19]),
                         ("03:17:33", "03:19:06"))
        loads = [x["loadavg"][0] for x in prov] + [pt["loadavg"][0] for pt in pts]
        self.assertEqual((min(loads), max(loads)), (5.26, 6.11))
        fulls = [tm[p6]["summary"]["full"]["mean_ms"] for p6 in P6]
        self.assertEqual((min(fulls), max(fulls)), (657.27, 664.22))
        sw3 = _load("slope_decomp.json")["models"]["3B"]
        mean_full = sw3["timing"]["mean_full_ms"]
        self.assertEqual(mean_full, 668.86)
        lo, hi = min(fulls) / mean_full, max(fulls) / mean_full
        self.assertEqual((f"{lo:.3f}", f"{hi:.3f}"), ("0.983", "0.993"))
        self.assertIn(
            f"Full prefill {min(fulls):.2f}\u2013{max(fulls):.2f} ms at the three timing runs = "
            f"{lo:.3f}\u2013{hi:.3f}\u00d7 the {mean_full:.2f} ms mean of the six stored normal-speed "
            "3B timing files", norm)
        self.assertIn(
            f"breakdown runs {prov[0]['timestamp'][11:19]}\u2013{prov[-1]['timestamp'][11:19]} and "
            f"timing runs {pts[0]['timestamp'][11:19]}\u2013{pts[-1]['timestamp'][11:19]} (stored "
            "timestamps; the breakdown files carry their own `timestamp` and `loadavg` since this "
            f"session), stored 1-minute load average at run start {min(loads):.2f}\u2013{max(loads):.2f}.",
            norm)

        # reading bullets
        self.assertIn(
            f"The replica-total slope rises {sg(jumps['replica_total'])} \u00b1 "
            f"{jump_se['replica_total']:.2f} ms/1k from the low to the high range (t "
            f"{jumps['replica_total'] / jump_se['replica_total']:.2f}), the engine's own "
            f"`_partial_forward` {sg(jumps['engine_partial'])} \u00b1 {jump_se['engine_partial']:.2f} "
            f"(t {jumps['engine_partial'] / jump_se['engine_partial']:.2f}) and the whole-call "
            f"timing {sg(tj['cacheblend'])} \u00b1 {tj_se['cacheblend']:.2f} (CacheBlend) / "
            f"{sg(tj['prophetkv'])} \u00b1 {tj_se['prophetkv']:.2f} (ProphetKV) ms/1k. The "
            f"attention jump is {sg(jumps['attention'])} \u00b1 {jump_se['attention']:.2f} (t "
            f"{jumps['attention'] / jump_se['attention']:.2f}) and the MLP jump "
            f"{sg(jumps['mlp'])} \u00b1 {jump_se['mlp']:.2f}; the only jump beyond twice its SE is "
            f"o_proj {sg(jumps['o_proj'])} \u00b1 {jump_se['o_proj']:.2f} ms/1k, a fall of "
            f"{abs(jumps['o_proj']):.2f} ms/1k (0.4 % of the replica-total slope). The SEs are too wide to "
            f"call the slope flat: a replica-total rise of up to about 7.5 ms/1k (95 % interval) is not "
            f"excluded, nor is an attention-segment rise of up to about 3.4 ms/1k \u2014 well below the "
            "+8.1 / +9.8 ms/1k replica-total jumps of 0.5B and 1.5B (section below).", norm)
        med = res["normal"]["median_jumps_high_minus_low"]
        self.assertIn(
            f"From the per-repeat medians the jumps are replica total {sg(med['replica_total'])}, attention "
            f"{sg(med['attention'])}, MLP {sg(med['mlp'])}, o_proj {sg(med['o_proj'])} and engine "
            f"{sg(med['engine_partial'])} ms/1k (no SE; the mean-based jump SE is {jump_se['replica_total']:.2f}): "
            "replica total, attention and MLP are positive, o_proj and engine negative, and the median-based "
            f"replica-total jump ({sg(med['replica_total'])}) is "
            f"{med['replica_total'] / jump_se['replica_total']:.1f}\u00d7 the mean-based jump SE.", norm)
        rt0 = bd["0.02"]["replica_total_samples_ms"]
        rt2 = bd["0.2"]["replica_total_samples_ms"]
        self.assertEqual((rt0[10], rt0[11], rt0[12], rt0[13]), (39.25, 46.35, 41.24, 39.29))
        self.assertEqual((min(rt0[:10]), max(rt0[:10])), (37.67, 38.04))
        self.assertEqual(max(rt2), 196.51)
        self.assertIn(
            f"The p = 0.02 run carries a mid-run bump (samples {rt0[10]:.2f}, {rt0[11]:.2f}, {rt0[12]:.2f}, "
            f"{rt0[13]:.2f} ms against {min(rt0[:10]):.2f}\u2013{max(rt0[:10]):.2f} before it) that lifts the "
            f"low-range mean, and the p = 0.2 run has single slow repeats up to {max(rt2):.2f} ms.", norm)
        rep = slopes["low"]["replica_total"]
        self.assertIn(
            f"Whole-call slopes sit above the replica total by a constant amount (CacheBlend "
            f"{sg(tsl['low']['cacheblend'] - rep)} / {sg(tsl['high']['cacheblend'] - slopes['high']['replica_total'])} "
            f"ms/1k low / high; ProphetKV {sg(tsl['low']['prophetkv'] - rep)} / "
            f"{sg(tsl['high']['prophetkv'] - slopes['high']['replica_total'])}), and the timing jumps differ "
            f"from the replica-total jump by {sg(tj['cacheblend'] - jumps['replica_total'])} \u00b1 "
            f"{tdiff_se['cacheblend']:.2f} (CacheBlend) and {sg(tj['prophetkv'] - jumps['replica_total'])} \u00b1 "
            f"{tdiff_se['prophetkv']:.2f} (ProphetKV) ms/1k \u2014 point estimates, not resolved at these SEs.", norm)
        sw_lo = {r: sw3["timing"]["slopes"]["low"][r] for r in ("cacheblend", "prophetkv")}
        sw_hi = {r: sw3["timing"]["slopes"]["high"][r] for r in ("cacheblend", "prophetkv")}
        sw_rise = {r: sw3["jumps_high_minus_low"][f"timing_{r}"] for r in ("cacheblend", "prophetkv")}
        self.assertIn(
            f"The stored normal-speed sweep's own 3B rise is {sg(sw_rise['cacheblend'])} / "
            f"{sg(sw_rise['prophetkv'])} ms/1k ({sw_lo['cacheblend']:.2f} \u2192 {sw_hi['cacheblend']:.2f}, "
            f"{sw_lo['prophetkv']:.2f} \u2192 {sw_hi['prophetkv']:.2f}), the same small magnitude as this "
            f"session's {sg(tj['cacheblend'])} / {sg(tj['prophetkv'])}; against the normal-speed rises of "
            f"0.5B (+8.81 / +7.84) and 1.5B (+8.32 / +9.93) the 3B point estimates are a fraction of the size.",
            norm)
        self.assertEqual((sw_rise["cacheblend"], sw_rise["prophetkv"]), (1.71, 1.93))
        self.assertEqual(sw3["jumps_high_minus_low"]["timing_cacheblend"], 1.71)

        lo3b = _load("slope_decomp.json")["models"]["3B"]
        ldj = lo3b["jumps_high_minus_low"]
        lds = lo3b["breakdown"]["slopes"]
        st = lo3b["session_timing"]["points"]
        loaded_full = (min(pt["full_ms"] for pt in st), max(pt["full_ms"] for pt in st))
        self.assertEqual(loaded_full, (891.85, 895.84))
        r_lo, r_hi = lds["low"]["replica_total"] / slopes["low"]["replica_total"], \
            lds["high"]["replica_total"] / slopes["high"]["replica_total"]
        self.assertEqual((f"{r_lo:.2f}", f"{r_hi:.2f}"), ("1.33", "1.43"))
        fr_lo, fr_hi = loaded_full[0] / mean_full, loaded_full[1] / mean_full
        self.assertIn(
            f"The loaded round-52 3B sweep gave replica-total slopes {lds['low']['replica_total']:.2f} "
            f"\u2192 {lds['high']['replica_total']:.2f} (jump {sg(ldj['replica_total'])} \u00b1 "
            f"{lo3b['jump_se']['replica_total']:.2f}), attention {sg(ldj['attention'])} \u00b1 "
            f"{lo3b['jump_se']['attention']:.2f}, MLP {sg(ldj['mlp'])} \u00b1 {lo3b['jump_se']['mlp']:.2f} and "
            f"engine {sg(ldj['engine_partial'])} \u00b1 {res['loaded']['series']['sweep']['jump_se']['engine_partial']:.2f}; the normal "
            f"session's slopes are {slopes['low']['replica_total']:.2f} \u2192 "
            f"{slopes['high']['replica_total']:.2f}, a ratio of {r_lo:.2f}\u2013{r_hi:.2f}\u00d7 that matches "
            f"the full-prefill ratio ({loaded_full[0]:.2f}\u2013{loaded_full[1]:.2f} / {mean_full:.2f} = "
            f"{fr_lo:.2f}\u2013{fr_hi:.2f}\u00d7), and its jump SE ({jump_se['replica_total']:.2f}) is smaller "
            "than any loaded series' (6.65, 10.53, 9.14).", norm)
        se_loaded = [res["loaded"]["series"][x]["jump_se"]["replica_total"] for x in ("sweep", "redo", "r20")]
        self.assertEqual(se_loaded, [6.65, 10.53, 9.14])
        l52 = [pt["loadavg"][0] for pt in st]
        self.assertEqual([f"{x:.2f}" for x in l52], ["6.64", "6.62", "7.43"])
        self.assertIn(
            f"The round-52 and round-53 3B series ran on a loaded machine (round 52: stored timing load average "
            f"{min(l52):.2f}\u2013{max(l52):.2f}, launcher log 10.80\u201311.52; round 53: load average rising "
            "13.24 \u2192 32.42); these six runs on 1 Jan 2027 are the same experiment at normal speed and low "
            "load.", norm)
        self.assertIn(
            "On the quiet machine the three measures (replica total, engine call, whole-call timing) agree as "
            "point estimates: the 3B disagreement of rounds 52\u201353 did not reproduce in this session. With one "
            "quiet session and these SEs, a 3B rise of the 0.5B/1.5B size (~8\u201310 ms/1k) is not resolved either "
            "way \u2014 what the session rules out is the loaded-machine disagreement and a rise that large in the "
            "point estimate.", norm)

        # README sentence
        self.assertIn(
            f"In a quiet normal-speed session on 1 Jan 2027 (full {min(fulls):.2f}\u2013{max(fulls):.2f} ms = "
            f"{lo:.3f}\u2013{hi:.3f}\u00d7 the {mean_full:.2f} ms normal-sweep mean, load average "
            f"{min(loads):.2f}\u2013{max(loads):.2f}; `bench/slope_3b_normal.py`, `slope_3b_normal.json`) the 3B "
            f"same-session measures agree as point estimates: replica total "
            f"{slopes['low']['replica_total']:.2f} \u2192 {slopes['high']['replica_total']:.2f} ms/1k "
            f"({sg(jumps['replica_total'])} \u00b1 {jump_se['replica_total']:.2f}), engine `_partial_forward` "
            f"{slopes['low']['engine_partial']:.2f} \u2192 {slopes['high']['engine_partial']:.2f} "
            f"({sg(jumps['engine_partial'])} \u00b1 {jump_se['engine_partial']:.2f}), whole-call timing "
            f"{tsl['low']['cacheblend']:.2f} \u2192 {tsl['high']['cacheblend']:.2f} CacheBlend / "
            f"{tsl['low']['prophetkv']:.2f} \u2192 {tsl['high']['prophetkv']:.2f} ProphetKV "
            f"({sg(tj['cacheblend'])} \u00b1 {tj_se['cacheblend']:.2f} / {sg(tj['prophetkv'])} \u00b1 "
            f"{tj_se['prophetkv']:.2f}); no 3B rise of the 0.5B/1.5B size is resolved (the SEs do not exclude one "
            f"up to about 7.5 ms/1k) \u2014 against the stored normal-speed sweep's own rise of "
            f"{sg(sw_rise['cacheblend'])} / {sg(sw_rise['prophetkv'])}, and +8.81 / +7.84 at 0.5B and "
            "+8.32 / +9.93 at 1.5B.", readme)

    def test_slope_normal_match_findings(self):
        """0.5B and 1.5B same-session breakdown sweep in the normal-speed quiet
        session: slope_normal.json recomputed from the stored breakdown and
        timing files; the FINDINGS tables, reading and README sentence."""
        import statistics
        from bench.cost_model import top_p_count
        from bench.slope_normal import build
        res = _load("slope_normal.json")
        self.assertEqual(build(RES), res)
        self.assertEqual(res["tool"], "bench/slope_normal.py")
        self.assertEqual(res["ranges"], {"low": [0.02, 0.2], "high": [0.2, 0.5]})
        self.assertEqual(list(res["models"]), ["0.5B", "1.5B"])
        text = (ROOT / "docs" / "FINDINGS.md").read_text()
        norm = " ".join(text.split())
        readme = " ".join((ROOT / "README.md").read_text().split())

        def um(x):
            return x.replace("-", "\u2212")

        def sg(x, nd=2):
            return um(f"{x:+.{nd}f}")

        P6 = ("0.02", "0.2", "0.5")
        segs = ("setup", "qkv_rope", "kv_scatter", "attention", "o_proj", "mlp", "lm_head")
        ranges = {"low": ("0.02", "0.2"), "high": ("0.2", "0.5")}
        keys = ("replica_total", "engine_partial") + segs
        dn = {"low": (1201 - 120) / 1000, "high": (3002 - 1201) / 1000}
        SW = {}
        for label, layers, tag in (("0.5B", 24, "0.5b"), ("1.5B", 28, "1.5b")):
            m = res["models"][label]
            self.assertEqual((m["tag"], m["layers"], m["C"], m["Q"]), (tag, layers, 6005, 45))
            bd = {}
            for p6 in P6:
                d = _load(f"stage2_breakdown_{tag}_example0_p{p6}_cudnn_normal.json")
                self.assertEqual((d["model"], d["masked_attention"], d["warmups"], d["repeats"],
                                  d["n_layers"], d["C"], d["Q"]),
                                 (m["model"], "cudnn", 2, 20, layers, 6005, 45))
                self.assertTrue(d["replica_logits_equal"])
                self.assertEqual(d["replica_max_abs_diff"], 0.0)
                self.assertEqual(d["n_selected"], top_p_count(6005, d["p"]))
                self.assertIsNotNone(d.get("timestamp"))
                bd[p6] = d
            self.assertEqual([bd[p6]["n_selected"] for p6 in P6], [120, 1201, 3002])

            def mean(p6, k):
                if k == "replica_total":
                    return bd[p6]["replica_total"]["mean_ms"]
                if k == "engine_partial":
                    return bd[p6]["engine_partial"]["mean_ms"]
                return bd[p6]["summary"][k]["mean_ms"]

            def samples(p6, k):
                if k == "replica_total":
                    return bd[p6]["replica_total_samples_ms"]
                if k == "engine_partial":
                    return bd[p6]["engine_partial_samples_ms"]
                return bd[p6]["samples_ms"][k]

            def sem(xs):
                return statistics.stdev(xs) / math.sqrt(len(xs))

            slopes = {k: {key: (mean(b, key) - mean(a, key)) / dn[k] for key in keys}
                      for k, (a, b) in ranges.items()}
            jumps = {key: slopes["high"][key] - slopes["low"][key] for key in keys}
            jump_se = {}
            for key in ("replica_total", "engine_partial", "attention", "mlp", "qkv_rope", "o_proj"):
                jump_se[key] = math.sqrt(
                    (sem(samples("0.02", key)) / dn["low"]) ** 2
                    + (sem(samples("0.2", key)) * (1.0 / dn["low"] + 1.0 / dn["high"])) ** 2
                    + (sem(samples("0.5", key)) / dn["high"]) ** 2)
            n = m["normal"]
            for k in ("low", "high"):
                for key in keys:
                    self.assertEqual(f"{n['slopes'][k][key]:.2f}", f"{slopes[k][key]:.2f}", (label, k, key))
            for key in keys:
                self.assertEqual(f"{n['jumps_high_minus_low'][key]:.2f}", f"{jumps[key]:.2f}", (label, key))
            for key, se in jump_se.items():
                self.assertEqual(f"{n['jump_se'][key]:.2f}", f"{se:.2f}", (label, key))
            SW[label] = dict(slopes=slopes, jumps=jumps, jump_se=jump_se, bd=bd)

        # table 1: stage slopes and jumps for both models
        rows1 = [
            ("attention (`_attend`, cuDNN masked)", "attention"),
            ("MLP + post-attention norm + residual", "mlp"),
            ("q/k/v projections + input norm + RoPE", "qkv_rope"),
            ("o_proj + residual", "o_proj"),
            ("replica total", "replica_total"),
            ("engine `_partial_forward` (event pair, same runs)", "engine_partial"),
        ]
        for lab, key in rows1:
            cells = []
            for label in ("0.5B", "1.5B"):
                w = SW[label]
                cells += [f"{w['slopes']['low'][key]:.2f}", f"{w['slopes']['high'][key]:.2f}",
                          f"{sg(w['jumps'][key])} \u00b1 {w['jump_se'][key]:.2f}"]
            row = f"| {lab} | " + " | ".join(cells) + " |"
            self.assertEqual(text.count(row), 1, row)
        kv3 = ("kv_scatter", "setup", "lm_head")
        cells = []
        for label in ("0.5B", "1.5B"):
            w = SW[label]
            lo3 = sum(w["slopes"]["low"][x] for x in kv3)
            hi3 = sum(w["slopes"]["high"][x] for x in kv3)
            j3 = sum(w["jumps"][x] for x in kv3)
            cells += [f"{lo3:.2f}", f"{hi3:.2f}", sg(j3)]
        row = "| KV scatter + setup + lm_head | " + " | ".join(cells) + " |"
        self.assertEqual(row, "| KV scatter + setup + lm_head | 0.16 | 0.10 | \u22120.06 | 0.17 | 0.16 | \u22120.01 |")
        self.assertEqual(text.count(row), 1, row)

        # table 2: same-session whole-call timing slopes and jumps
        facts = {}
        for label, tag in (("0.5B", "0.5b"), ("1.5B", "1.5b")):
            m = res["models"][label]
            tm = {}
            for p6 in P6:
                d = _load(f"timing_{tag}_n1_p{p6}_cudnn_normal.json")
                self.assertEqual((d["model"], d["n"], d["start"], d["layout"], d["softmax_domain"],
                                  d["masked_attention"], d["check_layer"], d["warmups"], d["repeats"],
                                  d["cudnn_masked"]),
                                 (m["model"], 1, 0, "raw", "context", "cudnn", 1, 2, 20, True))
                self.assertEqual((d["examples"][0]["C"], d["examples"][0]["Q"]), (6005, 45))
                tm[p6] = d
            tsl = {k: {r: (tm[b]["summary"][r]["mean_ms"] - tm[a]["summary"][r]["mean_ms"]) / dn[k]
                       for r in ("cacheblend", "prophetkv")} for k, (a, b) in ranges.items()}
            tj = {r: tsl["high"][r] - tsl["low"][r] for r in ("cacheblend", "prophetkv")}
            tsamp = {p6: {r: tm[p6]["examples"][0]["modes"][r]["samples_ms"] for r in ("cacheblend", "prophetkv")}
                     for p6 in P6}
            tj_se = {r: math.sqrt(
                (sem(tsamp["0.02"][r]) / dn["low"]) ** 2
                + (sem(tsamp["0.2"][r]) * (1.0 / dn["low"] + 1.0 / dn["high"])) ** 2
                + (sem(tsamp["0.5"][r]) / dn["high"]) ** 2) for r in ("cacheblend", "prophetkv")}
            self.assertEqual(m["timing"]["jump_se"],
                             {r: round(tj_se[r], 2) for r in ("cacheblend", "prophetkv")})
            w = SW[label]
            self.assertEqual(m["timing_jump_minus_breakdown_jump_se"],
                             {r: round(math.sqrt(tj_se[r] ** 2 + w["jump_se"]["replica_total"] ** 2), 2)
                              for r in ("cacheblend", "prophetkv")})
            row = (f"| {label} | {tsl['low']['cacheblend']:.2f} | {tsl['high']['cacheblend']:.2f} | "
                   f"{sg(tj['cacheblend'])} \u00b1 {tj_se['cacheblend']:.2f} | {tsl['low']['prophetkv']:.2f} | "
                   f"{tsl['high']['prophetkv']:.2f} | {sg(tj['prophetkv'])} \u00b1 {tj_se['prophetkv']:.2f} | "
                   f"{w['slopes']['low']['replica_total']:.2f} | {w['slopes']['high']['replica_total']:.2f} | "
                   f"{sg(w['jumps']['replica_total'])} \u00b1 {w['jump_se']['replica_total']:.2f} |")
            self.assertEqual(text.count(row), 1, row)
            facts[label] = dict(tsl=tsl, tj=tj, tj_se=tj_se, tm=tm,
                                tdiff_se=m["timing_jump_minus_breakdown_jump_se"],
                                tsl_str=tuple(f"{x:.2f}" for x in (tsl["low"]["cacheblend"], tsl["high"]["cacheblend"],
                                                                    tsl["low"]["prophetkv"], tsl["high"]["prophetkv"])))
            # provenance: timestamps, load average, full prefill
            prov = m["breakdown_provenance"]
            pts = m["timing"]["points"]
            loads = [x["loadavg"][0] for x in prov] + [pt["loadavg"][0] for pt in pts]
            fulls = [tm[p6]["summary"]["full"]["mean_ms"] for p6 in P6]
            self.assertEqual([pt["full_ms"] for pt in pts], fulls)
            self.assertEqual(m["timing"]["full_ms_range"], [min(fulls), max(fulls)])
            mean_full = m["normal_sweep_timing"]["mean_full_ms"]
            facts[label].update(prov=prov, pts=pts, loads=(min(loads), max(loads)),
                                fulls=(min(fulls), max(fulls)), mean_full=mean_full,
                                ratio=(min(fulls) / mean_full, max(fulls) / mean_full),
                                sw_rise=m["normal_sweep_timing"]["rise_high_minus_low"],
                                sw_slopes=m["normal_sweep_timing"]["slopes"],
                                medians=m["normal"]["median_jumps_high_minus_low"])
        self.assertEqual(facts["0.5B"]["tsl_str"], ("13.41", "22.18", "15.57", "22.71"))
        self.assertEqual(facts["1.5B"]["tsl_str"], ("54.08", "62.41", "55.49", "64.87"))

        # README sentence
        f05, f15 = facts["0.5B"], facts["1.5B"]

        def ratio_txt(f):
            return f"{f['ratio'][0]:.3f}\u2013{f['ratio'][1]:.3f}"

        self.assertIn(
            f"The same night's 0.5B and 1.5B sweeps (`bench/slope_normal.py`, `slope_normal.json`; full "
            f"{f05['fulls'][0]:.2f}\u2013{f05['fulls'][1]:.2f} ms = {ratio_txt(f05)}\u00d7 and "
            f"{f15['fulls'][0]:.2f}\u2013{f15['fulls'][1]:.2f} ms = {ratio_txt(f15)}\u00d7 normal) replicate "
            "round 52's attention-driven rise at normal speed: replica total "
            f"{sg(SW['0.5B']['jumps']['replica_total'])} \u00b1 {SW['0.5B']['jump_se']['replica_total']:.2f} and "
            f"{sg(SW['1.5B']['jumps']['replica_total'])} \u00b1 {SW['1.5B']['jump_se']['replica_total']:.2f} ms/1k, "
            f"of which attention {sg(SW['0.5B']['jumps']['attention'])} \u00b1 "
            f"{SW['0.5B']['jump_se']['attention']:.2f} (86 %) and {sg(SW['1.5B']['jumps']['attention'])} \u00b1 "
            f"{SW['1.5B']['jump_se']['attention']:.2f} (72 %), with whole-call timing jumps "
            f"{sg(f05['tj']['cacheblend'])} \u00b1 {f05['tj_se']['cacheblend']:.2f} / "
            f"{sg(f05['tj']['prophetkv'])} \u00b1 {f05['tj_se']['prophetkv']:.2f} (CacheBlend / ProphetKV) and "
            f"{sg(f15['tj']['cacheblend'])} \u00b1 {f15['tj_se']['cacheblend']:.2f} / "
            f"{sg(f15['tj']['prophetkv'])} \u00b1 {f15['tj_se']['prophetkv']:.2f}.", readme)
        self.assertEqual((f"{f05['tj_se']['cacheblend']:.2f}", f"{f05['tj_se']['prophetkv']:.2f}",
                          f"{f15['tj_se']['cacheblend']:.2f}", f"{f15['tj_se']['prophetkv']:.2f}"),
                         ("0.89", "1.51", "2.57", "2.72"))
        self.assertEqual((ratio_txt(f05), ratio_txt(f15)), ("0.990\u20130.997", "0.989\u20130.995"))

        # reading pins
        for label, tag, share, t_txt, t_engine, t_att, t_mlp, t_qkv, t_o in (
                ("0.5B", "0.5b", "86", "8.65", "8.27", "16.44", "2.24", "2.71", "4.39"),
                ("1.5B", "1.5b", "72", "6.89", "6.40", "15.41", "2.33", "5.27", "6.47")):
            w = SW[label]
            j, se = w["jumps"], w["jump_se"]
            self.assertEqual(f"{j['replica_total'] / se['replica_total']:.2f}", t_txt)
            self.assertEqual(f"{j['engine_partial'] / se['engine_partial']:.2f}", t_engine)
            self.assertEqual(f"{j['attention'] / se['attention']:.2f}", t_att)
            self.assertEqual(f"{j['mlp'] / se['mlp']:.2f}", t_mlp)
            self.assertEqual(f"{j['qkv_rope'] / se['qkv_rope']:.2f}", t_qkv)
            self.assertEqual(f"{j['o_proj'] / se['o_proj']:.2f}", t_o)
            self.assertEqual(f"{j['attention'] / j['replica_total'] * 100:.0f}", share)
            for s in (f"the attention slope goes {w['slopes']['low']['attention']:.2f} \u2192 "
                      f"{w['slopes']['high']['attention']:.2f} ({sg(j['attention'])} \u00b1 {se['attention']:.2f}, t {t_att}), {share} % ",
                      f"MLP {sg(j['mlp'])} \u00b1 {se['mlp']:.2f} (t {t_mlp})"):
                self.assertIn(s, norm, (label, s))

        # loaded comparison and quoted t / ratio strings
        self.assertIn(
            "loaded jumps 0.5B replica total +7.17 \u00b1 2.68, attention +6.29 \u00b1 1.23, MLP +1.11 \u00b1 1.12; "
            "1.5B +12.74 \u00b1 3.06, attention +8.85 \u00b1 0.95, MLP +2.93 \u00b1 1.75. The normal-speed estimates are "
            "consistent with them (jump differences +0.95 \u00b1 2.84 and \u22122.92 \u00b1 3.38; attention +0.68 "
            "\u00b1 1.30 and \u22121.78 \u00b1 1.06; the largest, \u22121.78 \u00b1 1.06, is 1.7 SE from zero), with "
            "replica-total jump SEs 2.86\u00d7 (0.5B) and 2.15\u00d7 (1.5B) smaller.", norm)
        # the loaded-vs-normal differences and SE ratios, recomputed unrounded from the sweep files
        def _bd_stats(tag, suffix):
            bd = {p6: _load(f"stage2_breakdown_{tag}_example0_p{p6}_{suffix}.json") for p6 in P6}

            def _mean(p6, k):
                if k == "replica_total":
                    return bd[p6]["replica_total"]["mean_ms"]
                if k == "engine_partial":
                    return bd[p6]["engine_partial"]["mean_ms"]
                return bd[p6]["summary"][k]["mean_ms"]

            def _samp(p6, k):
                if k == "replica_total":
                    return bd[p6]["replica_total_samples_ms"]
                if k == "engine_partial":
                    return bd[p6]["engine_partial_samples_ms"]
                return bd[p6]["samples_ms"][k]

            def _sem(xs):
                return statistics.stdev(xs) / math.sqrt(len(xs))

            out_j, out_se = {}, {}
            for k in ("replica_total", "attention", "mlp"):
                sl = {rg: (_mean(b, k) - _mean(a, k)) / dn[rg] for rg, (a, b) in ranges.items()}
                out_j[k] = sl["high"] - sl["low"]
                out_se[k] = math.sqrt(
                    (_sem(_samp("0.02", k)) / dn["low"]) ** 2
                    + (_sem(_samp("0.2", k)) * (1.0 / dn["low"] + 1.0 / dn["high"])) ** 2
                    + (_sem(_samp("0.5", k)) / dn["high"]) ** 2)
            return out_j, out_se
        diffs = {}
        for label, tag in (("0.5B", "0.5b"), ("1.5B", "1.5b")):
            jl, sel = _bd_stats(tag, "cudnn_sweep")
            d = {}
            for k in ("replica_total", "attention", "mlp"):
                d[k] = (SW[label]["jumps"][k] - jl[k],
                        math.sqrt(SW[label]["jump_se"][k] ** 2 + sel[k] ** 2),
                        sel[k] / SW[label]["jump_se"][k])
            diffs[label] = d
        f05d, f15d = diffs["0.5B"], diffs["1.5B"]
        worst_se = abs(f15d["attention"][0]) / f15d["attention"][1]
        self.assertEqual(f"{worst_se:.2f}", "1.69")
        self.assertEqual(
            f"(jump differences {sg(f05d['replica_total'][0])} \u00b1 {f05d['replica_total'][1]:.2f} and "
            f"{sg(f15d['replica_total'][0])} \u00b1 {f15d['replica_total'][1]:.2f}; attention "
            f"{sg(f05d['attention'][0])} \u00b1 {f05d['attention'][1]:.2f} and {sg(f15d['attention'][0])} \u00b1 "
            f"{f15d['attention'][1]:.2f}; the largest, {sg(f15d['attention'][0])} \u00b1 {f15d['attention'][1]:.2f}, "
            f"is {worst_se:.1f} SE from zero), with replica-total jump SEs {f05d['replica_total'][2]:.2f}\u00d7 "
            f"(0.5B) and {f15d['replica_total'][2]:.2f}\u00d7 (1.5B) smaller.",
            "(jump differences +0.95 \u00b1 2.84 and \u22122.92 \u00b1 3.38; attention +0.68 \u00b1 1.30 and "
            "\u22121.78 \u00b1 1.06; the largest, \u22121.78 \u00b1 1.06, is 1.7 SE from zero), with replica-total "
            "jump SEs 2.86\u00d7 (0.5B) and 2.15\u00d7 (1.5B) smaller.")
        self.assertIn(
            "(155.46\u2013156.00 / 114.35 = 1.36\u00d7 at 0.5B, 433.18\u2013435.01 / 328.79 = 1.32\u00d7 at 1.5B)", norm)
        L15 = res["models"]["1.5B"]["loaded"]["breakdown_slopes"]
        N15 = res["models"]["1.5B"]["normal"]["slopes"]
        L05 = res["models"]["0.5B"]["loaded"]["breakdown_slopes"]
        N05 = res["models"]["0.5B"]["normal"]["slopes"]
        self.assertEqual((L15["low"]["engine_partial"], L15["high"]["engine_partial"],
                          N15["low"]["engine_partial"], N15["high"]["engine_partial"]), (74.32, 83.24, 53.24, 63.46))
        self.assertEqual((L05["low"]["engine_partial"], L05["high"]["engine_partial"],
                          N05["low"]["engine_partial"], N05["high"]["engine_partial"]), (22.36, 32.42, 14.38, 22.43))
        self.assertIn(
            "At 1.5B every listed stage slope scales \u00d71.34\u20131.46 (replica total \u00d71.39 / \u00d71.38, "
            "attention \u00d71.46 / \u00d71.38, MLP \u00d71.37 / \u00d71.38, q/k/v \u00d71.40 / \u00d71.38, "
            "o_proj \u00d71.36 / \u00d71.34, low / high), the engine's own `_partial_forward` \u00d71.40 / \u00d71.31 "
            f"({L15['low']['engine_partial']:.2f} and {L15['high']['engine_partial']:.2f} loaded against "
            f"{N15['low']['engine_partial']:.2f} and {N15['high']['engine_partial']:.2f} normal); the KV scatter "
            "slopes are 0.07\u20130.29 ms/1k with loaded/normal ratios that scatter (\u00d73.10 / \u00d71.46 at "
            "1.5B, \u00d72.75 / \u00d71.25 at 0.5B), and the setup and lm_head slopes are at most 0.14 ms/1k (their "
            "eight ratios run from \u00d70.55 to \u00d73.00 or a sign flip, two scaling a zero normal slope). At 0.5B "
            "the five listed "
            "high-range slopes scale \u00d71.31\u20131.36 (replica total \u00d71.35, attention \u00d71.35, q/k/v "
            f"\u00d71.34, o_proj \u00d71.31, MLP \u00d71.36) and the engine \u00d71.45 ({L05['high']['engine_partial']:.2f} "
            f"against {N05['high']['engine_partial']:.2f}), as does the MLP low-range slope (\u00d71.36), while the "
            "low-range o_proj (\u00d71.40), q/k/v (\u00d71.55), replica total (\u00d71.61), engine (\u00d71.56: "
            f"{L05['low']['engine_partial']:.2f} against {N05['low']['engine_partial']:.2f}) and attention (\u00d72.89: "
            "5.83 loaded against 2.02 normal) slopes scale more; that is why the loaded 0.5B attention jump (+6.29) is "
            "smaller than the normal one (+6.97) although its high-range attention slope is higher (12.12 against "
            "8.99).", norm)
        # the Levels ratios, recomputed unrounded from the sweep and normal files
        def _bd_slopes(tag, suffix):
            bd = {p6: _load(f"stage2_breakdown_{tag}_example0_p{p6}_{suffix}.json") for p6 in P6}

            def _m(p6, k):
                if k == "replica_total":
                    return bd[p6]["replica_total"]["mean_ms"]
                if k == "engine_partial":
                    return bd[p6]["engine_partial"]["mean_ms"]
                return bd[p6]["summary"][k]["mean_ms"]

            return {rg: {k: (_m(b2, k) - _m(a2, k)) / dn[rg] for k in ("replica_total", "engine_partial",
                                                                     "attention", "mlp", "qkv_rope", "o_proj")}
                    for rg, (a2, b2) in ranges.items()}

        lr = {}
        for label, tag in (("0.5B", "0.5b"), ("1.5B", "1.5b")):
            ls_ = _bd_slopes(tag, "cudnn_sweep")
            ns_ = _bd_slopes(tag, "cudnn_normal")
            lr[label] = {rg: {k: ls_[rg][k] / ns_[rg][k] for k in ls_[rg]} for rg in ranges}
        five = ("replica_total", "attention", "mlp", "qkv_rope", "o_proj")
        r15 = [lr["1.5B"][rg][k] for rg in ("low", "high") for k in five]
        self.assertEqual((f"{min(r15):.2f}", f"{max(r15):.2f}"), ("1.34", "1.46"))
        r05h = lr["0.5B"]["high"]
        self.assertEqual((f"{min(r05h[k] for k in five):.2f}", f"{max(r05h[k] for k in five):.2f}"), ("1.31", "1.36"))
        r05l = lr["0.5B"]["low"]
        self.assertEqual((f"{r05l['mlp']:.2f}", f"{r05l['o_proj']:.2f}", f"{r05l['qkv_rope']:.2f}",
                          f"{r05l['replica_total']:.2f}", f"{r05l['engine_partial']:.2f}", f"{r05l['attention']:.2f}"),
                         ("1.36", "1.40", "1.55", "1.61", "1.56", "2.89"))
        self.assertEqual((f"{r05h['replica_total']:.2f}", f"{r05h['attention']:.2f}", f"{r05h['qkv_rope']:.2f}",
                          f"{r05h['o_proj']:.2f}", f"{r05h['mlp']:.2f}", f"{r05h['engine_partial']:.2f}"),
                         ("1.35", "1.35", "1.34", "1.31", "1.36", "1.45"))
        self.assertEqual((f"{lr['1.5B']['low']['engine_partial']:.2f}", f"{lr['1.5B']['high']['engine_partial']:.2f}"),
                         ("1.40", "1.31"))
        self.assertEqual((f"{lr['1.5B']['low']['replica_total']:.2f}", f"{lr['1.5B']['high']['replica_total']:.2f}",
                          f"{lr['1.5B']['low']['attention']:.2f}", f"{lr['1.5B']['high']['attention']:.2f}",
                          f"{lr['1.5B']['low']['mlp']:.2f}", f"{lr['1.5B']['high']['mlp']:.2f}",
                          f"{lr['1.5B']['low']['qkv_rope']:.2f}", f"{lr['1.5B']['high']['qkv_rope']:.2f}",
                          f"{lr['1.5B']['low']['o_proj']:.2f}", f"{lr['1.5B']['high']['o_proj']:.2f}"),
                         ("1.39", "1.38", "1.46", "1.38", "1.37", "1.38", "1.40", "1.38", "1.36", "1.34"))
        self.assertEqual((f"{lr['0.5B']['high']['o_proj']:.2f}", f"{lr['0.5B']['low']['o_proj']:.2f}",
                          f"{lr['0.5B']['low']['mlp']:.2f}"), ("1.31", "1.40", "1.36"))
        # the small stages (KV scatter, setup, lm_head) behind the Levels sentence
        def _small_slopes(tag, suffix):
            bd = {p6: _load(f"stage2_breakdown_{tag}_example0_p{p6}_{suffix}.json") for p6 in P6}
            return {rg: {k: (bd[b2]["summary"][k]["mean_ms"] - bd[a2]["summary"][k]["mean_ms"]) / dn[rg]
                         for k in ("kv_scatter", "setup", "lm_head")}
                    for rg, (a2, b2) in ranges.items()}
        kv_vals, sl_vals, ratios, zero_norm, kv_ratio = [], [], [], 0, {}
        for tag in ("0.5b", "1.5b"):
            ls_, ns_ = _small_slopes(tag, "cudnn_sweep"), _small_slopes(tag, "cudnn_normal")
            for rg in ("low", "high"):
                kv_vals += [abs(ls_[rg]["kv_scatter"]), abs(ns_[rg]["kv_scatter"])]
                kv_ratio[(tag, rg)] = ls_[rg]["kv_scatter"] / ns_[rg]["kv_scatter"]
                for k in ("setup", "lm_head"):
                    sl_vals.append(abs(ls_[rg][k]))
                    if ns_[rg][k] == 0:
                        zero_norm += 1
                    else:
                        ratios.append(ls_[rg][k] / ns_[rg][k])
        self.assertEqual((f"{min(kv_vals):.2f}", f"{max(kv_vals):.2f}"), ("0.07", "0.29"))
        self.assertEqual((f"{kv_ratio[('1.5b', 'low')]:.2f}", f"{kv_ratio[('1.5b', 'high')]:.2f}",
                          f"{kv_ratio[('0.5b', 'low')]:.2f}", f"{kv_ratio[('0.5b', 'high')]:.2f}"),
                         ("3.10", "1.46", "2.75", "1.25"))
        self.assertEqual(f"{max(sl_vals):.2f}", "0.14")
        pos = sorted(r for r in ratios if r > 0)
        neg = [r for r in ratios if r < 0]
        self.assertEqual((f"{min(pos):.2f}", f"{max(pos):.2f}", len(neg), zero_norm, len(ratios) + zero_norm),
                         ("0.55", "3.00", 2, 2, 8))
        self.assertIn(
            "the six stored normal-speed timing files rise +8.81 / +7.84 (0.5B) and +8.32 / +9.93 (1.5B) ms/1k "
            "(CacheBlend / ProphetKV); this session's whole-call jumps +8.77 \u00b1 0.89 / +7.14 \u00b1 1.51 and "
            "+8.33 \u00b1 2.57 / +9.38 \u00b1 2.72 match them, and differ from the replica-total jump by "
            "+0.66 \u00b1 1.29 / \u22120.97 \u00b1 1.78 (0.5B) and \u22121.49 \u00b1 2.94 / \u22120.44 \u00b1 3.07 "
            "(1.5B) ms/1k \u2014 all inside one SE of zero.", norm)
        self.assertEqual(f"{f05['tj_se']['cacheblend']:.2f} {f05['tj_se']['prophetkv']:.2f} "
                         f"{f15['tj_se']['cacheblend']:.2f} {f15['tj_se']['prophetkv']:.2f}",
                         "0.89 1.51 2.57 2.72")
        self.assertIn(
            "normal-speed replica-total jumps across the three sizes are +8.11 \u00b1 0.94 (0.5B), +9.82 \u00b1 1.43 "
            "(1.5B) and +0.74 \u00b1 3.47 (3B); the attention segment carries 86 % and 72 % of the jump at 0.5B and "
            "1.5B, and at 3B no rise of that size is resolved.", norm)
        self.assertIn(
            f"differ from the replica-total jump by {sg(f05['tj']['cacheblend'] - SW['0.5B']['jumps']['replica_total'])} "
            f"\u00b1 {f05['tdiff_se']['cacheblend']:.2f} / "
            f"{sg(f05['tj']['prophetkv'] - SW['0.5B']['jumps']['replica_total'])} \u00b1 {f05['tdiff_se']['prophetkv']:.2f} "
            f"(0.5B) and {sg(f15['tj']['cacheblend'] - SW['1.5B']['jumps']['replica_total'])} \u00b1 "
            f"{f15['tdiff_se']['cacheblend']:.2f} / {sg(f15['tj']['prophetkv'] - SW['1.5B']['jumps']['replica_total'])} "
            f"\u00b1 {f15['tdiff_se']['prophetkv']:.2f} (1.5B) ms/1k \u2014 all inside one SE of zero.", norm)
        self.assertEqual((f05["tdiff_se"]["cacheblend"], f05["tdiff_se"]["prophetkv"],
                          f15["tdiff_se"]["cacheblend"], f15["tdiff_se"]["prophetkv"]),
                         (1.29, 1.78, 2.94, 3.07))

    def test_lowp_kernel_pairs_match_findings(self):
        """0.5B low-p kernel pairs: lowp_kernel_pairs_0.5b.json recomputed
        from the six lowp timing files, the three auto reference files and the
        kernel probe; the FINDINGS section and README sentence that quote it."""
        import statistics
        from bench.cost_model import top_p_count
        from bench.cost_vs_timing import fit_line
        from bench.lowp_kernel_pairs import build
        res = _load("lowp_kernel_pairs_0.5b.json")
        self.assertEqual(build(RES, RES / "masked_attn_scaling.json", 1), res)
        self.assertEqual((res["model"], res["num_layers"], res["check_layer"], res["C"], res["Q"]),
                         ("Qwen/Qwen2.5-0.5B-Instruct", 24, 1, 6005, 45))
        self.assertEqual(res["probe_rows"], [165, 600])
        text = (ROOT / "docs" / "FINDINGS.md").read_text()
        norm = " ".join(text.split())
        readme = " ".join((ROOT / "README.md").read_text().split())

        def um(s):
            return s.replace("-", "\u2212")

        def sg(x, nd=2):
            return um(f"{x:+.{nd}f}")

        PS = (0.02, 0.05, 0.1)
        runs = {}
        for p in PS:
            for k in ("cudnn", "default"):
                d = _load(f"timing_0.5b_n1_p{p:g}_lowp_{k}.json")
                self.assertEqual((d["model"], d["n"], d["start"], d["layout"], d["softmax_domain"],
                                  d["masked_attention"], d["check_layer"], d["warmups"], d["repeats"]),
                                 ("Qwen/Qwen2.5-0.5B-Instruct", 1, 0, "raw", "context", k, 1, 2, 20))
                self.assertEqual(d["p"], p)
                self.assertEqual(d["cudnn_masked"], True if k == "cudnn" else None)
                runs[p, k] = d
        for pt in res["points"]:
            d = runs[pt["p"], pt["kernel"]]
            s = d["summary"]
            self.assertEqual((pt["selected"], pt["full_ms"], pt["cacheblend_ms"], pt["prophetkv_ms"],
                              pt["timestamp"], pt["loadavg"]),
                             (top_p_count(6005, pt["p"]), s["full"]["mean_ms"], s["cacheblend"]["mean_ms"],
                              s["prophetkv"]["mean_ms"], d["timestamp"], d["loadavg"]))
        diffs = {}
        for p in PS:
            cu, df = runs[p, "cudnn"], runs[p, "default"]
            dd = {}
            for r in ("cacheblend", "prophetkv"):
                dd[r] = {
                    "default_minus_cudnn_ms": round(df["summary"][r]["mean_ms"] - cu["summary"][r]["mean_ms"], 2),
                    "median_difference_ms": round(df["examples"][0]["modes"][r]["median_ms"]
                                                  - cu["examples"][0]["modes"][r]["median_ms"], 2),
                    "cudnn_default_ratio": round(cu["summary"][r]["mean_ms"] / df["summary"][r]["mean_ms"], 4),
                }
            diffs[f"{p:g}"] = dd
            self.assertEqual(res["paired_differences"][f"{p:g}"], dd)
        auto = {p: _load(f"timing_0.5b_n1_p{p:g}.json") for p in PS}
        for d in auto.values():
            self.assertEqual((d["masked_attention"], d["warmups"], d["repeats"]), ("auto", 2, 20))

        def two_point(xs, ys):
            return fit_line(xs, ys)["slope"]

        dn = (top_p_count(6005, 0.1) - top_p_count(6005, 0.02)) / 1000.0
        self.assertEqual(f"{dn:.3f}", "0.480")
        xs = [top_p_count(6005, p) / 1000.0 for p in PS]

        def endpoint(ys):
            # Two-point slope: the p = 0.02 -> 0.1 endpoints only.
            return (ys[-1] - ys[0]) / dn

        sl = res["two_point_slopes_ms_per_1000"]
        n_endpoint_ne_ols = 0
        for k in ("cudnn", "default"):
            for r in ("cacheblend", "prophetkv"):
                ys = [runs[p, k]["summary"][r]["mean_ms"] for p in PS]
                v = endpoint(ys)
                # The stored slope is the endpoint slope, not a 3-point OLS
                # fit through p = 0.02, 0.05 and 0.1 (which differs in 3 of 4).
                if f"{v:.3f}" != f"{two_point(xs, ys):.3f}":
                    n_endpoint_ne_ols += 1
                    self.assertNotEqual(f"{sl[f'{k}_{r}']:.3f}", f"{two_point(xs, ys):.3f}")
                self.assertEqual(f"{sl[f'{k}_{r}']:.3f}", f"{v:.3f}")
        self.assertEqual(n_endpoint_ne_ols, 3)
        for r in ("cacheblend", "prophetkv"):
            dv = (endpoint([runs[p, "default"]["summary"][r]["mean_ms"] for p in PS])
                  - endpoint([runs[p, "cudnn"]["summary"][r]["mean_ms"] for p in PS]))
            self.assertEqual(f"{sl[f'difference_{r}']:.3f}", f"{dv:.3f}")
            av = endpoint([auto[p]["summary"][r]["mean_ms"] for p in PS])
            self.assertEqual(f"{res['auto_reference_slopes_ms_per_1000'][r]:.3f}", f"{av:.3f}")
        self.assertEqual((f"{sl['difference_cacheblend']:.2f}", f"{sl['difference_prophetkv']:.2f}"),
                         ("21.10", "9.04"))
        self.assertEqual((f"{sl['cudnn_cacheblend']:.2f}", f"{sl['cudnn_prophetkv']:.2f}",
                          f"{sl['default_cacheblend']:.2f}", f"{sl['default_prophetkv']:.2f}"),
                         ("18.75", "34.83", "39.85", "43.88"))

        # Probe prediction over the low rows 165 -> 600 (times 24 layers).
        probe = _load("masked_attn_scaling.json")
        pm = probe["models"]["0.5B"]
        shp = {sh["rows"]: sh for sh in pm["shapes"] if sh["C"] == 6005 and sh["rows"] in (165, 600)}
        self.assertEqual(shp[165]["n_selected"], 120)
        self.assertEqual(shp[600]["n_selected"], 555)
        pf = {k: two_point([0.165, 0.6], [shp[165][k]["mean_ms"], shp[600][k]["mean_ms"]]) * pm["num_layers"]
              for k in ("cudnn", "default")}
        self.assertEqual(f"{res['probe_prediction']['attention_slope_ms_per_1000']['default']:.2f}",
                         f"{pf['default']:.2f}")
        self.assertEqual(f"{res['probe_prediction']['attention_slope_ms_per_1000']['cudnn']:.2f}",
                         f"{pf['cudnn']:.2f}")
        self.assertEqual(f"{res['probe_prediction']['predicted_difference_ms_per_1000']:.2f}",
                         f"{pf['default'] - pf['cudnn']:.2f}")
        self.assertEqual(f"{pf['default'] - pf['cudnn']:.2f}", "12.69")

        # FINDINGS section.
        self.assertIn("0.5B low-p kernel pairs on a calmer session: the default kernel's win below the row-adaptive "
                      "switch reproduces (p = 0.02 and 0.05 faster, p = 0.1 slower; still the loaded profile)", norm)
        self.assertIn("| p | selected | cuDNN CB / PKV ms | default CB / PKV ms | difference CB / PKV ms | "
                      "median diff CB / PKV | ratio CB / PKV |", norm)
        for pt, p in zip(res["points"][::2], PS):
            cu, df = runs[p, "cudnn"]["summary"], runs[p, "default"]["summary"]
            dd = res["paired_differences"][f"{p:g}"]
            self.assertIn(f"| {p:g} | {pt['selected']} | {cu['cacheblend']['mean_ms']:.2f} / "
                          f"{cu['prophetkv']['mean_ms']:.2f} | {df['cacheblend']['mean_ms']:.2f} / "
                          f"{df['prophetkv']['mean_ms']:.2f} | {sg(dd['cacheblend']['default_minus_cudnn_ms'])} / "
                          f"{sg(dd['prophetkv']['default_minus_cudnn_ms'])} | "
                          f"{sg(dd['cacheblend']['median_difference_ms'])} / "
                          f"{sg(dd['prophetkv']['median_difference_ms'])} | "
                          f"{dd['cacheblend']['cudnn_default_ratio']:.4f} / "
                          f"{dd['prophetkv']['cudnn_default_ratio']:.4f} |", norm)

        a, b, c = (res["paired_differences"][k] for k in ("0.02", "0.05", "0.1"))
        rows = {p: top_p_count(6005, p) + 45 for p in PS}  # selected + Q query rows
        self.assertEqual([rows[p] for p in PS], [165, 345, 645])
        self.assertIn(f"Below the switch the default kernel wins: at p = 0.02 ({top_p_count(6005, 0.02)} selected "
                      f"tokens, R = {rows[0.02]} rows) default is {-a['cacheblend']['default_minus_cudnn_ms']:.2f} ms "
                      f"(CacheBlend) and {-a['prophetkv']['default_minus_cudnn_ms']:.2f} ms (ProphetKV) faster than "
                      f"cuDNN (medians {sg(a['cacheblend']['median_difference_ms'])} / "
                      f"{sg(a['prophetkv']['median_difference_ms'])}); at p = 0.05 ({top_p_count(6005, 0.05)} selected, "
                      f"R = {rows[0.05]} rows) by {-b['cacheblend']['default_minus_cudnn_ms']:.2f} / "
                      f"{-b['prophetkv']['default_minus_cudnn_ms']:.2f} ms (medians "
                      f"{sg(b['cacheblend']['median_difference_ms'])} / {sg(b['prophetkv']['median_difference_ms'])}).",
                      norm)
        self.assertIn(f"Above it, at p = 0.1 ({top_p_count(6005, 0.1)} selected, R = {rows[0.1]} rows), default is "
                      f"{c['cacheblend']['default_minus_cudnn_ms']:.2f} / {c['prophetkv']['default_minus_cudnn_ms']:.2f} "
                      f"ms slower (medians {sg(c['cacheblend']['median_difference_ms'])} / "
                      f"{sg(c['prophetkv']['median_difference_ms'])}).", norm)
        # Earlier stored pairs: round 35 normal (auto = cuDNN then), round 36
        # loaded (0.05, 0.1), and the round-38 post-switch control (both default).
        pairs = [("timing_0.5b_n1_p0.02_auto.json", "timing_0.5b_n1_p0.02_default_attn.json"),
                 ("timing_0.5b_n1_p0.05_auto.json", "timing_0.5b_n1_p0.05_default_attn.json"),
                 ("timing_0.5b_n1_p0.1_auto.json", "timing_0.5b_n1_p0.1_default_attn.json"),
                 ("timing_0.5b_n1_p0.02_auto_rowswitch.json", "timing_0.5b_n1_p0.02_default_ref.json")]
        old, fulls = [], []
        for fa, fb in pairs:
            da, db = _load(fa)["summary"], _load(fb)["summary"]
            old.append((db["cacheblend"]["mean_ms"] - da["cacheblend"]["mean_ms"],
                        db["prophetkv"]["mean_ms"] - da["prophetkv"]["mean_ms"]))
            fulls.append((da["full"]["mean_ms"], db["full"]["mean_ms"]))
        self.assertEqual([f"{x:.2f}" for pair in old for x in pair],
                         ["-3.46", "-3.70", "-0.85", "-0.96", "4.32", "3.49", "0.06", "0.71"])
        self.assertEqual([f"{x:.2f}" for pair in fulls for x in pair],
                         ["115.80", "116.43", "155.62", "155.89", "156.27", "156.64", "157.16", "157.73"])
        r36_full = fulls[1] + fulls[2]
        self.assertEqual(f"full {min(r36_full):.2f}–{max(r36_full):.2f} ms", "full 155.62–156.64 ms")
        self.assertIn(f"the normal-speed p = 0.02 pair of round 35 (auto then chose cuDNN below the switch) gave "
                      f"{um(f'{old[0][0]:.2f}')} / {um(f'{old[0][1]:.2f}')} ms (full {fulls[0][0]:.2f} / "
                      f"{fulls[0][1]:.2f} ms); round 36, a loaded session too (full {min(r36_full):.2f}–"
                      f"{max(r36_full):.2f} ms), gave {um(f'{old[1][0]:.2f}')} / {um(f'{old[1][1]:.2f}')} at p = 0.05 "
                      f"and {sg(old[2][0])} / {sg(old[2][1])} at p = 0.1.", norm)
        self.assertIn(f"The post-switch check of round 38 at p = 0.02 (`default_ref` minus `auto_rowswitch`, both "
                      f"the default kernel at R = 165) is {sg(old[3][0])} / {sg(old[3][1])} ms — a "
                      f"same-session noise floor, not a kernel comparison.", norm)
        self.assertIn("This session's stored 1-minute load average at the six run starts is 4.49–8.13.", norm)
        self.assertIn("(means; difference of the two runs' per-example mode medians, `examples[0].modes.<rule>."
                      "median_ms`, in parentheses) and the cuDNN / default ratio:", norm)
        self.assertIn(f"Two-point slopes over the endpoints p = 0.02 → 0.1 (120 → 600 selected): cuDNN "
                      f"{sl['cudnn_cacheblend']:.2f} / {sl['cudnn_prophetkv']:.2f} ms/1k (CB / PKV), default "
                      f"{sl['default_cacheblend']:.2f} / {sl['default_prophetkv']:.2f}, difference "
                      f"{sg(sl['difference_cacheblend'])} / {sg(sl['difference_prophetkv'])} ms/1k (the difference of "
                      f"the two kernel slopes; the p = 0.05 point is not in the slope).", norm)
        self.assertIn("Two-point slopes over the endpoints p = 0.02 → 0.1 (120 → 600 selected): cuDNN 18.75 / 34.83 "
                      "ms/1k (CB / PKV), default 39.85 / 43.88, difference +21.10 / +9.04 ms/1k", norm)
        self.assertIn("The kernel probe's low rows (165 → 600 rows, 120 → 555 selected) predict a "
                      f"default-minus-cuDNN slope of {sg(res['probe_prediction']['predicted_difference_ms_per_1000'])} "
                      f"ms/1k (cuDNN {res['probe_prediction']['attention_slope_ms_per_1000']['cudnn']:.2f}, default "
                      f"{res['probe_prediction']['attention_slope_ms_per_1000']['default']:.2f})", norm)
        # Spike samples quoted in the Spikes bullet.
        self.assertEqual([f"{x:.2f}" for x in runs[0.05, "cudnn"]["examples"][0]["modes"]["prophetkv"]["samples_ms"][-3:]],
                         ["40.46", "45.95", "49.95"])
        self.assertEqual([f"{x:.2f}" for x in runs[0.05, "default"]["examples"][0]["modes"]["prophetkv"]["samples_ms"][-3:]],
                         ["38.84", "43.99", "49.81"])
        self.assertEqual([f"{x:.2f}" for x in runs[0.1, "cudnn"]["examples"][0]["modes"]["cacheblend"]["samples_ms"][-3:]],
                         ["38.03", "42.72", "47.39"])
        self.assertEqual([f"{x:.2f}" for x in runs[0.1, "default"]["examples"][0]["modes"]["cacheblend"]["samples_ms"][-3:]],
                         ["49.31", "51.68", "52.63"])
        self.assertIn("(p = 0.05 ProphetKV: cuDNN 40.46, 45.95, 49.95 ms and default 38.84, 43.99, 49.81; p = 0.1 "
                      "CacheBlend: cuDNN 38.03, 42.72, 47.39 and default 49.31, 51.68, 52.63)", norm)
        signs_ok = all((dd[r]["default_minus_cudnn_ms"] > 0) == (dd[r]["median_difference_ms"] > 0)
                       for dd in res["paired_differences"].values() for r in ("cacheblend", "prophetkv"))
        self.assertTrue(signs_ok)
        self.assertIn("agree with the means in sign in all six cells (p = 0.02 within 0.06 ms of the means)", norm)
        self.assertIn("Still the loaded profile (full 1.34–1.36× normal; no normal-speed session of this pair); one "
                      "run per (p, kernel) of 20 timed calls after 2 warm-ups; the load rose during the session "
                      "(1-minute load average 4.64 at the first start to 8.13 at the last)", norm)
        self.assertEqual((runs[0.02, "cudnn"]["loadavg"][0], runs[0.1, "default"]["loadavg"][0]), (4.64, 8.13))
        self.assertEqual(min(d["loadavg"][0] for d in runs.values()), 4.49)

        self.assertIn("On a calmer-load session still at the loaded profile (full 1.34–1.36× normal), 0.5B low-p "
                      "kernel pairs (`bench/lowp_kernel_pairs.py`, `lowp_kernel_pairs_0.5b.json`) give "
                      "default-minus-cuDNN differences of −6.00 / −2.73 ms at p = 0.02 (120 selected tokens), −0.69 / "
                      "−0.70 at p = 0.05 (300) and +4.13 / +1.61 at p = 0.1 (600) for CacheBlend / ProphetKV (medians "
                      "−6.06 / −2.72, −0.66 / −0.50, +3.03 / +4.29) — the sign the row-adaptive switch assumes, "
                      "against −3.46 / −3.70 at normal speed and −0.85 / −0.96 and +4.32 / +3.49 in the earlier loaded "
                      "pairs.", readme)
    def test_timing_chunkfix_chunk_peaks_match_findings(self):
        """Round-57 re-measure of the n=3 chunk peaks after the timing.py
        fix (timing_{0.5b,1.5b,3b}_n3_chunkfix.json): peaks, means, full
        times and session fields against the FINDINGS correction."""
        text = (ROOT / "docs" / "FINDINGS.md").read_text()
        norm = " ".join(text.split())
        want = {
            "0.5b": ("Qwen/Qwen2.5-0.5B-Instruct", [1236.9, 1223.4, 1226.6], 1228.97,
                     "timing_0.5b_n3_cudnn_r20.json"),
            "1.5b": ("Qwen/Qwen2.5-1.5B-Instruct", [3331.1, 3314.5, 3316.7], 3320.77,
                     "timing_1.5b_n3_cudnn.json"),
            "3b": ("Qwen/Qwen2.5-3B-Instruct", [6460.8, 6448.0, 6456.1], 6454.97,
                   "timing_3b_n3_cudnn.json"),
        }
        fulls, ts, loads, ests = [], [], [], []
        for tag, (model, peaks, mean, old_fn) in want.items():
            d = _load(f"timing_{tag}_n3_chunkfix.json")
            self.assertEqual((d["model"], d["n"], d["start"], d["p"], d["check_layer"], d["warmups"],
                              d["repeats"], d["layout"], d["softmax_domain"], d["masked_attention"],
                              d["cudnn_masked"]),
                             (model, 3, 0, 0.2, 1, 2, 20, "raw", "context", "auto", True), tag)
            exs = d["examples"]
            self.assertEqual([e["C"] for e in exs], [6005, 5823, 5938], tag)
            self.assertEqual([e["chunks_peak_mb"] for e in exs], peaks, tag)
            self.assertEqual(round(sum(peaks) / 3, 2), mean, tag)
            # example 0 equals the stored n=3 file's example 0 (never inflated)
            old = _load(old_fn)
            self.assertEqual(peaks[0], old["examples"][0]["chunks_peak_mb"], tag)
            # the round-56 subtraction estimate: old peak minus the previous
            # example's context KV (K and V, bf16, Hkv = 2, head_dim by size)
            L, hd = {"0.5b": (24, 64), "1.5b": (28, 128), "3b": (36, 128)}[tag]
            ctx_mib = lambda c: L * 2 * 2 * c * hd * 2 / (1024 * 1024)
            oex = old["examples"]
            est = (oex[0]["chunks_peak_mb"],
                   oex[1]["chunks_peak_mb"] - ctx_mib(oex[0]["C"]),
                   oex[2]["chunks_peak_mb"] - ctx_mib(oex[1]["C"]))
            self.assertLessEqual(abs(sum(est) / 3 - mean), 2.2,
                                 f"{tag}: estimate {sum(est) / 3:.2f} vs re-measured {mean}")
            ests.append(sum(est) / 3)
            fulls.append(d["summary"]["full"]["mean_ms"])
            ts.append(d["timestamp"][11:19])
            loads.append(d["loadavg"][0])
        self.assertEqual([f"{x:.2f}" for x in fulls], ["144.46", "423.07", "863.08"])
        self.assertEqual(ts, ["08:56:40", "08:57:21", "08:58:51"])
        self.assertEqual((min(loads), max(loads)), (5.11, 7.46))
        self.assertIn(f"full prefill {' / '.join(f'{x:.2f}' for x in fulls)} ms = "
                      f"{fulls[0] / 114.35:.2f}–{fulls[2] / 668.86:.2f}× the normal 114.35 / 328.79 / 668.86 ms",
                      norm)
        self.assertIn("stored timestamps 08:56:40 / 08:57:21 / 08:58:51 on 30 Dec 2026, 1-minute load average "
                      "at start 5.11–7.46", norm)
        self.assertIn("chunk peaks 1,236.9 / 1,223.4 / 1,226.6 MB (0.5B), 3,331.1 / 3,314.5 / 3,316.7 MB (1.5B), "
                      "6,460.8 / 6,448.0 / 6,456.1 MB (3B), means 1,229 / 3,321 / 6,455 MB", norm)
        # the quoted estimate integers are the rounded estimates from the old files
        self.assertEqual([f"{round(x):,}" for x in ests], ["1,231", "3,321", "6,456"])
        self.assertIn("Example 0 matches the stored value exactly in all three sizes, and the subtraction "
                      f"estimate ({' / '.join(f'{round(x):,}' for x in ests)}) is within 2.2 MB of the "
                      "re-measured mean.", norm)

    def test_normal_kernel_pairs_match_findings(self):
        """Near-normal-speed 0.5B low-p kernel pairs: normal_kernel_pairs_0.5b.json
        recomputed from the 18 stored timing files; the FINDINGS table and
        reading and the README sentence rebuilt from the JSON."""
        from bench.normal_kernel_pairs import build
        res = _load("normal_kernel_pairs_0.5b.json")
        self.assertEqual(build(RES, RES / "masked_attn_scaling.json", 1), res)
        self.assertEqual((res["model"], res["num_layers"], res["check_layer"],
                          res["C"], res["Q"], res["warmups"], res["repeats"]),
                         ("Qwen/Qwen2.5-0.5B-Instruct", 24, 1, 6005, 45, 2, 20))
        text = (ROOT / "docs" / "FINDINGS.md").read_text()
        norm = " ".join(text.split())
        readme = " ".join((ROOT / "README.md").read_text().split())

        def um(x):
            return x.replace("-", "\u2212")

        def sg(x, nd=2):
            return um(f"{x:+.{nd}f}")

        PS = (0.02, 0.05, 0.1)
        rows = []
        for p in PS:
            q = res["paired"][f"{p:g}"]
            cb, pk = q["cacheblend"], q["prophetkv"]
            rows.append(
                f"| {p:g} | {q['selected']} | "
                + " / ".join(sg(x) for x in cb["diffs_ms"]) + f" | {sg(cb['mean_ms'])} | "
                + " / ".join(sg(x) for x in pk["diffs_ms"]) + f" | {sg(pk['mean_ms'])} |")
            # each listed diff is the rounded difference of the stored summaries
            for i, row in enumerate(res["pairs"][f"{p:g}"]):
                for r in ("cacheblend", "prophetkv"):
                    cu = _load(f"timing_0.5b_n1_p{p:g}_normalpair_cudnn_r{i + 1}.json")
                    df = _load(f"timing_0.5b_n1_p{p:g}_normalpair_default_r{i + 1}.json")
                    self.assertEqual(row[r]["default_minus_cudnn_ms"],
                                     round(df["summary"][r]["mean_ms"] - cu["summary"][r]["mean_ms"], 2))
                    self.assertEqual(row[r]["median_difference_ms"],
                                     round(df["examples"][0]["modes"][r]["median_ms"]
                                           - cu["examples"][0]["modes"][r]["median_ms"], 2))
        self.assertEqual(rows, [
            "| 0.02 | 120 | \u22126.50 / \u22124.68 / \u22129.26 | \u22126.81 | "
            "\u22122.53 / \u22124.43 / \u22123.68 | \u22123.55 |",
            "| 0.05 | 300 | \u22121.65 / \u22123.62 / \u22124.21 | \u22123.16 | "
            "\u22120.95 / \u22123.24 / \u22121.85 | \u22122.01 |",
            "| 0.1 | 600 | +1.65 / \u22124.87 / \u22123.94 | \u22122.39 | "
            "+2.90 / +3.88 / +1.81 | +2.86 |",
        ])
        for row in rows:
            self.assertEqual(text.count(row), 1, row)

        q = res["paired"]
        self.assertIn(
            f"means {sg(q['0.02']['cacheblend']['mean_ms'])} / {sg(q['0.02']['prophetkv']['mean_ms'])} ms "
            f"at p = 0.02 and {sg(q['0.05']['cacheblend']['mean_ms'])} / "
            f"{sg(q['0.05']['prophetkv']['mean_ms'])} ms at p = 0.05", norm)
        self.assertIn(
            f"means of the per-round median differences {sg(q['0.02']['cacheblend']['median_mean_ms'])} / "
            f"{sg(q['0.02']['prophetkv']['median_mean_ms'])} and "
            f"{sg(q['0.05']['cacheblend']['median_mean_ms'])} / "
            f"{sg(q['0.05']['prophetkv']['median_mean_ms'])} ms", norm)
        pk = q["0.1"]["prophetkv"]
        cb = q["0.1"]["cacheblend"]
        self.assertEqual(pk["all_positive"], True)
        self.assertEqual(cb["all_negative"], False)
        self.assertIn(
            "default is " + " / ".join(sg(x) for x in pk["diffs_ms"]) + f" ms slower (mean "
            f"{sg(pk['mean_ms'])}; median differences "
            + " / ".join(sg(x) for x in pk["median_diffs_ms"])
            + f", mean {sg(pk['median_mean_ms'])})", norm)
        self.assertIn(
            "does not replicate: " + ", ".join(sg(x) for x in cb["diffs_ms"]) + f" ms (mean "
            f"{sg(cb['mean_ms'])}; median differences "
            + " / ".join(sg(x) for x in cb["median_diffs_ms"]) + ")", norm)
        ses = res["session"]
        self.assertIn(
            f"full prefill {ses['full_ms_min']:.2f}\u2013{ses['full_ms_max']:.2f} ms = "
            f"{ses['full_over_normal'][0]:.3f}\u2013{ses['full_over_normal'][1]:.3f}\u00d7 the "
            f"normal-speed {ses['normal_full_ms']:.2f} ms", norm)
        self.assertIn(
            f"Stored 1-minute load average at the run starts {ses['loadavg_min']:.2f}\u2013"
            f"{ses['loadavg_max']:.2f}", norm)
        self.assertIn(
            f"stored timestamps {ses['first_timestamp'][11:19]}\u2013{ses['last_timestamp'][11:19]} "
            "on 1 Jan 2027", norm)
        lowp = _load("lowp_kernel_pairs_0.5b.json")
        fulls = [pt["full_ms"] for pt in lowp["points"]]
        self.assertEqual((min(fulls), max(fulls)), (153.39, 155.42))
        self.assertIn("unlike the loaded `lowp_kernel_pairs_0.5b.json` session, "
                      "153.39\u2013155.42 ms)", norm)
        # p = 0.1 CacheBlend per-call sample levels, read from the six files
        def _samp(kernel):
            return [x for i in (1, 2, 3) for x in _load(
                f"timing_0.5b_n1_p0.1_normalpair_{kernel}_r{i}.json")["examples"][0]
                ["modes"]["cacheblend"]["samples_ms"]]
        cu_s, df_s = _samp("cudnn"), _samp("default")
        self.assertEqual((min(cu_s), max(cu_s)), (30.2, 44.48))
        self.assertEqual((max(x for x in cu_s if x < 36), min(x for x in cu_s if x > 36)),
                         (34.43, 36.97))
        self.assertEqual((min(df_s), max(df_s)), (32.07, 46.11))
        self.assertTrue(any(35 <= x <= 36.4 for x in df_s))
        self.assertIn("in the cuDNN runs (about 30\u201334 ms and 37\u201344 ms); the default-kernel "
                      "runs are less clean (32\u201346 ms, with samples at 35\u201336.4 ms)", norm)
        # the earlier-session quotes are rebuilt from the JSON's "earlier" block
        e54 = res["earlier"]["round54_loaded_default_minus_cudnn_ms"]
        e3536 = res["earlier"]["round35_36_pre_switch_default_minus_auto_ms"]
        self.assertEqual((e54["0.02"]["cacheblend"], e54["0.02"]["prophetkv"],
                          e54["0.05"]["cacheblend"], e54["0.05"]["prophetkv"],
                          e54["0.1"]["cacheblend"], e54["0.1"]["prophetkv"]),
                         (-6.0, -2.73, -0.69, -0.7, 4.13, 1.61))
        self.assertIn(
            "That replicates the loaded `lowp_kernel_pairs_0.5b.json` session ("
            + " / ".join(sg(x) for x in (e54["0.02"]["cacheblend"], e54["0.02"]["prophetkv"]))
            + " and " + " / ".join(sg(x) for x in (e54["0.05"]["cacheblend"], e54["0.05"]["prophetkv"]))
            + " ms) and the pre-switch p = 0.02 pair of round 35 ("
            + " / ".join(sg(e3536["0.02"][r]) for r in ("cacheblend", "prophetkv"))
            + f" ms, full {e3536['0.02']['full_auto_ms']:.2f} / {e3536['0.02']['full_default_ms']:.2f} ms).",
            norm)
        self.assertIn(
            "The p = 0.05 default win is larger here than in either loaded pair ("
            + " / ".join(sg(e54["0.05"][r]) for r in ("cacheblend", "prophetkv"))
            + " in that session, "
            + " / ".join(sg(e3536["0.05"][r]) for r in ("cacheblend", "prophetkv"))
            + " in round 36).", norm)
        self.assertIn(
            f"+{e54['0.1']['prophetkv']:.2f} ms in that session and "
            f"+{e3536['0.1']['prophetkv']:.2f} ms in round 36", norm)
        # the README sentence
        self.assertIn(
            "mean default-minus-cuDNN \u22126.81 / \u22123.55 ms at p = 0.02 and "
            "\u22123.16 / \u22122.01 at p = 0.05 (CacheBlend / ProphetKV). At p = 0.1 ProphetKV's "
            "cuDNN win replicates (+2.86 ms mean, all three pairs positive) while the CacheBlend "
            "cell is mixed (+1.65, \u22124.87, \u22123.94 ms; its per-call samples show two levels "
            "in this session).", readme)

    def test_normal_kernel_pairs_normalspeed_match_findings(self):
        """Normal-speed 0.5B low-p kernel pairs: normalspeed JSON recomputed
        from the 18 stored timing files; FINDINGS section and README sentence."""
        from bench.normal_kernel_pairs import build
        ns = _load("normal_kernel_pairs_0.5b_normalspeed.json")
        self.assertEqual(build(RES, RES / "masked_attn_scaling.json", 1, "normalspeed"), ns)
        self.assertEqual(ns["suffix"], "normalspeed")
        text = (ROOT / "docs" / "FINDINGS.md").read_text()
        norm = " ".join(text.split())
        readme = " ".join((ROOT / "README.md").read_text().split())

        def um(x):
            return x.replace("-", "\u2212")

        def sg(x, nd=2):
            return um(f"{x:+.{nd}f}")

        PS = (0.02, 0.05, 0.1)
        for p in PS:
            q = ns["paired"][f"{p:g}"]
            for r in ("cacheblend", "prophetkv"):
                self.assertEqual(q[r]["all_negative"] != q[r]["all_positive"], True)
        rows, meds = [], []
        for p in PS:
            q = ns["paired"][f"{p:g}"]
            cb, pk = q["cacheblend"], q["prophetkv"]
            rows.append(
                f"| {p:g} | {q['selected']} | "
                + " / ".join(sg(x) for x in cb["diffs_ms"]) + f" | {sg(cb['mean_ms'])} | "
                + " / ".join(sg(x) for x in pk["diffs_ms"]) + f" | {sg(pk['mean_ms'])} |")
            meds.append((sg(cb["median_mean_ms"]), sg(pk["median_mean_ms"])))
        self.assertEqual(rows, [
            "| 0.02 | 120 | \u22123.44 / \u22123.49 / \u22123.44 | \u22123.46 | "
            "\u22123.66 / \u22123.73 / \u22123.70 | \u22123.70 |",
            "| 0.05 | 300 | \u22121.44 / \u22121.40 / \u22121.37 | \u22121.40 | "
            "\u22121.40 / \u22121.43 / \u22121.23 | \u22121.35 |",
            "| 0.1 | 600 | +2.20 / +2.13 / +2.15 | +2.16 | +2.53 / +2.59 / +2.63 | +2.58 |",
        ])
        for row in rows:
            self.assertEqual(text.count(row), 1, row)
        self.assertEqual(meds, [("\u22123.47", "\u22123.69"), ("\u22121.36", "\u22121.38"),
                                ("+2.18", "+2.24")])
        self.assertIn(
            f"default faster at p = 0.02 ({sg(ns['paired']['0.02']['cacheblend']['mean_ms'])} / "
            f"{sg(ns['paired']['0.02']['prophetkv']['mean_ms'])} ms mean) and p = 0.05 "
            f"({sg(ns['paired']['0.05']['cacheblend']['mean_ms'])} / "
            f"{sg(ns['paired']['0.05']['prophetkv']['mean_ms'])}) for CacheBlend / ProphetKV, "
            "cuDNN faster at p = 0.1 "
            f"({sg(ns['paired']['0.1']['cacheblend']['mean_ms'])} / "
            f"{sg(ns['paired']['0.1']['prophetkv']['mean_ms'])})", norm)
        self.assertIn(
            "means of the per-round median differences "
            + " / ".join(meds[0]) + ", " + " / ".join(meds[1]) + " and "
            + " / ".join(meds[2]) + " ms", norm)
        ses = ns["session"]
        self.assertEqual((ses["full_ms_min"], ses["full_ms_max"],
                          ses["full_over_normal"]), (113.15, 116.05, [0.99, 1.015]))
        self.assertIn(
            f"full prefill {ses['full_ms_min']:.2f}\u2013{ses['full_ms_max']:.2f} ms = "
            f"{ses['full_over_normal'][0]:.3f}\u2013{ses['full_over_normal'][1]:.3f}\u00d7 the "
            "normal-speed 114.35 ms", norm)
        self.assertIn(
            f"stored timestamps {ses['first_timestamp'][11:19]}\u2013{ses['last_timestamp'][11:19]} "
            "on 1 Jan 2027", norm)
        self.assertIn(
            f"load average at the run starts {ses['loadavg_min']:.2f}\u2013{ses['loadavg_max']:.2f}",
            norm)
        # load-average endpoints from the stored points (first, last, minimum)
        lpts = [pt["loadavg"][0] for pt in ns["points"]]
        imin = lpts.index(min(lpts))
        self.assertEqual((lpts[0], lpts[-1], lpts[imin], imin + 1), (15.36, 7.24, 7.05, 15))
        self.assertIn(
            f"starts {ses['loadavg_min']:.2f}\u2013{ses['loadavg_max']:.2f} "
            f"({lpts[0]:.2f} at the first start, {lpts[-1]:.2f} at the last; minimum "
            f"{lpts[imin]:.2f} at the 15th start);", norm)
        self.assertIn(
            f"during the session (first start {lpts[0]:.2f}, last {lpts[-1]:.2f}; "
            f"minimum {lpts[imin]:.2f}); same HF reference", norm)
        # the loaded-session rescaling sentence, rebuilt from the JSON
        def ratio(a, b):
            return f"\u00d7{abs(a) / abs(b):.2f}"
        e54 = ns["earlier"]["round54_loaded_default_minus_cudnn_ms"]
        r36 = ns["earlier"]["round35_36_pre_switch_default_minus_auto_ms"]
        nm = {f"{p:g}": {r: ns["paired"][f"{p:g}"][r]["mean_ms"]
                         for r in ("cacheblend", "prophetkv")} for p in PS}
        self.assertIn(
            "The loaded sessions thus do not rescale the normal-speed differences uniformly: "
            "the loaded `lowp_kernel_pairs_0.5b.json` session overstates the CacheBlend difference at "
            f"p = 0.02 and p = 0.1 ({ratio(e54['0.02']['cacheblend'], nm['0.02']['cacheblend'])}, "
            f"{ratio(e54['0.1']['cacheblend'], nm['0.1']['cacheblend'])}), understates ProphetKV at all "
            f"three p ({ratio(e54['0.02']['prophetkv'], nm['0.02']['prophetkv'])}, "
            f"{ratio(e54['0.05']['prophetkv'], nm['0.05']['prophetkv'])}, "
            f"{ratio(e54['0.1']['prophetkv'], nm['0.1']['prophetkv'])}) and both rules at p = 0.05 "
            f"({ratio(e54['0.05']['cacheblend'], nm['0.05']['cacheblend'])}, "
            f"{ratio(e54['0.05']['prophetkv'], nm['0.05']['prophetkv'])}), while round 36 (loaded) "
            f"understates p = 0.05 for both rules ({ratio(r36['0.05']['cacheblend'], nm['0.05']['cacheblend'])}, "
            f"{ratio(r36['0.05']['prophetkv'], nm['0.05']['prophetkv'])}) and overstates p = 0.1 "
            f"({ratio(r36['0.1']['cacheblend'], nm['0.1']['cacheblend'])}, "
            f"{ratio(r36['0.1']['prophetkv'], nm['0.1']['prophetkv'])}); the sign pattern is the same "
            "in every loaded session.", norm)
        self.assertIn(
            "so the mixed cell there is consistent with a session artifact, not a different kernel "
            "ranking.", norm)
        e35 = ns["earlier"]["round35_36_pre_switch_default_minus_auto_ms"]["0.02"]
        q02 = ns["paired"]["0.02"]
        self.assertEqual((e35["cacheblend"], e35["prophetkv"]),
                         (q02["cacheblend"]["mean_ms"], q02["prophetkv"]["mean_ms"]))
        self.assertEqual((e35["full_auto_ms"], e35["full_default_ms"]), (115.8, 116.43))
        self.assertIn(
            f"The normal-speed p = 0.02 pair of round 35 gave {sg(e35['cacheblend'])} / "
            f"{sg(e35['prophetkv'])} ms (full {e35['full_auto_ms']:.2f} / "
            f"{e35['full_default_ms']:.2f} ms); this session reproduces it to 0.00 ms "
            f"({sg(q02['cacheblend']['mean_ms'])} / {sg(q02['prophetkv']['mean_ms'])})", norm)
        self.assertIn(
            "at p = 0.1 CacheBlend is " + " / ".join(
                sg(x) for x in ns["pairs"]["0.1"] for x in [x["cacheblend"]["default_minus_cudnn_ms"]])
            + f" ms slower on the default kernel (mean {sg(ns['paired']['0.1']['cacheblend']['mean_ms'])}; "
            "cuDNN faster in all three pairs)", norm)
        self.assertIn(
            "In a normal-speed session later (full 113.15\u2013116.05 ms = 0.990\u20131.015\u00d7 "
            "normal, `normal_kernel_pairs_0.5b_normalspeed.json`) all 18 paired comparisons have the "
            "sign the switch assumes \u2014 mean default-minus-cuDNN \u22123.46 / \u22123.70 ms at "
            "p = 0.02, \u22121.40 / \u22121.35 at p = 0.05 and +2.16 / +2.58 at p = 0.1 "
            "(CacheBlend / ProphetKV), reproducing the round-35 p = 0.02 pair (\u22123.46 / "
            "\u22123.70); the near-normal CacheBlend p = 0.1 cell is consistent with a session "
            "artifact.", readme)

    def test_slope_auto_match_findings(self):
        """0.5B row-adaptive `auto` normal-speed sweep: slope_auto_0.5b.json
        recomputed from the stored auto breakdown and timing files; the
        FINDINGS tables, reading and README sentence."""
        import statistics
        from bench.cost_model import top_p_count
        from bench.slope_auto import build, cudnn_raw, cudnn_timing_raw
        res = _load("slope_auto_0.5b.json")
        self.assertEqual(build(RES), res)
        self.assertEqual(res["tool"], "bench/slope_auto.py")
        self.assertEqual((res["model"], res["layers"], res["C"], res["Q"], res["masked_attention"]),
                         ("Qwen/Qwen2.5-0.5B-Instruct", 24, 6005, 45, "auto"))
        self.assertEqual(res["ranges"], {"low": [0.02, 0.2], "high": [0.2, 0.5]})
        text = (ROOT / "docs" / "FINDINGS.md").read_text()
        norm = " ".join(text.split())
        readme = " ".join((ROOT / "README.md").read_text().split())

        def um(x):
            return x.replace("-", "\u2212")

        def sg(x, nd=2):
            return um(f"{x:+.{nd}f}")

        def sem(xs):
            return statistics.stdev(xs) / math.sqrt(len(xs))

        P5 = ("0.02", "0.05", "0.1", "0.2", "0.5")
        P3 = ("0.02", "0.2", "0.5")
        segs = ("setup", "qkv_rope", "kv_scatter", "attention", "o_proj", "mlp", "lm_head")
        keys = ("replica_total", "engine_partial") + segs
        ranges = {"low": ("0.02", "0.2"), "high": ("0.2", "0.5")}
        jkeys = ("replica_total", "engine_partial", "attention", "mlp", "qkv_rope", "o_proj")
        rules = ("cacheblend", "prophetkv")

        bd = {}
        for p6 in P5:
            d = _load(f"stage2_breakdown_0.5b_example0_p{p6}_auto_normal.json")
            self.assertEqual((d["model"], d["masked_attention"], d["warmups"], d["repeats"],
                              d["n_layers"], d["C"], d["Q"]),
                             ("Qwen/Qwen2.5-0.5B-Instruct", "auto", 2, 20, 24, 6005, 45))
            self.assertTrue(d["replica_logits_equal"])
            self.assertEqual(d["replica_max_abs_diff"], 0.0)
            self.assertEqual(d["n_selected"], top_p_count(6005, d["p"]))
            bd[p6] = d
        tm = {}
        want_kernel = {"0.02": None, "0.05": None, "0.1": True, "0.2": True, "0.5": True}
        for p6 in P5:
            d = _load(f"timing_0.5b_n1_p{p6}_auto_normal.json")
            self.assertEqual((d["model"], d["n"], d["start"], d["layout"], d["softmax_domain"],
                              d["masked_attention"], d["check_layer"], d["warmups"], d["repeats"],
                              d["cudnn_masked"]),
                             ("Qwen/Qwen2.5-0.5B-Instruct", 1, 0, "raw", "context", "auto", 1, 2, 20,
                              want_kernel[p6]))
            self.assertEqual((d["examples"][0]["C"], d["examples"][0]["Q"]), (6005, 45))
            tm[p6] = d
        n = {p6: bd[p6]["n_selected"] for p6 in P5}
        self.assertEqual([n[p6] for p6 in P5], [120, 300, 600, 1201, 3002])
        dn = {k: (n[b] - n[a]) / 1000.0 for k, (a, b) in ranges.items()}
        self.assertEqual((dn["low"], dn["high"]), (1.081, 1.801))

        def mean(p6, k):
            if k == "replica_total":
                return bd[p6]["replica_total"]["mean_ms"]
            if k == "engine_partial":
                return bd[p6]["engine_partial"]["mean_ms"]
            return bd[p6]["summary"][k]["mean_ms"]

        def median(p6, k):
            if k == "replica_total":
                return bd[p6]["replica_total"]["median_ms"]
            if k == "engine_partial":
                return bd[p6]["engine_partial"]["median_ms"]
            return bd[p6]["summary"][k]["median_ms"]

        def samples(p6, k):
            if k == "replica_total":
                return bd[p6]["replica_total_samples_ms"]
            if k == "engine_partial":
                return bd[p6]["engine_partial_samples_ms"]
            return bd[p6]["samples_ms"][k]

        slopes = {k: {key: (mean(b, key) - mean(a, key)) / dn[k] for key in keys}
                  for k, (a, b) in ranges.items()}
        jumps = {key: slopes["high"][key] - slopes["low"][key] for key in keys}
        jump_se = {}
        for key in jkeys:
            jump_se[key] = math.sqrt(
                (sem(samples("0.02", key)) / dn["low"]) ** 2
                + (sem(samples("0.2", key)) * (1.0 / dn["low"] + 1.0 / dn["high"])) ** 2
                + (sem(samples("0.5", key)) / dn["high"]) ** 2)
        b = res["breakdown"]
        for k in ("low", "high"):
            for key in keys:
                self.assertEqual(f"{b['slopes'][k][key]:.2f}", f"{slopes[k][key]:.2f}", (k, key))
        for key in keys:
            self.assertEqual(f"{b['jumps_high_minus_low'][key]:.2f}", f"{jumps[key]:.2f}", key)
        for key in jkeys:
            self.assertEqual(f"{b['jump_se'][key]:.2f}", f"{jump_se[key]:.2f}", key)
        med_jumps = {key: (median("0.5", key) - median("0.2", key)) / dn["high"]
                     - (median("0.2", key) - median("0.02", key)) / dn["low"] for key in keys}
        for key in keys:
            self.assertEqual(f"{b['median_jumps_high_minus_low'][key]:.2f}", f"{med_jumps[key]:.2f}", key)

        # table 1: per-point means
        kern = {"0.02": "default", "0.05": "default", "0.1": "cuDNN", "0.2": "cuDNN", "0.5": "cuDNN"}
        for p6 in P5:
            sel = n[p6]
            rows = sel + 45
            row = (f"| {p6} | {sel:,} | {rows:,} | {kern[p6]} | {mean(p6, 'replica_total'):.2f} | "
                   f"{mean(p6, 'attention'):.2f} | {mean(p6, 'mlp'):.2f} | "
                   f"{tm[p6]['summary']['full']['mean_ms']:.2f} | "
                   f"{tm[p6]['summary']['cacheblend']['mean_ms']:.2f} | "
                   f"{tm[p6]['summary']['prophetkv']['mean_ms']:.2f} |")
            self.assertEqual(text.count(row), 1, row)
        for pt in res["points"]:
            self.assertEqual(pt["rows"], pt["selected"] + 45)
            self.assertEqual(pt["segments_ms"]["attention"], mean(f"{pt['p']:g}", "attention"))

        # table 2: stage slopes against the forced-cuDNN reference
        m05 = _load("slope_normal.json")["models"]["0.5B"]
        sd = m05["normal"]
        raw = cudnn_raw(RES)
        raw_t = cudnn_timing_raw(RES)
        for key in jkeys:
            self.assertEqual(f"{sd['slopes']['low'][key]:.2f} {sd['slopes']['high'][key]:.2f} "
                             f"{sd['jumps_high_minus_low'][key]:.2f} {sd['jump_se'][key]:.2f}",
                             f"{raw['slopes']['low'][key]:.2f} {raw['slopes']['high'][key]:.2f} "
                             f"{raw['jumps'][key]:.2f} {raw['jump_se'][key]:.2f}", key)
        self.assertEqual(f"{raw['slopes']['low']['replica_total']:.4f}", "14.4588")
        self.assertEqual(f"{raw['jumps']['mlp']:.4f}", "0.8366")
        slope_se = {k: {key: math.sqrt(sem(samples(a_, key)) ** 2 + sem(samples(b_, key)) ** 2) / dn[k]
                        for key in keys} for k, (a_, b_) in ranges.items()}
        rows2 = [
            ("attention (`_attend`; default kernel at p = 0.02 / 0.05, cuDNN above)", "attention"),
            ("MLP + post-attention norm + residual", "mlp"),
            ("q/k/v projections + input norm + RoPE", "qkv_rope"),
            ("o_proj + residual", "o_proj"),
            ("replica total", "replica_total"),
            ("engine `_partial_forward` (event pair, same runs)", "engine_partial"),
        ]
        for lab, key in rows2:
            row = (f"| {lab} | {slopes['low'][key]:.2f} | {slopes['high'][key]:.2f} | "
                   f"{sg(jumps[key])} \u00b1 {jump_se[key]:.2f} | {raw['slopes']['low'][key]:.2f} | "
                   f"{raw['slopes']['high'][key]:.2f} | {sg(raw['jumps'][key])} \u00b1 "
                   f"{raw['jump_se'][key]:.2f} |")
            self.assertEqual(text.count(row), 1, row)
        kv3_lo = sum(slopes["low"][x] for x in ("kv_scatter", "setup", "lm_head"))
        kv3_hi = sum(slopes["high"][x] for x in ("kv_scatter", "setup", "lm_head"))
        kv3_j = sum(jumps[x] for x in ("kv_scatter", "setup", "lm_head"))
        self.assertIn(f"KV scatter, setup and lm_head together are {kv3_lo:.2f} / {kv3_hi:.2f} ms/1k in the "
                      f"auto series (jump {sg(kv3_j)}).", norm)
        self.assertEqual((f"{kv3_lo:.2f}", f"{kv3_hi:.2f}", f"{kv3_j:.2f}"), ("0.21", "0.08", "-0.13"))

        # table 3: whole-call timing slopes and jumps
        tsl = {k: {r: (tm[b6]["summary"][r]["mean_ms"] - tm[a6]["summary"][r]["mean_ms"]) / dn[k]
                   for r in rules} for k, (a6, b6) in ranges.items()}
        tj = {r: tsl["high"][r] - tsl["low"][r] for r in rules}
        tsamp = {p6: {r: tm[p6]["examples"][0]["modes"][r]["samples_ms"] for r in rules} for p6 in P5}
        tj_se = {r: math.sqrt(
            (sem(tsamp["0.02"][r]) / dn["low"]) ** 2
            + (sem(tsamp["0.2"][r]) * (1.0 / dn["low"] + 1.0 / dn["high"])) ** 2
            + (sem(tsamp["0.5"][r]) / dn["high"]) ** 2) for r in rules}
        self.assertEqual(res["timing"]["jumps_high_minus_low"], {r: round(tj[r], 2) for r in rules})
        self.assertEqual(res["timing"]["jump_se"], {r: round(tj_se[r], 2) for r in rules})
        exp_amc = {
            "high_slope": {key: {"diff": round(slopes["high"][key] - raw["slopes"]["high"][key], 2),
                                 "se": round(math.sqrt(slope_se["high"][key] ** 2
                                                       + raw["slope_se"]["high"][key] ** 2), 2)}
                           for key in jkeys},
            "jump": {key: {"diff": round(jumps[key] - raw["jumps"][key], 2),
                           "se": round(math.sqrt(jump_se[key] ** 2 + raw["jump_se"][key] ** 2), 2)}
                     for key in jkeys},
            "timing_jump": {r: {"diff": round(tj[r] - raw_t["jumps"][r], 2),
                                "se": round(math.sqrt(tj_se[r] ** 2 + raw_t["jump_se"][r] ** 2), 2)}
                            for r in rules},
        }
        self.assertEqual(res["auto_minus_cudnn"], exp_amc)
        self.assertEqual(res["auto_minus_cudnn"]["high_slope"], {
            "replica_total": {"diff": 0.07, "se": 0.86}, "engine_partial": {"diff": 0.03, "se": 0.88},
            "attention": {"diff": 0.02, "se": 0.37}, "mlp": {"diff": 0.04, "se": 0.37},
            "qkv_rope": {"diff": 0.01, "se": 0.08}, "o_proj": {"diff": 0.0, "se": 0.03}})
        row = ("| auto | " + " | ".join(
            [f"{tsl['low'][r]:.2f} | {tsl['high'][r]:.2f} | {sg(tj[r])} \u00b1 {tj_se[r]:.2f}" for r in rules]
            + [f"{slopes['low']['replica_total']:.2f} | {slopes['high']['replica_total']:.2f} | "
               f"{sg(jumps['replica_total'])} \u00b1 {jump_se['replica_total']:.2f}"]) + " |")
        self.assertEqual(text.count(row), 1, row)
        row = ("| forced cuDNN | " + " | ".join(
            [f"{m05['timing']['slopes']['low'][r]:.2f} | {m05['timing']['slopes']['high'][r]:.2f} | "
             f"{sg(m05['timing']['jumps_high_minus_low'][r])} \u00b1 {m05['timing']['jump_se'][r]:.2f}"
             for r in rules]
            + [f"{sd['slopes']['low']['replica_total']:.2f} | {sd['slopes']['high']['replica_total']:.2f} | "
               f"{sg(sd['jumps_high_minus_low']['replica_total'])} \u00b1 {sd['jump_se']['replica_total']:.2f}"])
            + " |")
        self.assertEqual(text.count(row), 1, row)

        # table 4: adjacent-point slopes
        LOCAL = (("0.02", "0.05", "default \u2192 default"), ("0.05", "0.1", "default \u2192 cuDNN"),
                 ("0.1", "0.2", "cuDNN \u2192 cuDNN"), ("0.2", "0.5", "cuDNN \u2192 cuDNN"))
        for a6, b6, lab in LOCAL:
            dloc = (n[b6] - n[a6]) / 1000.0
            loc = {key: (mean(b6, key) - mean(a6, key)) / dloc for key in keys}
            lse = {key: math.sqrt(sem(samples(a6, key)) ** 2 + sem(samples(b6, key)) ** 2) / dloc
                   for key in keys}
            tloc = {r: (tm[b6]["summary"][r]["mean_ms"] - tm[a6]["summary"][r]["mean_ms"]) / dloc
                    for r in rules}
            row = (f"| p = {a6} \u2192 {b6} ({lab}) | {dloc:.3f} | "
                   f"{loc['replica_total']:.2f} \u00b1 {lse['replica_total']:.2f} | "
                   f"{loc['attention']:.2f} \u00b1 {lse['attention']:.2f} | "
                   f"{loc['mlp']:.2f} \u00b1 {lse['mlp']:.2f} | {tloc['cacheblend']:.2f} | "
                   f"{tloc['prophetkv']:.2f} |")
            self.assertEqual(text.count(row), 1, row)
            ls = res["breakdown"]["local_slopes"].get(f"{float(a6):g}->{float(b6):g}")
            self.assertEqual(f"{ls['slopes']['replica_total']:.2f}", f"{loc['replica_total']:.2f}")
            self.assertEqual(f"{ls['slope_se']['attention']:.2f}", f"{lse['attention']:.2f}")

        # table 5: same-p differences against the forced-cuDNN session of the same night
        cbd = {p6: _load(f"stage2_breakdown_0.5b_example0_p{p6}_cudnn_normal.json") for p6 in P3}
        ctm = {p6: _load(f"timing_0.5b_n1_p{p6}_cudnn_normal.json") for p6 in P3}
        ref_pts = {f"{pt['p']:g}": pt for pt in sd["points"]}
        for p6 in P3:
            self.assertEqual(f"{cbd[p6]['replica_total']['mean_ms']:.2f}",
                             f"{ref_pts[p6]['replica_total_ms']:.2f}")
            self.assertEqual(f"{ctm[p6]['summary']['cacheblend']['mean_ms']:.2f}",
                             f"{m05['timing']['points'][P3.index(p6)]['cacheblend_ms']:.2f}")
            diff = {
                "attention": mean(p6, "attention") - cbd[p6]["summary"]["attention"]["mean_ms"],
                "replica_total": mean(p6, "replica_total") - cbd[p6]["replica_total"]["mean_ms"],
                "cacheblend": tm[p6]["summary"]["cacheblend"]["mean_ms"] - ctm[p6]["summary"]["cacheblend"]["mean_ms"],
                "prophetkv": tm[p6]["summary"]["prophetkv"]["mean_ms"] - ctm[p6]["summary"]["prophetkv"]["mean_ms"],
                "full": tm[p6]["summary"]["full"]["mean_ms"] - ctm[p6]["summary"]["full"]["mean_ms"],
            }
            self.assertEqual(res["same_p_auto_minus_cudnn"][p6],
                             {f"{k}_ms": round(v, 2) for k, v in diff.items()})
            lab = "auto default, reference cuDNN" if p6 == "0.02" else "cuDNN in both"
            row = (f"| {p6} | {lab} | {sg(diff['attention'])} | {sg(diff['replica_total'])} | "
                   f"{sg(diff['cacheblend'])} | {sg(diff['prophetkv'])} | {sg(diff['full'])} |")
            self.assertEqual(text.count(row), 1, row)

        # reading: jumps, t values, differences, share, medians
        t_rt = jumps["replica_total"] / jump_se["replica_total"]
        t_ep = jumps["engine_partial"] / jump_se["engine_partial"]
        t_att = jumps["attention"] / jump_se["attention"]
        t_mlp = jumps["mlp"] / jump_se["mlp"]
        t_qkv = jumps["qkv_rope"] / jump_se["qkv_rope"]
        t_o = jumps["o_proj"] / jump_se["o_proj"]
        self.assertEqual((f"{t_rt:.2f}", f"{t_ep:.2f}", f"{t_att:.2f}", f"{t_mlp:.2f}",
                          f"{t_qkv:.2f}", f"{t_o:.2f}"),
                         ("4.93", "4.96", "8.45", "2.22", "2.33", "4.32"))
        self.assertEqual(f"{jumps['attention'] / jumps['replica_total'] * 100:.0f}", "77")
        for key in ("replica_total", "attention", "mlp", "engine_partial"):
            d = jumps[key] - raw["jumps"][key]
            se = math.sqrt(jump_se[key] ** 2 + raw["jump_se"][key] ** 2)
            if key == "replica_total":
                self.assertEqual((f"{d:+.2f}", f"{se:.2f}", f"{d / se:.2f}"), ("-3.38", "1.34", "-2.52"))
            elif key == "attention":
                self.assertEqual((f"{d:+.2f}", f"{se:.2f}", f"{d / se:.2f}"), ("-3.35", "0.60", "-5.56"))
            elif key == "mlp":
                self.assertEqual((f"{d:+.2f}", f"{se:.2f}"), ("+0.03", "0.54"))
            else:
                self.assertEqual((f"{d:+.2f}", f"{se:.2f}", f"{d / se:.2f}"), ("-3.35", "1.36", "-2.46"))
        d_rt = jumps["replica_total"] - raw["jumps"]["replica_total"]
        se_rt = math.sqrt(jump_se["replica_total"] ** 2 + raw["jump_se"]["replica_total"] ** 2)
        d_att = jumps["attention"] - raw["jumps"]["attention"]
        se_att = math.sqrt(jump_se["attention"] ** 2 + raw["jump_se"]["attention"] ** 2)
        d_mlp = jumps["mlp"] - raw["jumps"]["mlp"]
        se_mlp = math.sqrt(jump_se["mlp"] ** 2 + raw["jump_se"]["mlp"] ** 2)
        d_ep = jumps["engine_partial"] - raw["jumps"]["engine_partial"]
        se_ep = math.sqrt(jump_se["engine_partial"] ** 2 + raw["jump_se"]["engine_partial"] ** 2)
        self.assertIn(
            f"replica total {sg(jumps['replica_total'])} \u00b1 {jump_se['replica_total']:.2f} (t {t_rt:.2f}) "
            f"against {sg(raw['jumps']['replica_total'])} \u00b1 {raw['jump_se']['replica_total']:.2f} "
            f"(difference {sg(d_rt)} \u00b1 {se_rt:.2f}, t {um(f'{d_rt / se_rt:.2f}')}); attention "
            f"{sg(jumps['attention'])} \u00b1 {jump_se['attention']:.2f} (t {t_att:.2f}) against "
            f"{sg(raw['jumps']['attention'])} \u00b1 {raw['jump_se']['attention']:.2f} "
            f"(difference {sg(d_att)} \u00b1 {se_att:.2f}, t {um(f'{d_att / se_att:.2f}')}), "
            f"{jumps['attention'] / jumps['replica_total'] * 100:.0f} % of the auto replica-total jump; the "
            f"engine's own `_partial_forward` {sg(jumps['engine_partial'])} \u00b1 {jump_se['engine_partial']:.2f} "
            f"(t {t_ep:.2f}) against {sg(raw['jumps']['engine_partial'])} \u00b1 "
            f"{raw['jump_se']['engine_partial']:.2f} (difference {sg(d_ep)} \u00b1 {se_ep:.2f}); MLP "
            f"{sg(jumps['mlp'])} \u00b1 {jump_se['mlp']:.2f} (t {t_mlp:.2f}; difference {sg(d_mlp)} \u00b1 "
            f"{se_mlp:.2f}), q/k/v {sg(jumps['qkv_rope'])} \u00b1 {jump_se['qkv_rope']:.2f} (t {t_qkv:.2f}) "
            f"and o_proj {sg(jumps['o_proj'])} \u00b1 {jump_se['o_proj']:.2f} (t {t_o:.2f}).", norm)
        self.assertIn(
            f"replica total {sg(med_jumps['replica_total'])}, engine {sg(med_jumps['engine_partial'])}, "
            f"attention {sg(med_jumps['attention'])}, MLP {sg(med_jumps['mlp'])}.", norm)
        t_cb = tj["cacheblend"] / tj_se["cacheblend"]
        t_pk = tj["prophetkv"] / tj_se["prophetkv"]
        self.assertEqual((f"{t_cb:.2f}", f"{t_pk:.2f}"), ("4.84", "2.28"))
        self.assertIn(
            f"the auto jumps are {sg(tj['cacheblend'])} \u00b1 {tj_se['cacheblend']:.2f} (CacheBlend, "
            f"t {t_cb:.2f}) and {sg(tj['prophetkv'])} \u00b1 {tj_se['prophetkv']:.2f} (ProphetKV, t {t_pk:.2f})",
            norm)
        tjb = {r: tj[r] - jumps["replica_total"] for r in rules}
        tjb_se = {r: math.sqrt(tj_se[r] ** 2 + jump_se["replica_total"] ** 2) for r in rules}
        self.assertIn(
            f"that is {sg(tjb['cacheblend'])} \u00b1 {tjb_se['cacheblend']:.2f} / "
            f"{sg(tjb['prophetkv'])} \u00b1 {tjb_se['prophetkv']:.2f}, inside one SE of zero.", norm)
        for r in rules:
            d = tj[r] - raw_t["jumps"][r]
            se = math.sqrt(tj_se[r] ** 2 + raw_t["jump_se"][r] ** 2)
            if r == "cacheblend":
                self.assertEqual((f"{d:+.2f}", f"{se:.2f}", f"{d / se:.2f}"), ("-3.55", "1.40", "-2.54"))
            else:
                self.assertEqual((f"{d:+.2f}", f"{se:.2f}", f"{d / se:.2f}"), ("-3.78", "2.11", "-1.80"))
        self.assertIn(
            f"the differences are \u22123.55 \u00b1 1.40 (t \u22122.54) / \u22123.78 \u00b1 2.11 (t \u22121.80).", norm)
        # local slopes quoted in the reading
        self.assertIn(
            "p = 0.02 \u2192 0.05 (both default, 165 \u2192 345 rows): replica total 28.50 \u00b1 0.16, "
            "attention 16.61 \u00b1 0.04, MLP 9.83 \u00b1 0.02; p = 0.05 \u2192 0.1 (crosses the switch, "
            "345 \u2192 645 rows): 18.83 \u00b1 0.51, 7.17 \u00b1 0.36, 9.63 \u00b1 0.10; p = 0.1 \u2192 0.2 "
            "(cuDNN): 14.28 \u00b1 0.90, 1.13 \u00b1 0.44, 10.60 \u00b1 0.33; p = 0.2 \u2192 0.5 (cuDNN): "
            "22.64 \u00b1 0.64, 9.01 \u00b1 0.28, 11.07 \u00b1 0.28.", norm)
        self.assertIn("(CacheBlend 27.17, 18.33, 14.41, 22.84; ProphetKV 28.83, 19.67, 16.36, 22.71)", norm)
        def loc_sl(a6, b6, key):
            return (mean(b6, key) - mean(a6, key)) / ((n[b6] - n[a6]) / 1000.0)
        steps3 = (("0.02", "0.05"), ("0.05", "0.1"), ("0.1", "0.2"))
        la = [loc_sl(a6, b6, "attention") for a6, b6 in steps3]
        dl = [(n[b6] - n[a6]) / 1000.0 for a6, b6 in steps3]
        self.assertEqual([f"{x:.4f}" for x in la], ["16.6111", "7.1667", "1.1314"])
        self.assertEqual([f"{x:.3f}" for x in dl], ["0.180", "0.300", "0.601"])
        c1, c2, c3 = [v * d_ / dn["low"] for v, d_ in zip(la, dl)]
        self.assertEqual((f"{c1:.4f}", f"{c2:.4f}", f"{c3:.4f}", f"{c1 + c2 + c3:.4f}", f"{c1 + c2:.4f}",
                          f"{c1 + c2 + c3:.2f}", f"{c1 + c2:.2f}"),
                         ("2.7660", "1.9889", "0.6290", "5.3839", "4.7549", "5.38", "4.75"))
        self.assertIn(
            f"the low-range attention slope 5.38 ms/1k is the sum of gap-weighted adjacent-point contributions "
            f"{c1:.4f} (0.02 \u2192 0.05) + {c2:.4f} (0.05 \u2192 0.1) + {c3:.4f} (0.1 \u2192 0.2) = "
            f"{c1 + c2 + c3:.4f} (each unrounded local slope \u00d7 its share of the low-range gap: {la[0]:.4f} "
            f"\u00d7 {dl[0]:.3f}/1.081, {la[1]:.4f} \u00d7 {dl[1]:.3f}/1.081, {la[2]:.4f} \u00d7 {dl[2]:.3f}/1.081), "
            f"and the two steps with a default-kernel endpoint carry {c1 + c2:.4f} ({c1 + c2:.2f}) of it.", norm)
        ml = [loc_sl(a6, b6, "mlp") for a6, b6 in (("0.02", "0.05"), ("0.05", "0.1"), ("0.1", "0.2"),
                                                   ("0.2", "0.5"))]
        self.assertEqual((f"{min(ml):.2f}", f"{max(ml):.2f}"), ("9.63", "11.07"))
        self.assertTrue(any(ml[i] < ml[i - 1] for i in range(1, len(ml))))
        spread = (max(ml) / min(ml) - 1) * 100
        self.assertEqual(f"{spread:.0f}", "15")
        self.assertIn(
            f"MLP has no attention-like kink across the four local ranges ({min(ml):.2f}\u2013{max(ml):.2f} ms/1k; "
            f"a {spread:.0f} % spread, not monotonic)", norm)
        self.assertIn("the default kernel's attention cost rises steeply between 165 and 345 rows", norm)
        rtp = jumps["replica_total"] / raw["jumps"]["replica_total"] * 100
        attp = jumps["attention"] / raw["jumps"]["attention"] * 100
        self.assertEqual((f"{rtp:.0f}", f"{attp:.0f}"), ("58", "52"))
        self.assertIn(
            f"The jump is {rtp:.0f} % of the forced-cuDNN replica-total jump (attention {attp:.0f} %): replica "
            "total", norm)
        self.assertIn(
            "Quoted differences, t values and percentages are computed from unrounded values, so a quoted "
            "difference can be 0.01 away from the difference of two displayed 2-dp operands (MLP high range 11.07 "
            "against 11.02 gives +0.04 \u00b1 0.37; MLP jump +0.86 against +0.84 gives +0.03 \u00b1 0.54).", norm)
        amc = res["auto_minus_cudnn"]
        self.assertIn(
            "the row-adaptive switch still picks the faster kernel at the low-p shapes (default at 165 and 345 rows), "
            "and this section gives its effect on the slope fits: the high-minus-low slope rise is not a property of "
            "the engine alone \u2014 it is 58 % (replica total) of the forced-cuDNN figure when the low end runs on "
            "the default kernel, which lowers the p = 0.02 point while the high range (cuDNN in both sessions) "
            f"agrees within its SE (replica total difference {sg(amc['high_slope']['replica_total']['diff'])} \u00b1 "
            f"{amc['high_slope']['replica_total']['se']:.2f} ms/1k).", norm)
        self.assertIn(
            f"the default kernel puts the Stage II replica total at {mean('0.02', 'replica_total'):.2f} ms against "
            f"{cbd['0.02']['replica_total']['mean_ms']:.2f} ms forced cuDNN (engine `_partial_forward` "
            f"{mean('0.02', 'engine_partial'):.2f} against {cbd['0.02']['engine_partial']['mean_ms']:.2f}; "
            f"attention {mean('0.02', 'attention'):.2f} against {cbd['0.02']['summary']['attention']['mean_ms']:.2f}; "
            f"the whole call CacheBlend {tm['0.02']['summary']['cacheblend']['mean_ms']:.2f} against "
            f"{ctm['0.02']['summary']['cacheblend']['mean_ms']:.2f}, ProphetKV "
            f"{tm['0.02']['summary']['prophetkv']['mean_ms']:.2f} against "
            f"{ctm['0.02']['summary']['prophetkv']['mean_ms']:.2f}).", norm)
        self.assertIn(
            "with the default kernel at the low end the low-range slope is steeper and the high-minus-low jump is "
            f"58 % of the forced-cuDNN one (replica total {sg(jumps['replica_total'])} \u00b1 "
            f"{jump_se['replica_total']:.2f} ms/1k, attention {sg(jumps['attention'])} \u00b1 "
            f"{jump_se['attention']:.2f}); the cuDNN high range agrees within its SE (replica total difference "
            f"{sg(exp_amc['high_slope']['replica_total']['diff'])} \u00b1 "
            f"{exp_amc['high_slope']['replica_total']['se']:.2f} ms/1k)", norm)
        amc = res["auto_minus_cudnn"]
        self.assertIn(
            f"the high-range slopes agree within their SEs (replica total 22.64 against 22.57, difference "
            f"{sg(amc['high_slope']['replica_total']['diff'])} \u00b1 {amc['high_slope']['replica_total']['se']:.2f} "
            f"ms/1k; attention 9.01 against 8.99, {sg(amc['high_slope']['attention']['diff'])} \u00b1 "
            f"{amc['high_slope']['attention']['se']:.2f}; MLP 11.07 against 11.02, "
            f"{sg(amc['high_slope']['mlp']['diff'])} \u00b1 {amc['high_slope']['mlp']['se']:.2f}; the 95 % "
            f"interval on the replica-total difference reaches about \u00b1{1.96 * amc['high_slope']['replica_total']['se']:.1f} "
            "ms/1k), so \"no change is resolved\" is the claim, not equality.", norm)
        # provenance: timestamps, load average, full prefill ratio
        fulls = [tm[p6]["summary"]["full"]["mean_ms"] for p6 in P5]
        loads = [bd[p6]["loadavg"][0] for p6 in P5] + [tm[p6]["loadavg"][0] for p6 in P5]
        self.assertEqual((min(fulls), max(fulls)), (113.49, 114.53))
        self.assertEqual((min(loads), max(loads)), (5.11, 6.23))
        allvals = [v for p6 in P5 for x in (bd[p6]["loadavg"], tm[p6]["loadavg"]) for v in x]
        self.assertEqual((f"{min(allvals):.2f}", f"{max(allvals):.2f}"), ("5.11", "6.65"))
        self.assertIn(
            "breakdown runs 05:01:47\u201305:02:24 and timing runs 05:02:35\u201305:03:35, stored 1-minute load "
            "average 5.11\u20136.23 (loadavg[0]; the arrays span 5.11\u20136.65), full prefill "
            "113.49\u2013114.53 ms = 0.992\u20131.002\u00d7 the 114.35 ms normal-sweep mean.", norm)
        self.assertEqual((f"{min(fulls) / 114.35:.3f}", f"{max(fulls) / 114.35:.3f}"), ("0.992", "1.002"))

        # README sentence
        self.assertIn(
            "In the same night's row-adaptive `auto` 0.5B sweep (`bench/slope_auto.py`, "
            "`slope_auto_0.5b.json`; full 113.49\u2013114.53 ms = 0.992\u20131.002\u00d7 normal, "
            "the default kernel at p = 0.02 and 0.05 and cuDNN above), the high range agrees with the "
            "forced-cuDNN one within its SE (replica total difference "
            f"{sg(amc['high_slope']['replica_total']['diff'])} \u00b1 {amc['high_slope']['replica_total']['se']:.2f} "
            f"ms/1k, attention {sg(amc['high_slope']['attention']['diff'])} \u00b1 "
            f"{amc['high_slope']['attention']['se']:.2f}) and the low range is steeper "
            f"({slopes['low']['replica_total']:.2f}, {slopes['low']['attention']:.2f}), so the "
            f"replica-total jump is 58 % of the forced-cuDNN one: {sg(jumps['replica_total'])} \u00b1 "
            f"{jump_se['replica_total']:.2f} ms/1k with attention {sg(jumps['attention'])} \u00b1 "
            f"{jump_se['attention']:.2f} ({jumps['attention'] / jumps['replica_total'] * 100:.0f} % of it), "
            f"and whole-call timing {sg(tj['cacheblend'])} \u00b1 {tj_se['cacheblend']:.2f} CacheBlend / "
            f"{sg(tj['prophetkv'])} \u00b1 {tj_se['prophetkv']:.2f} ProphetKV.", readme)


    def test_rstar_auto_match_findings(self):
        """Break-even query count R* of the 0.5B row-adaptive auto sweep:
        rstar_auto_0.5b.json recomputed from the stored timing files; the
        FINDINGS tables, reading bullets and README sentence."""
        import statistics
        from bench.rstar_auto import build, top_p_count, RULES
        res = _load("rstar_auto_0.5b.json")
        self.assertEqual(build(RES), res)
        self.assertEqual(res["tool"], "bench/rstar_auto.py")
        self.assertEqual((res["model"], res["layers"], res["C"], res["Q"]),
                         ("Qwen/Qwen2.5-0.5B-Instruct", 24, 6005, 45))
        text = (ROOT / "docs" / "FINDINGS.md").read_text()
        norm = " ".join(text.split())
        readme = " ".join((ROOT / "README.md").read_text().split())

        def um(x):
            return x.replace("-", "\u2212")

        def sg(x, nd=2):
            return um(f"{x:+.{nd}f}")

        def sem(xs):
            return statistics.stdev(xs) / math.sqrt(len(xs))

        PS = ("0.02", "0.05", "0.1", "0.2", "0.5")
        P3 = ("0.02", "0.2", "0.5")
        PR = ("0.1", "0.2", "0.5")

        def rp(fn):
            d = _load(fn)
            ex = d["examples"][0]
            s = d["summary"]
            c = s["chunks"]["mean_ms"]
            out = {}
            for m in RULES:
                f = s["full"]["mean_ms"]
                mm = s[m]["mean_ms"]
                g = f - mm
                r = c / g
                se = r * math.sqrt((sem(ex["chunks_samples_ms"]) / c) ** 2
                                   + (sem(ex["modes"]["full"]["samples_ms"]) ** 2
                                      + sem(ex["modes"][m]["samples_ms"]) ** 2) / g ** 2)
                med = s["chunks"]["median_ms"] / (s["full"]["median_ms"] - s[m]["median_ms"])
                out[m] = {"r": r, "se": se, "med": med, "gap": g,
                          "sd": statistics.stdev(ex["modes"][m]["samples_ms"])}
            return out

        auto = {p: rp(f"timing_0.5b_n1_p{p}_auto_normal.json") for p in PS}
        ref = {p: rp(f"timing_0.5b_n1_p{p}_cudnn_normal.json") for p in P3}
        prior = {p: rp(f"timing_0.5b_n1_p{p}.json") for p in PR}
        pair = {p: (rp(f"timing_0.5b_n1_p{p}_auto.json"),
                    rp(f"timing_0.5b_n1_p{p}_default_attn.json")) for p in ("0.02", "0.05", "0.1")}

        def diff(a, b):
            out = {}
            for m in RULES:
                d_ = a[m]["r"] - b[m]["r"]
                se = math.sqrt(a[m]["se"] ** 2 + b[m]["se"] ** 2)
                out[m] = {"diff": d_, "se": se, "t": d_ / se,
                          "pct": (a[m]["r"] / b[m]["r"] - 1.0) * 100.0}
            return out

        def check_diff(stored, dd):
            for m in RULES:
                self.assertEqual(f"{stored[m]['diff']:+.4f}", f"{dd[m]['diff']:+.4f}", m)
                self.assertEqual(f"{stored[m]['se']:.4f}", f"{dd[m]['se']:.4f}", m)
                self.assertEqual(f"{stored[m]['t']:+.2f}", f"{dd[m]['t']:+.2f}", m)
                self.assertEqual(f"{stored[m]['pct']:+.1f}", f"{dd[m]['pct']:+.1f}", m)

        def sgn(x, nd=2):
            return um(f"{x:.{nd}f}")

        amc = {p: diff(auto[p], ref[p]) for p in P3}
        amp = {p: diff(auto[p], prior[p]) for p in PR}
        prd = {p: diff(pair[p][1], pair[p][0]) for p in ("0.02", "0.05", "0.1")}

        # stored JSON against the recomputation
        for i, p in enumerate(PS):
            pt = res["auto"]["points"][i]
            self.assertEqual((pt["p"], pt["kernel"], pt["selected"], pt["rows"]),
                             (float(p), "default" if p in ("0.02", "0.05") else "cuDNN",
                              top_p_count(6005, float(p)), top_p_count(6005, float(p)) + 45))
            d = _load(f"timing_0.5b_n1_p{p}_auto_normal.json")
            s, ex = d["summary"], d["examples"][0]
            self.assertEqual((pt["full_ms"], pt["cacheblend_ms"], pt["prophetkv_ms"], pt["chunks_ms"]),
                             (s["full"]["mean_ms"], s["cacheblend"]["mean_ms"], s["prophetkv"]["mean_ms"],
                              s["chunks"]["mean_ms"]))
            self.assertEqual((pt["chunks_sem_ms"], pt["full_sem_ms"]),
                             (round(sem(ex["chunks_samples_ms"]), 4),
                              round(sem(ex["modes"]["full"]["samples_ms"]), 4)))
            for m in RULES:
                self.assertEqual(pt["rstar"][m], round(auto[p][m]["r"], 4), (p, m))
                self.assertEqual(pt["rstar_se"][m], round(auto[p][m]["se"], 4), (p, m))
                self.assertEqual(pt["rstar_median"][m], round(auto[p][m]["med"], 4), (p, m))
                self.assertEqual(pt["gap_ms"][m], round(auto[p][m]["gap"], 4), (p, m))
                self.assertEqual(pt["mode_sem_ms"][m], round(sem(ex["modes"][m]["samples_ms"]), 4), (p, m))
            self.assertEqual((pt["timestamp"], pt["loadavg"]), (d["timestamp"], d["loadavg"]))
            if p in P3:
                rt = res["cudnn_normal"]["points"][P3.index(p)]
                self.assertEqual((rt["p"], rt["kernel"]), (float(p), "cuDNN"))
                for m in RULES:
                    self.assertEqual(rt["rstar"][m], round(ref[p][m]["r"], 4), (p, m))
                    self.assertEqual(rt["rstar_se"][m], round(ref[p][m]["se"], 4), (p, m))
                    self.assertEqual(rt["rstar_median"][m], round(ref[p][m]["med"], 4), (p, m))
        for p in P3:
            check_diff(res["auto_minus_cudnn"][p], amc[p])
        for p in PR:
            check_diff(res["prior_psweep"]["auto_minus_prior"][p], amp[p])
            for m in RULES:
                self.assertEqual(res["prior_psweep"]["points"][p]["rstar"][m], round(prior[p][m]["r"], 4))
        for p in ("0.02", "0.05", "0.1"):
            check_diff(res["prior_default_pair"][p]["default_minus_cudnn"], prd[p])
        # raw 4-dp R* values
        self.assertEqual((f"{auto['0.02']['cacheblend']['r']:.4f}", f"{auto['0.02']['prophetkv']['r']:.4f}"),
                         ("1.4897", "1.5888"))
        self.assertEqual((f"{auto['0.5']['cacheblend']['r']:.4f}", f"{auto['0.5']['prophetkv']['r']:.4f}"),
                         ("4.0141", "5.0988"))
        self.assertEqual((f"{auto['0.5']['cacheblend']['se']:.2f}", f"{auto['0.5']['prophetkv']['se']:.2f}"),
                         ("0.16", "0.27"))
        self.assertEqual((f"{auto['0.5']['cacheblend']['sd']:.2f}", f"{auto['0.5']['prophetkv']['sd']:.2f}"),
                         ("5.93", "6.05"))

        # session metadata
        load0 = [_load(f"timing_0.5b_n1_p{p}_auto_normal.json")["loadavg"][0] for p in PS]
        allv = [v for p in PS for v in _load(f"timing_0.5b_n1_p{p}_auto_normal.json")["loadavg"]]
        self.assertEqual((f"{min(load0):.2f}", f"{max(load0):.2f}", f"{max(allv):.2f}"), ("5.46", "6.03", "6.63"))
        fulls = [_load(f"timing_0.5b_n1_p{p}_auto_normal.json")["summary"]["full"]["mean_ms"] for p in PS]
        chunks = [_load(f"timing_0.5b_n1_p{p}_auto_normal.json")["summary"]["chunks"]["mean_ms"] for p in PS]
        self.assertEqual((f"{min(fulls):.2f}", f"{max(fulls):.2f}", f"{min(chunks):.2f}", f"{max(chunks):.2f}"),
                         ("113.49", "114.53", "140.70", "142.20"))
        ts = [_load(f"timing_0.5b_n1_p{p}_auto_normal.json")["timestamp"] for p in PS]
        self.assertEqual((ts[0], ts[-1]), ("2027-01-01T05:02:35+07:00", "2027-01-01T05:03:35+07:00"))
        rts = [_load(f"timing_0.5b_n1_p{p}_cudnn_normal.json")["timestamp"] for p in P3]
        self.assertEqual((rts[0], rts[-1]), ("2027-01-01T03:57:36+07:00", "2027-01-01T03:58:06+07:00"))
        self.assertIn("Same-p differences against the same night's forced-cuDNN session (03:57\u201303:58;", norm)
        self.assertIn("is from a separate session about an hour earlier (03:57\u201303:58)", norm)
        # med < r in all ten (p, rule) cells
        for p in PS:
            for m in RULES:
                self.assertLess(auto[p][m]["med"], auto[p][m]["r"], (p, m))

        # table 1: auto R* per p
        for i, p in enumerate(PS):
            pt = res["auto"]["points"][i]
            row = (f"| {p} | {pt['rows']:,} | {pt['kernel']} | {pt['full_ms']:.2f} | {pt['cacheblend_ms']:.2f} | "
                   f"{pt['prophetkv_ms']:.2f} | {pt['chunks_ms']:.2f} | {auto[p]['cacheblend']['r']:.2f} \u00b1 "
                   f"{auto[p]['cacheblend']['se']:.2f} | {auto[p]['prophetkv']['r']:.2f} \u00b1 "
                   f"{auto[p]['prophetkv']['se']:.2f} | {auto[p]['cacheblend']['med']:.2f} / "
                   f"{auto[p]['prophetkv']['med']:.2f} |")
            self.assertEqual(text.count(row + "\n"), 1, row)
        # table 2: same-p differences auto minus forced cuDNN
        for p in P3:
            k = "default / cuDNN" if p == "0.02" else "cuDNN / cuDNN"
            cb, pk = amc[p]["cacheblend"], amc[p]["prophetkv"]
            tc, tp = sgn(cb["t"]), sgn(pk["t"])
            row = (f"| {p} | {k} | {auto[p]['cacheblend']['r']:.2f} | {ref[p]['cacheblend']['r']:.2f} | "
                   f"{sg(cb['diff'])} \u00b1 {cb['se']:.2f} (t {tc}) | "
                   f"{auto[p]['prophetkv']['r']:.2f} | {ref[p]['prophetkv']['r']:.2f} | "
                   f"{sg(pk['diff'])} \u00b1 {pk['se']:.2f} (t {tp}) |")
            self.assertEqual(text.count(row + "\n"), 1, row)

        # reading bullets
        a, b = auto["0.02"], ref["0.02"]
        c0, p0 = amc["0.02"]["cacheblend"], amc["0.02"]["prophetkv"]
        pc_, pp_ = prd["0.02"]["cacheblend"], prd["0.02"]["prophetkv"]
        c0pct, p0pct = sgn(c0["pct"], 1), sgn(p0["pct"], 1)
        self.assertIn(
            f"R* is lower under auto by {sgn(abs(c0['diff']), 3)} \u00b1 {c0['se']:.3f} queries for CacheBlend "
            f"({b['cacheblend']['r']:.2f} \u2192 {a['cacheblend']['r']:.2f}; {c0pct} %) and "
            f"{sgn(abs(p0['diff']), 3)} \u00b1 {p0['se']:.3f} for ProphetKV ({b['prophetkv']['r']:.2f} \u2192 "
            f"{a['prophetkv']['r']:.2f}; {p0pct} %), {abs(c0['t']):.2f} and {abs(p0['t']):.2f} SE.", norm)
        tpc, tpp = sgn(pc_["t"]), sgn(pp_["t"])
        self.assertIn(
            f"gave {sg(pc_['diff'], 3)} \u00b1 {pc_['se']:.3f} (t {tpc}) / {sg(pp_['diff'], 3)} \u00b1 "
            f"{pp_['se']:.3f} (t {tpp}) at p = 0.02", norm)
        agree = max(abs(c0["diff"] - pc_["diff"]), abs(p0["diff"] - pp_["diff"]))
        self.assertEqual(f"{agree:.3f}", "0.002")
        self.assertEqual(f"{agree:.4f}", "0.0016")
        self.assertIn(
            f"the difference agrees within {agree:.3f} queries (largest gap {agree:.4f}) with the round-43 "
            f"pair's own same-session difference.", norm)

        d2, d5 = amc["0.2"], amc["0.5"]
        t2c, t2p, t5c, t5p = sgn(d2["cacheblend"]["t"]), sgn(d2["prophetkv"]["t"]), sgn(d5["cacheblend"]["t"]), sgn(d5["prophetkv"]["t"])
        self.assertIn(
            f"the same-p differences are {sg(d2['cacheblend']['diff'], 3)} \u00b1 {d2['cacheblend']['se']:.3f} "
            f"(t {t2c}) / {sg(d2['prophetkv']['diff'], 3)} \u00b1 {d2['prophetkv']['se']:.3f} "
            f"(t {t2p}) and {sg(d5['cacheblend']['diff'], 3)} \u00b1 {d5['cacheblend']['se']:.3f} "
            f"(t {t5c}) / {sg(d5['prophetkv']['diff'], 3)} \u00b1 {d5['prophetkv']['se']:.3f} "
            f"(t {t5p}) \u2014 not resolved.", norm)
        cb_auto = _load("timing_0.5b_n1_p0.5_auto_normal.json")["summary"]["cacheblend"]["mean_ms"]
        cb_ref = _load("timing_0.5b_n1_p0.5_cudnn_normal.json")["summary"]["cacheblend"]["mean_ms"]
        self.assertEqual((f"{cb_auto:.2f}", f"{cb_ref:.2f}", f"{cb_auto - cb_ref:+.2f}"), ("79.18", "76.95", "+2.23"))
        self.assertIn(
            f"At p = 0.5 the denominator full \u2212 mode is small ({auto['0.5']['cacheblend']['gap']:.2f} ms CacheBlend, "
            f"{auto['0.5']['prophetkv']['gap']:.2f} ms ProphetKV) and the mode samples are spread (sd "
            f"{auto['0.5']['cacheblend']['sd']:.2f} / {auto['0.5']['prophetkv']['sd']:.2f} ms over 20 calls), so the "
            f"SEs are {auto['0.5']['cacheblend']['se']:.2f} / {auto['0.5']['prophetkv']['se']:.2f}; a "
            f"{sg(cb_auto - cb_ref)} ms CacheBlend time in the auto session ({cb_auto:.2f} against {cb_ref:.2f}) "
            f"moves the point estimate by {sg(d5['cacheblend']['diff'])}.", norm)
        cbr = [f"{auto[p]['cacheblend']['r']:.2f}" for p in PS]
        pkr = [f"{auto[p]['prophetkv']['r']:.2f}" for p in PS]
        self.assertEqual(cbr, ["1.49", "1.57", "1.67", "1.86", "4.01"])
        self.assertEqual(pkr, ["1.59", "1.68", "1.82", "2.07", "5.10"])
        self.assertIn(
            f"Across p the auto R* is {cbr[0]} \u2192 {cbr[1]} \u2192 {cbr[2]} \u2192 {cbr[3]} \u2192 {cbr[4]} "
            f"(CacheBlend) and {pkr[0]} \u2192 {pkr[1]} \u2192 {pkr[2]} \u2192 {pkr[3]} \u2192 {pkr[4]} (ProphetKV): "
            "one chunk prefill (about 141 ms) is paid back within about two queries up to p = 0.2 (the "
            f"largest R* there is {pkr[3]}, ProphetKV at p = 0.2) and within about 4\u20135 queries at "
            f"p = 0.5 ({cbr[4]} CacheBlend / {pkr[4]} ProphetKV).", norm)
        # the "about two" / "about 4-5" bounds against the R* values themselves
        self.assertEqual((cbr[3], pkr[3], cbr[4], pkr[4]), ("1.86", "2.07", "4.01", "5.10"))
        self.assertLess(float(pkr[3]), 2.5)
        self.assertLess(float(pkr[4]), 5.5)
        # the unrounded-values note in the Limits bullet
        r_a, r_c = auto["0.02"]["prophetkv"]["r"], ref["0.02"]["prophetkv"]["r"]
        self.assertEqual((f"{r_a:.4f}", f"{r_c:.4f}"), ("1.5888", "1.6616"))
        pct_exact = (r_a / r_c - 1) * 100
        pct_disp = (1.59 / 1.66 - 1) * 100
        self.assertEqual((f"{pct_exact:.2f}", f"{pct_disp:.1f}"), ("-4.38", "-4.2"))
        self.assertIn(
            f"R* values, differences, SEs and percentages are computed from the stored summary means and the "
            f"per-sample standard errors (unrounded), so a quoted value can differ from the one the displayed "
            f"2-dp operands give (e.g. the {sgn(pct_exact, 1)} % for ProphetKV at p = 0.02 is {r_a:.4f} / "
            f"{r_c:.4f} \u2212 1, {sgn(pct_exact)} %, while the displayed 1.59 / 1.66 give {sgn(pct_disp, 1)} %).",
            norm)
        m02, m05 = auto["0.02"], auto["0.5"]
        self.assertIn(
            f"is lower at every p: {m02['cacheblend']['med']:.2f} / {m02['prophetkv']['med']:.2f} at p = 0.02, rising "
            f"to {m05['cacheblend']['med']:.2f} / {m05['prophetkv']['med']:.2f} at p = 0.5 (CacheBlend / ProphetKV).",
            norm)
        meds = [_load(f"timing_0.5b_n1_p{p}_auto_normal.json")["summary"]["chunks"]["median_ms"] for p in PS]
        self.assertEqual((f"{min(meds):.1f}", f"{max(meds):.1f}"), ("138.0", "139.2"))
        self.assertIn(
            f"median {min(meds):.1f}\u2013{max(meds):.1f} ms against mean {min(chunks):.1f}\u2013{max(chunks):.1f} ms "
            "over the five runs.", norm)
        self.assertEqual([f"{prior[p]['cacheblend']['r']:.2f}" for p in PR], ["1.68", "1.83", "3.79"])
        self.assertEqual([f"{prior[p]['prophetkv']['r']:.2f}" for p in PR], ["1.82", "2.06", "5.31"])
        self.assertEqual([f"{auto[p]['cacheblend']['r']:.2f}" for p in PR], ["1.67", "1.86", "4.01"])
        self.assertEqual([f"{auto[p]['prophetkv']['r']:.2f}" for p in PR], ["1.82", "2.07", "5.10"])
        self.assertIn("R* 1.68 / 1.82 at p = 0.1, 1.83 / 2.06 at p = 0.2 and 3.79 / 5.31 at p = 0.5.", norm)
        for p in PR:
            self.assertLess(abs(amp[p]["cacheblend"]["t"]), 1.0)
            self.assertLess(abs(amp[p]["prophetkv"]["t"]), 1.0)
            c, q = amp[p]["cacheblend"], amp[p]["prophetkv"]
            tc, tq = sgn(c["t"]), sgn(q["t"])
            piece = (f"{sg(c['diff'], 3)} \u00b1 {c['se']:.3f} (t {tc}) / {sg(q['diff'], 3)} \u00b1 "
                     f"{q['se']:.3f} (t {tq})")
            self.assertIn(piece, norm, p)
        self.assertIn("all within one SE of zero.", norm)
        q05, q1 = prd["0.05"], prd["0.1"]
        r36 = [d["summary"]["full"]["mean_ms"] for p in ("0.05", "0.1")
               for d in (_load(f"timing_0.5b_n1_p{p}_auto.json"),
                         _load(f"timing_0.5b_n1_p{p}_default_attn.json"))]
        self.assertEqual((f"{min(r36):.2f}", f"{max(r36):.2f}"), ("155.62", "156.64"))
        self.assertIn(
            "Round-43 same-session pairs at the other two p (round 36, a loaded session: full prefill "
            "155.62\u2013156.64 ms against the normal-speed 113.49\u2013114.53 ms here; the two runs of each "
            "pair share that session):", norm)
        t05c, t05p = sgn(q05["cacheblend"]["t"]), sgn(q05["prophetkv"]["t"])
        self.assertIn(
            f"at p = 0.05 default \u2212 cuDNN is {sg(q05['cacheblend']['diff'], 3)} \u00b1 {q05['cacheblend']['se']:.3f} "
            f"(t {t05c}) / {sg(q05['prophetkv']['diff'], 3)} \u00b1 {q05['prophetkv']['se']:.3f} (t {t05p})", norm)
        self.assertIn(
            f"(cuDNN in auto) {sg(q1['cacheblend']['diff'], 3)} \u00b1 {q1['cacheblend']['se']:.3f} "
            f"(t {q1['cacheblend']['t']:.2f}) / {sg(q1['prophetkv']['diff'], 3)} \u00b1 {q1['prophetkv']['se']:.3f} "
            f"(t {q1['prophetkv']['t']:.2f}).", norm)

        # headline
        self.assertIn(
            "Break-even query count R* of the 0.5B row-adaptive `auto` path at normal speed: the default kernel at "
            "p = 0.02 lowers R* by 0.06\u20130.07 queries against the same night's forced-cuDNN session, as the "
            "round-43 same-session pair said, and the cuDNN points agree with the stored pre-switch cuDNN rows", norm)

        # README sentence
        self.assertIn(
            "In break-even terms (`bench/rstar_auto.py`, `rstar_auto_0.5b.json`: R* = chunks / (full \u2212 mode) from "
            "the summary means, SE by the delta method), the auto sweep's R* is 1.49 \u2192 1.57 \u2192 1.67 \u2192 "
            "1.86 \u2192 4.01 (CacheBlend) and 1.59 \u2192 1.68 \u2192 1.82 \u2192 2.07 \u2192 5.10 (ProphetKV) across "
            "p = 0.02 \u2192 0.5; at p = 0.02 the default kernel lowers R* by 0.06 \u00b1 0.02 / 0.07 \u00b1 0.02 "
            "queries against the same night's forced-cuDNN session (the round-43 same-session pair gave \u22120.061 / "
            "\u22120.074), while at the cuDNN points p = 0.2 and 0.5 the same-p differences (+0.02 / +0.01 and +0.19 / "
            "\u22120.02) are not resolved.", readme)

    def test_base_slope_match_findings(self):
        """The non-attention base at normal speed measured from the
        same-session breakdowns: base_slope.json recomputed from the stored
        breakdown, timing and sweep files; the FINDINGS tables, composition,
        measured-vs-inferred and README sentence."""
        import statistics
        from bench.base_slope import SERIES, build, top_p_count
        res = _load("base_slope.json")
        self.assertEqual(build(RES), res)
        self.assertEqual(res["tool"], "bench/base_slope.py")
        self.assertEqual(res["ranges"], {"low": [0.02, 0.2], "high": [0.2, 0.5]})
        text = (ROOT / "docs" / "FINDINGS.md").read_text()
        norm = " ".join(text.split())
        readme = " ".join((ROOT / "README.md").read_text().split())

        def um(x):
            return x.replace("-", "\u2212")

        def sg(x, nd=2):
            return um(f"{x:+.{nd}f}")

        def sem(xs):
            return statistics.stdev(xs) / math.sqrt(len(xs))

        ranges = {"low": (0.02, 0.2), "high": (0.2, 0.5)}
        rules = ("cacheblend", "prophetkv")
        labels = {"0.5B cuDNN": "0.5B cuDNN", "0.5B auto": "0.5B `auto`",
                  "1.5B cuDNN": "1.5B cuDNN", "3B cuDNN": "3B cuDNN"}
        decomp = _load("slope_decomp.json")["models"]
        R = {}
        for name, cfg in SERIES.items():
            bd = {p: _load(f"stage2_breakdown_{cfg['tag']}_example0_p{p:g}_{cfg['suffix']}.json")
                  for p in cfg["ps"]}
            for p in cfg["ps"]:
                d = bd[p]
                self.assertEqual((d["model"], d["masked_attention"], d["warmups"], d["repeats"],
                                  d["index"], d["n_layers"]),
                                 (cfg["model"], cfg["masked_attention"], 2, 20, 0, cfg["layers"]))
                self.assertTrue(d["replica_logits_equal"])
                self.assertEqual(d["replica_max_abs_diff"], 0.0)
                self.assertEqual(d["n_selected"], top_p_count(6005, p))
            tm = {p: _load(f"timing_{cfg['tag']}_n1_p{p:g}_{cfg['suffix']}.json") for p in cfg["ps"]}
            sweep = [_load(f"timing_{cfg['tag']}_n1_p{p:g}.json")["summary"]["full"]["mean_ms"]
                     for p in (0.02, 0.05, 0.1, 0.2, 0.3, 0.5)]
            mean_full = sum(sweep) / 6
            L = cfg["layers"]
            rows_price = {"cacheblend": (L - 1) * 1000.0 / (L * 6050) * mean_full,
                          "prophetkv": L * 1000.0 / (L * 6050) * mean_full}
            n = {p: top_p_count(6005, p) for p in cfg["ps"]}
            dn = {k: (n[b] - n[a]) / 1000.0 for k, (a, b) in ranges.items()}
            base = {p: [r_ - a_ for r_, a_ in zip(bd[p]["replica_total_samples_ms"],
                                                 bd[p]["samples_ms"]["attention"])] for p in cfg["ps"]}

            def mean(p, k, bd=bd):
                if k == "base":
                    return bd[p]["replica_total"]["mean_ms"] - bd[p]["summary"]["attention"]["mean_ms"]
                if k == "replica_total":
                    return bd[p]["replica_total"]["mean_ms"]
                return bd[p]["summary"][k]["mean_ms"]

            def median(p, k, bd=bd):
                if k == "base":
                    return bd[p]["replica_total"]["median_ms"] - bd[p]["summary"]["attention"]["median_ms"]
                return bd[p]["replica_total"]["median_ms"]

            def samp(p, k, bd=bd, base=base):
                if k == "base":
                    return base[p]
                if k == "replica_total":
                    return bd[p]["replica_total_samples_ms"]
                return bd[p]["samples_ms"][k]

            sl = {k: {key: (mean(b_, key) - mean(a_, key)) / dn[k]
                      for key in ("base", "replica_total", "attention", "mlp", "qkv_rope", "o_proj")}
                  for k, (a_, b_) in ranges.items()}
            sl["low"]["base"] = (mean(0.2, "base") - mean(0.02, "base")) / dn["low"]
            sl["high"]["base"] = (mean(0.5, "base") - mean(0.2, "base")) / dn["high"]
            se = {k: math.sqrt(sem(base[a_]) ** 2 + sem(base[b_]) ** 2) / dn[k]
                  for k, (a_, b_) in ranges.items()}
            j = sl["high"]["base"] - sl["low"]["base"]
            jse = math.sqrt((sem(base[0.02]) / dn["low"]) ** 2
                            + (sem(base[0.2]) * (1 / dn["low"] + 1 / dn["high"])) ** 2
                            + (sem(base[0.5]) / dn["high"]) ** 2)
            rsl = {k: (mean(b_, "replica_total") - mean(a_, "replica_total")) / dn[k]
                   for k, (a_, b_) in ranges.items()}
            rj = rsl["high"] - rsl["low"]
            rjse = math.sqrt((sem(bd[0.02]["replica_total_samples_ms"]) / dn["low"]) ** 2
                             + (sem(bd[0.2]["replica_total_samples_ms"]) * (1 / dn["low"] + 1 / dn["high"])) ** 2
                             + (sem(bd[0.5]["replica_total_samples_ms"]) / dn["high"]) ** 2)
            asl = {k: (mean(b_, "attention") - mean(a_, "attention")) / dn[k]
                   for k, (a_, b_) in ranges.items()}
            aj = asl["high"] - asl["low"]
            ajse = math.sqrt((sem(bd[0.02]["samples_ms"]["attention"]) / dn["low"]) ** 2
                             + (sem(bd[0.2]["samples_ms"]["attention"]) * (1 / dn["low"] + 1 / dn["high"])) ** 2
                             + (sem(bd[0.5]["samples_ms"]["attention"]) / dn["high"]) ** 2)
            med_j = ((median(0.5, "base") - median(0.2, "base")) / dn["high"]
                     - (median(0.2, "base") - median(0.02, "base")) / dn["low"])
            s = res["series"][name]
            self.assertEqual((f"{s['mean_full_ms']:.2f}", f"{s['timing_full_ms_range'][0]:.2f}",
                              f"{s['timing_full_ms_range'][1]:.2f}"),
                             (f"{mean_full:.2f}", f"{min(tm[p]['summary']['full']['mean_ms'] for p in cfg['ps']):.2f}",
                              f"{max(tm[p]['summary']['full']['mean_ms'] for p in cfg['ps']):.2f}"))
            self.assertEqual(s["rows_price_ms_per_1000"],
                             {r: round(rows_price[r], 2) for r in rules})
            for k in ("low", "high"):
                for key in ("base", "replica_total", "attention", "mlp", "qkv_rope", "o_proj"):
                    self.assertEqual(f"{s['slopes'][k][key]:.2f}", f"{sl[k][key]:.2f}", (name, k, key))
            self.assertEqual(f"{s['slope_se']['low']['base']:.2f}", f"{se['low']:.2f}")
            self.assertEqual(f"{s['slope_se']['high']['base']:.2f}", f"{se['high']:.2f}")
            self.assertEqual(f"{s['jumps_high_minus_low']['base']:.2f}", f"{j:.2f}")
            self.assertEqual(f"{s['jump_se']['base']:.2f}", f"{jse:.2f}")
            self.assertEqual(f"{s['median_jumps_high_minus_low']['base']:.2f}", f"{med_j:.2f}")
            R[name] = dict(sl=sl, se=se, j=j, jse=jse, rj=rj, rjse=rjse, aj=aj, ajse=ajse, med_j=med_j,
                           rows_price=rows_price, mean_full=mean_full, bd=bd, tm=tm, base=base,
                           dn=dn, mean=mean)

        # table 1: base slopes, jumps, shares and ratios
        for name, w in R.items():
            sl, se = w["sl"], w["se"]
            bor = {k: sl[k]["base"] / sl[k]["replica_total"] for k in ("low", "high")}
            br = {k: {r: sl[k]["base"] / w["rows_price"][r] for r in rules} for k in ("low", "high")}
            row = (f"| {labels[name]} | {sl['low']['base']:.2f} \u00b1 {se['low']:.2f} | "
                   f"{sl['high']['base']:.2f} \u00b1 {se['high']:.2f} | {sg(w['j'])} \u00b1 {w['jse']:.2f} | "
                   f"{sg(w['rj'])} \u00b1 {w['rjse']:.2f} | {bor['low']:.2f} / {bor['high']:.2f} | "
                   f"{br['low']['cacheblend']:.3f} / {br['low']['prophetkv']:.3f} | "
                   f"{br['high']['cacheblend']:.3f} / {br['high']['prophetkv']:.3f} |")
            self.assertEqual(text.count(row), 1, row)
            self.assertEqual(f"{sl['low']['base']:.2f}", f"{res['series'][name]['slopes']['low']['base']:.2f}")
        self.assertEqual(text.count("| 0.5B `auto` | 12.53 \u00b1 0.26 | 13.64 \u00b1 0.37 | +1.11 \u00b1 0.53 | "
                                    "+4.73 \u00b1 0.96 | 0.70 / 0.60 | 0.692 / 0.663 | 0.753 / 0.721 |"), 1)

        # table 2: measured against the inferred base of slope_decomp.json
        for name, label in (("0.5B cuDNN", "0.5B"), ("1.5B cuDNN", "1.5B"), ("3B cuDNN", "3B")):
            w = R[name]
            inf = decomp[label]["base"]
            mi = {k: {r: w["sl"][k]["base"] - inf[k][r] for r in rules} for k in ("low", "high")}
            row = (f"| {label} cuDNN | {inf['low']['cacheblend']:.2f} / {inf['low']['prophetkv']:.2f} | "
                   f"{sg(mi['low']['cacheblend'])} / {sg(mi['low']['prophetkv'])} | "
                   f"{inf['high']['cacheblend']:.2f} / {inf['high']['prophetkv']:.2f} | "
                   f"{sg(mi['high']['cacheblend'])} / {sg(mi['high']['prophetkv'])} |")
            self.assertEqual(text.count(row), 1, row)
            self.assertEqual(res["series"][name]["inferred"]["base"], inf)

        # composition paragraph
        def pair(name, key):
            return f"{R[name]['sl']['low'][key]:.2f} / {R[name]['sl']['high'][key]:.2f} " \
                   f"({R[name]['sl']['low'][key] / R[name]['sl']['low']['base'] * 100:.0f} % / " \
                   f"{R[name]['sl']['high'][key] / R[name]['sl']['high']['base'] * 100:.0f} %)"

        self.assertIn(
            f"MLP {pair('0.5B cuDNN', 'mlp')}, q/k/v + RoPE {pair('0.5B cuDNN', 'qkv_rope')}, o_proj "
            f"{pair('0.5B cuDNN', 'o_proj')} at 0.5B cuDNN; {pair('0.5B auto', 'mlp')}, {pair('0.5B auto', 'qkv_rope')}, "
            f"{pair('0.5B auto', 'o_proj')} at 0.5B `auto`; {pair('1.5B cuDNN', 'mlp')}, "
            f"{pair('1.5B cuDNN', 'qkv_rope')}, {pair('1.5B cuDNN', 'o_proj')} at 1.5B; {pair('3B cuDNN', 'mlp')}, "
            f"{pair('3B cuDNN', 'qkv_rope')}, {pair('3B cuDNN', 'o_proj')} at 3B.", norm)
        rest_vals = {}
        rest_shares = {}
        for name, cfg in SERIES.items():
            w = R[name]
            for k, (a_, b_) in ranges.items():
                d_ = w["dn"][k]
                rr = sum((w["mean"](b_, st) - w["mean"](a_, st)) / d_ for st in ("setup", "kv_scatter", "lm_head"))
                rest_vals[name, k] = rr
                rest_shares[name, k] = rr / w["sl"][k]["base"]
        rmin, rmax = min(rest_vals.values()), max(rest_vals.values())
        self.assertEqual((f"{rmin:.2f}", f"{rmax:.2f}", f"{max(rest_shares.values()) * 100:.0f}"),
                         ("0.08", "0.26", "2"))
        self.assertIn(f"Setup, KV scatter and lm_head together are {rmin:.2f}\u2013{rmax:.2f} ms/1k "
                      f"({max(rest_shares.values()) * 100:.0f} % or less; the sum of the unrounded stage slopes).",
                      norm)
        # heading, method sentence, bullet 3 and the 0.02 ms sample-sum bound
        self.assertIn(
            "The non-attention base of the Stage II slope at normal speed, measured directly from the "
            "same-session breakdowns: 0.66\u20130.84 of the rows price in all sixteen cells, a rise of 6.7\u20139.2 % "
            "across the ranges in three of the four series, and no base change resolved between the kernel-switch "
            "series except a 0.07 ms lower p = 0.02 point under `auto`", norm)
        from decimal import Decimal
        worst = Decimal(0)
        for name_, cfg_ in SERIES.items():
            bd_ = R[name_]["bd"]
            for p_ in cfg_["ps"]:
                for i_ in range(20):
                    tot = sum(Decimal(str(bd_[p_]["samples_ms"][st][i_])) for st in
                              ("setup", "qkv_rope", "kv_scatter", "attention", "o_proj", "mlp", "lm_head"))
                    worst = max(worst, abs(tot - Decimal(str(bd_[p_]["replica_total_samples_ms"][i_]))))
        self.assertEqual(str(worst), "0.02")
        self.assertIn(
            "the base is `replica_total` minus the `attention` segment. The point values (per point, slopes, "
            "jumps) are differences of the stored summary means (`replica_total.mean_ms \u2212 attention.mean_ms`); "
            "the SEs come from the per-repeat differences of the two stored 2-dp sample lists (replica sample minus "
            "attention sample; the seven stage-segment samples sum to within 0.02 ms of the replica sample in "
            "these files).", norm)
        order_t = ("0.5B cuDNN", "0.5B auto", "1.5B cuDNN", "3B cuDNN")
        def tt(name_):
            return um(f"{R[name_]['j'] / R[name_]['jse']:.2f}")
        self.assertIn(
            f"The base rises much less than attention. Its high-minus-low jump is {sg(R['0.5B cuDNN']['j'])} "
            f"\u00b1 {R['0.5B cuDNN']['jse']:.2f} (t {tt('0.5B cuDNN')}) ms/1k at 0.5B cuDNN, "
            f"{sg(R['0.5B auto']['j'])} \u00b1 {R['0.5B auto']['jse']:.2f} (t {tt('0.5B auto')}) at 0.5B `auto`, "
            f"{sg(R['1.5B cuDNN']['j'])} \u00b1 {R['1.5B cuDNN']['jse']:.2f} (t {tt('1.5B cuDNN')}) at 1.5B and "
            f"{sg(R['3B cuDNN']['j'])} \u00b1 {R['3B cuDNN']['jse']:.2f} (t {tt('3B cuDNN')}, not resolved) at 3B "
            "\u2014 14 %, 23 % and 28 % of the replica-total jump at 0.5B cuDNN, 0.5B `auto` and 1.5B (the "
            "attention jump is the rest: +6.97 \u00b1 0.42, +3.62 \u00b1 0.43, +7.07 \u00b1 0.46).", norm)
        def lr(name_):
            cfg_ = SERIES[name_]
            bd_, tm_ = R[name_]["bd"], R[name_]["tm"]
            v0 = [bd_[p_]["loadavg"][0] for p_ in cfg_["ps"]] + [tm_[p_]["loadavg"][0] for p_ in cfg_["ps"]]
            vall = [v for p_ in cfg_["ps"] for v in bd_[p_]["loadavg"] + tm_[p_]["loadavg"]]
            return f"{min(v0):.2f}\u2013{max(v0):.2f}", f"{max(vall):.2f}"
        self.assertEqual([lr(n_) for n_ in order_t],
                         [("4.46\u20134.95", "6.24"), ("5.11\u20136.23", "6.65"),
                          ("4.95\u20136.11", "6.16"), ("5.26\u20136.11", "6.11")])
        self.assertIn(
            "full prefill 113.22\u2013113.97 ms, stored 1-minute load average 4.46\u20134.95 = loadavg[0], arrays "
            "to 6.24), 0.5B `auto` (05:01\u201305:03, 113.49\u2013114.53 ms, 5.11\u20136.23, arrays to 6.65), 1.5B "
            "cuDNN (03:58\u201303:59, 325.32\u2013327.14 ms, 4.95\u20136.11, arrays to 6.16) and 3B cuDNN "
            "(03:16\u201303:19, 657.27\u2013664.22 ms, 5.26\u20136.11, arrays to 6.11).", norm)
        # adjacent-point base slopes of the 0.5B auto series
        wa = R["0.5B auto"]
        ps = SERIES["0.5B auto"]["ps"]
        loc = []
        for a_, b_ in zip(ps, ps[1:]):
            dloc = (top_p_count(6005, b_) - top_p_count(6005, a_)) / 1000.0
            v = (wa["mean"](b_, "base") - wa["mean"](a_, "base")) / dloc
            vse = math.sqrt(sem(wa["base"][a_]) ** 2 + sem(wa["base"][b_]) ** 2) / dloc
            loc.append((v, vse))
        self.assertEqual([f"{v:.2f}" for v, _ in loc], ["11.89", "11.67", "13.14", "13.64"])
        self.assertIn(
            "The adjacent-point base slopes of the 0.5B `auto` series are " + ", ".join(
                f"{v:.2f} \u00b1 {s_:.2f}" for v, s_ in loc[:3]) + f" and {loc[3][0]:.2f} \u00b1 {loc[3][1]:.2f} "
            "ms/1k at p = 0.02 \u2192 0.05, 0.05 \u2192 0.1, 0.1 \u2192 0.2 and 0.2 \u2192 0.5.", norm)

        # reading bullet 1: ranges of base / rows price and rows price / base
        allv = [R[n]["sl"][k]["base"] / R[n]["rows_price"][r] for n in R for k in ("low", "high") for r in rules]
        cud = [R[n]["sl"][k]["base"] / R[n]["rows_price"][r] for n in R if "cuDNN" in n
               for k in ("low", "high") for r in rules]
        aut = [R[n]["sl"][k]["base"] / R[n]["rows_price"][r] for n in R if "auto" in n
               for k in ("low", "high") for r in rules]
        rob = [R[n]["rows_price"][r] / R[n]["sl"][k]["base"] for n in R for k in ("low", "high") for r in rules]
        self.assertEqual((f"{min(allv):.3f}", f"{max(allv):.3f}", f"{min(cud):.3f}", f"{max(cud):.3f}",
                          f"{min(aut):.3f}", f"{max(aut):.3f}", f"{min(rob):.2f}", f"{max(rob):.2f}"),
                         ("0.658", "0.835", "0.658", "0.835", "0.663", "0.753", "1.20", "1.52"))
        def rob_of(prefix):
            v = [R[n]["rows_price"][r] / R[n]["sl"][k]["base"] for n in R if n.startswith(prefix)
                 for k in ("low", "high") for r in rules]
            return f"{min(v):.2f}\u2013{max(v):.2f}\u00d7"
        self.assertEqual((rob_of("0.5B"), rob_of("1.5B"), rob_of("3B")),
                         ("1.33\u20131.52\u00d7", "1.20\u20131.32\u00d7", "1.22\u20131.26\u00d7"))
        self.assertIn(
            f"Measured directly, the non-attention base is {min(allv):.3f}\u2013{max(allv):.3f} of the rows price "
            f"in all sixteen cells (four series \u00d7 two ranges \u00d7 two rows-price rules; the 12 forced-cuDNN "
            f"cells {min(cud):.3f}\u2013{max(cud):.3f}, the four `auto` cells {min(aut):.3f}\u2013{max(aut):.3f}): "
            f"the rows price overstates the measured base by {min(rob):.2f}\u2013{max(rob):.2f}\u00d7 (0.5B "
            f"{rob_of('0.5B')}, 1.5B {rob_of('1.5B')}, 3B {rob_of('3B')}).", norm)

        # reading bullet 2: jumps, t values, shares, medians
        order = ("0.5B cuDNN", "0.5B auto", "1.5B cuDNN", "3B cuDNN")
        ts = {n: R[n]["j"] / R[n]["jse"] for n in order}
        self.assertEqual([f"{ts[n]:.2f}" for n in order], ["2.21", "2.08", "2.84", "-0.25"])
        self.assertIn(
            f"Its high-minus-low jump is {sg(R['0.5B cuDNN']['j'])} \u00b1 {R['0.5B cuDNN']['jse']:.2f} (t 2.21) "
            f"ms/1k at 0.5B cuDNN, {sg(R['0.5B auto']['j'])} \u00b1 {R['0.5B auto']['jse']:.2f} (t 2.08) at 0.5B "
            f"`auto`, {sg(R['1.5B cuDNN']['j'])} \u00b1 {R['1.5B cuDNN']['jse']:.2f} (t 2.84) at 1.5B and "
            f"{sg(R['3B cuDNN']['j'])} \u00b1 {R['3B cuDNN']['jse']:.2f} (t \u22120.25, not resolved) at 3B \u2014 "
            f"{R['0.5B cuDNN']['j'] / R['0.5B cuDNN']['rj'] * 100:.0f} %, {R['0.5B auto']['j'] / R['0.5B auto']['rj'] * 100:.0f} % "
            f"and {R['1.5B cuDNN']['j'] / R['1.5B cuDNN']['rj'] * 100:.0f} % of the replica-total jump at 0.5B cuDNN, "
            f"0.5B `auto` and 1.5B (the attention jump is the rest: {sg(R['0.5B cuDNN']['aj'])} \u00b1 "
            f"{R['0.5B cuDNN']['ajse']:.2f}, {sg(R['0.5B auto']['aj'])} \u00b1 {R['0.5B auto']['ajse']:.2f}, "
            f"{sg(R['1.5B cuDNN']['aj'])} \u00b1 {R['1.5B cuDNN']['ajse']:.2f}).", norm)
        rel = {n: R[n]["j"] / R[n]["sl"]["low"]["base"] * 100 for n in order}
        self.assertEqual([f"{rel[n]:.1f}" for n in order[:3]], ["9.2", "8.9", "6.7"])
        self.assertIn(
            f"In relative terms the base rises {rel['0.5B cuDNN']:.1f} % (0.5B cuDNN), {rel['0.5B auto']:.1f} % "
            f"(0.5B `auto`) and {rel['1.5B cuDNN']:.1f} % (1.5B) from its low-range slope; the per-repeat median "
            f"jumps are " + " / ".join(sg(R[n]["med_j"]) for n in order) + " ms/1k (0.5B cuDNN / 0.5B `auto` / "
            "1.5B / 3B).", norm)
        self.assertEqual(" / ".join(sg(R[n]["med_j"]) for n in order), "+1.70 / +1.32 / +2.67 / +2.92")

        # reading bullet 4: the kernel switch and the base (with SEs)
        cu, au = R["0.5B cuDNN"], R["0.5B auto"]
        pts = {}
        for p in (0.02, 0.2, 0.5):
            b_c = cu["mean"](p, "base")
            b_a = au["mean"](p, "base")
            se_p = math.sqrt(sem(au["base"][p]) ** 2 + sem(cu["base"][p]) ** 2)
            d_p = b_a - b_c
            sp = res["same_p_auto_minus_cudnn"][f"{p:g}"]
            self.assertEqual((f"{d_p:+.2f}", f"{se_p:.2f}", f"{d_p / se_p:+.2f}"),
                             (f"{sp['base_ms']:+.2f}", f"{sp['base_se_ms']:.2f}", f"{sp['base_t']:+.2f}"), p)
            pts[p] = (b_a, b_c, d_p, se_p,
                      au["mean"](p, "replica_total") - cu["mean"](p, "replica_total"),
                      au["mean"](p, "attention") - cu["mean"](p, "attention"))
        sd_base = res["auto_minus_cudnn_base"]
        sl_d = {}
        for k_ in ("low", "high"):
            v = au["sl"][k_]["base"] - cu["sl"][k_]["base"]
            se_k = math.sqrt(au["se"][k_] ** 2 + cu["se"][k_] ** 2)
            self.assertEqual((f"{sd_base[k_]['diff']:+.2f}", f"{sd_base[k_]['se']:.2f}",
                              f"{sd_base[k_]['t']:+.2f}"), (f"{v:+.2f}", f"{se_k:.2f}", f"{v / se_k:+.2f}"), k_)
            sl_d[k_] = (v, se_k)
        vj = au["j"] - cu["j"]
        sej = math.sqrt(au["jse"] ** 2 + cu["jse"] ** 2)
        self.assertEqual((f"{sd_base['jump']['diff']:+.2f}", f"{sd_base['jump']['se']:.2f}",
                          f"{sd_base['jump']['t']:+.2f}"), (f"{vj:+.2f}", f"{sej:.2f}", f"{vj / sej:+.2f}"))
        self.assertEqual((sl_d["low"], sl_d["high"], vj, sej),
                         ((R["0.5B auto"]["sl"]["low"]["base"] - R["0.5B cuDNN"]["sl"]["low"]["base"],
                           math.sqrt(R["0.5B auto"]["se"]["low"] ** 2 + R["0.5B cuDNN"]["se"]["low"] ** 2)),
                          (R["0.5B auto"]["sl"]["high"]["base"] - R["0.5B cuDNN"]["sl"]["high"]["base"],
                           math.sqrt(R["0.5B auto"]["se"]["high"] ** 2 + R["0.5B cuDNN"]["se"]["high"] ** 2)),
                          R["0.5B auto"]["j"] - R["0.5B cuDNN"]["j"],
                          math.sqrt(R["0.5B auto"]["jse"] ** 2 + R["0.5B cuDNN"]["jse"] ** 2)))
        att_share = pts[0.02][5] / pts[0.02][4] * 100
        self.assertEqual(f"{att_share:.0f}", "98")
        base_pct = abs(pts[0.02][2]) / pts[0.02][1] * 100
        self.assertEqual(f"{base_pct:.1f}", "1.2")
        self.assertIn(
            f"The kernel switch and the base: comparing the `auto` and cuDNN 0.5B series at the same p (different "
            f"sessions: 03:57 against 05:01), the base is {abs(pts[0.02][2]):.2f} ms lower under `auto` at p = 0.02 "
            f"({pts[0.02][0]:.2f} against {pts[0.02][1]:.2f} ms; {sg(pts[0.02][2])} \u00b1 {pts[0.02][3]:.2f} ms, "
            f"t {um(f'{pts[0.02][2] / pts[0.02][3]:.2f}')}, about {base_pct:.1f} % of the base) and differs by "
            f"{sg(pts[0.2][2])} \u00b1 {pts[0.2][3]:.2f} ms at p = 0.2 ({pts[0.2][0]:.2f} against {pts[0.2][1]:.2f}) "
            f"and {sg(pts[0.5][2])} \u00b1 {pts[0.5][3]:.2f} ms at p = 0.5 ({pts[0.5][0]:.2f} against "
            f"{pts[0.5][1]:.2f}), neither resolved. The base slopes differ by {sg(sl_d['low'][0], 3)} \u00b1 "
            f"{sl_d['low'][1]:.3f} ms/1k (low: {au['sl']['low']['base']:.3f} against {cu['sl']['low']['base']:.3f}, "
            f"unrounded) and {sg(sl_d['high'][0], 3)} \u00b1 {sl_d['high'][1]:.3f} (high: "
            f"{au['sl']['high']['base']:.3f} against {cu['sl']['high']['base']:.3f}) and the base jumps by "
            f"{sg(vj, 3)} \u00b1 {sej:.3f} ms/1k: no base-slope or base-jump change is resolved there "
            f"(\"no change is resolved\" is "
            f"the claim, not equality). The replica totals differ by {sg(pts[0.02][4])} / {sg(pts[0.2][4])} / "
            f"{sg(pts[0.5][4])} ms at the same p, so the p = 0.02 replica-total difference is almost all attention "
            f"({sg(pts[0.02][5])} ms, {att_share:.0f} %); the whole-call timing pairs of the normal-speed low-p "
            f"kernel section above give the same sign and size for the whole call at p = 0.02 (\u22123.46 / "
            f"\u22123.70 ms default minus cuDNN): the whole call is not unchanged at the low shapes.", norm)

        # reading bullet 5: measured vs inferred, probe marginal and the worked example
        diffs = [R[n]["sl"][k]["base"] - decomp[lab]["base"][k][r] for n, lab in
                 (("0.5B cuDNN", "0.5B"), ("1.5B cuDNN", "1.5B"), ("3B cuDNN", "3B"))
                 for k in ("low", "high") for r in rules]
        self.assertEqual((f"{min(diffs):.2f}", f"{max(diffs):.2f}"), ("-10.38", "-0.52"))
        marg = [decomp[lab]["probe_attention"]["marginal_ms_per_1000"][k][r] for lab in ("0.5B", "1.5B", "3B")
                for k in ("low", "high") for r in rules]
        self.assertEqual((f"{min(marg):.2f}", f"{max(marg):.2f}"), ("0.64", "29.78"))
        att_minus = [R[n]["sl"][k]["attention"] - decomp[lab]["probe_attention"]["marginal_ms_per_1000"][k][r]
                     for n, lab in (("0.5B cuDNN", "0.5B"), ("1.5B cuDNN", "1.5B"), ("3B cuDNN", "3B"))
                     for k in ("low", "high") for r in rules]
        self.assertEqual((f"{min(att_minus):.2f}", f"{max(att_minus):.2f}"), ("1.26", "5.65"))
        self.assertIn(
            f"Against the inferred base: the directly measured base is lower than the `slope_decomp.py` inferred "
            f"base in all twelve cells, by {sg(max(diffs))} to {sg(min(diffs))} ms/1k. The inferred base subtracts "
            f"the probe's bare-op marginal ({min(marg):.2f}\u2013{max(marg):.2f} ms/1k) from the whole-call "
            f"normal-sweep slope; the breakdown attention segment it should remove is larger than that marginal in "
            f"every cell (by {min(att_minus):.2f}\u2013{max(att_minus):.2f} ms/1k), less the small "
            "timing-minus-breakdown slope difference.", norm)
        ex = decomp["0.5B"]
        ts_cb = ex["timing"]["slopes"]["low"]["cacheblend"]
        pm_cb = ex["probe_attention"]["marginal_ms_per_1000"]["low"]["cacheblend"]
        inf_cb = ex["base"]["low"]["cacheblend"]
        rep_cb = cu["sl"]["low"]["replica_total"]
        att_cb = cu["sl"]["low"]["attention"]
        base_cb = cu["sl"]["low"]["base"]
        self.assertEqual((f"{ts_cb:.2f}", f"{pm_cb:.2f}", f"{inf_cb:.2f}", f"{rep_cb:.2f}", f"{att_cb:.2f}",
                          f"{base_cb:.2f}", f"{inf_cb - base_cb:.2f}"), ("13.60", "0.64", "12.96", "14.46", "2.02",
                                                                        "12.44", "0.52"))
        self.assertIn(
            f"For example at 0.5B CacheBlend low: inferred {inf_cb:.2f} = timing slope {ts_cb:.2f} \u2212 probe "
            f"marginal {pm_cb:.2f}; measured {base_cb:.2f} = replica slope {rep_cb:.2f} \u2212 attention segment "
            f"{att_cb:.2f}; the {inf_cb - base_cb:.2f} gap is ({att_cb:.2f} \u2212 {pm_cb:.2f}) + ({ts_cb:.2f} "
            f"\u2212 {rep_cb:.2f}).", norm)
        inf_ratio = [v for lab in ("0.5B", "1.5B", "3B") for k in ("low", "high") for v in
                     decomp[lab]["base_over_rows_price"][k].values()]
        self.assertEqual((f"{min(inf_ratio):.2f}", f"{max(inf_ratio):.2f}", f"{min(allv):.2f}", f"{max(allv):.2f}"),
                         ("0.72", "0.90", "0.66", "0.84"))
        self.assertIn(
            "The 0.72\u20130.90 figures of that accounting are therefore an upper bound on the base; the measured "
            "range is 0.66\u20130.84.", norm)

        # README sentence
        self.assertIn(
            "Measured directly in the same-session breakdowns (`bench/base_slope.py`, `base_slope.json`: replica "
            "total minus the attention segment), the non-attention base is 0.66\u20130.84 of the rows price in all "
            f"sixteen cells \u2014 0.5B cuDNN {cu['sl']['low']['base']:.2f} \u2192 {cu['sl']['high']['base']:.2f} "
            f"ms/1k (jump {sg(cu['j'])} \u00b1 {cu['jse']:.2f}), 0.5B auto {au['sl']['low']['base']:.2f} \u2192 "
            f"{au['sl']['high']['base']:.2f} ({sg(au['j'])} \u00b1 {au['jse']:.2f}), 1.5B "
            f"{R['1.5B cuDNN']['sl']['low']['base']:.2f} \u2192 {R['1.5B cuDNN']['sl']['high']['base']:.2f} "
            f"({sg(R['1.5B cuDNN']['j'])} \u00b1 {R['1.5B cuDNN']['jse']:.2f}), 3B "
            f"{R['3B cuDNN']['sl']['low']['base']:.2f} \u2192 {R['3B cuDNN']['sl']['high']['base']:.2f} "
            f"({sg(R['3B cuDNN']['j'])} \u00b1 {R['3B cuDNN']['jse']:.2f}) \u2014 is 81\u201385 % MLP; the kernel-switch "
            "comparison (0.5B `auto` against cuDNN, different sessions) gives base differences of "
            f"{sg(pts[0.02][2])} \u00b1 {pts[0.02][3]:.2f} ms at p = 0.02 (t {um(f'{pts[0.02][2] / pts[0.02][3]:.2f}')}, "
            f"about {base_pct:.1f} % of the base; the replica total differs by {sg(pts[0.02][4])} ms, almost all of it attention), "
            f"{sg(pts[0.2][2])} \u00b1 {pts[0.2][3]:.2f} at p = 0.2 and {sg(pts[0.5][2])} \u00b1 {pts[0.5][3]:.2f} at "
            f"p = 0.5, and base-slope differences of {sg(sl_d['low'][0])} \u00b1 {sl_d['low'][1]:.2f} (low) / "
            f"{sg(sl_d['high'][0])} \u00b1 {sl_d['high'][1]:.2f} (high) ms/1k \u2014 no base-slope change is resolved "
            "there.", readme)


    def test_stage1_opcount_match_findings(self):
        """Stage I aten op count (bench/stage1_opcount.py): the FINDINGS table,
        histogram bullet, saved-op arithmetic, geometry check and README
        sentence rebuilt from stage1_opcount_0.5b_head.json."""
        d = _load("stage1_opcount_0.5b_head.json")
        self.assertEqual(d["tool"], "stage1_opcount")
        self.assertEqual(d["dtype"], "bfloat16")
        norm = " ".join((ROOT / "docs" / "FINDINGS.md").read_text().split())
        readme = " ".join((ROOT / "README.md").read_text().split())
        P = d["paths"]

        # geometry and context quoted in the section
        g = d["geometry"]
        self.assertEqual((g["hidden_size"], g["num_attention_heads"], g["num_key_value_heads"],
                          g["head_dim"], g["vocab_size"], g["intermediate_size"]),
                         (896, 14, 2, 64, 256, 128))
        self.assertEqual((d["context"]["C"], d["context"]["Q"]), (16, 5))
        self.assertIn("hidden 896, 14 heads, 2 KV heads, head_dim 64, vocab 256, intermediate 128", norm)
        self.assertIn("C = 16, Q = 5", norm)
        g3 = d["geometry_3b"]
        self.assertEqual((g3["hidden_size"], g3["num_attention_heads"], g3["num_key_value_heads"],
                          g3["head_dim"]), (2048, 16, 2, 128))
        self.assertIn("hidden 2048, 16 heads, 2 KV heads, head_dim 128", norm)
        self.assertIn("`TorchDispatchMode` records every aten op of `BlendEngine.query_pass`", norm)

        # the table: header plus four rows from the JSON
        self.assertIn("| per Stage I layer | dense legacy | dense current | bf16 legacy | bf16 current |", norm)
        cols = (("dense", "legacy"), ("dense", "current"), ("bf16", "legacy"), ("bf16", "current"))
        for label, key in (("aten ops", "per_layer_total"), ("kernel ops", "per_layer_kernel"),
                           ("view ops", "per_layer_view"), ("fixed ops per `query_pass` call", "fixed_total")):
            cells = " | ".join(str(P[m][v][key]) for m, v in cols)
            self.assertIn(f"| {label} | {cells} |", norm)

        dl, dc = P["dense"]["legacy"], P["dense"]["current"]
        bl, bc = P["bf16"]["legacy"], P["bf16"]["current"]
        self.assertEqual((dl["per_layer_total"], dc["per_layer_total"],
                          bl["per_layer_total"], bc["per_layer_total"]), (96, 80, 94, 78))
        self.assertEqual((dl["per_layer_kernel"], dc["per_layer_kernel"],
                          bl["per_layer_kernel"], bc["per_layer_kernel"]), (54, 53, 52, 51))
        self.assertEqual((dl["per_layer_view"], dc["per_layer_view"],
                          bl["per_layer_view"], bc["per_layer_view"]), (42, 27, 42, 27))
        self.assertEqual((dl["fixed_total"], dc["fixed_total"],
                          bl["fixed_total"], bc["fixed_total"]), (42, 46, 42, 46))
        for mode in ("dense", "bf16"):
            self.assertEqual(P[mode]["saved"], {"total": 16, "kernel": 1, "view": 15})
            self.assertTrue(all(d["bit_exact_vs_legacy"][mode].values()))
            self.assertEqual(set(d["geometry_3b_check"][mode]), {"legacy", "current"})
            for variant in ("legacy", "current"):
                chk = d["geometry_3b_check"][mode][variant]
                pv = P[mode][variant]
                self.assertTrue(chk["equal_to_0.5b_head"], (mode, variant))
                self.assertEqual((chk["per_layer_total"], chk["per_layer_kernel"], chk["per_layer_view"]),
                                 (pv["per_layer_total"], pv["per_layer_kernel"], pv["per_layer_view"]),
                                 (mode, variant))
        self.assertEqual(d["bit_exact_vs_legacy"]["dense"],
                         {"alpha": True, "logits": True, "k_q": True, "v_q": True})
        self.assertEqual(d["bit_exact_vs_legacy"]["bf16"],
                         {"alpha": True, "logits": True, "k_q": True, "v_q": True})
        g3c = d["geometry_3b_check"]
        leg_t = [g3c[m]["legacy"]["per_layer_total"] for m in ("dense", "bf16")]
        cur_t = [g3c[m]["current"]["per_layer_total"] for m in ("dense", "bf16")]
        self.assertEqual((leg_t, cur_t), ([96, 94], [80, 78]))
        self.assertIn(
            f"gives the same per-layer counts for both formulations and both paths (legacy "
            f"{leg_t[0]} / {leg_t[1]}, current {cur_t[0]} / {cur_t[1]}; `geometry_3b_check`)", norm)

        # where the ops go, from the legacy dense histograms
        ko = dl["per_layer_kernel_ops"]
        self.assertEqual([ko[k] for k in ("aten.mul.Tensor", "aten._to_copy.default", "aten.add.Tensor",
                                          "aten.cat.default", "aten.mm.default", "aten.addmm.default",
                                          "aten.clone.default", "aten.mean.dim")],
                         [10, 7, 6, 4, 4, 3, 3, 3])
        for name in ("aten.bmm.default", "aten.neg.default", "aten.pow.Tensor_Scalar", "aten.rsqrt.default"):
            self.assertEqual(ko[name], 2, name)
        for name in ("aten._softmax.default", "aten.masked_fill_.Scalar", "aten.bitwise_not.default",
                     "aten.sum.dim_IntList", "aten.div.Tensor", "aten.silu.default"):
            self.assertEqual(ko[name], 1, name)
        self.assertEqual(len(ko), 18)
        self.assertEqual(sum(ko.values()), dl["per_layer_kernel"])
        self.assertIn("`mul` 10, `_to_copy` 7, `add` 6, `cat` 4, `mm` 4, `addmm` 3, `clone` 3, `mean` 3, "
                      "then `bmm`, `neg`, `pow` and `rsqrt` 2 each and `_softmax`, `masked_fill_`, "
                      "`bitwise_not`, `sum`, `div` and `silu` 1 each", norm)
        vo = dl["per_layer_view_ops"]
        self.assertEqual([vo[k] for k in ("aten.view.default", "aten.t.default", "aten.unsqueeze.default",
                                          "aten.expand.default", "aten.slice.Tensor", "aten.transpose.int",
                                          "aten._unsafe_view.default")],
                         [10, 7, 7, 6, 5, 5, 2])
        self.assertEqual(len(vo), 7)
        self.assertEqual(sum(vo.values()), dl["per_layer_view"])
        self.assertIn("`view` 10, `t` 7, `unsqueeze` 7, `expand` 6, `slice` 5, `transpose` 5 and "
                      "`_unsafe_view` 2", norm)

        # the cut: 16 ops per layer, where they come from, the fixed growth
        saved = dl["per_layer_total"] - dc["per_layer_total"]
        saved_k = dl["per_layer_kernel"] - dc["per_layer_kernel"]
        saved_v = dl["per_layer_view"] - dc["per_layer_view"]
        self.assertEqual(bl["per_layer_total"] - bc["per_layer_total"], saved)
        lv, cv = dl["per_layer_view_ops"], dc["per_layer_view_ops"]
        matmul_views = sum(lv.get(k, 0) - cv.get(k, 0) for k in
                           ("aten.expand.default", "aten.view.default", "aten._unsafe_view.default"))
        unsq = lv["aten.unsqueeze.default"] - cv["aten.unsqueeze.default"]
        self.assertEqual((matmul_views, unsq, saved_k, saved_v), (10, 5, 1, 15))
        self.assertEqual([lv.get(k, 0) - cv.get(k, 0) for k in ("aten.expand.default", "aten.view.default",
                                                                "aten._unsafe_view.default")], [4, 4, 2])
        for k in set(lv) | set(cv):
            if k not in ("aten.expand.default", "aten.view.default", "aten._unsafe_view.default",
                         "aten.unsqueeze.default"):
                self.assertEqual(lv.get(k, 0), cv.get(k, 0), k)
        self.assertEqual(dl["per_layer_kernel_ops"].get("aten.bitwise_not.default", 0), 1)
        self.assertEqual(dc["per_layer_kernel_ops"].get("aten.bitwise_not.default", 0), 0)
        saved_kd = dl["per_layer_kernel_ops"]["aten.bitwise_not.default"] - dc["per_layer_kernel_ops"].get("aten.bitwise_not.default", 0)
        self.assertEqual(saved_kd, saved_k)
        self.assertIn(f"The cut removes {saved} aten ops per layer in both paths: {matmul_views} view ops "
                      f"(five per 3-D matmul, two matmuls), {saved_kd} `bitwise_not` kernel and 1 `unsqueeze` "
                      f"view for the mask, {unsq - 1} `unsqueeze` views for the RoPE broadcasts. "
                      f"Kernel ops {dl['per_layer_kernel']} \u2192 {dc['per_layer_kernel']} (dense) and "
                      f"{bl['per_layer_kernel']} \u2192 {bc['per_layer_kernel']} (bf16); view ops "
                      f"{dl['per_layer_view']} \u2192 {dc['per_layer_view']}; fixed ops per call "
                      f"{dl['fixed_total']} \u2192 {dc['fixed_total']}.", norm)
        fixed_delta = dc["fixed_total"] - dl["fixed_total"]
        self.assertEqual((saved, fixed_delta), (16, 4))
        nets = [saved * L - fixed_delta for L in (24, 28, 36)]
        self.assertEqual(nets, [380, 444, 572])
        self.assertIn(f"Net per `query_pass` call: {saved}L \u2212 {fixed_delta} fewer aten ops, i.e. "
                      f"{' / '.join(map(str, nets))} at 24 / 28 / 36 layers (0.5B / 1.5B / 3B)", norm)

        # bf16 vs dense casts
        for v in ("legacy", "current"):
            dd = {k: P["dense"][v]["per_layer_ops"].get(k, 0) - P["bf16"][v]["per_layer_ops"].get(k, 0)
                  for k in set(P["dense"][v]["per_layer_ops"]) | set(P["bf16"][v]["per_layer_ops"])}
            self.assertEqual({k: n for k, n in dd.items() if n}, {"aten._to_copy.default": 2}, v)
        self.assertIn("The bf16 path is 2 kernel ops lighter than dense in both formulations", norm)
        self.assertIn(
            "where the bf16 path's attention casts only probs to float32 for alpha (of the 7 against 5 "
            "`_to_copy` per layer, the other 4 are the same in both)", norm)

        # exactness, scope, the GPU-down note
        self.assertIn("the combined cut is bit-exact", norm)
        self.assertIn("the legacy mirror and the engine are `torch.equal` on alpha, logits, `k_q` and "
                      "`v_q` for both paths (`bit_exact_vs_legacy`)", norm)
        self.assertIn("Not a timing: the GPU is unavailable on this machine (NVML driver/library mismatch, "
                      "1 Jan 2027)", norm)
        self.assertIn(f"Of the {saved} ops, only one is a kernel launch; the other {saved_v} are view ops", norm)
        self.assertEqual((saved_k, saved_v), (1, 15))

        # README sentence
        self.assertIn(
            f"Counting the aten ops of one Stage I layer on a CPU tiny model with the 0.5B head geometry "
            f"(`bench/stage1_opcount.py`, `stage1_opcount_0.5b_head.json`) gives the dense path "
            f"{dc['per_layer_total']} aten ops per layer ({dc['per_layer_kernel']} kernel, "
            f"{dc['per_layer_view']} view) after an op-count cut, down from {dl['per_layer_total']} "
            f"({dl['per_layer_kernel']} kernel, {dl['per_layer_view']} view), and the bf16 path "
            f"{bc['per_layer_total']} ({bc['per_layer_kernel']}, {bc['per_layer_view']}) from "
            f"{bl['per_layer_total']} ({bl['per_layer_kernel']}, {bl['per_layer_view']}), plus "
            f"{dc['fixed_total']} fixed ops per call, up from {dl['fixed_total']}: `torch.bmm` on "
            f"the 3-D operands replaces `torch.matmul`'s five view ops per product and the mask and RoPE "
            f"broadcasts are built once per call, bit-exact (`torch.equal`); the cut is not timed "
            f"(op count only).", readme)


    def test_stage1_gqa_fold_match_findings(self):
        """Stage I GQA-fold probe (bench/stage1_gqa_fold.py): the FINDINGS
        table, op difference, cast, real-shape and geometry sentences and the
        README sentence rebuilt from stage1_gqa_fold_0.5b_head.json."""
        d = _load("stage1_gqa_fold_0.5b_head.json")
        self.assertEqual(d["tool"], "stage1_gqa_fold")
        self.assertEqual(d["dtype"], "bfloat16")
        norm = " ".join((ROOT / "docs" / "FINDINGS.md").read_text().split())
        readme = " ".join((ROOT / "README.md").read_text().split())
        P = d["paths"]
        cols = (("dense", "current"), ("dense", "fold"), ("bf16", "current"), ("bf16", "fold"))

        def fmt(v):
            if v == 0:
                return "0"
            m, e = f"{v:.2e}".split("e")
            return f"{m}e{int(e)}"

        # header, geometry, context, versions
        self.assertIn("**Stage I GQA fold: aten op count and bit-exactness (CPU probe, "
                      "Qwen2.5-0.5B head geometry)**", norm)
        self.assertIn("C = 16, Q = 5", norm)
        g = d["geometry"]
        self.assertEqual((g["hidden_size"], g["num_attention_heads"], g["num_key_value_heads"],
                          g["head_dim"]), (896, 14, 2, 64))
        g15, g3 = d["geometry_1p5b"], d["geometry_3b"]
        self.assertEqual((g15["hidden_size"], g15["num_attention_heads"],
                          g15["num_key_value_heads"], g15["head_dim"]), (1536, 12, 2, 128))
        self.assertIn("hidden 1536, 12 heads, 2 KV heads, head_dim 128", norm)
        self.assertEqual((g3["hidden_size"], g3["num_attention_heads"],
                          g3["num_key_value_heads"], g3["head_dim"]), (2048, 16, 2, 128))
        self.assertIn("hidden 2048, 16 heads, 2 KV heads, head_dim 128", norm)
        self.assertEqual((d["torch"], d["transformers"]), ("2.12.1+cu130", "4.57.6"))
        self.assertIn(f"Exact on CPU tiny models (C = 16, Q = 5; torch {d['torch']}, "
                      f"transformers {d['transformers']}): the fold is `torch.equal` to the "
                      f"engine on alpha, logits, `k_q` and `v_q` for both paths", norm)

        # the table, from the JSON
        self.assertIn("| per Stage I layer | dense current | dense fold | bf16 current | bf16 fold |", norm)
        for label, key in (("aten ops", "per_layer_total"), ("kernel ops", "per_layer_kernel"),
                           ("view ops", "per_layer_view"),
                           ("fixed ops per `query_pass` call", "fixed_total")):
            cells = " | ".join(str(P[m][v][key]) for m, v in cols)
            self.assertIn(f"| {label} | {cells} |", norm)
        dc, df, bc, bf = P["dense"]["current"], P["dense"]["fold"], P["bf16"]["current"], P["bf16"]["fold"]
        self.assertEqual((dc["per_layer_total"], df["per_layer_total"],
                          bc["per_layer_total"], bf["per_layer_total"]), (80, 76, 78, 74))
        self.assertEqual((dc["per_layer_kernel"], df["per_layer_kernel"],
                          bc["per_layer_kernel"], bf["per_layer_kernel"]), (53, 52, 51, 50))
        self.assertEqual((dc["per_layer_view"], df["per_layer_view"],
                          bc["per_layer_view"], bf["per_layer_view"]), (27, 24, 27, 24))
        self.assertEqual((dc["fixed_total"], df["fixed_total"], bc["fixed_total"], bf["fixed_total"]),
                         (46, 49, 46, 49))

        # the op difference and the arithmetic sentence
        for mode in ("dense", "bf16"):
            self.assertEqual(P[mode]["saved"], {"total": 4, "kernel": 1, "view": 3, "fixed": -3}, mode)
            self.assertEqual(d["saved_ops_per_layer"][mode],
                             {"aten._unsafe_view.default": -1, "aten.clone.default": 1,
                              "aten.expand.default": 2, "aten.unsqueeze.default": 2}, mode)
        saved = dc["per_layer_total"] - df["per_layer_total"]
        saved_k = dc["per_layer_kernel"] - df["per_layer_kernel"]
        saved_v = dc["per_layer_view"] - df["per_layer_view"]
        fixed_delta = df["fixed_total"] - dc["fixed_total"]
        self.assertEqual((saved, saved_k, saved_v, fixed_delta), (4, 1, 3, 3))
        nets = [saved * L - fixed_delta for L in (24, 28, 36)]
        self.assertEqual(nets, [93, 109, 141])
        self.assertIn(f"The fold removes {saved} aten ops per layer in both paths", norm)
        self.assertIn("(`saved_ops_per_layer`: `clone` +1, `expand` +2, `unsqueeze` +2, "
                      "`_unsafe_view` −1; all other ops unchanged)", norm)
        self.assertIn(f"Net: {saved_k} kernel op (a clone) and {saved_v} view ops per layer; "
                      f"{saved}L − {fixed_delta} fewer aten ops per `query_pass` call — "
                      f"{' / '.join(map(str, nets))} at 24 / 28 / 36 layers (0.5B / 1.5B / 3B)", norm)

        # dense KV cast sentence
        c = d["dense_kv_cast_elements"]
        self.assertEqual(c["S_real"], 6050)
        cast = [c[k] for k in ("0.5b_head", "1.5b_head", "3b_head")]
        self.assertEqual([(x["fold_elements"], x["current_elements"], x["ratio"]) for x in cast],
                         [(774400, 5420800, 7), (1548800, 9292800, 6), (1548800, 12390400, 8)])
        self.assertIn(
            f"{cast[0]['fold_elements']:,} against {cast[0]['current_elements']:,} elements per layer "
            f"at C = 6,005, Q = 45 on the 0.5B head shape ({cast[0]['ratio']}x), "
            f"{cast[1]['fold_elements']:,} against {cast[1]['current_elements']:,} at 1.5B "
            f"({cast[1]['ratio']}x) and {cast[2]['fold_elements']:,} against "
            f"{cast[2]['current_elements']:,} at 3B ({cast[2]['ratio']}x)", norm)

        # tiny-model exactness
        mat = d["bit_exact_matrix"]
        self.assertEqual(mat["n_rows"], 48)
        self.assertTrue(mat["all_equal"])
        self.assertTrue(all(r["equal"] for r in mat["rows"]))
        for mode in ("dense", "bf16"):
            self.assertEqual(d["bit_exact"][mode],
                             {"alpha": True, "logits": True, "k_q": True, "v_q": True})
        self.assertTrue(all(d["bit_exact_custom_positions"].values()))
        self.assertIn("in all 48 rows of the bit-exact matrix", norm)
        self.assertIn("and with custom query positions on the 0.5B head (duplicated, "
                      "overlapping, decreasing; bfloat16, softmax_domain context, both paths)", norm)

        # real-shape check: bullet, table, README clause
        rc = d["real_shape_check"]
        self.assertEqual((rc["C"], rc["Q"], rc["S"]), (6005, 45, 6050))
        self.assertFalse(rc["all_equal"])
        rows = rc["rows"]
        self.assertEqual(len(rows), 12)
        lab = {"0.5b_head": "0.5B", "1.5b_head": "1.5B", "3b_head": "3B"}
        self.assertIn("| geometry | dtype | path | out equal (mismatch / elements) | max |Δout| | "
                      "alpha equal (mismatch / elements) | max |Δalpha| | "
                      "top-p set differs (p = 0.2 / 0.02) |", norm)
        for r in rows:
            o, a, sel = r["out"], r["alpha"], r["selection"]
            self.assertEqual(sel, {"0.2": {"size": 1201, "mismatch": 0},
                                   "0.02": {"size": 120, "mismatch": 0}}, (r["geometry"], r["dtype"]))
            eq = "yes" if o["equal"] else "no"
            aeq = "yes" if a["equal"] else "no"
            line = (f"| {lab[r['geometry']]} | {r['dtype']} | {r['stage1_attention']} | "
                    f"{eq} ({o['mismatch']:,} / {o['elements']:,}) | {fmt(o['max_abs_delta'])} | "
                    f"{aeq} ({a['mismatch']:,} / {a['elements']:,}) | {fmt(a['max_abs_delta'])} | "
                    f"{sel['0.2']['mismatch']} / {sel['0.02']['mismatch']} |")
            self.assertIn(line, norm)
        equal_rows = [r for r in rows if r["out"]["equal"] and r["alpha"]["equal"]]
        self.assertEqual(len(equal_rows), 3)
        self.assertTrue(all(r["dtype"] == "bfloat16" and r["stage1_attention"] == "bf16"
                            for r in equal_rows))
        bf_rows = [r for r in rows if r["stage1_attention"] == "dense" and r["dtype"] == "bfloat16"]
        f32_rows = [r for r in rows if r["stage1_attention"] == "dense" and r["dtype"] == "float32"]
        bf_out_n = " / ".join(str(r["out"]["mismatch"]) for r in bf_rows)
        bf_out_e = " / ".join(f"{r['out']['elements']:,}" for r in bf_rows)
        bf_out_m = " / ".join(fmt(r["out"]["max_abs_delta"]) for r in bf_rows)
        bf_a_n = " / ".join(str(r["alpha"]["mismatch"]) for r in bf_rows)
        bf_a_m = " / ".join(fmt(r["alpha"]["max_abs_delta"]) for r in bf_rows)
        f32_out_n = " / ".join(f"{r['out']['mismatch']:,}" for r in f32_rows)
        f32_out_m = " / ".join(fmt(r["out"]["max_abs_delta"]) for r in f32_rows)
        f32_a_n = " / ".join(str(r["alpha"]["mismatch"]) for r in f32_rows)
        f32_a_m = " / ".join(fmt(r["alpha"]["max_abs_delta"]) for r in f32_rows)
        self.assertEqual((bf_out_n, bf_a_n, f32_out_n, f32_a_n),
                         ("9 / 24 / 16", "318 / 424 / 379", "3,151 / 63,542 / 84,710",
                          "561 / 680 / 684"))
        self.assertIn(
            f"On the default dense path a bf16 model differs in {bf_out_n} of {bf_out_e} output "
            f"elements (max |Δ| {bf_out_m} = one bf16 step at the output scale where the grouped "
            f"GEMM rounds differently) and alpha in {bf_a_n} of 6,005 (max |Δ| {bf_a_m}); float32 "
            f"models differ in {f32_out_n} output elements (max |Δ| {f32_out_m}) "
            f"and {f32_a_n} alpha entries (max |Δ| {f32_a_m}).", norm)
        self.assertIn("The top-p set taken from this single-layer alpha is unchanged at p = 0.2 "
                      "(1,201 tokens) and p = 0.02 (120) in all twelve cells.", norm)
        self.assertIn("the tiny-model exactness does **not** carry to the real shapes except the "
                      "bf16 model on the bf16 path (3 of 12 rows `torch.equal` on out and alpha)", norm)
        self.assertIn("The grouped bmm `[Hkv, n_rep*Q, d] x [Hkv, d, S]` (per bmm call) rounds "
                      "differently from the per-head bmm at this size (CPU MKL, one thread inside "
                      "`build()`)", norm)
        self.assertIn("any default switch would need a GPU check (and a decision that the rounding "
                      "is acceptable), not only a timing", norm)

        # geometry, MHA, scope
        for geom in ("1.5b_head", "3b_head"):
            for mode in ("dense", "bf16"):
                for variant in ("current", "fold"):
                    self.assertTrue(d["geometry_checks"][geom][mode][variant]["equal_to_0.5b_head"])
        mh = d["mha_check"]
        self.assertEqual([mh[m][v]["per_layer_total"] for m in ("dense", "bf16") for v in ("current", "fold")],
                         [72, 75, 70, 73])
        for m in ("dense", "bf16"):
            self.assertEqual(mh[m]["current"]["per_layer_kernel"], mh[m]["fold"]["per_layer_kernel"])
            self.assertEqual(mh[m]["fold"]["per_layer_view"] - mh[m]["current"]["per_layer_view"], 3)
        self.assertIn("(75 against 72 dense, 73 against 70 bf16, kernel counts equal; `mha_check`): "
                      "the fold only pays when n_rep > 1", norm)
        self.assertIn("Not a timing and not in the engine: the GPU is unavailable on this machine "
                      "(NVML driver/library mismatch, 1 Jan 2027)", norm)

        # README sentence
        self.assertIn(
            f"A GQA-fold probe (`bench/stage1_gqa_fold.py`, `stage1_gqa_fold_0.5b_head.json`) "
            f"attends without `repeat_interleave` — query heads grouped per KV head, the mask "
            f"folded once per call — and counts {df['per_layer_total']} aten ops per layer dense "
            f"({df['per_layer_kernel']} kernel, {df['per_layer_view']} view) against "
            f"{dc['per_layer_total']} ({dc['per_layer_kernel']}, {dc['per_layer_view']}), bf16 "
            f"{bf['per_layer_total']} ({bf['per_layer_kernel']}, {bf['per_layer_view']}) against "
            f"{bc['per_layer_total']} ({bc['per_layer_kernel']}, {bc['per_layer_view']}), with the "
            f"dense `k_full` float32 cast 7x / 6x / 8x smaller at 0.5B / 1.5B / 3B; the fold is "
            f"bit-exact on CPU tiny models (48 dtype / domain / path / geometry rows) but at the "
            f"real C = 6,005, Q = 45 shapes only a bf16 model on the bf16 path stays `torch.equal` "
            f"(dense path with a bf16 model: {bf_out_n} of {bf_out_e} output elements differ by one "
            f"bf16 step at the output scale, alpha by ≤ {fmt(max(r['alpha']['max_abs_delta'] for r in bf_rows))}, top-p set "
            f"unchanged); an MHA model (nothing to fold) costs 3 view ops more, and the fold is "
            f"not timed and not in the engine.", readme)

if __name__ == "__main__":
    unittest.main()
