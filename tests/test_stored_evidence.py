"""The claims in FINDINGS §4 that rest on stored artifacts stay checkable."""

import json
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
        for name in ("1.5b_raw", "1.5b_chat", "0.5b_raw", "1.5b_wikimqa_raw", "0.5b_chat", "0.5b_wikimqa_raw", "1.5b_wikimqa_chat"):
            d = _load(f"first_token_links_{name}.json")
            probe = _load(d["probe"].split("bench/results/")[1])
            ev = _load(d["eval"].split("bench/results/")[1])
            self.assertEqual(table(probe["examples"], ev["examples"]), d["pairs"], name)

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
                     "sweep_wikimqa_0.5b_table.json"):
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
        from bench.power import power_rows
        for pf, sf in [("power_1.5b.json", "sweep_1.5b_table.json"),
                       ("power_wikimqa_1.5b.json", "sweep_wikimqa_1.5b_table.json"),
                       ("power_wikimqa_1.5b_chat.json", "sweep_wikimqa_1.5b_chat_table.json"),
                       ("power_0.5b.json", "sweep_0.5b_table.json"),
                       ("power_wikimqa_0.5b.json", "sweep_wikimqa_0.5b_table.json")]:
            p = _load(pf)
            s = _load(sf)
            files = [_load(pathlib.Path(x).name) for x in s["files"]]
            self.assertEqual(power_rows(s, files, alpha=p["alpha"], power=p["power"]),
                             p["rows"], pf)

    def test_findings_power_table_matches_json(self):
        import statistics
        from bench.power import required_n
        text = (ROOT / "docs" / "FINDINGS.md").read_text()
        i = text.index("Statistical power of the three 1.5B sweeps")
        block = text[i:].splitlines()
        hdr = next(k for k, l in enumerate(block) if l.startswith("| setting |"))
        got = {}
        for line in block[hdr + 2:]:
            if not line.startswith("|"):
                break
            cells = [c.strip() for c in line.strip().strip("|").split("|")]
            got[cells[0]] = cells[1:]
        tag = {"prophetkv-full": "PKV\u2212full", "cacheblend-full": "CB\u2212full",
               "prophetkv-cacheblend": "PKV\u2212CB"}
        for label, name in [("Musique raw", "power_1.5b.json"),
                            ("WikiMQA raw", "power_wikimqa_1.5b.json"),
                            ("WikiMQA chat", "power_wikimqa_1.5b_chat.json")]:
            rows = [r for r in _load(name)["rows"] if r["mde"] is not None]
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
            self.assertEqual(got.get(label), want, label)

    def test_findings_power_prose_claims(self):
        from bench.power import required_n
        text = (ROOT / "docs" / "FINDINGS.md").read_text()
        i = text.index("Statistical power of the three 1.5B sweeps")
        j = text.index("**Softmax domain switch", i)
        prose = text[i:j]
        names = ["power_1.5b.json", "power_wikimqa_1.5b.json", "power_wikimqa_1.5b_chat.json"]
        allrows = []
        for name in names:
            rows = [r for r in _load(name)["rows"] if r["mde"] is not None]
            self.assertEqual(len(rows), 12)
            allrows += rows
        self.assertEqual(len(allrows), 36)
        # "in every row |mean| is below its MDE"
        self.assertTrue(all(abs(r["mean"]) < r["mde"] for r in allrows))
        ses = [r["se"] for r in allrows]
        self.assertIn(f"{min(ses):.3f}\u2013{max(ses):.3f}", prose)
        for name in names:
            rows = [r for r in _load(name)["rows"] if r["mde"] is not None]
            for target in (0.04, 0.03):
                vals = [required_n(r["se"], 150, target) for r in rows]
                self.assertIn(f"{min(vals)}\u2013{max(vals)}", prose, (name, target))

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
        from bench.multiplicity import adjust_rows
        d = _load("holm_sweeps_1.5b.json")
        labels = {"sweep_1.5b_table.json": "Musique raw",
                  "sweep_wikimqa_1.5b_table.json": "WikiMQA raw",
                  "sweep_wikimqa_1.5b_chat_table.json": "WikiMQA chat"}
        names = [pathlib.Path(s["table"]).name for s in d["settings"]]
        self.assertEqual(names, list(labels))  # order and no duplicates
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
        total = 0
        for s in d["settings"]:
            name = pathlib.Path(s["table"]).name
            table = json.loads((ROOT / s["table"]).read_text())
            self.assertEqual(adjust_rows(table["rows"]), s["rows"], name)
            real = [r for r in s["rows"] if r["holm_p"] is not None]
            self.assertEqual(len(real), 8)
            total += len(real)
            smallest = min(real, key=lambda r: r["vs_full_p"])
            mode = {"cacheblend": "CacheBlend", "prophetkv": "ProphetKV"}[smallest["mode"]]
            any_sig = "yes" if any(r["holm_p"] < 0.05 for r in real) else "no"
            want = [f"{smallest['vs_full_p']:.3f} ({mode} p {smallest['p']})",
                    f"{smallest['holm_p']:.3f}", any_sig]
            self.assertEqual(got.get(labels[name]), want, name)
        self.assertEqual(total, 24)
        # the 0.5B Musique sweep is its own family (holm_0.5b.json)
        d5 = _load("holm_0.5b.json")
        self.assertEqual(len(d5["settings"]), 1)
        s5 = d5["settings"][0]
        self.assertEqual(adjust_rows(_load("sweep_0.5b_table.json")["rows"]), s5["rows"])
        real5 = [r for r in s5["rows"] if r["holm_p"] is not None]
        self.assertEqual(len(real5), 8)
        smallest = min(real5, key=lambda r: r["vs_full_p"])
        mode = {"cacheblend": "CacheBlend", "prophetkv": "ProphetKV"}[smallest["mode"]]
        self.assertEqual(got.get("Musique raw 0.5B"),
                         [f"{smallest['vs_full_p']:.3f} ({mode} p {smallest['p']})",
                          f"{smallest['holm_p']:.3f}", "no"])
        total += len(real5)
        # and the 0.5B WikiMQA sweep (holm_wikimqa_0.5b.json)
        dw = _load("holm_wikimqa_0.5b.json")
        self.assertEqual(len(dw["settings"]), 1)
        sw = dw["settings"][0]
        self.assertEqual(adjust_rows(_load("sweep_wikimqa_0.5b_table.json")["rows"]), sw["rows"])
        realw = [r for r in sw["rows"] if r["holm_p"] is not None]
        self.assertEqual(len(realw), 8)
        smallest = min(realw, key=lambda r: r["vs_full_p"])
        mode = {"cacheblend": "CacheBlend", "prophetkv": "ProphetKV"}[smallest["mode"]]
        self.assertEqual(got.get("WikiMQA raw 0.5B"),
                         [f"{smallest['vs_full_p']:.3f} ({mode} p {smallest['p']})",
                          f"{smallest['holm_p']:.3f}", "no"])
        total += len(realw)
        self.assertEqual(total, 40)
        prose = " ".join(text[i:text.index("**Softmax domain switch", i)].split())
        self.assertIn("none of the 40 vs-full sweep", prose)
        self.assertIn("the 0.5B WikiMQA sweep has none (smallest raw p "
                      f"{smallest['vs_full_p']:.3f})", prose)

    def test_agreement_sweeps_recompute_and_rise_with_p(self):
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
        labels = {"agreement_sweep_1.5b.json": "Musique raw",
                  "agreement_sweep_wikimqa_1.5b.json": "WikiMQA raw",
                  "agreement_sweep_wikimqa_1.5b_chat.json": "WikiMQA chat",
                  "agreement_sweep_0.5b.json": "Musique raw 0.5B",
                  "agreement_sweep_0.5b_wikimqa.json": "WikiMQA raw 0.5B"}
        dash = "\u2013"
        for name, label in labels.items():
            d = _load(name)
            ref = _load(pathlib.Path(d["reference"]).name)["examples"]
            self.assertEqual([s["p"] for s in d["settings"]], [0.1, 0.2, 0.3, 0.5, 1.0], label)
            prev = {}
            for s in d["settings"]:
                data = _load(pathlib.Path(s["file"]).name)
                self.assertEqual(s["p"], data["p"])
                ex = attach_reference(data["examples"], ref)
                self.assertEqual(agreement(ex), {k: s[k] for k in ("n", "modes", "pairs")},
                                 s["file"])
                self.assertEqual(s["n"], 150)
                pr = s["pairs"]
                # "agreement with full rises with the recompute ratio" (full-* pairs)
                for key, v in pr.items():
                    # monotone for agreement with full everywhere; for the
                    # two rules' mutual agreement only at 1.5B
                    if key in prev and (key.startswith("full-") or "0.5B" not in label):
                        self.assertGreaterEqual(v["same"], prev[key], (label, key, s["p"]))
                    prev[key] = v["same"]
                want = [str(pr["full-cacheblend"]["same"]) if "full-cacheblend" in pr else dash,
                        str(pr["full-prophetkv"]["same"]),
                        str(pr["cacheblend-prophetkv"]["same"]) if "cacheblend-prophetkv" in pr else dash]
                self.assertEqual(got.get((label, s["p"])), want, (label, s["p"]))
                if "full-cacheblend" in pr:
                    a, b = pr["full-prophetkv"]["same"], pr["full-cacheblend"]["same"]
                    if label == "WikiMQA chat" and s["p"] == 0.1:
                        # the one exception, quoted as "ProphetKV 71 vs CacheBlend 75"
                        self.assertEqual((a, b), (71, 75))
                        self.assertIn("ProphetKV 71 vs CacheBlend 75",
                                      text[i:text.index("**Multiplicity across", i)])

                    else:
                        self.assertGreater(a, b, (label, s["p"]))
            self.assertEqual(prev["full-prophetkv"], 150)  # p = 1.0 identity
            # "rise by several times their sampling error" from p = 0.1 to p = 0.5:
            # the gain in agreement with full is at least 2 binomial standard errors
            first, last = d["settings"][0]["pairs"], d["settings"][3]["pairs"]
            for key in ("full-cacheblend", "full-prophetkv"):
                p1, p2 = first[key]["same"] / 150, last[key]["same"] / 150
                se = ((p1 * (1 - p1) + p2 * (1 - p2)) / 150) ** 0.5
                self.assertGreaterEqual((p2 - p1) / se, 2, (label, key))
            window = " ".join(text[i:text.index("**Multiplicity across", i)].split())
            if "0.5B" in label:
                # at 0.5B the two rules' mutual agreement does not rise with p
                seq = [x["pairs"]["cacheblend-prophetkv"]["same"] for x in d["settings"][:4]]
                want = {"Musique raw 0.5B": [42, 43, 30, 36],
                        "WikiMQA raw 0.5B": [52, 49, 55, 50]}[label]
                self.assertEqual(seq, want, label)
                self.assertNotEqual(seq, sorted(seq), label)
                self.assertIn(" ".join(map(str, want)).replace(" ", " \u2192 "), window, label)
            else:
                # "at 1.5B the two rules agree with each other more as p grows"
                seq = [x["pairs"]["cacheblend-prophetkv"]["same"] for x in d["settings"][:4]]
                self.assertEqual(seq, sorted(seq), label)
                short = {"Musique raw": "Musique", "WikiMQA raw": "WikiMQA raw",
                         "WikiMQA chat": "chat"}[label]
                self.assertIn(f"{short} {seq[0]} \u2192 {seq[-1]}", window, label)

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

    def test_f1_trend_claims(self):
        """Mean F1 across the recompute ratio: which of the ten rule columns rise
        monotonically, and how large the p = 0.1 to 0.5 gain is in paired SEs."""
        from bench.stats import compare
        settings = [("1.5B Musique", "musique_1.5b_n150_sweep_p{}.json"),
                    ("1.5B WikiMQA", "wikimqa_1.5b_n150_sweep_p{}.json"),
                    ("1.5B WikiMQA chat", "wikimqa_1.5b_n150_sweep_chat_p{}.json"),
                    ("0.5B Musique", "musique_0.5b_n150_sweep_p{}.json"),
                    ("0.5B WikiMQA", "wikimqa_0.5b_n150_sweep_p{}.json")]
        gains, monotone = {}, []
        for label, pat in settings:
            runs = [_load(pat.format(q))["examples"] for q in ("0.1", "0.2", "0.3", "0.5")]
            for m in ("cacheblend", "prophetkv"):
                seq = [sum(e["modes"][m]["f1"] for e in ex) / len(ex) for ex in runs]
                if [round(x, 4) for x in seq] == sorted(round(x, 4) for x in seq):
                    monotone.append((label, m))
                c = compare([e["modes"][m]["f1"] for e in runs[-1]],
                            [e["modes"][m]["f1"] for e in runs[0]])
                gains[(label, m)] = c
        self.assertEqual(monotone, [("1.5B WikiMQA", "prophetkv"),
                                    ("1.5B WikiMQA chat", "cacheblend")])
        self.assertEqual(sum(1 for c in gains.values() if abs(c["mean"]) < c["se"]), 6)
        big = [k for k, c in gains.items() if abs(c["mean"]) / c["se"] > 3]
        self.assertEqual(big, [("1.5B WikiMQA chat", "cacheblend")])
        chat, wiki = gains[("1.5B WikiMQA chat", "cacheblend")], gains[("1.5B WikiMQA", "prophetkv")]
        text = (ROOT / "docs" / "FINDINGS.md").read_text()
        i = text.index("**Recompute-ratio sweep, Qwen2.5-1.5B-Instruct, WikiMQA n=150**")
        prose = " ".join(text[i:text.index("**Recompute-ratio sweep, Qwen2.5-0.5B-Instruct", i)].split())
        self.assertIn(f"ratio (+{wiki['mean']:.3f} from p = 0.1 to 0.5, t {wiki['t']:.2f}, "
                      f"p {wiki['p']:.3f}) — not significant", prose)
        self.assertIn(f"a gain of +{chat['mean']:.3f} from p = 0.1 to 0.5 (t {chat['t']:.2f}, "
                      f"p {chat['p']:.3f}) — the only one of the ten rule columns in the five "
                      "sweeps whose gain exceeds three paired standard errors", prose)
        # the four rule columns of the two raw-layout 1.5B sweeps
        four = [gains[(setting, m)] for setting in ("1.5B Musique", "1.5B WikiMQA")
                for m in ("cacheblend", "prophetkv")]
        self.assertEqual(sum(1 for c in four if abs(c["mean"]) < c["se"]), 3)
        self.assertIn(f"it is {abs(wiki['mean']) / wiki['se']:.2f} standard", prose)
        # the agreement section quotes the same two columns
        k = text.index("Agreement with full prefill across recompute ratios")
        prose2 = " ".join(text[k:text.index("**Multiplicity across", k)].split())
        self.assertIn("rise monotonically in two of the ten columns", prose2)
        self.assertIn(f"0.254 \u2192 0.313, +{wiki['mean']:.3f}, t {wiki['t']:.2f}", prose2)
        self.assertIn(f"0.232 \u2192 0.304, +{chat['mean']:.3f}, t {chat['t']:.2f}, "
                      f"p {chat['p']:.3f}", prose2)
        self.assertIn("in six columns the gain from p = 0.1 to 0.5 is smaller than one paired", prose2)
        self.assertNotIn("shows no trend", text[k:text.index("**Multiplicity across", k)])

    def test_1p5b_cudnn_rerun_identity_counts(self):
        a = _load("musique_1.5b_n150_p02.json")["examples"]
        b = _load("musique_1.5b_n150_p02_cudnn.json")["examples"]
        same = {m: sum(1 for x, y in zip(a, b)
                       if x["modes"][m]["text"] == y["modes"][m]["text"])
                for m in ("full", "naive", "cacheblend", "prophetkv")}
        self.assertEqual(same, {"full": 150, "naive": 150, "cacheblend": 121, "prophetkv": 129})


if __name__ == "__main__":
    unittest.main()
