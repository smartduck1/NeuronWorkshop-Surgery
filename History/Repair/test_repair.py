"""CPU regression and fault-injection suite. Run from the lab root."""

import unittest, tempfile, shutil, json
from pathlib import Path
from types import SimpleNamespace
from wsp_verdict import read, batch
from wsp_coda import parts, build, restore
from wsp_search import normalize, coordinates, PRIMARY
from wsp_frontier import neighbours, interactions, compare, variants
from wsp_counterexample import score, vulnerable
from wsp_lineage import classify, transition, history
from wsp_casebook import q_runs, complete_sets, verify_holdout, clocks
from wsp_eval import matched, contrast, registry
from wsp_review import review
from wsp_timefix import transform
from wsp_probes import challenges
from wsp_witness import scancheck, confirm
from wsp_history import publish

R = Path(__file__).parent


def row(ok, answer=None):
    return {
        "k": dict(
            group="g",
            split="fresh",
            id="k",
            prompt="one",
            expected=1,
            answer=answer if answer else str(ok),
            ok=ok,
            tokens=[ok],
        )
    }


class EditTests(unittest.TestCase):
    def test_ranges(self):
        a = parts("am28to30_o30")
        self.assertEqual(a[30], set("amo"))
        self.assertEqual(a[28], set("am"))

    def test_overlapping(self):
        for x in ("m28_m28", "mo28to30_o30", "aa28", "a28to29_a28"):
            with self.assertRaises(ValueError):
                parts(x)

    def test_outside(self):
        for x in ("o27", "m40", "a38to36", "o28_a412", "m28/29", "m28_", "am", "28", "../bad"):
            with self.assertRaises(ValueError):
                parts(x)

    def test_independent_switches(self):
        for j in range(36):
            code = tuple(int(i == j) for i in range(36))
            self.assertEqual(coordinates(normalize(code)), code)

    def test_nonbinary(self):
        for v in ([1] * 35, [0] * 37, [0] * 35 + [2]):
            with self.assertRaises(ValueError):
                normalize(v)

    def test_no_cross_backbone(self):
        for x in ("orig", "base"):
            with self.assertRaises(ValueError):
                coordinates(x)

    def test_all_active(self):
        self.assertEqual(normalize([1] * 36), "amo28to39")
        self.assertEqual(normalize([0] * 36), "full")

    def test_nearby(self):
        v = list(neighbours("amo28to32"))
        self.assertEqual(len({x for x, _, _ in v}), 36)
        self.assertEqual(sum(m == "remove" for _, _, m in v), 15)

    def test_pairs(self):
        record = {
            "am28": {"x": 1, "y": 0, "z": 1},
            "m28": {"x": 1, "y": 0},
            "a28": {"x": 1, "y": 0},
            "full": {"x": 0, "y": 1},
        }
        cube = interactions(record, "am28")[0]
        self.assertEqual(cube["events"], {"x": "1110", "y": "0001"})
        self.assertEqual(cube["n"], 2)

    def test_absent_pair(self):
        self.assertEqual(interactions({"am28": {"k": 1}}, "am28"), [])

    def test_unique(self):
        a = variants(["am28to29", "ao31"])
        self.assertEqual(len(a), len(set(a)))

    def test_atomic(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "a"
            publish(p, b"first")
            with self.assertRaises(FileExistsError):
                publish(p, b"second")
            self.assertEqual(p.read_bytes(), b"first")

    def test_offset(self):
        def make(v):
            return SimpleNamespace(
                data=v,
                sha="mock",
                span={"meta.cd_omega": (0, 24)},
                spec={"meta.cd_omega": ("BF16", [12])},
                tensor=lambda k: v,
            )

        t = SimpleNamespace(
            a=make(bytes(range(24))),
            b=make(bytes([42] * 24)),
            diff={"meta.cd_omega": {"group": "coda"}},
        )
        b, rec = build(t, "o28_o39")
        self.assertEqual(b, bytes([0, 1] + [42] * 20 + [22, 23]))
        self.assertEqual(rec["bytes_touched"], 4)
        self.assertEqual(t.b.data, bytes([42] * 24))
        with tempfile.TemporaryDirectory() as d:
            rec["sha256"] = "bogus"
            with self.assertRaises(ValueError):
                restore(t, rec, Path(d) / "untrusted")

    def test_source_check(self):
        for n in (0, 10, 20, 50, 100, 1000):
            with self.assertRaises(ValueError):
                transform(b"unknown engine", n)


class EvidenceTests(unittest.TestCase):
    @unittest.skipUnless((R / "suites/blind.json").exists(), "Requires optional experiment input suites/blind.json")
    def test_new_probes(self):
        cases = challenges()
        self.assertEqual(read(R / "suites/blind.json"), cases)
        self.assertEqual(read(R / "suites/blindrev.json"), cases[::-1])
        old = {
            c["prompt"]
            for p in (R / "suites").glob("*.json")
            if "blind" not in p.stem
            for c in read(p)
        }
        self.assertFalse(set(c["prompt"] for c in cases) & old)

    @unittest.skipUnless((R / "suites/direct.json").exists(), "Requires optional experiment input suites/direct.json")
    def test_json_types(self):
        c = next(x for x in read(R / "suites/direct.json") if x["id"] == "sort2")
        self.assertFalse(review(c, '["4","6","11"]')[0])
        self.assertTrue(review(c, "[4,6,11]")[0])

    @unittest.skipUnless((R / "suites/screen.json").exists(), "Requires optional experiment input suites/screen.json")
    def test_no_partial(self):
        c = read(R / "suites/screen.json")[0]
        self.assertFalse(review(c, "9", "length")[0])
        self.assertFalse(review(c, "9 or 7")[0])
        self.assertTrue(review(c, "**9**")[0])

    def test_rewrite(self):
        x = matched([{"s": row(1), "t": row(1, "**1**")}], "s", "t")
        self.assertEqual(x["stats"]["all"]["rewrites"], 1)
        self.assertEqual(x["stats"]["all"]["lost"], [])

    def test_order_risk(self):
        x = matched([{"s": row(1), "t": row(j)} for j in (1, 0)], "s", "t")
        self.assertEqual(x["stats"]["all"]["at_risk"], ["k"])
        self.assertEqual(x["stats"]["all"]["lost"], [])

    def test_pair_integrity(self):
        x = row(1)
        x["k"]["prompt"] = "changed"
        with self.assertRaises(ValueError):
            contrast(row(1), x)

    def test_incomplete_sets(self):
        with self.assertRaises(ValueError):
            complete_sets([], [])

    def test_unseen(self):
        self.assertEqual(
            compare({"a": 1, "b": 1}, {"a": 0}), dict(failed=["a"], gained=[], unknown=["b"])
        )

    def test_skip_is_not_success(self):
        p = {"questions": PRIMARY, "protect": ["stars1"], "baseline": []}
        s = score(p, "am28", {"python12": 0})
        self.assertIn("stars1", s["missing"])
        self.assertIn("python12", s["priority_failures"])

    def test_lineage(self):
        self.assertEqual(transition(classify([1, 1]), classify([0, 0])), "loss")
        self.assertEqual(transition("fail", "pass"), "recovery")
        self.assertEqual(transition("mixed", "pass"), "unsettled")
        with self.assertRaises(ValueError):
            classify([])

    @unittest.skipUnless((R / "discovery/q3full").exists(), "Requires optional experiment input discovery/q3full")
    def test_corrupt_run(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "b"
            shutil.copytree(R / "discovery/q3full", p)
            f = p / "raw.jsonl"
            f.write_bytes(f.read_bytes() + b" ")
            with self.assertRaisesRegex(ValueError, "broken receipt"):
                batch(p, read(p / "config.json"), read(R / "suites/screen.json"))

    def test_wrong_decode(self):
        tok = SimpleNamespace(
            encode=lambda *a, **k: SimpleNamespace(ids=[0]), decode=lambda *a, **k: "x"
        )
        with self.assertRaisesRegex(ValueError, "decoding drift"):
            confirm(
                tok,
                True,
                {"prompt": "p"},
                {"id": "x", "ids": [1], "prompt_ids": [0], "answer": "y"},
            )

    @unittest.skipUnless((R / "deck/reference.json").exists(), "Requires optional experiment input deck/reference.json")
    def test_controls(self):
        rt = registry(R)
        self.assertEqual(len(scancheck(R, "calib", rt)["control_token_diffs"]), 2)
        self.assertEqual(scancheck(R, "fencedcheck", rt)["control_token_diffs"], [])

    @unittest.skipUnless((R / "deck/reference.json").exists(), "Requires optional experiment input deck/reference.json")
    def test_pilot(self):
        runs = q_runs(R, registry(R))
        key = read(R / "plans/champions.json")[0]["profiles"][0]
        d = {c["id"]: c for c in history(R, runs, key)["cases"]}
        self.assertTrue(d["python12"]["recovered"])
        self.assertEqual(d["sort2"]["events"], ["kept", "loss"])
        self.assertEqual(len(d), 208)

    @unittest.skipUnless((R / "deck/reference.json").exists(), "Requires optional experiment input deck/reference.json")
    def test_counterexample_source(self):
        cases, c7, orig = vulnerable(R)
        self.assertIn("sort2", c7 & orig)
        self.assertIn("python12", orig - c7)
        self.assertNotIn("cashx2", [k["id"] for k in cases])

    @unittest.skipUnless((R / "deck/reference.json").exists(), "Requires optional experiment input deck/reference.json")
    def test_clock_contract(self):
        self.assertTrue(clocks(R, registry(R))["verified"])

    @unittest.skipUnless((R / "suites/blind.json").exists(), "Requires optional experiment input suites/blind.json")
    def test_supplemental_proofs(self):
        from wsp_proof import proof

        rows = {x["id"]: x for x in read(R / "suites/blind.json")}
        s = "X + X + X = 4 + (-5) + 3 = 2"
        self.assertTrue(proof(rows["tabx3"], s))
        self.assertFalse(proof(rows["tabx3"], s.replace("-5", "-6")))
        self.assertFalse(proof(rows["tabx3"], s, "length"))
        self.assertTrue(proof(rows["triplex3"], "<answer>C(11,2) = 55</answer>"))
        self.assertFalse(proof(rows["triplex3"], "<answer>C(10,2) = 55</answer>"))

    @unittest.skipUnless((R / "deck/reference.json").exists(), "Requires optional experiment input deck/reference.json")
    def test_proof_does_not_change_locked_results(self):
        from wsp_proof import audit

        a = audit(R)["comparisons"]["full"]
        self.assertEqual(a["after"], [33, 33])
        runs = q_runs(R, registry(R), True)
        candidate = verify_holdout(R, runs)
        self.assertEqual(sum(v["ok"] for v in runs["blind"][candidate].values()), 31)

    def test_bf16_nearest_even(self):
        from wsp_dose import blend
        from wsp_witness import nearest

        a = bytes([128, 63, 129, 63, 0, 0])
        b = bytes([129, 63, 130, 63, 0, 0])
        c = blend(a, b, 50)
        self.assertEqual(c, bytes([128, 63, 130, 63, 0, 0]))
        nearest(a, b, c, 50)
        with self.assertRaises(ValueError):
            nearest(a, b, b, 50)

    def test_multi_crossing(self):
        from wsp_response import transitions

        self.assertEqual(
            [v["effect"] for v in transitions({25: 1, 50: 0, 75: 1})], ["fail", "pass"]
        )

    def test_bad_blend(self):
        from wsp_dose import split

        with self.assertRaises(ValueError):
            split("f00_a28")
        with self.assertRaises(ValueError):
            split("f15_full")

    @unittest.skipUnless((R / "deck/reference.json").exists(), "Requires optional experiment input deck/reference.json")
    def test_native_interaction_checks(self):
        from wsp_frontier import validate_pairs

        self.assertEqual([x["grades"] for x in validate_pairs(R, registry(R))], [[1, 1, 1, 0]] * 2)

    @unittest.skipUnless((R / "suites/screen.json").exists(), "Requires optional experiment input suites/screen.json")
    def test_context_panels(self):
        from wsp_recheck import panel

        self.assertEqual(len(panel(R / "suites/screen.json")), 19)
        self.assertEqual(len(panel(R / "suites/clock.json")), 54)

    @unittest.skipUnless((R / "suites/screen.json").exists(), "Requires optional experiment input suites/screen.json")
    def test_reject_ambiguous_panels(self):
        from wsp_recheck import panel

        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "cases.json"
            c = read(R / "suites/screen.json")[0]
            for obj in ([c, c], [dict(c, prompt="<|im_start|>")], [dict(c, expected=True)]):
                p.write_text(json.dumps(obj), encoding="utf8")
                with self.assertRaises(ValueError):
                    panel(p)

    @unittest.skipUnless((R / "scans/disputes.json").exists(), "Requires optional experiment input scans/disputes.json")
    def test_challenge_design(self):
        from wsp_bridge import generate
        from wsp_rescue import plan

        self.assertEqual(generate(R), read(R / "scans/bridge.json")["variants"])
        self.assertEqual(plan(R), read(R / "scans/rescue.json"))

    @unittest.skipUnless((R / "deck/reference.json").exists(), "Requires optional experiment input deck/reference.json")
    def test_no_silent_change(self):
        from wsp_casebook import rank

        x = q_runs(R, registry(R))
        self.assertTrue(any(not v["priority_misses"] for v in rank(R, x)))
        p = read(R / "plans/roundtwo.json")[0]["profiles"][0]
        for s in ["direct", "reverse"]:
            t = contrast(x[s]["full"], x[s][p])
            self.assertEqual(set(t["losses"]), set())
            self.assertIn("python12", t["fixes"])

    @unittest.skipUnless((R / "viewer.html").exists(), "Requires optional experiment input viewer.html")
    def test_html_escaping(self):
        from wsp_report import render

        doc = render(R, {"x": "</script><script>test</script>"}).decode()
        self.assertNotIn("<script>test</script>", doc)

    @unittest.skipUnless((R / "deck/reference.json").exists(), "Requires optional experiment input deck/reference.json")
    def test_frozen_choice(self):
        self.assertEqual(
            verify_holdout(R, q_runs(R, registry(R), True)), read(R / "decision.json")["name"]
        )


if __name__ == "__main__":
    unittest.main()
