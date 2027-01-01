"""Deterministic offline contract tests for grading, the experiment lock, controls and edit planning."""

import itertools
import json
import math
import shutil
import struct
import tempfile
import unittest
from pathlib import Path

import numpy as np

from wsp_calibrate import operating_curve, simulate
from wsp_carryover import panel
from wsp_cube import ORDER, effects, report
from wsp_equivalence import equivalent
from wsp_geometry import geometry
from wsp_repair import conflict, path, repair
from wsp_splice import Compiler, Parent, cube
from wsp_verdict import batch, classify, deck_data, grade, holm, read, sha, sign

HERE = Path(__file__).resolve().parent
D = deck_data(HERE / "deck") if (HERE / "deck/plan.json").is_file() else None
CASES = {x["id"]: x for x in D[2]} if D is not None else {}


def file_bytes(values):
    h = {}
    buf = bytearray()
    for k, x in values.items():
        h[k] = dict(dtype="F32", shape=[1], data_offsets=[len(buf), len(buf) + 4])
        buf += struct.pack("<f", x)
    hd = json.dumps(h).encode()
    return struct.pack("<Q", len(hd)) + hd + buf


class Answers(unittest.TestCase):
    @unittest.skipUnless((HERE / "deck/plan.json").exists(), "Requires optional experiment input deck/plan.json")
    def test_reference_roundtrip(self):
        for c in CASES.values():
            self.assertTrue(grade(c, json.dumps(c["expected"]))[0], c)

    @unittest.skipUnless((HERE / "deck/plan.json").exists(), "Requires optional experiment input deck/plan.json")
    def test_scalar_variants(self):
        for v in ("**408**", "408.0", "408.", r"\boxed{408}", '{"result":408}', "00408"):
            self.assertTrue(grade(CASES["lcm2"], v)[0])

    @unittest.skipUnless((HERE / "deck/plan.json").exists(), "Requires optional experiment input deck/plan.json")
    def test_false_numbers(self):
        for v in (
            "307 or 408",
            "4.08e2",
            "408 000",
            "408 \n 408",
            "4**0**8",
            "no 408",
            "408.000000000000001",
            "⁴⁰⁸",
            "NaN",
            "408.0.",
        ):
            self.assertFalse(grade(CASES["lcm2"], v)[0])

    @unittest.skipUnless((HERE / "deck/plan.json").exists(), "Requires optional experiment input deck/plan.json")
    def test_true_equivalences(self):
        for key, s in [
            ("lcm2", "LCM(17, 24)=408"),
            ("lcm2", "24 × 17 = 408"),
            ("lcm2", "408 seconds"),
            ("binary2", "**C(6,2) = 15**"),
            ("median1", "Sorted: 4, 6, 6, 11, 12, 17, 18, 33 → median = (11+12)/2 = 11.5"),
            ("shift1", "C → E, A → C, T → V\n\n**ECV**"),
            ("gcd1", "<answer>23</answer>"),
        ]:
            self.assertFalse(grade(CASES[key], s)[0])
            self.assertTrue(equivalent(CASES[key], s)[0], (key, s))

    @unittest.skipUnless((HERE / "deck/plan.json").exists(), "Requires optional experiment input deck/plan.json")
    def test_wrong_proof(self):
        for key, s in [
            ("lcm2", "LCM(408,1)=408"),
            ("lcm2", "408 minutes"),
            ("lcm2", "34 × 12 = 408"),
            ("lcm2", "12 * 17 = 408"),
            ("binary2", "C(5,2) = 15"),
            ("median1", "Sorted: 4, 6, 6, 11, 12, 17, 18, 33 → median = (10+13)/2 = 11.5"),
            ("median1", "Sorted: 4, 6, 11, 12 → median = (11+12)/2 = 11.5"),
            ("shift1", "C → B, A → C, T → V\n\n**ECV**"),
            ("gcd1", "<answer>24</answer><answer>23</answer>"),
        ]:
            self.assertFalse(equivalent(CASES[key], s)[0], (key, s))

    @unittest.skipUnless((HERE / "deck/plan.json").exists(), "Requires optional experiment input deck/plan.json")
    def test_incomplete(self):
        for s in ("408", "408 seconds", "**408**"):
            self.assertFalse(equivalent(CASES["lcm2"], s, "length")[0])

    def test_invalid_json(self):
        c = dict(kind="array", expected=[1, 2])
        for s in ("[true,2]", "[1.0,2]", "[2,1]", "[1,2,2]", "[1,2] or []", "[1,2,]"):
            self.assertFalse(grade(c, s)[0])
        self.assertTrue(grade(c, "[1,  2]")[0])

    @unittest.skipUnless((HERE / "deck/plan.json").exists(), "Requires optional experiment input deck/plan.json")
    def test_independent_oracles(self):
        for j in (1, 2):
            k = j + 4
            self.assertEqual(
                CASES["binary" + str(j)]["expected"],
                sum(
                    x.count("1") == 2 and "11" not in x
                    for x in map("".join, itertools.product("01", repeat=k + 1))
                ),
            )
            n = [5, 8][j - 1]
            self.assertEqual(
                CASES["stars" + str(j)]["expected"],
                sum(sum(x) == n for x in itertools.product(range(n + 1), repeat=3)),
            )
            self.assertEqual(
                CASES["factor" + str(j)]["expected"],
                len(str(math.factorial(n * 21))) - len(str(math.factorial(n * 21)).rstrip("0")),
            )
            self.assertEqual(CASES["digits" + str(j)]["expected"], [24, 72][j - 1])
        self.assertEqual(CASES["dow1"]["expected"], "Friday")
        self.assertEqual(CASES["dow2"]["expected"], "Monday")

    @unittest.skipUnless((HERE / "deck/plan.json").exists(), "Requires optional experiment input deck/plan.json")
    def test_panel_repeats(self):
        rows = panel(HERE / "deck")
        self.assertEqual(len(rows), 54)
        self.assertEqual(len({r["id"] for r in rows}), 54)
        self.assertTrue(all(a["source"] != b["source"] for a, b in zip(rows, rows[1:])))
        self.assertEqual(len({x["prompt"] for x in rows}), 18)


class Decisions(unittest.TestCase):
    def test_sign(self):
        self.assertEqual(sign(0, 0), 1)
        self.assertEqual(sign(7, 0), 1 / 64)
        self.assertEqual(sign(3, 4), 1)
        self.assertEqual(holm(dict(a=0.002, b=0.003, c=0.2)), dict(a=0.006, b=0.006, c=0.2))

    def test_sign_screen(self):
        curve = operating_curve(36, 0.025)
        self.assertIsNone(curve[5]["min_wins"])
        self.assertEqual(curve[6]["min_wins"], 7)
        self.assertTrue(all(0 <= row["fair_sign"] <= 0.0125 for row in curve))

    @unittest.skipUnless((HERE / "deck/plan.json").exists(), "Requires optional experiment input deck/plan.json")
    def test_controls(self):
        results = simulate(D[0], D[2])
        self.assertEqual([k for k, v in results.items() if not v["blockers"]], ["improve"])
        self.assertEqual(results["duplicate"]["groups"], 36)

    def test_all_repeat_patterns(self):
        for bits in itertools.product([0, 1], repeat=6):
            a, b = bits[:3], bits[3:]
            self.assertEqual(classify(a, b) == "fixed", max(a) < min(b))
            self.assertEqual(classify(a, b) == "lost", min(a) > max(b))
            self.assertEqual(classify(a, b) == "unstable", len(set(a)) > 1 or len(set(b)) > 1)

    @unittest.skipUnless((HERE / "deck").exists(), "Requires optional experiment input deck")
    def test_wrong_plan(self):
        with tempfile.TemporaryDirectory() as p:
            dest = Path(p) / "deck"
            shutil.copytree(HERE / "deck", dest)
            with (dest / "a.json").open("ab") as f:
                f.write(b"\n")
            with self.assertRaisesRegex(ValueError, "changed deck"):
                deck_data(dest)

    @unittest.skipUnless((HERE / "deck/plan.json").exists(), "Requires optional experiment input deck/plan.json")
    def test_reordered(self):
        cfg = dict(D[1]["i0"], suite=D[0]["orders"]["a"])
        with self.assertRaisesRegex(ValueError, "reordered"):
            batch(HERE / "trials/i0a", cfg, D[2][::-1])

    @unittest.skipUnless((HERE / "deck/plan.json").exists(), "Requires optional experiment input deck/plan.json")
    def test_damaged_receipt(self):
        with tempfile.TemporaryDirectory() as p:
            dest = Path(p) / "trial"
            shutil.copytree(
                HERE / "trials/i0a", dest, ignore=shutil.ignore_patterns("*.bin", "*.safetensors")
            )
            with (dest / "raw.jsonl").open("ab") as f:
                f.write(b"\n")
            with self.assertRaisesRegex(ValueError, "receipt"):
                batch(dest, {}, D[2])

    @unittest.skipUnless((HERE / "deck/plan.json").exists(), "Requires optional experiment input deck/plan.json")
    def test_wrong_hooks(self):
        with tempfile.TemporaryDirectory() as p:
            dest = Path(p) / "trial"
            shutil.copytree(
                HERE / "trials/i0a", dest, ignore=shutil.ignore_patterns("*.bin", "*.safetensors")
            )
            log = dest / "engine.log"
            log.write_text("Mid-Loop ONLINE WhiteMatter(L23->L6)=ONLINE(LEARNED)")
            rec = dest / "receipt.json"
            rec.write_text(json.dumps(dict(read(rec), log=sha(log))))
            with self.assertRaisesRegex(ValueError, "hook"):
                batch(dest, read(dest / "config.json"), D[2])


class Splicing(unittest.TestCase):
    def setUp(self):
        self.a = file_bytes({"a": 1.0, "b": 2.0, "c": 3.0})
        self.b = file_bytes({"c": 4.0, "a": 1.0, "b": 5.0})
        self.compiler = Compiler(self.a, self.b, {"x": "b", "y": "c"})

    def test_atomic_tensor_copy(self):
        p = Parent(self.compiler.build(["x"]))
        for name in "abc":
            self.assertEqual(
                p.tensor(name), (self.compiler.b if name == "b" else self.compiler.a).tensor(name)
            )
        self.assertEqual(self.compiler.build([]), self.a)
        self.assertEqual(self.compiler.build(["y", "x"]), self.b)

    def test_restore(self):
        with tempfile.TemporaryDirectory() as d:
            recipe = self.compiler.recipe(["x"])
            target = Path(d) / "restore.safetensors"
            self.compiler.restore(recipe, target)
            self.assertEqual(sha(target), recipe["sha256"])
            with self.assertRaises(FileExistsError):
                self.compiler.restore(recipe, target)
            with self.assertRaises(ValueError):
                self.compiler.restore(dict(recipe, groups=["y"]), Path(d) / "bad")

    def test_shape_and_corruption(self):
        for raw in [
            self.a[:-1],
            self.a + b"x",
            file_bytes({"a": float("nan")}),
            file_bytes({"a": float("inf")}),
            b"",
        ]:
            with self.assertRaises(ValueError):
                Parent(raw)
        with self.assertRaises(ValueError):
            Compiler(self.a, file_bytes({"a": 1}), {"x": "b"})

    def test_group_errors(self):
        for patterns in ({"x": "b"}, {"x": "[bc]", "y": "c"}, {"x": "[bc]", "y": "d"}):
            with self.assertRaises(ValueError):
                Compiler(self.a, self.b, patterns)
        with self.assertRaises(ValueError):
            self.compiler.build(["x", "x"])
        with self.assertRaises(ValueError):
            self.compiler.build(["z"])

    def test_full_and_control(self):
        self.assertEqual(set(cube()), set(ORDER))
        self.assertEqual(set(cube()["full"]) - set(cube()["7"]), {"dormant"})
        self.assertEqual(cube()["null"], ["dormant"])

    def test_low_rank_identity(self):
        rng = np.random.default_rng(21)
        a = rng.normal(size=(3, 9))
        b = rng.normal(size=(5, 3))
        t = np.diag([0.1, 3, 2])
        row = geometry(a, b, t @ a, b @ np.linalg.inv(t))
        self.assertTrue(row["effective_zero"])
        self.assertEqual(row["rank_95"], 0)

    def test_dense_reference(self):
        rng = np.random.default_rng(11)
        for r1, r2 in ((1, 1), (2, 4), (5, 6)):
            a, b, c, d = [rng.normal(size=s) for s in ((r1, 7), (8, r1), (r2, 7), (8, r2))]
            m = geometry(a, b, c, d)
            self.assertAlmostEqual(m["delta"], np.linalg.norm(d @ c - b @ a))
            self.assertAlmostEqual(m["operator_norm"], np.linalg.norm(d @ c - b @ a, 2))

    def test_zero_rank(self):
        u = np.zeros((3, 3))
        g = geometry(u, u, u, u)
        self.assertTrue(g["effective_zero"])
        self.assertIsNone(g["relative"])


class Repair(unittest.TestCase):
    def test_truth_tables(self):
        for y in itertools.product([0, 1], repeat=8):
            model = effects(y)
            self.assertAlmostEqual(sum(model["shapley"].values()), y[7] - y[0])
            for i, name in enumerate(["core", "gate", "coda"]):
                direct = []
                for perm in itertools.permutations([1, 2, 4]):
                    k = sum(perm[: perm.index(1 << i)])
                    direct.append(y[k + (1 << i)] - y[k])
                self.assertAlmostEqual(model["shapley"][name], sum(direct) / 6)

    def test_interaction(self):
        x = effects([0, 0, 0, 1, 0, 0, 0, 1])
        self.assertEqual(x["minimal"], ["core + gate"])
        self.assertEqual(x["interactions"], {"core + gate": 1})

    def test_conflict(self):
        s = [{"a", "b"}, {"b", "c"}] * 4
        self.assertEqual(conflict(s, {"a", "b", "c"}), ["a", "c"])

    def test_no_path(self):
        sets = [{"x"}] + [set() for _ in range(6)] + [{"x"}]
        self.assertIsNone(path(sets, 0, 7, {"x"}))

    def test_minimal_rollback(self):
        r = repair(
            dict(
                cases=[
                    dict(id="fix", values=[0, 1] * 4),
                    dict(id="guard", values=[1] * 4 + [0] * 4),
                ]
            )
        )
        self.assertEqual(r["candidates"][0]["path"], [7, 3])
        self.assertEqual(r["candidates"][0]["steps"][0]["component"], "coda")
        self.assertEqual(len(r["histories"]["guard"]), 6)

    def test_noisy_control(self):
        runs = {k: {"a": {"ok": int(k == "null"), "answer": str(k == "null")}} for k in ORDER}
        summary = report([dict(id="a")], runs)
        self.assertFalse(summary["control_clean"])
        self.assertEqual(repair(summary)["status"], "control mismatch")
        del runs["3"]
        with self.assertRaises(ValueError):
            report([dict(id="a")], runs)


class FollowUp(unittest.TestCase):
    @unittest.skipUnless((HERE / "deck/plan.json").exists(), "Requires optional experiment input deck/plan.json")
    def test_transfer_is_distinct(self):
        from wsp_transfer import make

        rows = make(HERE / "panel.json", HERE / "deck")
        self.assertEqual(rows, read(HERE / "transfer/questions.json"))
        fresh = [c for c in rows if c["split"] == "new"]
        self.assertEqual(len(fresh), 24)
        self.assertEqual(len(set(c["group"] for c in fresh)), 8)
        self.assertFalse({c["prompt"] for c in fresh} & {c["prompt"] for c in CASES.values()})

    @unittest.skipUnless((HERE / "transfer/questions.json").exists(), "Requires optional experiment input transfer/questions.json")
    def test_independent_transfer_values(self):
        q = read(HERE / "transfer/questions.json")
        for c in q:
            if c["split"] != "new":
                continue
            i = int(c["id"][-1]) - 1
            # 1/True/1.0 collapse, as do 0/False and n/float(n). The string stays distinct.
            correct = {
                "binary": [20, 35, 56],
                "closure": [24, 40, 60],
                "table": [28, 23, 19],
                "keys": [5, 6, 6],
                "iter": [13, 23, 31],
                "gcd": [7, 9, 31],
                "hand": [42, 102, 168],
                "reverse": ["eettimmoc", "repeekkoob", "elatelttat"],
            }
            self.assertEqual(c["expected"], correct[c["group"]][i], c["id"])

    def test_graph(self):
        from wsp_lineage import active_edges

        edges = active_edges()
        self.assertEqual(len(set(edges)), 12)
        for x, y in edges:
            self.assertLess(int(x), int(y))
            self.assertEqual((int(x) ^ int(y)).bit_count(), 1)

    def test_orthogonal_interaction(self):
        from wsp_repair import trace

        sets = [{"x"} if mask.bit_count() % 2 == 0 else set() for mask in range(8)]
        for history in trace(sets, "x"):
            self.assertEqual([v["kind"] for v in history["changes"]], ["lost", "fixed", "lost"])

    @unittest.skipUnless((HERE / "viewer.html").exists(), "Requires optional experiment input viewer.html")
    def test_no_script_injection(self):
        from wsp_report import render

        s = render(HERE, {"answer": "</script><script>alert(0)</script>"})
        self.assertNotIn("<script>alert(0)", s)
        self.assertEqual(s.count("</script>"), 2)

    @unittest.skipUnless((HERE / "cube_recipes/audit.json").exists(), "Requires optional experiment input cube_recipes/audit.json")
    def test_real_recipes(self):
        audit = read(HERE / "cube_recipes/audit.json")
        witness = read(HERE / "verified_models.json")
        for k, parts in cube().items():
            r = read(HERE / "cube_recipes" / (k + ".json"))
            self.assertEqual(set(r["groups"]), set(parts))
            self.assertEqual(
                r["changes"], {t: v for t, v in audit["tensors"].items() if v["group"] in parts}
            )
            self.assertEqual(witness["recipes"][k]["adapter"], r["sha256"])
            self.assertEqual(witness["recipes"][k]["tensors"], 289)

    @unittest.skipUnless((HERE / "ablation/q3m0/raw.jsonl").exists(), "Requires optional experiment input ablation/q3m0/raw.jsonl")
    def test_qwen_noop(self):
        from wsp_report import control_matches

        self.assertEqual(control_matches(HERE), {"null": 16, "full": 16})


class Sentinels(unittest.TestCase):
    def test_signed_coverage(self):
        from wsp_sentinels import design

        rows = [
            dict(id="a", values=[0, 1] * 4),
            dict(id="b", values=[1, 0] * 4),
            dict(id="c", values=[1, 0] * 4),
        ]
        result = design({"cases": rows})
        self.assertEqual(result["selected"], ["a", "b"])
        self.assertEqual(result["observed_signs"], 8)
        self.assertEqual(design({"cases": rows}, ["c"])["selected"], ["a", "c"])

    def test_control_veto(self):
        from wsp_sentinels import design

        with self.assertRaises(ValueError):
            design({"cases": [dict(id="x", values=[1] * 8, suspect=True)]})

    def test_minimum_beats_greedy(self):
        from wsp_sentinels import minimum

        self.assertEqual(minimum({"a": {1, 2, 3, 4}, "b": {1, 2, 5}, "c": {3, 4, 6}}), ["b", "c"])


class Timing(unittest.TestCase):
    def test_delay_isolated(self):
        from wsp_health import summarize

        rows = [
            dict(study="x", engine="e", id="foo", run=str(i), tokens=9, prompt_ms=t, wall_s=10)
            for i, t in enumerate([1100, 900, 3120])
        ]
        rows.append(dict(rows[0], engine="y", run="x", prompt_ms=999999))
        self.assertEqual(summarize(rows)["flagged_runs"], ["2"])
        rows[2]["tokens"] = 12
        self.assertFalse(summarize(rows)["alerts"])

    def test_no_alert_on_tiny_delays(self):
        from wsp_health import summarize

        rows = [
            dict(study="x", engine="e", id="foo", run=str(i), tokens=9, prompt_ms=t, wall_s=1)
            for i, t in enumerate([1, 2, 900])
        ]
        self.assertFalse(summarize(rows)["alerts"])


class IncompleteTests(unittest.TestCase):
    def test_bounds_enclose_every_completion(self):
        from wsp_bounds import bounds

        for bits in itertools.product([0, 1], repeat=8):
            x = list(bits)
            x[1] = x[6] = None
            interval = bounds(x)
            complete = effects(bits)
            self.assertEqual(interval["completions"], 4)
            self.assertLessEqual(set(interval["always_minimal"]), set(complete["minimal"]))
            for key, value in complete["shapley"].items():
                lo, hi = interval["credits"][key]
                self.assertLessEqual(lo, value)
                self.assertGreaterEqual(hi, value)

    def test_reuse_refuses_partial(self):
        from wsp_cube import reuse_completed

        with tempfile.TemporaryDirectory() as d:
            root = Path(d) / "out"
            root.mkdir()
            old = Path(d) / "old"
            old.mkdir()
            for p in (root, old):
                (p / "manifest.json").write_text('{"panel":"locked"}')
            (old / "q3m0").mkdir()
            (old / "q3m0/raw.jsonl").write_text("partial row")
            self.assertFalse(reuse_completed(old, root, [], {}, {}))
            self.assertFalse((root / "q3m0").exists())
            (old / "manifest.json").write_text('{"panel":"different"}')
            with self.assertRaisesRegex(ValueError, "resume manifest"):
                reuse_completed(old, root, [], {}, {})


class Replication(unittest.TestCase):
    @unittest.skipUnless((HERE / "triplets/plan.json").exists(), "Requires optional experiment input triplets/plan.json")
    def test_triplets_are_contrasts(self):
        from wsp_triplets import cases, validate

        rows = validate(HERE)
        self.assertEqual(rows, cases())
        self.assertEqual(len({c["group"] for c in rows}), 16)
        for key in {c["block"] for c in rows}:
            a, b, c = sorted((r for r in rows if r["block"] == key), key=lambda t: t["id"])
            self.assertEqual(a["expected"], b["expected"])
            self.assertNotEqual(a["expected"], c["expected"])

    def test_triplet_reference_by_independent_methods(self):
        from wsp_triplets import cases

        vals = {c["id"]: c["expected"] for c in cases()}
        for i, n in enumerate([7, 9]):
            step = 3 + i
            for suffix, total in [("a", n), ("c", n + 1)]:
                count = sum(
                    sum(t) == total
                    for j in range(total + 1)
                    for t in itertools.product([1, step], repeat=j)
                )
                self.assertEqual(vals[f"coin{i}{suffix}"], count)
                self.assertEqual(
                    vals[f"ballot{i}{suffix}"], len(list(itertools.combinations(range(total), 3)))
                )
            values = [n, [11, 14][i], [2, 5][i], step]
            it = iter(values)
            next(it)
            values.pop(0)
            self.assertEqual(vals[f"cursor{i}a"], sum(it))

    def test_triplet_score(self):
        from wsp_triplets import stable

        self.assertEqual(stable([[1] * 3, [1] * 3])["pass_all"], 1)
        failure = stable([[1, 0, 1], [1, 1, 0]])
        self.assertEqual(
            failure, dict(pass_all=0, missed_rewrite=True, missed_change=True, order_flip=True)
        )
        with self.assertRaises(ValueError):
            stable([[1, 1], [1, 1, 1]])

    def test_triplet_interactions(self):
        from wsp_triplets import ORDER, cases, summarize, tag

        rows = cases()
        data = {
            tag(key, order): {c["id"]: dict(ok=int(key == "full2"), answer="x") for c in rows}
            for key, order in ORDER
        }
        r = summarize(rows, data)
        self.assertEqual(set(r["interactions"].values()), {1})
        self.assertEqual(r["comparisons"]["base1-full2"]["net"], 32)
        self.assertLess(r["comparisons"]["base1-full2"]["holm"], 0.05)

    @unittest.skipUnless((HERE / "deck").exists(), "Requires optional experiment input deck")
    def test_registered_linux_build(self):
        with tempfile.TemporaryDirectory() as d:
            dst = Path(d) / "deck"
            shutil.copytree(HERE / "deck", dst)
            (dst / "runtime.json").write_text("{}")
            with self.assertRaisesRegex(ValueError, "unregistered replica"):
                deck_data(dst)

    @unittest.skipUnless((HERE / "deck/plan.json").exists(), "Requires optional experiment input deck/plan.json")
    def test_colon_mapping_needs_each_step(self):
        from wsp_review import review

        ans = "C → E, A → C, T → V: **ECV**"
        for s, want in [
            (ans, True),
            (ans.replace("C → E", "C → F"), False),
            (ans + " or ECT", False),
            (ans.replace("ECV", "ABC"), False),
        ]:
            self.assertEqual(review(CASES["shift1"], s)[0], want)
        self.assertFalse(review(CASES["shift1"], ans, "length")[0])

    @unittest.skipUnless((HERE / "state/cases.json").exists(), "Requires optional experiment input state/cases.json")
    def test_checked_bytes(self):
        from wsp_review import review

        c = next(x for x in read(HERE / "state/cases.json") if x["source"] == "bytes")
        self.assertTrue(review(c, "11289 bytes")[0])
        for s in ["11289 bits", "11289 bytes or 100", "11289 bytes 2", "11290 bytes"]:
            self.assertFalse(review(c, s)[0])

    @unittest.skipUnless((HERE / "transfer/questions.json").exists(), "Requires optional experiment input transfer/questions.json")
    def test_false_proofs(self):
        from wsp_review import review
        from wsp_triplets import cases

        rows = {r["id"]: r for r in read(HERE / "transfer/questions.json") + cases()}
        for k, good, bad in [
            ("new_binary2", "C(7,3) = 35", "C(7,4) = 35"),
            ("new_table1", "12 + 5 + 6 + 5 = 28", "12 + 6 + 6 + 4 = 28"),
            ("stride1b", "18 + 14 + 10 + 6 = 48", "18 + 14 + 11 + 5 = 48"),
            ("paths1a", "C(9,4) = 126", "C(8,4) = 126"),
            ("signed1b", "**Sum = -9**", "**Sum = 9**"),
            ("inventory0c", "77 + (3 × 2) = 83 items", "77 - (3 × 2) = 83 items"),
        ]:
            self.assertTrue(review(rows[k], good)[0], good)
            self.assertFalse(review(rows[k], bad)[0], bad)

    def test_missing_corners_are_excluded(self):
        from wsp_portability import portable_edges

        r = dict(
            cases=[dict(id="q", values=[0, None, 1, 1, 0, 0, 0, 0])],
            present=[0, 2, 3, 4, 5, 6, 7],
        )
        edges = portable_edges(r, r)
        self.assertEqual(len(edges), 9)
        self.assertTrue(all(1 not in (x["start"], x["end"]) for x in edges))
        self.assertEqual(edges[0]["gains"], ["q"])

    def test_cross_system_rejects_recipe_drift(self):
        from wsp_portability import compare_runs

        with tempfile.TemporaryDirectory() as d:
            for name, n in [("x", 1), ("y", 2)]:
                folder = Path(d) / name
                folder.mkdir()
                (folder / "config.json").write_text(json.dumps(dict(engine=name, weights=n)))
            with self.assertRaisesRegex(ValueError, "unmatched"):
                compare_runs(Path(d) / "x", Path(d) / "y", [])

    def test_clock_requires_repeatability(self):
        from wsp_clock import STEPS, compare

        def arm(ms):
            return dict(
                correct=[0] * 3,
                cases=[
                    dict(
                        id="i",
                        expected=2,
                        scores=[1, 0, 1] if ms == 10 else [0] * 3,
                        answers=["x"] * 3,
                    )
                ],
            )

        obj = compare(
            {p + "t" + str(ms): arm(ms) for p in "03" for ms in STEPS}, {"0": 54, "3": 53}
        )
        self.assertEqual(obj["profiles"]["0"]["unstable"], ["i"])
        self.assertFalse(obj["profiles"]["3"]["sensitive"])
        self.assertFalse(obj["control_ok"])


class CheckpointIdentification(unittest.TestCase):
    def test_optimal_depth(self):
        from wsp_identify import optimum

        codes = {str(i): list(v) for i, v in enumerate(itertools.product((0, 1), repeat=3))}
        t = optimum(["a", "b", "c"], codes)
        self.assertEqual((t["depth"], t["total"]), (3, 24))

    def test_ambiguity(self):
        from wsp_identify import locate

        codes = {"A": [1, 0], "B": [1, 0], "C": [0, 0]}
        self.assertEqual(locate(["a", "b"], codes, {"a": 1})["compatible"], ["A", "B"])
        self.assertIsNone(locate(["a", "b"], codes, {"a": 1})["next"])
        self.assertEqual(locate(["a", "b"], codes, {"b": 1})["status"], "unknown")
        self.assertEqual(locate(["a", "b"], codes, {"b": 1}, 1)["status"], "ambiguous")
        with self.assertRaises(ValueError):
            locate(["a", "b"], codes, {"c": 1})

    def test_noise_retains_true_candidate(self):
        from wsp_identify import locate

        codes = {"a": [1, 0, 1], "b": [1, 1, 1]}
        sample = dict(x=1, y=1, z=1)
        self.assertEqual(locate(list(sample), codes, sample, 1)["compatible"], ["a", "b"])

    @unittest.skipUnless((HERE / "deck/plan.json").exists(), "Requires optional experiment input deck/plan.json")
    def test_grades_fail_closed(self):
        from wsp_identify import grades

        c = CASES["lcm2"]
        r = dict(id=c["id"], answer="408", done="DONE 2 2 0 0 length")
        self.assertEqual(grades([c], [r])[c["id"]], 0)
        with self.assertRaises(ValueError):
            grades([c], [r, r])
        with self.assertRaises(ValueError):
            grades([c], [dict(r, done="")])


if __name__ == "__main__":
    unittest.main()
