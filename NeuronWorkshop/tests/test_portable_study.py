"""Keep the public 208 study figures reproducible from the included aggregate records."""

from pathlib import Path
import unittest
import json

from workshop_core.common import digest, hashfile

ROOT = Path(__file__).resolve().parents[1]


def report(name):
    return json.loads((ROOT / "evidence" / "208" / (name + ".json")).read_bytes())


class Records(unittest.TestCase):
    def test_held_out_inputs_and_negative_decisions(self):
        plan = report("digits-plan")
        evidence = report("digits-results")
        self.assertEqual(digest(plan), evidence["registration"])
        self.assertEqual(hashfile(ROOT / "examples/halves.py"), plan["script"])
        self.assertEqual([r["seed"] for r in plan["arms"]], [813, 2971, 5039])
        self.assertEqual(plan["conditions"], evidence["protocol"])
        self.assertEqual(
            (plan["training"], plan["selection"], evidence["test_inputs"]),
            (3100, 723, 1797),
        )
        outputs = []
        for registration, run in zip(plan["arms"], evidence["arms"], strict=True):
            self.assertEqual(run["seed"], registration["seed"])
            self.assertEqual(registration["original_coefficients"], 8840)
            self.assertGreater(registration["new_nonzero_connections"], 0)
            for side in ("left", "right"):
                self.assertEqual(run["source_check"][side]["disagreements"], 0)
                d = run["outputs"][side]
                outputs.append(d)
                self.assertEqual(d["passes_per_revision"], 6)
                self.assertEqual(
                    d["candidate"] - d["baseline"], d["gains"] - d["losses"]
                )
                self.assertGreater(d["losses"], 0)
                self.assertFalse(d["eligible"])
            after = [v for v in run["influence"]["after"] if v["source"] != v["target"]]
            self.assertEqual(len(after), 2)
            self.assertTrue(all(min(x["affected"]) > 0 for x in after))
        totals = [
            sum(x[k] for x in outputs)
            for k in ["questions", "baseline", "candidate", "gains", "losses", "review"]
        ]
        self.assertEqual(totals, [10782, 9459, 10464, 1062, 57, 0])

    def test_browser_vs_native(self):
        native = report("digits-results")
        web = report("browser-results")
        self.assertEqual(web["registration"], native["registration"])
        outputs = {
            (a["seed"], k): v for a in native["arms"] for k, v in a["outputs"].items()
        }
        self.assertEqual(
            set(outputs), {(v["seed"], v["output"]) for v in web["comparisons"]}
        )
        self.assertTrue(web["same_answers_and_stops"])
        self.assertEqual(sum(r["score_changes"] for r in web["comparisons"]), 122196)
        self.assertEqual(web["total"], 129384)
        self.assertAlmostEqual(web["max_abs"], 5.7220458984375e-06)
        for item in web["comparisons"]:
            ref = outputs[item["seed"], item["output"]]
            self.assertEqual(item["native"], ref["report"])
            self.assertNotEqual(item["web"], item["native"])
            self.assertEqual(
                item["matched"], 2 * ref["questions"] * ref["passes_per_revision"]
            )
            self.assertEqual(item["scores"], item["matched"])
            self.assertEqual(item["unmatched_ranks"], 0)
            self.assertTrue(item["blocked"])
            self.assertFalse(item["passed"])

    def test_static_adapter_record(self):
        trace = report("adapters")
        self.assertFalse(trace["frameworks_loaded"])
        rows = trace["cases"]
        self.assertEqual(len({r["case"] for r in rows}), 18)
        self.assertEqual(sum(r["weights"] for r in rows), 48)
        self.assertTrue(
            all(
                r["exact_undo"] and r["batches"] == [1, 3, 6] and r["effect"] > 1e-4
                for r in rows
            )
        )
        self.assertLess(max(r["max_absolute_error"] for r in rows), 1.44e-6)

    def test_engine_checks_and_storage_scope(self):
        native = report("native")
        self.assertTrue(native["torch_zip"][1]["exact_files"])
        self.assertFalse(native["torch_zip"][0]["uses_torch"])
        self.assertEqual(native["torch_zip"][1]["native_tensor_mismatches"], 0)
        pipeline = native["diffusers"]
        self.assertGreater(pipeline["changed_values"], 0)
        self.assertTrue(pipeline["exact_files"])
        self.assertEqual(pipeline["mismatches"], 0)
        self.assertEqual(sorted(r["bits"] for r in native["mlx"]), [2, 3, 4, 5, 6, 8])
        self.assertEqual(len(native["bnb"]), 12)
        self.assertTrue(
            all(r["native_mismatches"] == 0 and r["recovered"] for r in native["bnb"])
        )
        for tag, row in report("roundtrip").items():
            self.assertTrue(row["exact_files"] and row["input_unchanged"])
            self.assertIsNone(row["native_check"])
            self.assertFalse(row["graded"])
            original, edited = report("atlas-" + tag)
            self.assertEqual(original["totals"]["changed"], 0)
            self.assertEqual(edited["totals"]["changed"], row["verified_changes"])
            self.assertEqual(edited["totals"]["reversed_sign"], row["verified_changes"])

    def test_numerics_and_limits(self):
        for n in (384, 1024):
            cases = report(f"path-{n}")
            self.assertEqual(len(cases), 3)
            for r in cases:
                self.assertEqual(r["width"], n)
                self.assertEqual(r["decision_mismatches"], 0)
                self.assertEqual(r["residual_estimate_violations"], 0)
                self.assertGreater(r["ratio"], 0)
        prefix = report("prefix")
        self.assertTrue(prefix["matched"] and prefix["stable"])
        self.assertFalse(prefix["exact"])
        self.assertEqual(len(prefix["measurements"]), 42)
        self.assertEqual(report("credit")["verified"], 32805)
        self.assertEqual(len(report("staging")["ids"]), 8)


if __name__ == "__main__":
    unittest.main()
