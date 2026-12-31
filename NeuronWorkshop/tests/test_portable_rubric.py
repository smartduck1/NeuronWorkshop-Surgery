"""Sensitivity is a read-only check. Additional forms can conceal losses too."""

from __future__ import annotations

import argparse
import copy
from pathlib import Path
import tempfile
import unittest

import numpy as np

from workshop_core import Project, evaluate
from workshop_core.browser import BrowserDrive
from workshop_core.cli import add_commands, execute
from workshop_core.common import WorkshopError, canonical, loads, digest, json_new
from workshop_core.evaluation import check_evidence
from workshop_core.rubric import audit_grades
from workshop_core.runners import response


class Wording(unittest.TestCase):
    def setUp(self):
        box = tempfile.TemporaryDirectory()
        self.addCleanup(box.cleanup)
        self.root = Path(box.name)
        p = self.root / "model.npy"
        np.save(p, np.array([1.0], dtype=np.float32))
        self.project = Project(p, self.root / "history")
        self.first = self.project.stage(
            dict(edits=[dict(target="array", op="add", slice=[0], value=1.0)])
        )
        self.second = self.project.stage(
            dict(edits=[dict(target="array", op="add", slice=[0], value=1.0)]),
            parent=self.first,
        )
        self.panel = dict(
            batches=[1, 3],
            repeats=2,
            split="test",
            cases=[
                dict(
                    id="fruit",
                    input="first private prompt",
                    accept=["A"],
                    grade="fold",
                    group="route",
                    families=["version-1"],
                ),
                dict(
                    id="access",
                    input="second private prompt",
                    accept=["B"],
                    grade="text",
                    group="route",
                    families=["version-1", "shared"],
                ),
                dict(
                    id="verb",
                    input="different question",
                    accept=["C"],
                    group="noun",
                    families=["shared"],
                ),
                dict(id="arithmetic", input="two", accept=[2], grade="numeric"),
                dict(id="vector", input=1.0, accept=[[1, 2]], grade="items"),
            ],
        )

    def record(self, partial=False):
        class Engine:
            identity = "readout"

            def __call__(self, path, request):
                slot = int(np.load(path)[0]) - 1
                values = dict(
                    fruit=["x", "Reply A", "C"],
                    access=["B", "B", "Answer: B"],
                    verb=["The answer is C", "C", "C"],
                    arithmetic=["2", "2", "2"],
                    vector=[[1, 2]] * 3,
                )
                rows = []
                for item in request["items"]:
                    k = item["id"]
                    val = values[k][slot]
                    stop = "stop"
                    if (
                        partial
                        and k == "fruit"
                        and slot == 1
                        and request["batch_size"] == 3
                        and request["repeat"] == 1
                    ):
                        stop = "length"
                    rows.append(dict(id=k, answer=val, stop=stop))
                return response(request, rows)

        return evaluate(self.project, self.second, self.panel, Engine())

    def test_loss_at_intermediate_depth_and_removed_gain(self):
        report = self.record()
        raw = canonical(report)
        review = audit_grades(report, include_answers=True, include_panel=True)
        self.assertTrue(review["diagnostic_only"])
        self.assertEqual(review["new_losses"], ["fruit"])
        self.assertEqual(review["removed_losses"], ["access"])
        self.assertEqual(review["removed_gains"], ["verb"])
        self.assertEqual(review["matched_cases"], 3)
        self.assertEqual(review["alternative"]["losses"], ["fruit"])
        self.assertEqual(review["recorded"]["losses"], ["access"])
        self.assertEqual(review["details"][0]["earlier"]["depth"], 1)
        self.assertEqual(review["details"][0]["earlier"]["answer"], "Reply A")
        self.assertEqual(review["details"][0]["outcome"]["answer"], "C")
        self.assertFalse(review["details"][0]["outcome"]["accepted"])
        self.assertEqual(review["families"]["recorded"]["count"], 3)
        self.assertEqual(review["families"]["alternative"]["variants"], 1)
        self.assertEqual(review["families"]["alternative"]["lost"], 1)
        self.assertEqual(review["validation_panel"]["split"], "validation")
        self.assertEqual(
            review["validation_panel_id"], digest(review["validation_panel"])
        )
        self.assertEqual(
            review["validation_panel"]["cases"][-2:], self.panel["cases"][-2:]
        )
        self.assertEqual(canonical(report), raw)
        self.assertNotIn("eligible", review)
        with self.assertRaises(ValueError):
            check_evidence(review)
        with self.assertRaises(ValueError):
            self.project.bake(self.second, self.root / "out", evidence=review)
        self.assertFalse((self.root / "out").exists())

    def test_specific_groups_unicode_and_all_passes(self):
        report = self.record(True)
        check = audit_grades(report, dict(groups=["route"], forms=["reply {answer}"]))
        self.assertEqual(check["new_losses"], ["fruit"])
        self.assertEqual(check["removed_gains"], [])
        self.assertEqual(check["incomplete_cases"], ["fruit"])
        self.assertEqual(check["incomplete_counts"], {"length": 1})
        self.assertIn("fruit", check["alternative"]["review"])
        self.assertEqual(check["alternative"]["losses"], ["access", "fruit"])
        more = audit_grades(
            report,
            dict(alternatives=dict(access=["Answer: B", "答え B", "B"])),
            include_panel=True,
        )
        self.assertEqual(more["added_forms"], 2)
        self.assertEqual(more["removed_losses"], ["access"])
        self.assertIn("答え B", more["validation_panel"]["cases"][1]["accept"])
        self.assertEqual(audit_grades(report, {})["changed_cases"], [])

    def test_never_read_partial_as_answer_or_negation(self):
        report = self.record()
        for row in report["payload"]["runs"][self.first]:
            for item in row["rows"]:
                if item["id"] == "fruit":
                    item["stop"] = "unknown"
        from workshop_core.evaluation import _summarize

        report["id"] = digest(report["payload"])
        report["summary"] = _summarize(report["payload"])
        alt = audit_grades(report)
        self.assertEqual(alt["incomplete_counts"], {"unknown": 4})
        self.assertEqual(alt["new_losses"], [])
        self.assertEqual(
            audit_grades(self.record(), dict(forms=["Do not reply {answer}"]))[
                "changed_cases"
            ],
            [],
        )
        self.assertIn("fruit", alt["alternative"]["review"])

    def test_sensitive_text_opt_in_and_bounded_detail(self):
        result = audit_grades(self.record(), detail=1)
        self.assertEqual(len(result["details"]), 1)
        self.assertEqual(len(result["changed_cases"]), 3)
        self.assertNotIn(b"Reply A", canonical(result))
        self.assertNotIn(b"private prompt", canonical(result))
        self.assertNotIn("validation_panel", result)
        self.assertEqual(audit_grades(self.record(), detail=0)["details"], [])

    def test_refuse_corruption_and_unsafe_rules(self):
        report = self.record()
        for rules in [
            dict(groups=[]),
            dict(groups=["missing"]),
            dict(groups=[1]),
            dict(forms=["{answer}"]),
            dict(forms=["{}"]),
            dict(forms=["{answer} {answer}"]),
            dict(forms=["{x}{answer}"]),
            dict(forms=["X{answer}"] * 33),
            dict(forms=["{answer}."], split="test"),
            [],
            dict(alternatives=dict(missing=["v"])),
            dict(alternatives=dict(arithmetic=["two"])),
            dict(alternatives=dict(vector=["v"])),
            dict(alternatives=dict(access=[" "])),
            dict(groups=["route"], alternatives=dict(verb=["x"])),
        ]:
            with self.subTest(rule=rules), self.assertRaises(ValueError):
                audit_grades(report, rules)
        for key in ("summary", "payload"):
            other = copy.deepcopy(report)
            other[key]["changed"] = True
            with self.assertRaises(ValueError):
                audit_grades(other)
        with self.assertRaises(ValueError):
            audit_grades(report, detail=True)
        with self.assertRaises(ValueError):
            audit_grades(report, include_answers=1)

    def test_live_chain_and_cli(self):
        from wsp_tools.wsp_live_surgery import LiveChain

        ev = self.root / "report.json"
        panel = self.root / "validation.json"
        out = self.root / "audit.json"
        policy = self.root / "policy.json"
        json_new(ev, self.record())
        json_new(policy, dict(forms=["Reply {answer}"]))
        parser = argparse.ArgumentParser()
        add_commands(parser.add_subparsers(dest="action"))
        args = parser.parse_args(
            [
                "audit-grades",
                str(ev),
                "--policy",
                str(policy),
                "--panel-out",
                str(panel),
                "--out",
                str(out),
            ]
        )
        value = execute(args)
        self.assertEqual(value["new_losses"], ["fruit"])
        self.assertEqual(loads(out.read_bytes()), value)
        p = loads(panel.read_bytes())
        self.assertEqual(p["split"], "validation")
        self.assertIs(type(p["cases"][-1]["input"]), float)
        self.assertEqual(
            LiveChain.audit_grades(ev, dict(forms=["Reply {answer}"])), value
        )
        with self.assertRaises(ValueError):
            execute(args)

    def test_read_only_studio_and_web(self):
        drive = BrowserDrive(self.root / "Web")
        np.savez(drive.studio.inputs / "weights.npz", W=np.eye(2, dtype="f4"))

        def call(action, **extra):
            return drive.run(dict(action=action, project="Lab", **extra))

        call("create", kind="tensor", model="weights.npz")
        ref = call(
            "stage",
            plan=dict(edits=[dict(target="W", op="set", slice=[0, 0], value=3.0)]),
        )["revision"]
        score = call(
            "grade",
            revision=ref,
            runtime=dict(type="dense", layers=[dict(weight="W")]),
            name="One",
            panel=dict(cases=[dict(id="x", input=[0.25, 0.5], accept=[0])]),
        )
        old = drive.generation
        saved = call(
            "audit_grades",
            revision=ref,
            report="One",
            evidence_id=score["id"],
            draft=True,
            json_fields=dict(settings='{"forms":["Reply {answer}"]}'),
        )
        self.assertEqual(loads(saved["panel_json"])["split"], "validation")
        self.assertEqual(saved["affected_cases"], 0)
        self.assertEqual(call("evidence", report="One")["id"], score["id"])
        with self.assertRaises(WorkshopError):
            call("audit_grades", report="One", evidence_id="0" * 64)
        with self.assertRaises(WorkshopError):
            call("audit_grades", report="One", evidence_id=score["id"], revision="base")
        self.assertEqual(old, drive.generation)


if __name__ == "__main__":
    unittest.main()
