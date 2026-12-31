"""Migration diagnostics must reject changed tasks and reveal losses hidden by totals."""

from __future__ import annotations

import copy
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from workshop_core import Project, evaluate
from workshop_core.browser import BrowserDrive
from workshop_core.common import WorkshopError, canonical, json_new, loads
from workshop_core.parity import compare_reports
from workshop_core.runners import Sequential, response
from workshop_core.studio import Studio, decode_forms


class Pair(unittest.TestCase):
    def setUp(self):
        d = tempfile.TemporaryDirectory()
        self.addCleanup(d.cleanup)
        self.root = Path(d.name)
        p = self.root / "A.npz"
        np.savez(p, W=np.array([[1, 0.5], [0, 1]], dtype="f4"))
        self.j = Project(p, self.root / "experiment")
        self.rev = self.j.stage(
            dict(edits=[dict(target="W", op="set", slice=[1, 1], value=2)])
        )
        self.cases = [
            dict(id=f"q{i}", input=[x, 1.0], accept=["yes", "YES"])
            for i, x in enumerate([0, 1, 2])
        ]

    def record(self, f, *, name="local", cases=None, batches=None):
        class Host:
            identity = name

            def __call__(self, path, request):
                with np.load(path) as m:
                    edited = int(m["W"][1, 1] == 2)
                rows = []
                for item in request["items"]:
                    val = f(
                        edited,
                        int(item["id"][1:]),
                        request["batch_size"],
                        request["repeat"],
                    )
                    if not isinstance(val, dict):
                        val = {"answer": val}
                    rows.append({"id": item["id"], "stop": "stop", **val})
                return response(request, rows)

        panel = dict(cases=cases or self.cases, batches=batches or [1, 3], repeats=2)
        return evaluate(self.j, self.rev, panel, Host())

    def test_equal_totals_hide_a_new_failure(self):
        ref = self.record(lambda edited, i, *_: "yes" if i != 0 and edited else "no")
        other = self.record(
            lambda edited, i, *_: "yes" if i != 2 and edited else "no", name="other"
        )
        pair = compare_reports(ref, other)
        self.assertEqual(pair["reference"]["candidate"], 2)
        self.assertEqual(pair["trial"]["candidate"], 2)
        self.assertFalse(pair["same_grades"])
        self.assertFalse(pair["same_outcome_sets"])
        self.assertEqual(
            pair["changes"]["gains"], dict(shared=1, removed=["q2"], added=["q0"])
        )
        self.assertEqual(pair["counts"]["observations"], 24)
        self.assertEqual(pair["counts"]["new_failures"], 4)
        self.assertEqual(pair["counts"]["recoveries"], 4)
        self.assertEqual(pair["affected"]["new_failures"], ["q2"])
        self.assertEqual(pair["examples"][0]["id"], "q2")
        self.assertNotIn('"yes"', json.dumps(pair))

    def test_accepted_rewrites_and_token_paths(self):
        def changed(version):
            def run(e, i, w, r):
                return dict(
                    answer="yes" if not version else "YES",
                    tokens=[2, 4 + version],
                    trace=[
                        dict(layer="first", values=[1]),
                        dict(layer="deep", values=[2, -version]),
                    ],
                )

            return self.record(run)

        pair = compare_reports(changed(0), changed(1))
        self.assertTrue(pair["same_grades"])
        self.assertTrue(pair["same_outcome_sets"])
        self.assertFalse(pair["same_answers_and_stops"])
        self.assertEqual(pair["counts"]["accepted_rewrites"], 24)
        self.assertEqual(pair["counts"]["different_traces"], 24)
        self.assertEqual(pair["examples"][0]["first_token"], 1)
        self.assertEqual(
            pair["examples"][0]["first_trace"], dict(layer="deep", index=1, max_abs=1)
        )

    def test_one_incomplete_repeat_and_prior_subcase(self):
        cases = [
            dict(id=f"q{i}", input=[i], grade="items", accept=[[1, 2, 3]])
            for i in range(3)
        ]
        before = self.record(lambda *a: [1, 2, 0], cases=cases)
        after = self.record(
            lambda e, i, b, r: (
                dict(answer=[1, 2, 0], stop="length")
                if (e, i, b, r) == (1, 0, 3, 1)
                else [1, 2, 0]
            ),
            cases=cases,
        )
        pair = compare_reports(before, after)
        self.assertEqual(pair["counts"]["lost_checks"], 2)
        self.assertEqual(pair["counts"]["incomplete"], 1)
        self.assertEqual(pair["examples"][0]["lost_checks"], [0, 1])
        self.assertEqual(pair["changes"]["review"]["added"], ["q0"])
        self.assertEqual(pair["changes"]["losses"]["added"], ["q0"])
        self.assertFalse(pair["same_grades"])

    def test_same_loss_but_different_failed_components(self):
        cases = [
            dict(id=f"q{i}", input=[i], grade="items", accept=[[1, 2]])
            for i in range(3)
        ]
        a = self.record(lambda *a: [1, 3], cases=cases)
        b = self.record(lambda e, i, b, r: [0, 2] if i == 0 else [1, 3], cases=cases)
        r = compare_reports(a, b, detail=0)
        self.assertEqual(r["counts"]["lost_checks"], 8)
        self.assertEqual(r["counts"]["recovered_checks"], 8)
        self.assertEqual(r["counts"]["grade_changes"], 0)
        self.assertFalse(r["same_grades"])
        self.assertEqual(r["examples"], [])

    def test_aligned_top_two_only(self):
        def captured(delta=0.0, second=2, prompt=42):
            return self.record(
                lambda *_: dict(
                    answer="yes",
                    tokens=[1],
                    prompt_ids=[prompt],
                    scores=[
                        dict(
                            k=0,
                            preferred=1,
                            emitted=1,
                            second=second,
                            logits=[1.0 + delta, 0.0],
                        )
                    ],
                )
            )

        first = captured()
        changed = compare_reports(first, captured(0.125))
        self.assertEqual(changed["largest_aligned_score_delta"]["max_abs"], 0.125)
        self.assertEqual(changed["counts"]["score_changes"], 24)
        for mismatch in [captured(5, 3), captured(5, 2, 45)]:
            pair = compare_reports(first, mismatch)
            self.assertEqual(pair["counts"]["compared_scores"], 0)
            self.assertEqual(pair["counts"]["unaligned_scores"], 24)
            self.assertIsNone(pair["largest_aligned_score_delta"])

    def test_checks_panel_types_and_report_bytes(self):
        ref = self.record(lambda *a: "yes")
        altered = copy.deepcopy(self.cases)
        altered[1]["input"][1] = 1
        other = self.record(lambda *a: "yes", cases=altered)
        self.assertEqual(ref["payload"]["panel"], other["payload"]["panel"])
        with self.assertRaisesRegex(WorkshopError, "panel"):
            compare_reports(ref, other)
        other = copy.deepcopy(ref)
        other["summary"]["candidate"] = 5
        with self.assertRaisesRegex(WorkshopError, "grade"):
            compare_reports(ref, other)
        other = copy.deepcopy(ref)
        other["payload"]["runtime"] = "different"
        with self.assertRaisesRegex(WorkshopError, "Damaged"):
            compare_reports(ref, other)
        with self.assertRaises(WorkshopError):
            compare_reports(ref, ref, detail=-1)
        p = self.root / "result.json"
        json_new(p, ref)
        self.assertTrue(compare_reports(p, ref)["same_answers_and_stops"])

    def test_same_graded_model_across_runtime_ids(self):
        panel = dict(
            cases=[
                dict(id=f"x{i}", input=v, accept=[k])
                for i, (v, k) in enumerate(
                    [([1.0, 1.0], 1), ([2.0, 1.0], 0), ([0.0, 1.0], 1)]
                )
            ],
            batches=[1, 3],
        )
        reports = [
            evaluate(self.j, self.rev, panel, Sequential([dict(weight="W")], trace=t))
            for t in (True, False)
        ]
        from wsp_tools.wsp_live_surgery import LiveChain

        pair = LiveChain.runtime_parity(*reports)
        self.assertTrue(pair["same_answers_and_stops"])
        self.assertFalse(pair["same_runtime"])
        self.assertEqual(pair["counts"]["missing_trace"], 24)
        self.assertEqual(pair["counts"]["compared_scores"], 24)
        self.assertTrue(pair["trial"]["eligible"])


class Forms(unittest.TestCase):
    def test_literal_fields(self):
        raw = '{"a":1.0,"b":9007199254740993,"c":-0.0}'
        value = decode_forms(dict(json_fields={"plan": raw}))
        self.assertEqual(canonical(value["plan"]), raw.encode())
        with tempfile.TemporaryDirectory() as d:
            s = Studio(Path(d) / "session")
            val = s.run(dict(action="format_json", json_fields=dict(plan=raw)))
            self.assertEqual(canonical(loads(val)), raw.encode())
            (s.inputs / "source.json").write_text(raw, encoding="utf8")
            np.savez(s.inputs / "weights.npz", W=np.eye(2, dtype="f4"))
            s.run(
                dict(
                    action="create",
                    project="Portable",
                    kind="tensor",
                    model="weights.npz",
                )
            )
            txt = s.run(
                dict(
                    action="preset",
                    file="source.json",
                    project="Portable",
                    as_text=True,
                )
            )
            self.assertEqual(canonical(loads(txt)), raw.encode())

    def test_no_command_injection_and_no_duplicate_fields(self):
        for request in [
            dict(json_fields=dict(action="{}")),
            dict(json_fields=dict(trusted="{}")),
            dict(json_fields=dict(plan='{"x":0,"x":1}')),
            dict(plan={}, json_fields=dict(plan="{}")),
            dict(json_fields=dict(panel='[{"a":0}]')),
            dict(json_fields=dict(inputs='{"x":1e1000}')),
            dict(json_fields=dict(recipes='{"recipes":[],"action":"other"}')),
        ]:
            with self.subTest(request=request), self.assertRaises(ValueError):
                decode_forms(request)
        with tempfile.TemporaryDirectory() as d:
            drive = BrowserDrive(Path(d) / "drive")
            with self.assertRaisesRegex(WorkshopError, "browser"):
                drive.run(
                    dict(
                        action="inventory",
                        json_fields=dict(runtime='{"type":"session"}'),
                    )
                )
            self.assertEqual(drive.generation, 0)


if __name__ == "__main__":
    unittest.main()
