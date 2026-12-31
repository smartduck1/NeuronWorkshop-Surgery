"""Public library lookup and native data flowing between tools across projects."""

from pathlib import Path
import importlib.util
import json
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from workshop_core import Workbench, Project
from workshop_core import partition
from workshop_core.common import hashfile, load
from workshop_core.history import undo
from workshop_core.workbench import lookup, review, tools
from wsp_tools.wsp_live_surgery import LiveChain

ROOT = Path(__file__).resolve().parents[1]


class Pipeline(unittest.TestCase):
    def setUp(self):
        t = tempfile.TemporaryDirectory()
        self.addCleanup(t.cleanup)
        self.root = Path(t.name)
        self.model = self.root / "original.npz"
        self.matrix = np.array([[3.0, 0.0, 0.0], [0.0, 1.0, 0.0]], "<f4")
        np.savez(self.model, classifier=self.matrix)
        self.j = Project(self.model, self.root / "archive")
        self.b = LiveChain.workbench(self.j)
        self.sample = load(ROOT / "examples/band.plan.json")

    def test_workbench_uses_short_and_full_aliases(self):
        self.assertTrue(isinstance(self.b, Workbench))
        self.assertEqual(
            len(tools("core.spectrum")), len(tools("workshop_core.spectrum"))
        )
        self.assertGreater(len(tools("wsp_live_surgery")), 150)
        for k in (
            "core.spectrum.band",
            "lab.storage.fingerprint.distance",
            "active_rank.repair",
            "wsp_live_surgery.LiveChain.trace_transmission",
        ):
            row = lookup(k)
            self.assertIs(row, lookup(row.qualified))
            self.assertTrue(row.signature)
        with self.assertRaises(ValueError):
            lookup("subprocess.run")
        with self.assertRaises(ValueError):
            lookup("wsp_live_surgery.LiveChain.__init__")
        ref = self.b.weight(
            "classifier", slice=[None, [0, 2]], transpose=True, dtype="float64"
        )
        np.testing.assert_array_equal(ref, self.matrix[:, :2].T)
        ref[0, 0] = -1.0
        self.assertEqual(self.b.weight("classifier")[0, 0], 3.0)
        x = self.b.call("core.transmission.LinearMap.dense", self.matrix)
        y = self.b.call("core.transmission.LinearMap.dense", self.matrix.T)
        self.assertGreater(
            self.b.call("core.transmission.LinearMap.into", y, on=x)["output_gain"], 0
        )
        with self.assertRaises(ValueError):
            self.b.call("core.transmission.LinearMap.into", y, on=1)

    def test_linked_plan_bake_detached_and_recover(self):
        dest = self.root / "prepared"
        spec = review(self.sample)
        self.assertEqual(spec["dependencies"]["aligned"], ["delta", "reader"])
        self.assertEqual(spec["used_weights"], {"classifier": ["selected"]})
        plan = self.b.session(self.sample, variables={"gain": 1.25})
        with self.assertRaises(ValueError):
            plan.execute(dest)
        self.assertFalse(dest.exists())
        with patch(
            "workshop_core.workbench.importlib.import_module", wraps=__import__
        ) as mock:
            review(self.sample)
            self.assertFalse(mock.called)
        result = plan.execute(dest, allow_tools=True)
        self.assertIsNone(result["revision"])
        self.assertTrue(result["checks_passed"])
        self.assertTrue(all(x["passed"] for x in result["checks"]))
        self.assertEqual(load(dest / "receipt.json")["inputs"], self.b.binding())
        self.assertEqual(len(self.j.ledger.list()), 0)
        with self.assertRaises(ValueError):
            plan.execute(self.root / "again", allow_tools=True)
        rev = self.j.stage(dest / "recipe.json")
        with self.assertRaises(ValueError):
            self.j.stage(dest / "recipe.json", parent=rev)
        for f in dest.glob("data-edit-*.npy"):
            f.unlink()
        self.j.bake(rev, self.root / "final", weights_only=True)
        with np.load(self.root / "final/model/original.npz") as f:
            self.assertEqual(f["classifier"][0, 0], 3.75)
        self.assertTrue(
            undo(self.root / "final", self.root / "archive", self.root / "recovered")[
                "exact_files"
            ]
        )

    def test_preflight_and_immutable_calls(self):
        for key, val in [
            ("on", "doesnotexist"),
            ("id", "../bad"),
            ("tool", "pathlib.Path.rename"),
            ("args", [{"$use": "reader"}]),
            ("save", "py"),
            ("kwargs", {"x": {"$code": "print(123)"}}),
        ]:
            bad = [{**self.sample["steps"][0], key: val}] + self.sample["steps"][1:]
            with self.assertRaises(ValueError):
                review(dict(self.sample, steps=bad))
        options = {"allow_tools": True, "stage": True}
        with self.assertRaises(ValueError):
            self.b.run(self.sample, self.root / "a", variables={"extra": 6}, **options)
        with self.assertRaises(ValueError):
            self.b.run(
                dict(self.sample, inputs=dict(self.b.binding(), base="1" * 64)),
                self.root / "b",
                **options,
            )
        name = "core.spectrum.band"
        with self.assertRaises(ValueError):
            review(dict(self.sample, requires={name: "0" * 64}))
        review(dict(self.sample, requires={name: lookup(name).sha256}))
        x = self.b.session(self.sample)
        x.spec["steps"][0]["id"] = "userchange"
        with self.assertRaises(ValueError):
            x.execute(self.root / "c", **options)
        self.assertFalse((self.root / "c").exists())
        with self.assertRaises(ValueError):
            self.b.run(
                self.sample, self.root / "d", validate=lambda view: False, **options
            )
        self.assertFalse(self.j.ledger.list())

    def test_diagnostics_survive_but_failed_guard_writes_no_recipe(self):
        self.sample["checks"][1]["expect"] = 100000.0
        dest = self.root / "blocked"
        row = self.b.run(self.sample, dest, stage=True, allow_tools=True)
        self.assertFalse(row["checks_passed"])
        self.assertIsNone(row["revision"])
        self.assertFalse((dest / "recipe.json").exists())
        self.assertFalse(load(dest / "receipt.json")["checks"][1]["passed"])
        self.assertFalse(self.j.ledger.list())

    def test_merge_and_pin_external_arrays(self):
        asset = self.root / "donor.npz"
        np.savez(asset, extra=self.matrix * 0.25)
        (self.root / "gain.json").write_text('{"weights":[1.0,1.0]}')
        panel = dict(cases=[dict(id="a", input=[8, 9], accept=[1])], split="validation")
        (self.root / "selection.json").write_text(json.dumps(panel))
        hashed = hashfile(asset)
        spec = dict(
            type="workshop.plan.v1",
            reserve=["selection.json"],
            steps=[
                dict(
                    id="delta",
                    tool="core.merge.directions",
                    args=[
                        [
                            {"$tensor": "extra", "file": asset.name, "sha256": hashed},
                            {
                                "$array": (self.matrix * 0.125).tolist(),
                                "dtype": "float64",
                            },
                        ],
                        {"$json": "gain.json", "path": ["weights"]},
                    ],
                )
            ],
            recipe=dict(
                edits=[
                    dict(
                        op="add",
                        target="classifier",
                        value={"$use": "delta", "path": [0]},
                    )
                ]
            ),
        )
        result = self.b.run(
            spec, self.root / "prep", assets=self.root, stage=True, allow_tools=True
        )
        rev = result["revision"]
        np.testing.assert_allclose(self.j.read("classifier", rev), self.matrix * 1.1875)
        self.assertEqual(
            partition.reserved(self.j.ledger, rev)["validation"],
            partition.panel_keys(panel),
        )
        self.assertIn(asset.name, load(self.root / "prep/receipt.json")["files"])
        asset.write_bytes(b"changed")
        with self.assertRaises(ValueError):
            self.b.run(
                spec,
                self.root / "failed",
                assets=self.root,
                stage=True,
                allow_tools=True,
            )
        self.assertFalse((self.root / "failed").exists())

    def test_borrow_another_revision_preserves_prior_exclusions(self):
        seen = partition.training_keys([[1.0, 3.0]])
        branch = self.j.stage(
            dict(
                exclude=seen,
                edits=[dict(op="set", target="classifier", slice=[0, 0], value=4.0)],
            )
        )
        self.sample["steps"][1]["args"][0]["revision"] = branch
        out = self.b.run(
            self.sample, self.root / "borrowed", allow_tools=True, stage=True
        )
        self.assertEqual(
            partition.reserved(self.j.ledger, out["revision"])["exclude"], seen
        )

    @unittest.skipUnless(importlib.util.find_spec("torch"), "Optional PyTorch")
    def test_original_tool_through_dataclass_to_recipe(self):
        plan = dict(
            type="workshop.plan.v1",
            steps=[
                dict(
                    id="guard",
                    tool="protect.ProtectedMetric",
                    args=[
                        {
                            "$array": [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]],
                            "backend": "torch",
                            "dtype": "float32",
                        }
                    ],
                ),
                dict(
                    id="held",
                    tool="protect.ProtectedMetric.anchors",
                    on="guard",
                    args=[
                        {
                            "$array": [[1.0, 2.0, 1.0]],
                            "backend": "torch",
                            "dtype": "float32",
                        }
                    ],
                ),
                dict(
                    id="details",
                    tool="protect.AnchorResult.report",
                    on="held",
                    save="json",
                ),
            ],
            recipe=dict(
                edits=[
                    dict(
                        op="add",
                        target="classifier",
                        slice=[1, None],
                        value={
                            "$use": "held",
                            "path": ["directions"],
                            "slice": [0, None],
                        },
                    )
                ]
            ),
        )
        out = self.b.run(plan, self.root / "guarded", stage=True, allow_tools=True)
        self.assertEqual(load(self.root / "guarded/data-details.json")["silent"], 1)
        expected = self.matrix.copy()
        expected[1, 2] = 1.0
        np.testing.assert_array_equal(
            self.j.read("classifier", out["revision"]), expected
        )
