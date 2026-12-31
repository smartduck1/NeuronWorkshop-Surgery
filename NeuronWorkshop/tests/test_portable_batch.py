"""Independent stored results, shared disk reads and late error isolation for sibling edits."""

import json
import tempfile
from pathlib import Path
from unittest import TestCase
from unittest.mock import patch

import numpy as np

from workshop_core import Project
from workshop_core.history import undo, verify_bake
from workshop_core.studio import Studio
from wsp_tools.wsp_live_surgery import LiveChain


class Batches(TestCase):
    def setUp(self):
        t = tempfile.TemporaryDirectory()
        self.addCleanup(t.cleanup)
        self.d = Path(t.name)
        self.w = np.random.default_rng(5).normal(size=(87, 19)).astype("f")
        self.p = self.d / "input.npy"
        np.save(self.p, self.w)
        self.j = Project(self.p, self.d / "trials")
        self.name = next(iter(self.j.model.slots))
        self.tile = patch("workshop_core.streaming.ELEMENTS", 110)
        self.tile.start()
        self.addCleanup(self.tile.stop)

    def operation(self, op, **params):
        return {"op": op, "target": self.name, **params}

    def recipe(self, **params):
        return {"edits": [self.operation("add", slice=[3, 0], value=0.25)], **params}

    def test_mixed_parent_and_exact_published_content(self):
        j = self.j
        name = self.name
        first = j.stage(self.recipe())
        edit = self.operation
        recipes = [
            self.recipe(
                label="first", edits=[edit("add", slice=[86, 18], value=0.125)]
            ),
            self.recipe(
                label="second",
                edits=[edit("scatter", indices=[[0, 0], [86, 4]], value=[0.5, 0.1])],
            ),
            self.recipe(label="third", edits=[edit("scale", scale=0.1)]),
            self.recipe(
                label="mixed",
                edits=[edit("scale", scale=1.25), edit("set", slice=[2, 3], value=1)],
            ),
            self.recipe(
                label="fallback",
                edits=[edit("scale", slice=[[2, 6], None], scale=1.25)],
            ),
            self.recipe(label="last", edits=[edit("add", slice=[86, 18], value=0.5)]),
        ]
        reads = []
        blocks = j.model.blocks

        def count(*a, **kw):
            reads.append(a[0])
            return blocks(*a, **kw)

        with patch.object(j.model, "blocks", side_effect=count):
            ids = LiveChain.stage_many(j, recipes, parent=first)
        # One shared pass over compatible jobs, one separate full-tensor fallback.
        self.assertEqual(reads, [name, name])
        parent = self.w.copy()
        parent[3, 0] += 0.25
        for i, rev in enumerate(ids):
            value = parent.copy()
            if i == 0:
                value[86, 18] += 0.125
            if i == 1:
                value[0, 0] += 0.5
                value[86, 4] += 0.1
            if i == 2:
                value *= 0.1
            if i == 3:
                value *= 1.25
                value[2, 3] = 1
            if i == 4:
                value[2:6] *= 1.25
            if i == 5:
                value[86, 18] += 0.5
            np.testing.assert_array_equal(value, j.read(name, rev))
            rec = j.ledger.read(rev)
            self.assertEqual(rec["parent"], first)
            delta = np.linalg.norm(value.astype("d") - parent) / np.linalg.norm(
                parent.astype("d")
            )
            self.assertAlmostEqual(
                delta, rec["changes"][0]["metrics"]["relative_norm"], 13
            )
        self.assertEqual(ids, [j.stage(v, parent=first) for v in recipes])
        j.bake(ids[-1], self.d / "result", weights_only=True)
        _, baked = verify_bake(self.d / "result")
        np.testing.assert_array_equal(baked.read(name), j.read(name, ids[-1]))
        self.assertTrue(undo(self.d / "result", j.root, self.d / "base")["exact_files"])
        self.assertEqual(len(j.ledger.list(deep=True)), 7)
        np.testing.assert_array_equal(np.load(self.p), self.w)

    def test_duplicate_entries_and_more_than_one_chunk(self):
        r = [
            self.recipe(
                label=f"candidate {i}",
                edits=[self.operation("add", slice=[i, 0], value=0.125)],
            )
            for i in range(70)
        ]
        ids = self.j.stage_many(r + [r[0]])
        self.assertEqual(ids[0], ids[-1])
        self.assertEqual(len(set(ids)), 70)
        self.assertEqual(len(self.j.ledger.list(deep=True)), 70)
        self.assertEqual(self.j.ledger.read(ids[64])["parent"], "base")

    def test_rejection_before_commit(self):
        j = self.j
        a = self.recipe()
        for b in (
            self.recipe(limits={"max_abs": 0.05}),
            self.recipe(edits=[self.operation("add", slice=[0, 2], value=0.0)]),
            self.recipe(edits=[self.operation("add", slice=[88, 2], value=0.25)]),
        ):
            with self.assertRaises(ValueError):
                j.stage_many([a, b])
            self.assertEqual(j.ledger.list(), [])
        observed = []

        def guard(pending):
            observed.append(pending.read(self.name)[3, 0])
            return len(observed) == 1

        with self.assertRaises(ValueError):
            j.stage_many([a, self.recipe(label="other")], validate=guard)
        self.assertEqual(len(observed), 2)
        self.assertEqual(j.ledger.list(), [])
        for x in ([], [a, ["nested"]], {"recipes": [a]}):
            with self.assertRaises(ValueError):
                j.stage_many(x)

    def test_multiple_sources_retained_across_fresh_project(self):
        np.savez(self.d / "host.npz", w=self.w, b=np.zeros(87, dtype="f"))
        a = np.arange(19, dtype="f")[None, :]
        b = np.arange(87, dtype="f")[:, None]
        np.save(self.d / "a.npy", a)
        j = Project(self.d / "host.npz", self.d / "p")
        ops = [
            {
                "target": "w",
                "op": "low_rank",
                "A": {"file": "a.npy"},
                "B": b.tolist(),
                "scale": 0.01,
            },
            {"target": "b", "op": "add", "value": 1.0, "broadcast": True},
        ]
        path = self.d / "recipes.json"
        path.write_text(json.dumps([{"edits": ops}, {"edits": ops[1:]}]))
        left, right = j.stage_many(path)
        (self.d / "a.npy").unlink()
        resumed = Project(self.d / "host.npz", self.d / "p", create=False)
        np.testing.assert_allclose(
            resumed.read("w", left), self.w + b @ a * 0.01, rtol=1e-5, atol=1e-6
        )
        np.testing.assert_array_equal(resumed.read("w", right), self.w)
        np.testing.assert_array_equal(resumed.read("b", right), np.ones(87))
        self.assertEqual(resumed.compare(left, right)["tensors"][0]["name"], "w")

    def test_ui_does_not_accept_recipe_path(self):
        studio = Studio(self.d / "browser")
        np.save(studio.inputs / "host.npy", self.w)
        name = studio.run(
            {
                "action": "create",
                "project": "trial",
                "kind": "tensor",
                "model": "host.npy",
            }
        )["project"]
        request = {
            "action": "stage_batch",
            "project": name,
            "revision": "base",
            "recipes": str(self.p),
        }
        with self.assertRaisesRegex(ValueError, "array of recipes"):
            studio.run(request)
        info = studio.run({"action": "open", "project": name})
        key = info["model"]["items"][0]["name"]
        request["recipes"] = [
            {"edits": [dict(target=key, op="add", slice=[0, 0], value=v)]}
            for v in (0.25, 0.5)
        ]
        r = studio.run(request)
        self.assertEqual(r["distinct"], 2)
        self.assertTrue(all(e["changed"] == 1 for e in r["revisions"]))
