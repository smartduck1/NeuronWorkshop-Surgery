"""Verify simultaneous readout repair on new layouts, stored precision and adversarial inputs."""

from pathlib import Path
import unittest, tempfile, argparse
import numpy as np
from workshop_core.common import hashfile, load, json_new
from workshop_core import Project, cli
from workshop_lab.chain import page_trace as page, route_repair as rr, vote_guard as vg
from wsp_tools.wsp_live_surgery import LiveChain


class Votes(unittest.TestCase):
    def setUp(self):
        t = tempfile.TemporaryDirectory()
        self.addCleanup(t.cleanup)
        self.p = p = Path(t.name)
        w = np.array([[6.0, 6.0, 0.0, 0.0], [0.0, 0.0, 6.0, 6.0]], dtype="f")
        u = np.array([[0.0, 0.0, 0.0, 0.0], [6.0, 6.0, 6.0, 6.0]], dtype="f")
        f = np.eye(4)
        self.y = y = np.array([0, 1, 1, 1])
        self.d = dict(
            w=w, u=u, f=f, y=y, ratio=np.full(4, 4.0), a=w.T.copy(), b=u.T.copy()
        )
        np.savez(p / "input.npz", **self.d)
        np.savez(p / "weights.npz", head=w)
        self.plan = dict(
            target="head", sources={"custom": "input.npz"}, eligible=["custom"], size=2
        )

    def test_projection(self):
        w, steps = rr.solve(self.d, size=2)
        self.assertEqual(steps[0]["raw"], 1)
        self.assertEqual(steps[-1]["raw"], 0)
        self.assertEqual(w.dtype, np.dtype("f"))
        for layout in page.layouts(self.y, size=2).values():
            np.testing.assert_array_equal(
                page.flatten(layout, w.T, self.d["ratio"]), self.y
            )
        invalid = dict(self.d, b=self.d["b"] + 0.5)
        with self.assertRaisesRegex(ValueError, "logits"):
            rr.solve(invalid, size=2)
        with self.assertRaisesRegex(ValueError, "nconsistent"):
            rr.project([[1], [-1]], [0.1, 0.1])
        with self.assertRaises(ValueError):
            rr.solve(self.d, pages={"bad": [[1, 1], [0, 2]]})

    def test_mapping_and_derivative(self):
        z = np.array([[0.8, 1.1, -2.0, 1.25], [0.25, 0.1, -0.1, 0.2]])
        settings = dict(mapping=[0, 1, -2, 1])
        old, g = vg.sensitivity(z, **settings)
        for i in range(4):
            increment = np.eye(4)[i] * 1.0e-6
            change = (
                vg.sensitivity(z + increment, **settings)[0]
                - vg.sensitivity(z - increment, **settings)[0]
            ) / (2.0e-6)
            np.testing.assert_allclose(change, g[:, i], atol=1.0e-8)
        z = np.eye(7)[4][None, None] * 30
        self.assertEqual(page.route(z, np.ones((1, 1)) * 5).item(), 4)
        self.assertEqual(
            page.route(z, np.ones((1, 1)) * 5, mapping="scripts").item(), 0
        )
        with self.assertRaises(ValueError):
            page.route(z, np.ones((1, 1)), mapping=[0] * 6)

    def test_stage_and_bake(self):
        p = self.p
        project = Project(p / "weights.npz", p / "revs")
        result = LiveChain.repair_votes(project, self.plan, source_dir=p)
        self.assertEqual(result["history"][-1]["violations"], 0)
        rev = result["revision"]
        self.assertGreaterEqual(len(project.ledger.read(rev)["exclude"]), 4)
        project.bake(rev, p / "sealed", weights_only=True)
        model = next((p / "sealed").rglob("weights.npz"))
        with np.load(model) as z:
            np.testing.assert_array_equal(z["head"].T.argmax(1), self.y)
        self.assertEqual(project.read("head")[0, 1], 6.0)
        with self.assertRaisesRegex(ValueError, "differs"):
            LiveChain.repair_votes(project, self.plan, source_dir=p, parent=rev)
        with self.assertRaises(ValueError):
            vg.from_plan(
                project,
                dict(self.plan, sources={"custom": "../input.npz"}),
                source_dir=p,
            )
        with self.assertRaises(ValueError):
            vg.from_plan(
                project,
                dict(
                    self.plan,
                    sources={"custom": dict(file="input.npz", sha256="0" * 64)},
                ),
                source_dir=p,
            )

    def test_joint(self):
        p = self.p
        other = {k: v[[0, 2]] if k not in ("w", "u") else v for k, v in self.d.items()}
        w, summary = vg.fit_arrays({"main": self.d, "guard": other}, ["main"], size=2)
        self.assertEqual(summary["allowed"], dict(main=[1], guard=[]))
        self.assertEqual(summary["history"][-1]["violations"], 0)
        np.testing.assert_array_equal(w[:, [0, 2, 3]], self.d["w"][:, [0, 2, 3]])
        json_new(p / "plan.json", self.plan)
        parser = argparse.ArgumentParser()
        cli.add_commands(parser.add_subparsers(dest="action"))
        result = cli.execute(
            parser.parse_args(
                [
                    "repair-votes",
                    str(p / "weights.npz"),
                    str(p / "h"),
                    str(p / "plan.json"),
                ]
            )
        )
        self.assertEqual(
            result["development_sha256"]["custom"], hashfile(p / "input.npz")
        )
        with self.assertRaises(ValueError):
            vg.fit_arrays({"one": self.d, "two": self.d}, ["one"], size=2)

    def test_disk_replay(self):
        p = self.p
        prior = p / "first"
        prior.mkdir()
        np.save(prior / "prev.npy", self.d["w"])
        json_new(
            prior / "fit.json",
            {"selected": {"file": "prev.npy", "sha": hashfile(prior / "prev.npy")}},
        )
        json_new(
            p / "manifest.json",
            {"files": {"input": {"cache": hashfile(p / "input.npz")}}},
        )
        note = vg.fit(p, prior, p / "new", size=2)
        self.assertEqual(note["selected"]["sha"], hashfile(p / "new/step0.npy"))
        self.assertEqual(note, load(p / "new/fit.json"))
        with self.assertRaises(ValueError):
            vg.fit(p, prior, p / "again", names=["outside"], size=2)
