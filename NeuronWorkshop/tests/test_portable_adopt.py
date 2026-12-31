"""Move one CLI checkpoint into a private Studio workspace and bake it later."""

from __future__ import annotations

import argparse
import tempfile
import unittest
import zipfile
from pathlib import Path

import numpy as np

from workshop_core import Project, evaluate, workspace
from workshop_core.archive import ArchiveProject
from workshop_core.common import WorkshopError, hashfile, json_new
from workshop_core.runners import runner_from_config
from workshop_core.studio import Studio


class Transfer(unittest.TestCase):
    def setUp(self):
        root = tempfile.TemporaryDirectory()
        self.addCleanup(root.cleanup)
        self.temp = Path(root.name)
        self.source = self.temp / "base.npz"
        np.savez(self.source, weight=np.eye(2, dtype=np.float32))
        self.host = Project(self.source, self.temp / "ledger")

        def edit(value, parent="base"):
            return self.host.stage(
                dict(
                    edits=[dict(target="weight", op="set", slice=[1, 1], value=value)]
                ),
                parent=parent,
            )

        self.rev = edit(2)
        self.rival = edit(-2)
        self.target = self.temp / "Workshop.zip"
        self.panel = dict(
            cases=[
                dict(id="a", input=[1, 1], accept=[1]),
                dict(id="b", input=[1, 0], accept=[0]),
            ],
            repeats=2,
            batches=[1, 2],
        )
        self.model = dict(type="dense", layers=[dict(weight="weight")], trace=True)
        self.report = evaluate(
            self.host, self.rev, self.panel, runner_from_config(self.model)
        )
        self.reports = {"Local results": (self.report, self.model)}

    def test_resume_and_graded_bake_with_no_original(self):
        (self.temp / "unrelated.txt").write_text("unrelated")
        from wsp_tools.wsp_live_surgery import LiveChain
        info = LiveChain.pack_workspace(self.host, self.rev, self.target, reports=self.reports)
        self.assertEqual(info["sha256"], hashfile(self.target))
        self.assertTrue(info["private"])
        self.assertEqual(info["imported"]["reports"][0]["id"], self.report["id"])
        self.assertTrue(info["imported"]["reports"][0]["eligible"])
        with zipfile.ZipFile(self.target) as bundle:
            self.assertFalse(
                any(
                    self.rival in name or "unrelated" in name
                    for name in bundle.namelist()
                )
            )
        self.source.unlink()
        workspace.restore(self.target, self.temp / "moved", sha256=info["sha256"])
        desktop = Studio(self.temp / "moved")

        def act(action, **args):
            return desktop.run(dict(project="Imported branch", action=action, **args))

        view = act("open")
        self.assertEqual([h["id"] for h in view["history"]], [self.rev])
        self.assertTrue(act("evidence", report="Local results")["summary"]["eligible"])
        answer = act("bake", revision=self.rev, name="Final", report="Local results")
        self.assertTrue(answer["replayed"])
        with np.load(Path(answer["output"]) / self.source.name) as got:
            np.testing.assert_array_equal(got["weight"], [[1, 0], [0, 2]])

    def test_cli_mapping_and_restricted_roots(self):
        panel = self.temp / "native.json"
        json_new(panel, self.report)
        spec = self.temp / "reports.json"
        json_new(spec, {"Test": {"file": panel.name, "runtime": self.model}})
        parser = argparse.ArgumentParser()
        workspace.commands(parser)
        args = parser.parse_args(
            [
                "pack",
                str(self.source),
                str(self.host.root),
                self.rev,
                str(self.target),
                "--name",
                "Lab",
                "--reports",
                str(spec),
            ]
        )
        result = workspace.execute(args)
        self.assertEqual(result["imported"]["project"], "Lab")
        self.assertEqual(result["imported"]["reports"][0]["name"], "Test")
        spec.parent.joinpath("configs").mkdir()
        bad = spec.parent / "configs" / spec.name
        json_new(bad, {"Invalid": {"file": "../native.json", "runtime": self.model}})
        with self.assertRaises(WorkshopError):
            workspace._report_list(bad)

    def test_wrong_engine_report_or_branch_is_rejected(self):
        for label, pair in [
            ("Wrong runtime", (self.report, dict(self.model, trace=False))),
            ("Program", (self.report, {"type": "process", "command": ["ignore"]})),
            (
                "Other revision",
                (
                    evaluate(
                        self.host,
                        self.rival,
                        self.panel,
                        runner_from_config(self.model),
                    ),
                    self.model,
                ),
            ),
        ]:
            with self.subTest(label=label), self.assertRaises(WorkshopError):
                workspace.pack(self.host, self.rev, self.target, reports={label: pair})
            self.assertFalse(self.target.exists())
        with self.assertRaises(WorkshopError):
            workspace.pack(self.host, self.rev, self.host.root / "private.zip")
        with self.assertRaises(WorkshopError):
            workspace.pack(self.host, self.rev, self.target, scratch=self.host.root)
        with self.assertRaises(WorkshopError):
            workspace.pack(self.host, self.rev, self.target, max_bytes=1)
        self.assertFalse(self.target.exists())

    def test_structural_project_retains_sidecars(self):
        a = self.temp / "first"
        b = self.temp / "second"
        a.mkdir()
        b.mkdir()
        (a / "weights").write_bytes(b"a")
        (b / "weights").write_bytes(b"b")
        (b / "labels").write_bytes(b"new")
        parent = ArchiveProject(a, self.temp / "structural")
        rev = parent.stage(b)
        info = workspace.pack(parent, rev, self.target)
        self.assertEqual(info["imported"]["revision"], rev)
        dest = self.temp / "copy"
        workspace.restore(self.target, dest)
        studio = Studio(dest)
        result = studio.run(
            dict(
                project="Imported branch",
                action="bake",
                weights_only=True,
                revision=rev,
                name="Structural",
            )
        )
        exported = Path(result["output"])
        self.assertEqual((exported / "weights").read_bytes(), b"b")
        self.assertEqual((exported / "labels").read_bytes(), b"new")
        self.assertFalse((a / "labels").exists())
        with self.assertRaises(WorkshopError):
            workspace.pack(parent, rev, a / "nest" / "bad.zip")
        self.assertFalse((a / "nest").exists())


if __name__ == "__main__":
    unittest.main()
