"""Use an independently loaded native model during preview, grading and replay."""

from __future__ import annotations

import json
import runpy
import shutil
import sys
import tempfile
from pathlib import Path
from unittest import TestCase
from unittest.mock import patch

import workshop
from workshop_core.cli import execute
from workshop_core.common import WorkshopError
from workshop_core.runners import Process, runner_from_config
from workshop_core.studio import Studio

WORKER = Path(__file__).resolve().parents[1] / "examples" / "standalone_worker.py"


class Engines(TestCase):
    def setUp(self):
        f = tempfile.TemporaryDirectory()
        self.addCleanup(f.cleanup)
        self.root = Path(f.name) / "space & native"
        self.root.mkdir()
        self.worker = self.root / "other app.py"
        shutil.copyfile(WORKER, self.worker)
        self.args = [sys.executable, "-I", "-S", "-B", str(self.worker)]
        self.engine = Process(self.args)
        self.alias = "Private CPU"
        self.start()

    def start(self):
        self.s = Studio(self.root, engines={self.alias: self.engine})
        inv = self.s.run(dict(action="inventory"))
        (self.settings,) = inv["engines"]
        self.assertEqual(set(self.settings), {"name", "identity", "type"})
        self.assertEqual(self.settings["identity"], self.engine.identity)
        self.assertEqual(self.settings["name"], self.alias)

    def run_job(self, action, **data):
        return self.s.run(dict(action=action, project="Trial", **data))

    def sample(self):
        self.ref = self.run_job("create", kind="example")["revision"]
        self.project = self.run_job("open")
        return self.project["panel"]

    def grade(self):
        panel = self.sample()
        measured = self.run_job(
            "grade",
            name="Outside",
            revision=self.ref,
            panel=panel,
            runtime=self.settings,
        )
        self.assertTrue(measured["summary"]["eligible"])
        self.assertEqual(len(measured["summary"]["gains"]), 5)
        self.assertEqual(measured["summary"]["losses"], [])
        record = self.root / "Projects/Trial/reports/Outside/runtime.json"
        self.assertEqual(json.loads(record.read_bytes()), self.settings)
        self.assertNotIn(str(self.worker.name), record.read_text())
        return measured

    def test_external_preview_and_replay(self):
        report = self.grade()
        xs = [case["input"] for case in self.project["panel"]["cases"]]
        response = self.run_job(
            "preview",
            runtime=self.settings,
            revision=self.ref,
            inputs=dict(inputs=xs, batch_size=7, repeats=2),
        )
        self.assertFalse(response["graded"])
        self.assertTrue(all(r["repeated_same"] for r in response["rows"]))
        self.assertEqual(sum(r["different"] for r in response["rows"]), 5)
        self.assertTrue(
            all(r["first"] == 0 for r in response["rows"] if r["different"])
        )
        self.s = Studio(self.root)
        with self.assertRaisesRegex(WorkshopError, "Register"):
            self.run_job("bake", name="Closed", revision=self.ref, report="Outside")
        self.assertFalse((self.root / "Projects/Trial/exports/Closed").exists())
        self.start()
        rec = self.run_job(
            "bake",
            name="Approved",
            revision=self.ref,
            report="Outside",
            with_recovery=True,
        )
        self.assertTrue(rec["replayed"])
        self.assertEqual(
            {x["id"] for x in rec["tests"]},
            {
                report["id"],
                next(
                    v["id"]
                    for v in self.project["results"]
                    if v["name"] == "correction"
                ),
            },
        )
        self.assertEqual(rec["status"], "graded")

    def test_program_change_blocks_existing_and_reopened_session(self):
        self.grade()
        self.worker.write_bytes(self.worker.read_bytes() + b"\n# new code\n")
        with self.assertRaisesRegex(WorkshopError, "changed"):
            self.run_job("bake", name="Wrong", revision=self.ref, report="Outside")
        self.engine = Process(self.args)
        self.start()
        with self.assertRaisesRegex(WorkshopError, "changed"):
            self.run_job("bake", name="Wrong", revision=self.ref, report="Outside")
        self.assertFalse((self.root / "Projects/Trial/exports/Wrong").exists())

    def test_only_exact_startup_bindings_can_be_used(self):
        self.sample()
        with self.assertRaises(WorkshopError):
            runner_from_config(self.settings, trusted=True)
        for bad in (
            dict(self.settings, command=self.args),
            dict(self.settings, name="Other"),
            dict(self.settings, identity="0" * 64),
            dict(type="process", argv=self.args),
            dict(type="session", name=self.alias),
            dict(self.settings, name="../Trial"),
        ):
            with (
                self.subTest(setting=bad),
                patch(
                    "subprocess.run",
                    side_effect=AssertionError("Unexpected process launch"),
                ),
                self.assertRaises(WorkshopError),
            ):
                self.run_job(
                    "preview",
                    runtime=bad,
                    revision=self.ref,
                    inputs={"inputs": [[1] * 5]},
                )
        for spec in (
            {"A": self.args},
            {"bad/name": self.engine},
            {"A": self.engine, "a": self.engine},
            [self.engine],
        ):
            with self.assertRaises(WorkshopError):
                Studio(self.root, engines=spec)

    def test_cli_registration_is_explicit(self):
        parser = workshop.command_parser(prog="workshop")
        first = ["studio", str(self.root), "--no-open"]
        with patch("workshop_core.server.serve", return_value={}) as launch:
            for tail in (
                ["--engine", self.alias],
                ["--process"] + self.args,
                ["--engine", self.alias, "--process"],
            ):
                with self.assertRaises(WorkshopError):
                    execute(parser.parse_args(first + tail))
            launch.assert_not_called()
            execute(
                parser.parse_args(
                    first
                    + ["--engine", self.alias, "--timeout", "15", "--process"]
                    + self.args
                )
            )
            worker = launch.call_args.kwargs["engines"][self.alias]
            self.assertEqual(worker.argv, self.engine.argv)
            self.assertEqual(worker.identity, self.engine.identity)
            self.assertEqual(worker.timeout, 15)

    def test_portable_worker_contract(self):
        respond = runpy.run_path(str(self.worker))["respond"]
        message = dict(
            model="example.wsp.json",
            request_id="a" * 64,
            request=dict(
                context="fresh",
                batch_size=2,
                protocol="workshop.inputs.v1",
                items=[dict(id=str(i), input=i) for i in range(5)],
            ),
        )
        batches = []

        def loader(path):
            return path.name

        def infer(model, batch):
            self.assertEqual(model, message["model"])
            batches.append(list(batch))
            return [dict(answer=value + 1, stop="stop") for value in batch]

        out = respond(message, loader, infer)
        self.assertEqual(batches, [[0, 1], [2, 3], [4]])
        self.assertEqual([v["answer"] for v in out["rows"]], [1, 2, 3, 4, 5])
        with self.assertRaises(ValueError):
            respond(message, loader, lambda *_: [])
        message["request"]["items"][0]["accept"] = [0]
        with self.assertRaises(ValueError):
            respond(message, loader, infer)
