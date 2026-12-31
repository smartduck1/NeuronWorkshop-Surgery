"""Reopen private workspace ZIPs, reject incomplete imports and separate model-only downloads."""

from __future__ import annotations

import json
import tempfile
import zipfile
from pathlib import Path
from unittest import TestCase
from unittest.mock import patch

import numpy as np

from workshop_core import workspace
from workshop_core.browser import BrowserDrive
from workshop_core.common import hashfile
from workshop_core.studio import Studio


def edit(zipin, zipout, key, replace):
    with zipfile.ZipFile(zipin) as old, zipfile.ZipFile(zipout, "x") as new:
        for info in old.infolist():
            content = old.read(info)
            if info.filename == key:
                info, content = replace(info, content)
            new.writestr(info, content)


class Transfer(TestCase):
    def setUp(self):
        f = tempfile.TemporaryDirectory()
        self.addCleanup(f.cleanup)
        self.d = Path(f.name)
        self.drive = BrowserDrive(self.d / "virtual")
        self.base = self.drive.studio.root
        self.source = self.drive.studio.inputs
        self.pack = self.d / "private.zip"

    def do(self, action, **details):
        return self.drive.run(dict(action=action, **details))

    def put(self, entries):
        table = []
        for i, (name, data) in enumerate(entries):
            (self.drive.inbox / str(i)).write_bytes(data)
            table.append(dict(name=name, size=len(data)))
        return self.do("import", entries=table)

    def sample(self):
        (self.source / "with space").mkdir()
        (self.source / "with space" / "é.dat").write_bytes(b"\x00\x01")
        (self.source / "empty folder").mkdir()
        return workspace.save(self.base, self.pack)

    def test_rename_and_byte_reuse(self):
        info = self.sample()
        self.assertTrue(info["private"])
        self.assertEqual(workspace.verify(self.pack, sha256=info["sha256"])["bytes"], 2)
        place = self.d / "copy"
        workspace.restore(self.pack, place, max_bytes=2)
        self.assertEqual((place / "Inputs/with space/é.dat").read_bytes(), b"\x00\x01")
        self.assertTrue((place / "Inputs/empty folder").is_dir())
        other = workspace.save(place, self.d / "another.zip")
        self.assertEqual(other["sha256"], info["sha256"])
        for fn in [
            lambda: workspace.restore(self.pack, place),
            lambda: workspace.save(self.base, self.pack),
            lambda: workspace.save(self.base, self.base / "self.zip"),
            lambda: workspace.restore(self.pack, self.d / "bad", sha256="0" * 64),
            lambda: workspace.verify(self.pack, max_bytes=1),
            lambda: workspace.save(place, self.d / "big.zip", max_bytes=1),
        ]:
            with self.assertRaises(ValueError):
                fn()
        self.assertFalse((self.d / "bad").exists())
        self.assertFalse((self.d / "big.zip").exists())
        self.assertEqual(hashfile(self.pack), info["sha256"])

    def test_duplicate_data_tampering_and_directories(self):
        self.sample()
        file = "Workspace/Inputs/with space/é.dat"

        def mutate(info, data):
            spec = json.loads(data)
            row = next(r for r in spec["entries"] if r["path"].endswith("dat"))
            row["sha256"] = "1" * 64
            return info, json.dumps(spec)

        def symlink(info, data):
            info.external_attr = 0o120777 << 16
            return info, data

        def same(info, data):
            content = json.loads(data)
            content["entries"].append(content["entries"][-1])
            return info, json.dumps(content)

        cases = [
            (file, lambda i, b: (i, b"12")),
            (file, lambda i, b: ("../escape", b)),
            (file, symlink),
            (workspace.INDEX, mutate),
            (workspace.INDEX, same),
            (workspace.INDEX, lambda i, b: (i, b"{}")),
        ]
        for number, (name, change) in enumerate(cases):
            other = self.d / f"broken{number}.zip"
            edit(self.pack, other, name, change)
            dest = self.d / "partial"
            with self.subTest(number=number), self.assertRaises(ValueError):
                workspace.restore(other, dest)
            self.assertFalse(dest.exists())
            self.assertFalse((self.d / "escape").exists())
            self.assertFalse(list(self.d.glob(".nw-partial*")))

    def test_change_during_backup_leaves_no_archive(self):
        (self.source / "file").write_bytes(b"start")
        verify = workspace.verify

        def race(*a, **kw):
            checked = verify(*a, **kw)
            (self.source / "file").write_bytes(b"after")
            return checked

        with (
            patch.object(workspace, "verify", side_effect=race),
            self.assertRaisesRegex(ValueError, "changed"),
        ):
            workspace.save(self.base, self.pack)
        self.assertFalse(self.pack.exists())

    def test_case_insensitive_and_unsafe_file_names(self):
        self.put([("Folder/model.bin", b"first")])
        for bad in (
            "folder/a",
            "Folder/model.bin",
            "Folder/MODEL.BIN",
            "a/../x",
            "c:/temp",
            "/a",
            "AUX.dat",
            "double//a",
            "a./foo",
            "x/.writer-active",
            "a/" + "x" * 260,
        ):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                self.put([("new.bin", b"other"), (bad, b"changed")])
            self.assertFalse((self.source / "new.bin").exists())
            self.assertEqual((self.source / "Folder/model.bin").read_bytes(), b"first")
        with self.assertRaises(ValueError):
            self.put([("A/a", b"new"), ("a", b"other")])
        self.assertFalse((self.source / "A").exists())

    def test_signature_mismatch_and_failed_import_keep_original_drive(self):
        self.sample()
        other = BrowserDrive(self.d / "other")
        (other.inbox / "0").write_bytes(self.pack.read_bytes())
        with self.assertRaises(ValueError):
            other.run(dict(action="resume_workspace", sha256="1" * 64))
        self.assertTrue(other.run(dict(action="drive"))["can_open"])
        out = json.loads(
            other.dispatch(
                json.dumps(dict(action="resume_workspace", sha256=hashfile(self.pack)))
            )
        )
        self.assertEqual(out["result"]["files"], 1)
        self.assertFalse(other.run(dict(action="drive"))["can_open"])
        self.assertIn(
            "error", json.loads(other.dispatch('{"action":"resume_workspace"}'))
        )
        for bad in ("Inputs/with space", "../virtual", "/app", "../../test"):
            with self.assertRaises(ValueError):
                other.run(dict(action="download", key=bad))
        self.assertFalse((other.outbox / "output.zip").exists())
        self.assertIn(
            "error", json.loads(other.dispatch('{"action":"import","entries":true}'))
        )

    def test_snapshot_roundtrip_execution_and_separate_download(self):
        np.savez(self.source / "state.npz", w=np.diag([1.0, 0.5]))
        ref = "Layers"
        self.do("create", kind="tensor", model="state.npz", project=ref)
        self.do(
            "stage",
            project=ref,
            plan={"edits": [dict(op="add", target="w", slice=[1, 1], value=1)]},
        )
        current = self.do("open", project=ref)
        head = current["history"][-1]["id"]
        report = self.do(
            "grade",
            project=ref,
            revision=head,
            name="new results",
            runtime=dict(type="dense", layers=[{"weight": "w"}]),
            panel={
                "cases": [
                    dict(id="flip", input=[1, 1], accept=[1]),
                    dict(id="same", input=[1, 0], accept=[0]),
                ],
                "batches": [1, 2],
                "repeats": 2,
            },
        )
        self.assertTrue(report["summary"]["eligible"])
        info = self.do("download", key="workspace")
        self.assertTrue(info["private"])
        self.assertEqual(self.do("drive")["saved"], 0)
        self.do("confirm_saved", generation=info["generation"])
        workspace.restore(
            self.drive.outbox / "output.zip", self.d / "desktop", sha256=info["sha256"]
        )
        desk = Studio(self.d / "desktop")
        record = desk.run(
            dict(
                action="bake",
                project=ref,
                name="release",
                revision=head,
                report="new results",
                with_recovery=True,
            )
        )
        self.assertTrue(record["replayed"])
        workspace.save(desk.root, self.pack)
        third = BrowserDrive(self.d / "second tab")
        (third.inbox / "0").write_bytes(self.pack.read_bytes())
        third.run(dict(action="resume_workspace", sha256=hashfile(self.pack)))
        choices = third.run(dict(action="drive"))["downloads"]
        (choice,) = [d for d in choices if d["kind"] == "model"]
        result = third.run(dict(action="download", key=choice["key"]))
        self.assertFalse(result["private"])
        with zipfile.ZipFile(third.outbox / "output.zip") as files:
            self.assertEqual(files.namelist(), ["state.npz"])
            self.assertEqual(
                files.read("state.npz"),
                (Path(record["output"]) / "state.npz").read_bytes(),
            )
        self.assertIn(
            "error",
            json.loads(
                third.dispatch('{"action":"preview","runtime":{"type":"process"}}')
            ),
        )

    def test_changed_after_download_fails_old_confirmation(self):
        self.put([("x.npy", b"1")])
        info = self.do("download", key="workspace")
        self.put([("y.npy", b"2")])
        with self.assertRaises(ValueError):
            self.do("confirm_saved", generation=info["generation"])
        self.assertEqual(self.do("drive")["saved"], 0)
        with self.assertRaises(ValueError):
            self.do("resume_workspace")
