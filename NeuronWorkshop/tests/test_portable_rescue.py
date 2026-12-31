"""Test a private recovery set after the project and original files are gone."""

from __future__ import annotations

import io
import shutil
import tempfile
import zipfile
from pathlib import Path
from unittest import TestCase
from unittest.mock import patch

import numpy as np

from workshop_core import Project, ArchiveProject
from workshop_core.history import undo, verify_bake
from workshop_core.rescue import info, verify, restore
from workshop_core.studio import Studio
from workshop_core.window import sample
from wsp_tools.wsp_live_surgery import LiveChain


def edit(name="a"):
    return dict(edits=[dict(op="set", target=name, slice=[8], value=1.75)])


def original(root):
    p = root / "model.npz"
    np.savez_compressed(p, a=np.arange(1112, dtype="f"), side=np.arange(3))
    return p


class Recovery(TestCase):
    def setUp(self):
        td = tempfile.TemporaryDirectory()
        self.addCleanup(td.cleanup)
        self.d = Path(td.name)
        self.export = self.d / "Baked"

    def test_compressed_copy_without_history(self):
        with tempfile.TemporaryDirectory(dir=self.d) as t:
            p = original(Path(t))
            expected = p.read_bytes()
            j = Project(p, Path(t) / "History")
            r = j.stage(edit())
            LiveChain.finalize(j, r, self.export, weights_only=True, recovery=True)
            _, m = verify_bake(self.export)
            with zipfile.ZipFile(m.path) as z:
                self.assertTrue(
                    all(x.compress_type == zipfile.ZIP_DEFLATED for x in z.infolist())
                )
            with np.load(m.path) as data:
                self.assertEqual(data["a"][8], 1.75)
            self.assertEqual(p.read_bytes(), expected)
            self.assertEqual([x.name for x in m.root.iterdir()], ["model.npz"])
            pin = info(self.export)["sha256"]
        self.assertFalse(p.exists())
        self.assertFalse(j.root.exists())
        self.assertTrue(verify(self.export, sha256=pin)["checked"])
        target = self.d / "Back"
        out = LiveChain.restore_original(self.export, target, sha256=pin)
        self.assertTrue(out["exact_files"])
        self.assertEqual((target / "model.npz").read_bytes(), expected)
        with self.assertRaises(ValueError):
            restore(self.export, target, sha256=pin)
        with self.assertRaises(ValueError):
            restore(self.export, self.export / "inside", sha256=pin)

    def test_shrink_grow_add_delete(self):
        with tempfile.TemporaryDirectory(dir=self.d) as t:
            p = Path(t)
            base = p / "before"
            other = p / "after"
            a = {
                "w/one": b"abcd" * 999,
                "two": b"abc",
                "three": b"",
                "deleted": b"secret-old",
                "untouched": b"1234",
            }
            b = {
                "w/one": b"a",
                "two": b"XYZ" * 64000,
                "three": b"1234",
                "added": b"abc",
                "untouched": b"1234",
            }
            for dest, data in ((base, a), (other, b)):
                for k, v in data.items():
                    path = dest / k
                    path.parent.mkdir(parents=True, exist_ok=True)
                    path.write_bytes(v)
            job = ArchiveProject(base, p / "h")
            r = job.stage(other)
            job.bake(r, self.export, weights_only=True, recovery=True)
            pin = info(self.export)["sha256"]
        result = verify(self.export, sha256=pin)
        self.assertEqual(
            (result["original_files"], result["final_files"], result["patches"]),
            (5, 5, 5),
        )
        back = self.d / "recover"
        restore(self.export, back, sha256=pin)
        self.assertEqual(
            {
                p.relative_to(back).as_posix(): p.read_bytes()
                for p in back.rglob("*")
                if p.is_file()
            },
            a,
        )
        self.assertFalse((self.export / "model" / "deleted").exists())

    def test_failure_does_not_publish(self):
        p = original(self.d)
        j = Project(p, self.d / "h")
        r = j.stage(edit())
        with patch(
            "workshop_core.rescue.verify", side_effect=ValueError("bad reverse stream")
        ):
            with self.assertRaisesRegex(ValueError, "bad reverse"):
                j.bake(r, self.export, weights_only=True, recovery=True)
        self.assertFalse(self.export.exists())
        j.bake(r, self.export, weights_only=True)
        self.assertEqual(
            sorted(x.name for x in self.export.iterdir()), ["model", "receipt.json"]
        )
        with self.assertRaises(ValueError):
            info(self.export)

    def test_damage_to_any_leg_rejected(self):
        p = original(self.d)
        j = Project(p, self.d / "h")
        j.bake(j.stage(edit()), self.export, weights_only=True, recovery=True)
        pin = info(self.export)["sha256"]
        out = self.d / "bad"
        with self.assertRaises(ValueError):
            restore(self.export, out, sha256="0" * 64)
        for path in (
            self.export / "model" / p.name,
            self.export / "receipt.json",
            self.export / "recovery" / "delivery.json",
            next((self.export / "recovery").glob("*.nwd")),
        ):
            with self.subTest(path=path.name):
                old = path.read_bytes()
                path.write_bytes(bytes([old[0] ^ 1]) + old[1:])
                for f in (
                    lambda: verify(self.export, sha256=pin),
                    lambda: restore(self.export, out, sha256=pin),
                ):
                    with self.assertRaises(ValueError):
                        f()
                self.assertFalse(out.exists())
                path.write_bytes(old)
        self.assertTrue(verify(self.export, sha256=pin)["checked"])

    def test_direct_numpy_storage_and_checksum(self):
        p = self.d / "model.npz"
        np.savez(
            p, a=np.arange(1024 * 320, dtype="f4"), side=np.array([12, 19], dtype="i8")
        )
        expected = p.read_bytes()
        project = Project(p, self.d / "History")
        self.assertTrue(project.model.direct)
        with patch.object(
            project.model,
            "raw",
            side_effect=AssertionError("Unexpected materialization"),
        ):
            self.assertEqual(sample(project, "a", 8, 3)["source_bytes"], 12)
            r = project.stage(edit())
            project.bake(r, self.export, weights_only=True, recovery=True)
        self.assertLess(info(self.export)["patch_bytes"], 512)
        with zipfile.ZipFile(self.export / "model" / p.name) as z:
            self.assertIsNone(z.testzip())
        report = undo(self.export, project.root, self.d / "Recovered")
        self.assertTrue(report["exact_files"])
        self.assertEqual(
            (self.d / "Recovered" / "model" / p.name).read_bytes(), expected
        )
        with p.open("r+b") as f:
            f.seek(project.model.slot("a").offset + 20000)
            f.write(b"\x00\xff")
        with self.assertRaisesRegex(ValueError, "checksum|CRC"):
            Project(p, self.d / "Broken")

    def test_archive_comments_and_fortran_arrays(self):
        p = self.d / "custom.npz"
        a = np.asfortranarray(np.arange(36, dtype="f").reshape(3, 12))
        z = io.BytesIO()
        np.lib.format.write_array(z, a, version=(2, 0))
        with zipfile.ZipFile(p, "x") as file:
            f = zipfile.ZipInfo("矩阵.npy", date_time=(2019, 6, 1, 1, 1, 2))
            f.compress_type = zipfile.ZIP_DEFLATED
            f.comment = b"member"
            file.comment = b"archive"
            file.writestr(f, z.getvalue())
        j = Project(p, self.d / "History")
        r = j.stage(
            dict(edits=[dict(op="set", target="矩阵", slice=[2, 10], value=-2.0)])
        )
        j.bake(r, self.export, weights_only=True, recovery=True)
        path = self.export / "model" / p.name
        with zipfile.ZipFile(path) as check:
            self.assertEqual(check.comment, b"archive")
            [member] = check.infolist()
            self.assertEqual(
                (member.comment, member.date_time), (b"member", f.date_time)
            )
            self.assertEqual(check.read(member)[:8], z.getvalue()[:8])
        with np.load(path) as data:
            a[2, 10] = -2.0
            np.testing.assert_array_equal(data["矩阵"], a)
            self.assertTrue(data["矩阵"].flags.f_contiguous)
        restore(self.export, self.d / "Back", sha256=info(self.export)["sha256"])
        self.assertEqual((self.d / "Back" / p.name).read_bytes(), p.read_bytes())

    def test_studio_without_old_project(self):
        studio = Studio(self.d / "old")
        original(studio.inputs)

        def run(action, **kw):
            return studio.run(dict(action=action, project="Trials", **kw))

        run("create", kind="tensor", model="model.npz")
        r = run("stage", plan=edit())["revision"]
        result = run(
            "bake", name="Good", revision=r, with_recovery=True, weights_only=True
        )
        pin = result["recovery"]["sha256"]
        self.assertTrue(run("rescue_check", sha256=pin, export="Good")["checked"])
        fresh = Studio(self.d / "Portable")
        shutil.copytree(Path(result["output"]).parent, fresh.inputs / "Saved")
        checked = fresh.run(
            dict(action="rescue", folder="Saved", sha256=pin, name="Original model")
        )
        self.assertEqual(
            (Path(checked["output"]) / "model.npz").read_bytes(),
            (studio.inputs / "model.npz").read_bytes(),
        )
        for bad in (
            {"folder": "../old"},
            {"name": "../wrong"},
            {"name": "Original model"},
        ):
            with self.assertRaises(ValueError):
                fresh.run(
                    dict(action="rescue", folder="Saved", sha256=pin, name="Copy") | bad
                )
