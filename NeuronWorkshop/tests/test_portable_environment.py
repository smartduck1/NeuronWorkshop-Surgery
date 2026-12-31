"""Exercise the offline kit contracts without fetching or installing packages."""

import hashlib
import os
import sys
import tempfile
import unittest
import zipfile
from pathlib import Path
from unittest.mock import patch

import workshop
from workshop_core import environment as kit
from workshop_core.common import WorkshopError


def source(folder):
    """Make a minimal inert source manifest. Keep the real verifier in the loop."""
    folder.mkdir()
    files = {
        "workshop.py": "# CLI\n",
        "README.md": "# Workshop\n",
        "START HERE.html": "<p>Welcome</p>",
        "neuronkit/__init__.py": "# Kit\n",
        "wsp_tools/wsp_live_surgery.py": "# Entry\n",
        "requirements.txt": "numpy>=1.24\n",
        "pyproject.toml": (
            '[project]\ndependencies = ["numpy>=1.24"]\n'
            "[project.optional-dependencies]\n"
            'voice = ["soundfile>=0.12"]\n'
            'media = ["soundfile>=0.12", "Pillow>=10"]\n'
        ),
    }
    rows = []
    for k, s in sorted(files.items()):
        p = folder / k
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(s.encode())
        rows.append(hashlib.sha256(s.encode()).hexdigest() + "  " + k + "\n")
    (folder / "SHA256SUMS").write_bytes("".join(rows).encode())


def wheel(folder, name="numpy", version="2.2.6", extra=None):
    """Synthetic wheel metadata only. No package code is installed."""
    p = folder / f"{name}-{version}-py3-none-any.whl"
    with zipfile.ZipFile(p, "x") as z:
        z.writestr(
            f"{name}-{version}.dist-info/METADATA",
            f"Metadata-Version: 2.1\nName: {name}\nVersion: {version}\n\n",
        )
        if extra is not None:
            z.writestr(extra, "x")
    return p


class LocalKit(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.home = Path(tmp.name)
        self.folder = self.home / "Kit & test"
        self.store = self.home / "Source"
        self.store.mkdir()
        self.numpy = wheel(self.store)
        unpack = patch.object(workshop, "unpack", side_effect=source)
        unpack.start()
        self.addCleanup(unpack.stop)
        deny = patch.object(
            kit, "_run", side_effect=AssertionError("Unexpected subprocess")
        )
        deny.start()
        self.addCleanup(deny.stop)

    def test_local(self):
        for name, version in (("SoundFile", "0.13.1"), ("Pillow", "10.0")):
            wheel(self.store, name, version)
        result = kit.prepare(
            self.folder, wheels=self.store, profiles=["voice", "media"]
        )
        self.assertEqual(result["packages"], 3)
        self.assertEqual(
            result["requirements"], ["Pillow>=10", "numpy>=1.24", "soundfile>=0.12"]
        )
        self.assertEqual(result["sha256"], kit.hashfile(self.folder / "Kit.json"))
        self.assertEqual(kit.verify(self.folder)["host"], kit.host())
        minor = f"{sys.version_info.major}.{sys.version_info.minor}"
        for name, selector in (
            ("Setup Workshop.cmd", "py.exe -" + minor),
            ("Setup Workshop.command", "python" + minor),
            ("setup-workshop.sh", "python" + minor),
        ):
            self.assertIn(selector, (self.folder / name).read_text(encoding="utf-8"))
        self.assertTrue(self.numpy.exists())
        with self.assertRaises((OSError, ValueError)):
            kit.prepare(self.folder, wheels=self.store)
        self.assertEqual(len(kit.verify(self.folder)["wheels"]), 3)

    def test_wrong_host(self):
        kt = kit.prepare(self.folder, wheels=self.store)
        out = self.home / "Installation"
        wrong = {**kt["host"], "abi": "other"}
        with patch.object(kit, "host", return_value=wrong):
            self.assertEqual(kit.verify(self.folder, match=False)["host"], kt["host"])
            with self.assertRaisesRegex(WorkshopError, "ABI"):
                kit.install(self.folder, out)
            self.assertFalse(out.exists())

    def test_changes_detected(self):
        kit.prepare(self.folder, wheels=self.store)
        for item in (
            "Setup Workshop.cmd",
            "setup-workshop.sh",
            "NeuronWorkshop/SHA256SUMS",
            "NeuronWorkshop/README.md",
            "Wheels/" + self.numpy.name,
        ):
            with self.subTest(item=item):
                path = self.folder / item
                data = path.read_bytes()
                path.write_bytes(data + b"!")
                with self.assertRaises(ValueError):
                    kit.verify(self.folder)
                path.write_bytes(data)
        wheel(self.folder / "Wheels", "unexpected", "1")
        with self.assertRaisesRegex(WorkshopError, "wheel set"):
            kit.verify(self.folder)

    def test_no_implicit_download_or_aliases(self):
        for kw in (
            {},
            {"download": True, "wheels": self.store},
            {"wheels": self.store, "profiles": ["foreign"]},
            {"wheels": self.store, "profiles": ["media"]},
        ):
            with self.subTest(kw=kw):
                with self.assertRaises(WorkshopError):
                    kit.prepare(self.folder, **kw)
                self.assertFalse(self.folder.exists())
        with self.assertRaises(WorkshopError):
            kit.prepare(self.store / "out", wheels=self.store)
        wheel(self.store, "NuMpY", "2.0.0")
        with self.assertRaisesRegex(WorkshopError, "one wheel"):
            kit.prepare(self.folder, wheels=self.store)
        self.assertFalse(self.folder.exists())

    def test_wheel_hygiene(self):
        broken = self.store / "empty-1-py3-none-any.whl"
        broken.write_bytes(b"")
        with self.assertRaisesRegex(WorkshopError, "Unreadable"):
            kit._wheel(broken)
        for pos, member in enumerate(("../outside", "a\\file", "C:/x", "dir//x")):
            with self.subTest(member=member):
                p = wheel(self.store, f"pkg{pos}", "1", member)
                if "\\" in member:
                    # The Windows ZIP writer normalizes separator bytes on write.
                    data = p.read_bytes().replace(
                        member.replace("\\", "/").encode(), member.encode()
                    )
                    p.write_bytes(data)
                    self.assertIn(member.encode(), data)
                with self.assertRaises(WorkshopError):
                    kit._wheel(p)
        other = self.numpy.with_name("numpy-1-py3-none-any.whl")
        other.write_bytes(self.numpy.read_bytes())
        with self.assertRaisesRegex(WorkshopError, "differs"):
            kit._wheel(other)
        self.assertFalse((self.home / "outside").exists())

    def test_private_environment(self):
        with patch.dict(
            os.environ,
            {
                "PIP_EXTRA_INDEX_URL": "hidden",
                "PYTHONPATH": "hidden",
                "PYTHONHOME": "hidden",
                "CONDA_PREFIX": "hidden",
                "VIRTUAL_ENV": "hidden",
            },
        ):
            env = kit._environment()
            for key in (
                "PIP_EXTRA_INDEX_URL",
                "PYTHONPATH",
                "PYTHONHOME",
                "CONDA_PREFIX",
                "VIRTUAL_ENV",
            ):
                self.assertNotIn(key, env)
                self.assertIn(key, os.environ)
            self.assertEqual(env["PIP_CONFIG_FILE"], os.devnull)
            self.assertEqual(env["HF_HUB_OFFLINE"], "1")
