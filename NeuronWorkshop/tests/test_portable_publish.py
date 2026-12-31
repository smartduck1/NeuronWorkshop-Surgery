"""Commit complete files once even if hard links are unavailable."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory
import os
import sys
import unittest
from unittest.mock import patch

from workshop_core import common


class Commit(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.out = self.root / "trials and weights μ"

    def test_one_of_many(self):
        files = [self.root / str(i) for i in range(24)]
        for src in files:
            src.write_bytes(src.name.encode() * 9000)

        def save(src):
            try:
                common.publish_file(src, self.out)
            except FileExistsError:
                return None
            return src.name

        with ThreadPoolExecutor(max_workers=5) as pool:
            written = [v for v in pool.map(save, files) if v is not None]
        self.assertEqual(len(written), 1)
        self.assertEqual(self.out.read_bytes(), written[0].encode() * 9000)

    def test_empty_folder_collision(self):
        with self.assertRaises(ValueError):
            with common.publish_dir(self.out) as pending:
                self.out.mkdir()
                (pending / "b").touch()
        self.assertEqual(list(self.out.iterdir()), [])
        self.assertEqual(list(self.root.iterdir()), [self.out])

    def test_exclusive_fallback(self):
        src = self.root / "merged"
        src.write_bytes(b"one")
        with patch.object(common, "_move_exclusive", return_value=False):
            try:
                common.publish_file(src, self.out)
            except OSError:
                self.skipTest("No hard links on this filesystem")
            with self.assertRaises(FileExistsError):
                common.publish_file(src, self.out)
        self.assertEqual(self.out.read_bytes(), b"one")

    @unittest.skipUnless(os.name == "nt" or sys.platform in ("linux","darwin"),"Platform without exclusive rename")
    def test_older_surgery_export_on_storage_without_links(self):
        from wsp_tools.wsp_live_surgery import immutable
        from workshop_lab.vision.history import write
        from neuronkit.object_store import Objects
        stage = self.root / "trial"
        stage.touch()
        if not common._move_exclusive(stage, self.root / "start"):
            self.skipTest("Exclusive rename unsupported by this host")
        with patch.object(os, "link", side_effect=AssertionError("hard link required")):
            key = immutable(self.out, {"id": 2})
            self.assertEqual(common.hashfile(self.out), key)
            with self.assertRaises(FileExistsError):
                immutable(self.out, {"id": 3})
            self.assertEqual(common.load(self.out), {"id": 2})
            write(self.root / "new", {"result": "ready"})
            store = Objects(self.root / "db", create=True)
            self.assertEqual(store.read(store.write(b"x")), b"x")
            with common.publish_dir(self.root / "New Model") as d:
                (d / "weights").write_bytes(b"okay")
        self.assertEqual((self.root / "New Model" / "weights").read_bytes(), b"okay")
