import unittest
from pathlib import Path
import tempfile
import torch
from neuronkit.motion_book import MotionBook


class MotionGallery(unittest.TestCase):
    def make(self, limit=100000):
        b = MotionBook(
            {"full": ("Full", "Two-frame input"), "cut": ("Cut", "Link disabled")},
            'A <tag> </script> & "caption"',
            max_bytes=limit,
        )
        x = torch.rand(2, 3, 6, 6)
        present = x[:1].expand_as(x).clone()
        future = x.flip(0)
        runs = {"full": (future, [1, 2], {"Level": [1.0, 1.0]}), "cut": (future, [-1, -1], {})}
        return b, ["Panel", "A", x, present, future, [1, 2], runs]

    def test_export(self):
        b, a = self.make()
        with self.assertRaises(ValueError):
            b.document()
        b.pair(*a)
        a[-1]["full"][1][0] = 0
        self.assertEqual(b.records[0]["runs"][0]["position"], [1, 2])
        s = b.document()
        self.assertNotIn("A <tag>", s)
        self.assertIn("u003c", s)
        self.assertNotIn("innerHTML", s)
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "view.html"
            info = b.write(p)
            self.assertEqual(p.read_text(encoding="utf8"), s)
            self.assertEqual(info["images"], 2)
            with self.assertRaises(FileExistsError):
                b.write(p)

    def test_bad_pairs(self):
        b, a = self.make()
        for j, item in [(2, a[4]), (3, a[2]), (4, a[4] * 0.0), (5, [1, 1]), (5, [1, -1]), (6, {})]:
            q = a.copy()
            q[j] = item
            with self.assertRaises(ValueError):
                b.pair(*q)
        a[-1]["full"][2]["Level"] = [float("nan"), 2.0]
        with self.assertRaises(ValueError):
            b.pair(*a)
        self.assertFalse(b.files)

    def test_atomic_budget(self):
        b, a = self.make(240)
        with self.assertRaises(ValueError):
            b.pair(*a)
        self.assertFalse(b.records)
        self.assertFalse(b.byhash)
        self.assertFalse(b.files)
        self.assertEqual(b.used, 0)
