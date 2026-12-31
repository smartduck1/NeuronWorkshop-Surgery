"""Validate the local viewer using generated tensors, without protected data."""

import base64
import hashlib
import json
from pathlib import Path
import re
import struct
import tempfile
import unittest
import zlib

import torch
from neuronkit.gallery import Gallery
from neuronkit.shutter_control import examples, protocol


class GalleryTests(unittest.TestCase):
    def setUp(self):
        self.s = "</script><script>window.bad=1</script>&\N{SNOWMAN}"
        self.bank = Gallery(self.s, self.s, {"seen": self.s, "swap": "copy"})
        self.black = torch.zeros(1, 2, 3)
        self.entry = (self.black, ["left", "top"], True, None)
        self.opts = {
            "seen": self.entry,
            "swap": (-self.black - 2, ["right", "top"], False, [-0.5, 1.0]),
        }

    def insert(self, book=None, variants=None, axis=0):
        (self.bank if book is None else book).add(
            "A",
            self.s,
            [self.s, "two"],
            self.black,
            self.black,
            ["left", "top"],
            self.opts if variants is None else variants,
            independent=axis,
        )

    def test_viewer(self):
        self.insert()
        self.insert()
        with tempfile.TemporaryDirectory() as folder:
            target = Path(folder) / "offline.html"
            r = self.bank.save(target)
            raw = target.read_bytes()
            self.assertEqual(hashlib.sha256(raw).hexdigest(), r["sha256"])
            self.assertEqual(
                (2, 1, 1, len(raw)), (r["scenes"], r["images"], r["groups"], r["bytes"])
            )
            with self.assertRaises(FileExistsError):
                self.bank.save(target)
            self.assertEqual(raw, target.read_bytes())
        html = raw.decode("utf8")
        self.assertNotIn(self.s, html)
        self.assertNotIn("innerHTML", html)
        self.assertIn("connect-src 'none'", html)
        data = json.loads(re.search(r'id="record">(.+?)</script>', html).group(1))
        self.assertEqual(self.s, data["title"])
        self.assertEqual(self.s, data["scenes"][1]["questions"][0])
        self.assertEqual(data["scenes"][0]["trials"][1][3:], [False, 2.0, [-0.5, 1.0]])
        png = base64.b64decode(next(iter(data["images"].values())), validate=True)
        self.assertTrue(png.startswith(b"\x89PNG\r\n\x1a\n"))
        self.assertEqual(struct.unpack(">II", png[16:24]), (3, 2))
        i = 8
        while i < len(png):
            n = int.from_bytes(png[i : i + 4], "big")
            body = png[i + 4 : i + n + 8]
            self.assertEqual(int.from_bytes(png[i + n + 8 : i + n + 12], "big"), zlib.crc32(body))
            if body[:4] == b"IDAT":
                self.assertEqual(zlib.decompress(body[4:]), bytes(20))
            i += 12 + n
        self.assertEqual(i, len(png))

    def test_append_is_atomic(self):
        self.insert()
        n = self.bank.used
        for bad in (
            torch.zeros(3, 2, 3),
            self.black / 0,
            torch.zeros(2, 2),
            torch.zeros(1, 2, 3, device="meta"),
        ):
            with self.assertRaises(ValueError):
                self.insert(
                    variants={"seen": self.entry, "swap": (bad, ["up", "down"], False, None)}
                )
        for bad in (
            {"swap": self.entry},
            {"seen": self.entry},
            {},
            dict(self.opts, unregistered=self.entry),
            {"seen": self.entry, "swap": (self.black, ["x", "y"], True, [0, float("nan")])},
        ):
            with self.assertRaises(ValueError):
                self.insert(variants=bad)
        with self.assertRaises(ValueError):
            self.insert(axis=True)
        self.assertEqual((1, 1, n), (len(self.bank.cases), len(self.bank.content), self.bank.used))

    def test_size(self):
        g = Gallery("example", "demo", {"seen": "ok", "swap": "other"}, max_bytes=1500)
        with self.assertRaises(ValueError):
            g.save("not-created.html")
        self.insert(g)
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "refuse.html"
            with self.assertRaises(ValueError):
                g.save(path)
            self.assertFalse(path.exists())
        tiny = Gallery("example", "demo", {"seen": "ok", "swap": "other"}, max_bytes=1)
        with self.assertRaises(ValueError):
            self.insert(tiny)
        self.assertFalse(tiny.content or tiny.cases or tiny.groups or tiny.used)

    def test_controls(self):
        counts = protocol()
        self.assertEqual(
            {k: x["rows"] for k, x in counts.items()},
            dict(instruction=96, development=32, reserved=48, future=32),
        )
        for phase, stats in counts.items():
            rows = examples(phase)
            self.assertEqual(len(rows), stats["rows"])
            for i, (act, stop) in enumerate(zip(rows[::2], rows[1::2])):
                self.assertTrue(act["active"] and not stop["active"])
                self.assertEqual(act["pair"], i)
                self.assertEqual(stop["pair"], i)
                self.assertEqual(act["side"], stop["side"])
                if phase == "future":
                    self.assertTrue(stop["text"].startswith(act["text"][:-1] + "?"))
        with self.assertRaises(ValueError):
            examples("bad")
