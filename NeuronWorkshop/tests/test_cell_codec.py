import unittest, torch, struct
from safetensors.torch import save
from neuronkit.ledger import Cells
from neuronkit.cell_codec import unpack, _HEADER


class Codec(unittest.TestCase):
    def test_roundtrips(self):
        gen = torch.Generator().manual_seed(7193)
        for dtype in (torch.float16, torch.bfloat16, torch.float32, torch.float64):
            w = torch.randn(150000, generator=gen, dtype=dtype)
            for v in (
                torch.tensor([72]),
                torch.arange(7, 8000),
                torch.arange(10, 600, 2),
                torch.arange(500, 130000, 117),
                torch.arange(990, 149000, 3999),
                torch.tensor([11, 140901]),
                torch.randperm(130000, generator=gen)[:170],
            ):
                alt = -w[v]
                c = Cells.select(w, v, alt)
                p = c.pack()
                self.assertEqual(p, c.pack())
                r = Cells.unpack(p, w)
                self.assertTrue(torch.equal(c.index, r.index))
                self.assertTrue(torch.equal(c.before.view(torch.uint8), r.before.view(torch.uint8)))
                self.assertTrue(torch.equal(c.after.view(torch.uint8), r.after.view(torch.uint8)))

    def test_limits(self):
        w = torch.ones(10000)
        c = Cells.select(w, torch.arange(9000), torch.full((9000,), 2.0))
        b = c.pack()
        self.assertLess(len(b), 1000)
        with self.assertRaises(ValueError):
            Cells.unpack(b, w, limit=512)
        for bad in (b[:10], b[:-1], b + b"junk"):
            with self.assertRaises(ValueError):
                Cells.unpack(bad, w)
        with self.assertRaises(ValueError):
            Cells.unpack(b, w.half())
        x = bytearray(b)
        x[8:16] = struct.pack("<Q", 2**45)
        with self.assertRaises(ValueError):
            Cells.unpack(bytes(x), w)

    def test_legacy(self):
        w = torch.tensor([5.0, -1.0, 0.0])
        v = save(
            dict(before=w[1:].clone(), after=torch.tensor([2.0, -0.0]), index=torch.tensor([1]))
        )
        d = Cells.unpack(v, w)
        self.assertTrue(torch.signbit(d.after[-1]))
        self.assertEqual(d.index.tolist(), [1, 2])

    def test_bitwise(self):
        w = torch.randn(4000, dtype=torch.float16)
        w[::2] = 0.0
        c = Cells.select(w, torch.arange(len(w)), -w)
        r = Cells.unpack(c.pack(), w)
        self.assertTrue(torch.equal(r.after.view(torch.uint8), (-w).view(torch.uint8)))

    def test_bad_gaps(self):
        w = torch.ones(6, dtype=torch.half)
        b = _HEADER.pack(b"NWC1", 0, 1, 0, 0, 2, 0, 4)
        with self.assertRaises(ValueError):
            unpack(b + b"\x00" * 9, w, 4096)
        b = _HEADER.pack(b"NWC1", 0, 3, 0, 0, 2, 0, 6)
        with self.assertRaises(ValueError):
            unpack(b + b"\xff" * 9, w, 4096)
