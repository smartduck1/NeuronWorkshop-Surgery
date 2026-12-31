import unittest
import importlib.util
import torch
from neuronkit.frontier import windows, grid


class Grid(unittest.TestCase):
    def setUp(self):
        self.a = torch.tensor([[1.0, 0.0], [0.0, 1.0], [0.5, 1.0]], dtype=torch.double)
        self.b = torch.tensor([[0.0, 1.0], [1.0, 0.0], [1.5, 0.0]], dtype=torch.double)
        self.y = torch.tensor([0, 0, 0])
        self.x = torch.tensor([0.0, 0.25, 0.375, 0.375, 0.4, 0.625, 0.625, 1.0], dtype=torch.double)

    def check(self, which):
        for group in [None, torch.tensor([3, 5, 3]), torch.tensor([-1, -1, 9])]:
            q = grid(self.a, self.b, self.y, self.x, group=group, margin=0.25, engine=which)
            self.assertTrue(
                torch.equal(
                    q, windows(self.a, self.b, self.y, group=group, margin=0.25).counts(self.x)
                )
            )
        for seed in range(7):
            gen = torch.Generator().manual_seed(392 + seed)
            a = torch.randn(197, 14, dtype=torch.float32, generator=gen)
            b = torch.randn(197, 14, dtype=torch.float64, generator=gen)
            y = torch.randint(0, 14, (197,), generator=gen)
            y[:85] = a[:85].argmax(1)
            y[85:132] = b[85:132].argmax(1)
            m = torch.rand(197, generator=gen) * 0.12 + 0.01
            x = torch.rand(257, generator=gen).sort().values
            for g in (None, torch.randint(-36, 160, (197,), generator=gen)):
                ref = windows(a, b, y, margin=m, group=g).counts(x)
                self.assertTrue(torch.equal(grid(a, b, y, x, margin=m, group=g, engine=which), ref))
        for x in (self.x.flip(0), self.x + float("nan"), self.x + 1.0):
            with self.assertRaises(ValueError):
                grid(self.a, self.b, self.y, x, engine=which)
        for y in (self.y - 1, self.y + 3):
            with self.assertRaises(ValueError):
                grid(self.a, self.b, y, self.x, engine=which)
        z = self.a.clone()
        z[0, 0] = float("nan")
        with self.assertRaises(ValueError):
            grid(z, self.b, self.y, self.x, engine=which)
        with self.assertRaises(ValueError):
            grid(self.a, self.b, self.y, self.x, margin=0.0, engine=which)
        with self.assertRaises(ValueError):
            grid(self.a, self.b, self.y, self.x, max_bytes=32, engine=which)

    def test_generic(self):
        self.check("torch")

    @unittest.skipUnless(importlib.util.find_spec("numba"), "optional Numba")
    def test_histogram(self):
        import numba

        old = numba.get_num_threads()
        try:
            numba.set_num_threads(min(old, 4))
            self.check("numba")
        finally:
            numba.set_num_threads(old)
