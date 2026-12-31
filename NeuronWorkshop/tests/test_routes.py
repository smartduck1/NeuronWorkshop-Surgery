import unittest
import torch
from neuronkit.routes import choose


class RouteTests(unittest.TestCase):
    def data(self):
        grid = torch.arange(8.0).double()
        z = torch.full((2, 8, 4), -2.0)
        z[0, 1:3, 0] = 8.0
        z[0, 2:4, 2] = 7.0
        z[1, 2:7, 0] = 2.0
        z[1, 2:7, 2] = 2.0
        z[1, 4, 2] = -1.0
        z[0, 1:4, 1::2] = 0.6
        z[1, 1:5, 1::2] = 0.4
        base = torch.tensor([[0.0, 6.0], [3.0, 1.0], [2.0, 5.0], [2.0, 1.0]])
        g = torch.tensor([0, 1, 0, 1])
        return grid, z, base, g

    def test_do_not_merge(self):
        r = choose(*self.data(), expected=torch.tensor([2, 2]))
        self.assertEqual(r.channel.tolist(), [1, -1])
        self.assertFalse(r.possible[0, 0])
        self.assertEqual(float(r.lower[0, 1]), 5)
        self.assertEqual(float(r.upper[0, 1]), 6)
        with self.assertRaises(ValueError):
            r.selected()

    def test_fallback(self):
        r = choose(*self.data(), floor=0.3, inset=0.1)
        self.assertAlmostEqual(float(r.threshold[1]), 0.48, places=5)
        self.assertEqual(r.selected()[0].tolist(), [1, 0, 1, 0])
        self.assertAlmostEqual(float(r.cost[0, 1]), 0.1)
        r = choose(*self.data(), floor=0.3, allowed=torch.tensor([[True, True], [False, True]]))
        self.assertEqual(r.channel.tolist(), [1, 1])
        self.assertAlmostEqual(float(r.threshold[1]), 0.32, places=5)

    def test_input(self):
        x, z, b, g = self.data()
        for k in (
            dict(scale=b),
            dict(inset=float("nan")),
            dict(max_bytes=7),
            dict(floor=2.0),
            dict(expected=torch.tensor([1, 3])),
        ):
            with self.assertRaises(ValueError):
                choose(x, z, b, g, **k)
        with self.assertRaises(ValueError):
            choose(x.flip(0), z, b, g)
        with self.assertRaises(ValueError):
            choose(x, z, b, g * 2)
        z[0, 2, 1] = torch.nan
        with self.assertRaises(ValueError):
            choose(x, z, b, g)

    def test_enumerated(self):
        gen = torch.Generator().manual_seed(16)
        for _ in range(24):
            g = torch.randperm(15, generator=gen) % 5
            x = torch.arange(8.0).double()
            y = torch.randn(4, 8, 15, generator=gen) + 0.5
            b = torch.rand(15, 4, generator=gen) * 7
            sc = torch.rand(15, 4, generator=gen) + 0.1
            r = choose(x, y, b, g, minimum=0.3, scale=sc, inset=0.125)
            for i in range(5):
                for j in range(4):
                    valid = (y[j, :, g == i].double() >= 0.3).all(1).tolist()
                    options = []
                    for start in range(7):
                        for end in range(start + 1, 8):
                            if not all(valid[start : end + 1]):
                                continue
                            lo = start + 0.125
                            hi = end - 0.125
                            movement = max(
                                max(lo - v, v - hi, 0) / s
                                for v, s in zip(
                                    b[g == i, j].tolist(), sc[g == i, j].tolist(), strict=True
                                )
                            )
                            options.append(movement)
                    self.assertEqual(bool(options), bool(r.possible[i, j]))
                    if options:
                        self.assertAlmostEqual(float(r.cost[i, j]), min(options), places=9)
