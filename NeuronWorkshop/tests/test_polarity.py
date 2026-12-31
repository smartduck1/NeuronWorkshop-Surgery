import unittest
from dataclasses import replace

import torch
from neuronkit.polarity import separate, check


class TestPolarity(unittest.TestCase):
    def test_midpoint(self):
        x = torch.tensor([[4.0, 1.0], [4.0, -1.0], [1.0, 0.0], [5.0, 6.0], [0.0, 1.0]])
        t = torch.tensor([True, True, False, True, False])
        r = separate(x, t)
        self.assertTrue(check(x, t, r))
        self.assertAlmostEqual(r.floor, 3.0, places=4)
        self.assertAlmostEqual(r.ceiling, 3.0, places=4)
        self.assertLessEqual(r.ceiling - r.floor, 1.0e-5)
        with self.assertRaises(ValueError):
            check(x, t, replace(r, ceiling=0.0))
        with self.assertRaises(ValueError):
            check(x, t, replace(r, mass=-r.mass))

    def test_intersection(self):
        x = torch.tensor([[0.0, 1.0], [0.0, -1.0], [-1.0, 0.0], [1.0, 0.0]])
        t = torch.tensor([True, True, False, False])
        for q in [x, x * 0.0]:
            r = separate(q, t)
            self.assertTrue(check(q, t, r))
            self.assertLess(r.ceiling, 1.0e-6)
            self.assertEqual(r.floor, 0.0)

    def test_reference(self):
        g = torch.Generator().manual_seed(296)
        t = torch.arange(90) % 2 == 0
        x = torch.randn(90, 6, dtype=torch.double, generator=g)
        x[t, 0] += 7.0
        for precision in (torch.float16, torch.float32):
            r = separate(x, t, storage=precision, rounds=6, steps=64)
            self.assertTrue(check(x, t, r))
            delta = x[t, None] - x[None, ~t]
            w = r.direction.double()
            self.assertAlmostEqual((delta @ w).min().item() / max(1.0, w.norm().item()), r.floor)
            self.assertTrue(0 < r.floor <= r.ceiling + 1.0e-9)
            self.assertTrue(r.ceiling - r.floor < 0.02)
        with self.assertRaises(ValueError):
            separate(x, t, max_bytes=1024)
        with self.assertRaises(ValueError):
            separate(x, t & False)
        with self.assertRaises(ValueError):
            separate(x / 0.0, t)

    def test_fast(self):
        import importlib.util

        if importlib.util.find_spec("numba") is None:
            self.skipTest("optional CPU compiler unavailable")
        g = torch.Generator().manual_seed(28674)
        for n, d in [(2, 1), (11, 9), (173, 51), (256, 32)]:
            for sep in (0.0, 5.0):
                x = torch.randn(n, d, generator=g)
                t = torch.arange(n) % 3 == 0
                x[t, 0] += sep
                a = separate(x, t, rounds=6, steps=105)
                b = separate(x, t, rounds=6, steps=105, engine="numba")
                self.assertTrue(check(x, t, b))
                self.assertAlmostEqual(a.floor, b.floor, places=6)
                self.assertAlmostEqual(a.ceiling, b.ceiling, places=6)
                torch.testing.assert_close(a.mass, b.mass, atol=1.0e-12, rtol=1.0e-10)
        with self.assertRaises(ValueError):
            separate(x, t, engine="unknown")
        z = separate(torch.ones(17, 1), torch.arange(17) > 7, engine="numba")
        self.assertEqual(z.floor, 0.0)
