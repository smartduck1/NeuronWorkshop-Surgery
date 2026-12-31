import unittest
import torch
from neuronkit.dual import solve


class DualTest(unittest.TestCase):
    def test_exact(self):
        a = torch.eye(6, dtype=torch.float64)
        inf = float("inf")
        b = torch.tensor([1.0, -inf, -2.0, 3.0, 0.0, -inf], dtype=a.dtype)
        c = torch.tensor([inf, -0.5, -2.0, 3.0, 0.4, inf], dtype=a.dtype)
        y, r = solve(a, b, c)
        self.assertEqual(y.tolist(), [1.0, -0.5, -2.0, 3.0, 0.0, 0.0])
        self.assertTrue(r["stationary"])
        self.assertEqual(r["iterations"], 0)
        z, r = solve(a, b, c, pivots=0, iterations=8)
        torch.testing.assert_close(z, y)
        self.assertEqual(r["iterations"], 8)

    def test_matched_optima(self):
        for i in range(24):
            g = torch.Generator().manual_seed(7000 + i)
            x = torch.randn((10, 17), dtype=torch.float64, generator=g)
            a = x @ x.T
            a = a / torch.linalg.eigvalsh(a)[-1]
            truth = x[:, 0].clone()
            truth[3:6] = 0
            target = a @ truth
            lo = torch.where(truth > 0, target, target - 0.3)
            hi = torch.where(truth < 0, target, target + 0.5)
            y, d = solve(a, lo, hi, warm=x[:, 1], iterations=1000)
            self.assertLess(d["error"], 1.0e-8)
            torch.testing.assert_close(y, truth, atol=1.0e-7, rtol=1.0e-7)

    def test_impossible(self):
        G = torch.ones(2, 2, dtype=torch.float64)
        v = torch.arange(2, dtype=torch.float64)
        y, d = solve(G, v, v)
        self.assertFalse(d["stationary"])
        self.assertAlmostEqual(float(y.sum()), 0.5, places=6)
        self.assertGreater(d["violation"], 0.49)

    def test_bad(self):
        a = torch.eye(4, dtype=torch.double)
        for q in [
            dict(iterations=-1),
            dict(pivots=-2),
            dict(tolerance=float("nan")),
            dict(max_bytes=4),
        ]:
            with self.assertRaises(ValueError):
                solve(a, a[0], a[0], **q)
        with self.assertRaises(ValueError):
            solve(a, a[0], a[2])
        a[2, 1] = 0.4
        with self.assertRaises(ValueError):
            solve(a, a[0], a[0])
