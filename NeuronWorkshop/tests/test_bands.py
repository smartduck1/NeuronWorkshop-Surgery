import unittest, torch, math
from neuronkit.bands import signed, Bands


class TestBands(unittest.TestCase):
    def test_projection(self):
        for n, d in ((9, 7), (13, 15)):
            gen = torch.Generator().manual_seed(391613)
            x = torch.randn(n, d, dtype=torch.float64, generator=gen)
            w = torch.randn(3, d, dtype=torch.float64, generator=gen)
            y = x @ w.T
            lo = torch.full_like(y, -torch.inf)
            lo[1, 0] = y[1, 0] + 0.4
            metric = x.T @ x + 0.05 * torch.eye(d, dtype=x.dtype)
            v = torch.linalg.solve(metric, x[1])
            r = Bands(x, ridge=0.05).solve(
                w, lo, torch.inf, clearance=1.0e-10, tolerance=1e-9, steps=333, check_every=1
            )
            self.assertIsNotNone(r.weight)
            # A feasible early dual iterate may overshoot the minimum-distance point.
            jump = r.weight[0] - w[0]
            torch.testing.assert_close(jump / jump.norm(), v / v.norm())
            self.assertGreaterEqual(float(jump @ x[1]), 0.39999999)
            torch.testing.assert_close(r.weight[1:], w[1:])

    def test_multi_guard(self):
        gen = torch.Generator().manual_seed(33321)
        x = torch.randn(12, 45, generator=gen)
        y = torch.randint(-1, 2, (12, 4), generator=gen)
        w = torch.zeros(4, 45, dtype=torch.float16)
        l, h = signed(y, 0.25, 0.75)
        fit = Bands(x, ridge=0.001)
        s = fit.solve(w, l, h, clearance=0.05)
        self.assertIsNotNone(s.weight)
        self.assertEqual(s.weight.dtype, w.dtype)
        z = x.double() @ s.weight.double().T
        self.assertTrue(((z >= l) & (z <= h)).all())
        same = fit.solve(s.weight, l, h)
        self.assertTrue(torch.equal(s.weight, same.weight))
        self.assertEqual(len(same.report["trace"]), 1)
        self.assertEqual(w.count_nonzero(), 0)
        self.assertEqual(s.violations.shape, (0, 2))

    def test_incompatible(self):
        x = torch.tensor([[1.0, 2.0, 3.0], [1.0, 2.0, 3.0]])
        l, h = signed(torch.tensor([[1], [-1]]), 0.1)
        r = Bands(x).solve(x[:1], l, h, steps=33)
        self.assertIsNone(r.weight)
        self.assertGreater(len(r.violations), 0)
        self.assertEqual(r.report["status"], "unresolved")

    def test_mutation_and_invalid(self):
        x = torch.eye(3, dtype=torch.double)
        t = Bands(x)
        x.zero_()
        sol = t.solve(x, 1.0, 3.0, clearance=0.5)
        self.assertTrue((sol.weight >= 1.0).all())
        with self.assertRaises(ValueError):
            t.solve(x, 2.0, 1.0)
        with self.assertRaises(ValueError):
            t.solve(x, math.nan, math.inf)
        with self.assertRaises(ValueError):
            t.solve(x, torch.ones(4), 2.0)
        with self.assertRaises(ValueError):
            Bands(x, max_bytes=100)
        with self.assertRaises(ValueError):
            signed(x + 2.0, 1.0)
        with self.assertRaises(ValueError):
            signed(x, 2.0, 0.1)

    def test_rounding(self):
        w = torch.zeros((1, 2), dtype=torch.float16)
        t = Bands(torch.eye(2))
        r = t.solve(w, 1.00004, 1.00005, steps=3, check_every=1)
        self.assertIsNone(r.weight)
        self.assertEqual(r.report["status"], "unresolved")
        s = t.solve(w, 1.00004, 1.00005, tolerance=0.001)
        self.assertIsNotNone(s.weight)
