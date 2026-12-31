import unittest
import torch
import importlib.util
from neuronkit.angular_mix import Band, measure
from neuronkit.gain_surface import solve
from neuronkit.coexist import Concordance


class AngularTests(unittest.TestCase):
    def test_constraints(self):
        g = torch.Generator().manual_seed(72341)
        a, b = [torch.randn(300, 5, generator=g, dtype=torch.double) for _ in (0, 1)]
        p = measure(a, b)
        t = p.band(
            earlier_tangent=1.3, incoming_tangent=0.7, earlier_support=0.1, incoming_support=0.8
        )
        for y in (1.0, 1.12, 2.11, 3.4, 7.1, 8.0):
            u = a + b * y

            def passes(h, tan, threshold):
                n = h.norm(dim=1)
                scale = (u * h).sum(1) / n.square()
                cross = (u - h * scale[:, None]).norm(dim=1)
                return (scale >= threshold) & (cross <= scale * n * tan)

            v = passes(a, 1.3, 0.1) & passes(b, 0.7, 0.8)
            self.assertTrue(torch.equal(t.accepts(torch.full_like(p.r, y)), v))

    def test_clipped(self):
        a = torch.tensor([[0.0, 0.0], [1.0, 0.0], [-1.0, 0.0], [1.0, 1.0], [0.0, 0.0]])
        b = torch.tensor([[1.0, 0.0], [0.0, 0.0], [1.0, 0.0], [0.0, 1.0], [0.0, 0.0]])
        q = measure(a, b)
        band = q.band(earlier_tangent=1.0, incoming_tangent=1.0)
        self.assertTrue(band.blocked()[2])
        self.assertFalse(band.blocked()[:2].any())
        self.assertTrue(band.accepts(q.gain(1.0, 0.5))[[0, 1, 3, 4]].all())

    def test_on_module(self):
        g = torch.Generator().manual_seed(6782)
        u = torch.randn(8, 7, generator=g)
        a = torch.randn(127, 4, generator=g)
        b = torch.randn(127, 3, generator=g)
        pair = measure(a.double() @ u[:, :4].T.double(), b.double() @ u[:, 4:].T.double())
        actual = Concordance()(a, b, u)
        intended = b * pair.gain(0.5, 0.75).float()[:, None]
        torch.testing.assert_close(actual, intended, atol=2.0e-5, rtol=1.0e-4)

    def match(self, compiled):
        g = torch.Generator().manual_seed(781)
        for count in range(23):
            n = (11 * count) % 41 + 1
            p = measure(torch.randn(n, 5, generator=g), torch.randn(n, 5, generator=g))
            x = torch.linspace(3.0, 0.1, 1 + count % 7, dtype=torch.double)
            y = torch.linspace(0.1, 4.0, 1 + count % 11, dtype=torch.double)
            lower = torch.rand(n, generator=g) * 6
            upper = torch.rand(n, generator=g) * 6
            lower[::2] = 1.0
            if count % 3 == 0:
                lower = p.gain(float(x[-1]), float(y[-1]))
                upper = lower.clone()
            if count % 3 == 1:
                lower, upper = lower.floor(), upper.ceil()
            band = Band(lower, upper)
            hard = torch.rand(n, generator=g) > 0.8
            priority = torch.randint(6, (n,), generator=g)
            v = solve(p, band, x, y, priority=priority, protected=hard, compiled=compiled)
            best = None
            for i, u in enumerate(x.tolist()):
                for j, z in enumerate(y.tolist()):
                    hit = band.accepts(p.gain(u, z))
                    key = (int((hit & hard).sum()), int(priority[hit].sum()), -i, -j)
                    if best is None or key > best:
                        best = key
            self.assertEqual(v.index, (-best[2], -best[3]))
            self.assertEqual(v.report["credit"], best[1])
            for method in ("compact", "tree", "table"):
                alt = solve(
                    p,
                    band,
                    x,
                    y,
                    priority=priority,
                    protected=hard,
                    compiled=compiled,
                    method=method,
                )
                self.assertEqual(alt.index, v.index)
                self.assertEqual(alt.report["score"], v.report["score"])

    def test_rectangle(self):
        self.match(False)

    @unittest.skipUnless(importlib.util.find_spec("numba"), "optional numba")
    def test_compiled(self):
        self.match(True)

    def test_large_axes(self):
        a = torch.eye(6)
        q = measure(a, a)
        grid = torch.linspace(0.1, 3.0, 10001, dtype=torch.double)
        b = Band(torch.ones(6) * 1.5, torch.ones(6) * 2.0)
        result = solve(q, b, grid.flip(0), grid)
        self.assertEqual(result.report["method"], "compact")
        self.assertTrue(result.accepted.all())
        self.assertEqual(result.index[0], 0)
        with self.assertRaises(ValueError):
            solve(q, b, grid.flip(0), grid, method="table")

    def test_invalid(self):
        a = torch.tensor([[1.0, 0.0]], dtype=torch.double)
        t = measure(a, a)
        x = torch.tensor([1.0])
        b = Band(x, x)
        for kwargs in [
            {"max_bytes": 56},
            {"maximum": 0.8},
            {"protected": x},
            {"priority": torch.tensor([-1])},
        ]:
            with self.assertRaises(ValueError):
                solve(t, b, x, x, **kwargs)
        with self.assertRaises(ValueError):
            solve(t, b, torch.tensor([1.0, 2.0]), x)
        with self.assertRaises(ValueError):
            solve(t, b, x, torch.tensor([2.0, 1.0]))
        with self.assertRaises(ValueError):
            measure(a, a, max_bytes=1)
