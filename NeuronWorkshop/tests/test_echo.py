import unittest

import torch
from torch import nn

from neuronkit.echo import Echo, connect, fit


class Pair(nn.Module):
    def __init__(self):
        super().__init__()
        self.a, self.b = nn.Identity(), nn.Identity()
        self.eval()

    def forward(self, x, y, skip=False):
        if skip:
            return self.b(y)
        self.a(x)
        return self.b(y)


class TestEdge(unittest.TestCase):
    def setUp(self):
        g = torch.Generator().manual_seed(117)
        self.u = torch.eye(5)[:3].repeat(10, 1)
        x = self.u + torch.randn(30, 5, generator=g) * 0.005
        self.y = torch.tensor([[1.0, 0.0], [0.0, 3.0], [0.0, -4.0]]).repeat(10, 1)
        self.data = x, self.y
        self.unit, self.stats = fit(x, self.y, groups=3, mix=1.0, temperature=40.0)

    def test_recall(self):
        h = self.u * 1.7
        old = torch.rand(len(h), 2)
        self.assertEqual(self.stats["sizes"], [10, 10, 10])
        self.assertEqual(self.stats["opposed"], 0)
        torch.testing.assert_close(self.unit(h, old), self.y, rtol=1.0e-4, atol=1.0e-4)
        self.assertTrue(torch.equal(self.unit(h * 0.0, old), old))
        self.assertTrue(torch.equal(self.unit.adjust(mix=0.0)(h, old), old))
        self.assertTrue(torch.equal(self.unit(-self.u, old), old))
        restored = Echo.restore(self.unit.state_dict())
        self.assertTrue(torch.equal(self.unit(h, old), restored(h, old)))
        half = self.unit.adjust(mix=0.5, magnitude=2.0)
        torch.testing.assert_close(half(h, old), old * 0.5 + self.y, rtol=1.0e-4, atol=1.0e-4)

    def test_temporary(self):
        m = Pair()
        x = self.u.view(3, 10, 5)
        y = self.y.view(3, 10, 2)
        empty = torch.zeros_like(y)
        with connect(m, m.a, m.b, self.unit):
            self.assertIn("b.echo_edge.read", m.state_dict())
            torch.testing.assert_close(m(x, empty), y)
            with self.assertRaises(ValueError):
                m(x, y, True)
            with self.assertRaises(ValueError):
                m(x, y[:1])
            with self.assertRaises(ValueError):
                with connect(m, m.a, m.b, self.unit):
                    pass
            torch.testing.assert_close(m(x, empty), y)
        self.assertEqual(len(m.state_dict()), 0)
        self.assertTrue(torch.equal(m(x, empty), empty))

    def test_rejections(self):
        x, y = self.data
        for a, b in [(0.0 * x, y), (x, y[:-1]), (torch.ones_like(x), y)]:
            with self.assertRaises(ValueError):
                fit(a, b, groups=3)
        with self.assertRaises(ValueError):
            fit(x, y, groups=3, max_bytes=1)
        with self.assertRaises(ValueError):
            self.unit.adjust(mix=2.0)
        with self.assertRaises(ValueError):
            Echo.restore(dict(self.unit.state_dict(), read=x[:3] * 3.0))
