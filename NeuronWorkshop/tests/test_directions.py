import torch
import unittest
from neuronkit.directions import steer


class TestMove(unittest.TestCase):
    def test_exact(self):
        w = torch.eye(4)
        gradients = torch.tensor([[0.0, 1, 0, 0], [0.0, 1, 1, 0], [0.0, -1, 0, 0], [1.0, 0, 0, 0]])
        cols = torch.tensor([0, 0, 0, 2])
        low = torch.tensor([0.2, 0.25, -0.21, 0.3])
        r = steer(w, gradients, cols, low, sphere=False, radius=1.0, iterations=400, damping=0.0003)
        self.assertTrue(torch.equal(r.weight[:, 1], w[:, 1]))
        self.assertLess(float(r.predicted_shortfall.max()), 0.001)
        expected = ((r.weight - w)[:, cols].T.double() * gradients).sum(1)
        torch.testing.assert_close(r.expected, expected)

    def test_sphere(self):
        torch.manual_seed(1026)
        g = torch.randn(107, 19)
        w = torch.randn(19, 4).half()
        c = torch.arange(len(g)) % 4
        low = torch.ones(len(c)) * 2
        r = steer(w, g, c, low, radius=0.013)
        self.assertTrue(
            ((r.weight.double() - w.double()).norm(dim=0) <= w.double().norm(dim=0) * 0.013).all()
        )
        torch.testing.assert_close(
            r.weight.float().norm(dim=0), w.float().norm(dim=0), rtol=0.001, atol=1.0e-5
        )
        for k in (dict(max_bytes=1), dict(radius=0.0), dict(damping=-1.0)):
            with self.assertRaises(ValueError):
                steer(w, g, c, low, **k)
        rep = steer(w, g * 0, c, low)
        self.assertTrue(torch.equal(rep.weight, w))
        self.assertTrue(torch.equal(rep.predicted_shortfall, low))
