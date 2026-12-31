import unittest
import torch
import importlib.util
from neuronkit.angular_guard import required, conditions, solve
from neuronkit.angular_mix import measure
from neuronkit.cross_gram import CrossGram


class AngleConditions(unittest.TestCase):
    def test_four_inequalities(self):
        g = torch.Generator().manual_seed(52717)
        old = (
            torch.randn(1100, 3, generator=g, dtype=torch.double)
            * torch.logspace(-3.0, 3.0, 1100)[:, None]
        )
        new = torch.randn(1100, 3, generator=g, dtype=torch.double)
        p = measure(old, new)
        ratio = old.norm(dim=1) / new.norm(dim=1)
        cosine = torch.nn.functional.cosine_similarity(old, new)
        for a, b, m, h in [
            (2.0, 0.5, 1.0, 8.0),
            (0.1, 0.8, 2.0, 6.0),
            (0.5, 2.0, 1.0, 1.0),
            (0.5, 0.8, 5.0, 50.0),
        ]:
            threshold = required(ratio, a, b, minimum=m, maximum=h)
            band = p.band(earlier_tangent=a, incoming_tangent=b, minimum=m, maximum=h)
            self.assertTrue(torch.equal(cosine >= threshold, ~band.blocked()))
        with self.assertRaises(ValueError):
            required(ratio, 1.0, 1.1)
        with self.assertRaises(ValueError):
            required(ratio * -1.0, 1.0, 0.1)

    @unittest.skipUnless(importlib.util.find_spec("scipy"), "optional LP")
    def test_shield(self):
        e = torch.eye(8, dtype=torch.double)
        a = e[:, :2]
        b = e[:, 2:4]
        d = CrossGram(a, b)
        x = torch.diag(torch.tensor([1.0, 0.3]))
        y = torch.eye(2)
        view = conditions(d, x, y, 2.0, 0.5)
        self.assertEqual(view.nearest(3).tolist(), [1])
        r = solve(d, x, y, torch.tensor([1]), shift=0.6)
        self.assertEqual(r.report["status"], "local")
        self.assertEqual(r.report["retained"], 1)
        self.assertEqual(r.report["gained"], 1)
        v = d.realize(r.projection)
        test = measure(x.double() @ a.T, y.double() @ v.weight.T)
        self.assertFalse(test.band(earlier_tangent=2.0, incoming_tangent=0.5).blocked().any())
        with self.assertRaises(ValueError):
            solve(d, x, y, torch.tensor([0]))
        self.assertIsNone(solve(d, x, y, torch.tensor([1]), shift=0.0001).projection)
        self.assertIsNone(solve(d, x, y, torch.tensor([1]), cap=0.05, shift=0.6).projection)
