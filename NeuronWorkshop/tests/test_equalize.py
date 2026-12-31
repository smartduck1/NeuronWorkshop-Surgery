import torch
import unittest

from neuronkit.equalize import invert, energy, learn


class TestEqualize(unittest.TestCase):
    def test_positive_inverse(self):
        v = torch.cat([torch.zeros(1), torch.logspace(-10, 5, 400)]).double()
        x = invert(v, iterations=20)
        self.assertEqual(float(x[0]), 0.0)
        self.assertTrue((x[1:] > 0).all())
        torch.testing.assert_close(x * torch.nn.functional.silu(x), v, rtol=1.0e-10, atol=1.0e-10)
        with self.assertRaises(ValueError):
            invert(-v)

    def test_recovery(self):
        g = torch.Generator().manual_seed(31)
        x = torch.rand((100, 12), generator=g)
        raw = x @ torch.rand(12, generator=g)
        goal = raw * torch.nn.functional.silu(raw)
        scale = 2.5
        unit = learn(x, goal, ridge=1.0e-5, dtype=torch.float16, round_to=torch.float16, gain=scale)
        z = unit.measure(x, round_to=torch.float16)
        self.assertTrue((z > 0).all())
        self.assertLess(float((z / goal - 1).abs().max()), 0.004)
        self.assertTrue((unit.measure(-x) >= 0).all())
        self.assertEqual(unit.report["inactive"], 0)
        p = energy(x, raw)
        torch.testing.assert_close(p, x.double().norm(dim=1) * (raw.double() + 1.0e-6).sqrt())
        with self.assertRaises(ValueError):
            learn(x, goal, max_bytes=1)
        with self.assertRaises(ValueError):
            learn(x, goal, gain=0.0)
        with self.assertRaises(ValueError):
            energy(x, -raw)
