import unittest
import torch
from neuronkit.moments import Moments


class Samples(unittest.TestCase):
    def test_weight_and_omit(self):
        g = torch.Generator().manual_seed(99234)
        x = torch.randn(157, 15, dtype=torch.float64, generator=g)
        y = torch.randn(157, 4, dtype=torch.float64, generator=g)
        importance = torch.rand(157, dtype=torch.float64, generator=g)
        prior = torch.randn(15, 4, dtype=torch.float64, generator=g)
        bank = Moments(15, 4)
        bank.add("first", [(x[:75], y[:75], importance[:75])], chunk=11)
        bank.add("tail", [(x[75:], y[75:])])
        self.assertEqual(bank.counts(), dict(first=75, tail=82))
        self.assertEqual(bank.storage, 2 * 19**2 * 8)
        v = bank.fit(0.2, {"first": 2.0, "tail": 0.4}, prior=prior)
        weights = importance.clone()
        weights[:75] *= 2
        weights[75:] = 0.4
        a = torch.cat((weights.sqrt()[:, None] * x, (0.2**0.5) * torch.eye(15, dtype=x.dtype)))
        b = torch.cat((weights.sqrt()[:, None] * y, (0.2**0.5) * prior))
        self.assertAlmostEqual(v.mass, float(weights.sum()))
        torch.testing.assert_close(v.weight, torch.linalg.lstsq(a, b).solution)
        err, uncertain = bank.error(v.weight, {"tail": 1.0})
        self.assertFalse(uncertain.any())
        torch.testing.assert_close(err, (x[75:] @ v.weight - y[75:]).square().mean(0))
        self.assertEqual(bank.fit(0.1, {"tail": 1.0}).rows, 82)

    def test_atomic(self):
        bank = Moments(2, 1)
        x = torch.eye(2)
        y = torch.ones(2, 1)
        with self.assertRaises(ValueError):
            bank.add("bad", [(x, y), (y, x)])
        self.assertEqual(bank.counts(), {})
        with torch.inference_mode():
            bank.add("one", [(x, y)])
        with self.assertRaises(ValueError):
            bank.add("one", [(x, y)])
        with self.assertRaises(ValueError):
            bank.fit(0.2, {"two": 1.0})
        with self.assertRaises(ValueError):
            bank.fit(-1.0)
        with self.assertRaises(ValueError):
            bank.add("bad", [(x, y, torch.zeros(2))])
        with self.assertRaises(ValueError):
            Moments(256, 2, max_bytes=1000)
        bank._tables["one"][0].zero_()
        with self.assertRaises(ValueError):
            bank.fit(0.2)
