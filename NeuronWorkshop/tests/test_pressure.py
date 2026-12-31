import unittest
import torch
from torch import nn
from neuronkit.pressure import Counter, monitor


class TestPressure(unittest.TestCase):
    def test_monitor(self):
        a = nn.Identity()
        v = torch.tensor([[0.1, 0.4], [0.0, 0.6], [float("nan"), 1.0]])
        with monitor({"site": (a, lambda m, x, y: y)}, threshold=0.5, chunk=2) as r:
            for i in range(5):
                row = v[None]
                self.assertIs(a(row), row)
                a(v[:1])
        self.assertEqual(r["site"]["steps"], 10)
        self.assertEqual(r["site"]["tokens"], 20)
        self.assertEqual(r["site"]["nonzero"], 5)
        self.assertEqual(r["site"]["nonfinite"], 5)
        self.assertAlmostEqual(r["site"]["peak"], 0.6)
        self.assertEqual(len(a._forward_hooks), 0)

    def test_failures(self):
        a = nn.Identity()
        with self.assertRaises(ValueError):
            with monitor({"x": (a, lambda m, x, y: y)}):
                pass
        self.assertFalse(a._forward_hooks)
        c = Counter(chunk=1)
        c.add(torch.zeros(1, 2))
        with self.assertRaises(ValueError):
            c.add(torch.zeros(2, 1))
        self.assertEqual(c.finish()["peak"], 0.0)
        with self.assertRaises(ValueError):
            c.finish()
