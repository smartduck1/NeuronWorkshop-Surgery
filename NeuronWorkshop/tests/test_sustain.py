import unittest
import torch
from torch import nn

from neuronkit.sustain import Interchange, sustain


class TestSustain(unittest.TestCase):
    def test_prefill_and_stop(self):
        x = torch.arange(2 * 3 * 4, dtype=torch.float32).view(2, 3, 4)
        k = Interchange(torch.tensor([1, 0]))
        y = k(x)
        self.assertTrue(torch.equal(y[:, :2], x[:, :2]))
        self.assertTrue(torch.equal(y[:, 2], x[:, 2].flip(0)))
        expect = y[:, 2:].clone()
        x[0, 2] = 0.0
        y[1, 2] = 0.0
        z = k(x[:, 2:].expand(-1, 5, -1))
        self.assertTrue(torch.equal(z, expect.expand_as(z)))
        self.assertEqual(k.report()["donor_drift"], [0, 5])
        with self.assertRaises(ValueError):
            k(x.double())
        k.clear()
        with self.assertRaises(ValueError):
            k(x)

    def test_tuple_and_cleanup(self):
        a = nn.Identity().eval()
        x = torch.randn(4, 3, 2, 3)
        order = torch.tensor([1, 0, 3, 2])
        with sustain(a, order, field=0) as check:
            u, v = a((x, x))
            self.assertIs(v, x)
            self.assertTrue(torch.equal(u[:, -1], x[order, -1]))
            self.assertEqual(check.report()["compared"], 1)
        self.assertIs(a(x), x)
        with self.assertRaises(ValueError):
            with sustain(a, order):
                pass
        with self.assertRaises(ValueError):
            with sustain(a, order, field=0):
                a(x)
        self.assertIs(a(x), x)

    def test_bad(self):
        p = torch.tensor([1, 0])
        with self.assertRaises(ValueError):
            Interchange(torch.zeros_like(p))
        with self.assertRaises(ValueError):
            Interchange(p, max_bytes=16)(torch.zeros(2, 3, 2))
        with self.assertRaises(ValueError):
            Interchange(p)(torch.full((2, 2, 3), float("inf")))
        with self.assertRaises(ValueError):
            Interchange(p)(torch.ones(2, 2, 3, requires_grad=True))
