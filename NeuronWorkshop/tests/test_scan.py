import unittest
import torch
from neuronkit.scan import Trace, State


class TestScan(unittest.TestCase):
    def test_prefix_backend(self):
        g = torch.Generator().manual_seed(0)
        a = torch.rand(3, 17, 2, 3, dtype=torch.double, generator=g)
        ops = ("sum", "maximum", "product", "previous_value")
        results = {k: [] for k in ops}
        old = None
        for chunk in a.split(3, 1):
            t = Trace("weights0", old)
            for op in ops:
                results[op].append(getattr(t, op)(chunk))
            old = t.finish().validate()
            self.assertEqual(old.size, 4 * len(a) * 2 * 3 * 8)
        torch.testing.assert_close(torch.cat(results["sum"], 1), a.cumsum(1))
        torch.testing.assert_close(torch.cat(results["product"], 1), a.cumprod(1))
        torch.testing.assert_close(torch.cat(results["maximum"], 1), a.cummax(1).values)
        torch.testing.assert_close(torch.cat(results["previous_value"], 1)[:, 1:], a[:, :-1])
        with self.assertRaises(ValueError):
            t.finish()
        with self.assertRaises(ValueError):
            t.sum(a)

    def test_reject(self):
        x = torch.randn(5, 4, 1)
        a = Trace("a")
        with self.assertRaises(ValueError):
            a.finish()
        a.product(x)
        a.history(x, 3)
        h = a.finish()
        z = Trace("a", h)
        with self.assertRaises(ValueError):
            z.sum(x)
        z = Trace("a", h)
        z.product(x)
        with self.assertRaises(ValueError):
            z.finish()
        with self.assertRaises(ValueError):
            Trace("a", h).product(x[1:])
        with self.assertRaises(ValueError):
            h.select(torch.tensor([-1]))
        with self.assertRaises(ValueError):
            h.select(torch.arange(5), max_bytes=8)
        with self.assertRaises(ValueError):
            h.validate(binding="b")
        u = State("a", 4, h.signature, (h.items[0] * float("nan"), h.items[1]))
        with self.assertRaises(ValueError):
            u.validate()
