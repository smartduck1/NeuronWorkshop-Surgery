import unittest
import torch
from neuronkit.headroom import assess


class TestHeadroom(unittest.TestCase):
    def test_tight(self):
        g = torch.tensor([[2.0, 0], [1, 1], [0.0, 0]])
        u = torch.tensor([[0.0, 2], [-1, -1], [0.0, 0]])
        z = assess(
            g,
            u,
            scale_gate=-0.5,
            scale_up=torch.tensor([2.0, 1, 0]),
            radius=2.0,
            storage=torch.float16,
        ).require()
        torch.testing.assert_close(
            z.limits["product"], torch.tensor([8.0, 4.0, 0.0], dtype=torch.double)
        )
        self.assertEqual(z.report()["flagged"], [])
        self.assertTrue(z.remaining[-1].isinf())
        q = assess(g * 300.0, u * 300.0, storage=torch.float16)
        self.assertEqual(q.report()["flagged"], [0, 1])
        self.assertLess(float(q.remaining[1]), 1.0)
        with self.assertRaises(ValueError):
            q.require()

    def test_random(self):
        gen = torch.Generator().manual_seed(6)
        g, u = torch.randn(2, 17, 8, generator=gen)
        x = torch.nn.functional.normalize(torch.randn(400, 8, generator=gen)) * 1.2
        s = assess(g, u, scale_gate=8.0, scale_up=-6.0, radius=1.2)
        prod = torch.nn.functional.silu(8 * x @ g.T) * (-6 * x @ u.T)
        self.assertTrue((prod.abs() <= s.limits["product"]).all())
        for args in [
            dict(reserve=1.0),
            dict(radius=-1),
            dict(storage=torch.long),
            dict(scale_up=torch.ones(8)),
        ]:
            with self.assertRaises(ValueError):
                assess(g, u, **args)
