import unittest
import torch
from torch import nn

from neuronkit.deference import Defer, fit
from neuronkit.conduit import Permission
from wsp_tools.wsp_live_surgery import LiveChain


def points():
    states = torch.tensor(
        [
            [1.0, 1.0],
            [2.0, 1.0],
            [1.0, 2.0],
            [1.0, -1.0],
            [-1.0, 1.0],
            [-1.0, -1.0],
            [-1.0, -2.0],
            [-2.0, -1.0],
        ]
    )
    labels = states > 0
    return states, labels, states[:3].clone()


class TestDeference(unittest.TestCase):
    def test_multicriterion(self):
        x, y, p = points()
        original = Permission(torch.tensor([1.0, 0.0]), -3.0, -2.5)
        before = {k: v.clone() for k, v in original.state_dict().items()}
        plan = LiveChain.fit_deference(x, y, p, ridge=0.02)
        current = plan.bind(original)
        self.assertFalse(current.training)
        values = current(x.half()[None]).flatten()
        torch.testing.assert_close(values, y.all(1).float())
        self.assertEqual(plan.report["blocked"], 5)
        self.assertEqual(plan.report["geometry"]["mode"], "primal")
        self.assertEqual(plan.report["criteria"], 2)
        torch.testing.assert_close(before, original.state_dict())
        torch.testing.assert_close(current(p[None]), original(p[None]))
        self.assertTrue(torch.equal(current.weight, plan.weight))
        old = current.weight.clone()
        plan.weight.add_(1.0)
        self.assertTrue(torch.equal(current.weight, old))

    def test_no_new_permission(self):
        x, y, p = points()
        data = fit(x, y, p)
        gate = Permission(torch.tensor([1.0, 0.0]), 1.0, 3.0)
        m = data.bind(gate)
        z = torch.randn(3, 7, 2, generator=torch.Generator().manual_seed(306))
        self.assertTrue((m(z) <= gate(z)).all())
        a = m(x[None]).flatten()
        self.assertEqual(a[0].item(), 0.0)
        self.assertEqual(a[1].item(), 0.5)
        self.assertEqual(int((a > 0.0).sum()), 1)
        with self.assertRaises(ValueError):
            m.half()(z)

    def test_dual_and_reserve(self):
        x, y, p = points()
        x = x.repeat(1, 8)
        q = fit(x, y, x[:5])
        self.assertEqual(q.report["geometry"]["mode"], "dual")
        self.assertGreater(q.report["passed"], 0)
        w = Permission(torch.ones(16), -10.0, 1.0)
        d = q.bind(w)
        self.assertTrue((d.allowance(x[None, :5]) == 1.0).all())
        self.assertTrue((d(x[None]) <= w(x[None])).all())
        self.assertEqual(q.report["protected"], 5)

    def test_invalid(self):
        x, y, p = points()
        for bad in (
            dict(max_bytes=4),
            dict(ridge=0.0),
            dict(reserve=1e-36),
            dict(ramp=float("nan")),
        ):
            with self.assertRaises(ValueError):
                fit(x, y, p, **bad)
        for a, b, c in [
            (x, y.int(), p),
            (x, y[:, 0], p),
            (x, y, torch.ones(4, 3)),
            (x, y, torch.full_like(p, float("nan"))),
            (x, y[:-1], p),
            (x, torch.ones_like(y), p),
            (x * 0.0, y, p),
        ]:
            with self.assertRaises(ValueError):
                fit(a, b, c)
        with self.assertRaises(ValueError):
            fit(x, y, p).bind(nn.Identity())
        with self.assertRaises(ValueError):
            fit(x, y, p).bind(nn.Identity().eval())(x[None])
        with self.assertRaises(ValueError):
            Defer(nn.Identity().eval(), x, torch.ones_like(x))
