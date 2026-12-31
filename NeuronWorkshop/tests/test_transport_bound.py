import unittest
import torch
from neuronkit.transport_bound import measure, calibrate, Limit
from neuronkit.impulse_pair import Confirmed
from neuronkit.continuity import Portrayal, Fidelity
from neuronkit.bilateral import Transition


class Travel(unittest.TestCase):
    def test_exact(self):
        g = torch.Generator().manual_seed(431691)
        x = torch.randn((40, 10, 4), generator=g, dtype=torch.float64)
        v = torch.randn(x.shape, generator=g, dtype=torch.float64)
        v[:2] = 0.0
        y = x + v * 0.83 + 0.34 * torch.randn(x.shape, generator=g, dtype=torch.float64)
        sample = measure(x, v, y)
        a, b = torch.rand((2, len(x)), generator=g)
        prev = (x + a[:, None, None] * v - y).square().sum((-2, -1))
        next_ = (x + b[:, None, None] * v - y).square().sum((-2, -1))
        torch.testing.assert_close(next_ - prev, sample.difference(a, b))
        self.assertEqual(int(sample.usable.sum()), 38)
        ids = torch.arange(len(x)) % 2
        z = calibrate(sample, ids, coverage=1.0, minimum=8)
        self.assertEqual(z.lower, float(sample.optimum[sample.usable].min()))
        later = z.mechanism()(a, b)
        self.assertTrue(bool((later >= a).all()))
        self.assertTrue(bool((sample.difference(a, later) <= 0.0).all()))

    def test_user_control(self):
        x = torch.tensor([0.05, 0.55, 0.9])
        y = Limit(0.73)(x, torch.ones_like(x))
        torch.testing.assert_close(y, torch.tensor([1.0, 0.91, 0.9]))
        self.assertTrue(torch.equal(x, Limit(-0.1)(x, x + 1.0)))
        g = measure(torch.zeros(10, 1), torch.ones(10, 1), torch.arange(10.0)[:, None])
        self.assertEqual(
            calibrate(g, torch.zeros(10, dtype=torch.long), coverage=0.8, minimum=4).lower, 2.0
        )

    def test_error(self):
        with self.assertRaises(ValueError):
            Limit(float("nan"))
        t = torch.arange(10.0)[:, None]
        with self.assertRaises(ValueError):
            measure(t, t, t, max_bytes=43)
        with self.assertRaises(ValueError):
            measure(t, t, t * float("nan"))
        for opts in [dict(coverage=0.0), dict(minimum=True), dict(minimum=100)]:
            with self.assertRaises(ValueError):
                calibrate(measure(t, t, t), torch.zeros(10, dtype=torch.long), **opts)

    def test_recheck(self):
        def judge(offset):
            return Fidelity(
                Portrayal(torch.eye(2).repeat(2, 1, 1)),
                torch.zeros(96),
                torch.ones(96),
                torch.zeros(2, 96),
                torch.zeros(2),
                torch.ones(2),
                torch.tensor([offset]),
                torch.tensor([1.2, 2.0]),
            )

        def wire(gate):
            l = torch.stack([torch.eye(12).roll(d, 0) for d in (1, -1)])
            bank = Transition(l, torch.eye(2).repeat(2, 1, 1))
            return Confirmed(bank, judge(3.0), judge(gate), travel_lower=0.8)

        early = torch.zeros(2, 12, 2)
        early[:, 1] = 1.0
        later = early.roll(1, 1)
        m = wire(3.0)
        old = m.decide(early, later)
        self.assertTrue(torch.equal(old, torch.tensor([[1.0, 0.0], [1.0, 0.0]])))
        self.assertTrue(torch.equal(m(early, later), later.roll(1, 1)))
        self.assertTrue(torch.equal(m(later, later), later))
        self.assertTrue(torch.equal(wire(-2.0)(early, later), later))
        with m.accepted.register_forward_hook(lambda m, a, v: v * 0.0):
            self.assertTrue(torch.equal(m(early, later), later))
        with m.proposed.register_forward_hook(lambda m, a, v: v * 0.0):
            self.assertTrue(torch.equal(m(early, later), later.roll(1, 1)))
        with self.assertRaises(ValueError):
            m(early, later, max_bytes=32)
