import unittest
import torch
from torch import nn
from neuronkit.gated import refactor, measure


class TwoFactorTests(unittest.TestCase):
    def task(self):
        x = torch.eye(4, dtype=torch.double)
        g = torch.tensor(
            [[-22.0, -18.0, -9.0, -41.0], [-16.0, -9.0, -3.0, -33.0]], dtype=torch.double
        )
        u = torch.zeros_like(g)
        which = torch.tensor([0, 1, 0])
        lo = torch.full((4, 2), -torch.inf, dtype=x.dtype)
        hi = torch.full((4, 2), -10.0, dtype=x.dtype)
        rows = (torch.arange(3), which)
        lo[rows] = 5.0
        hi[rows] = 7.0
        return (
            x,
            g,
            u,
            which,
            dict(
                contexts=x,
                gate_low=lo,
                gate_high=hi,
                gate_options=dict(clearance=0.3),
                value_options=dict(clearance=0.25),
            ),
        )

    def test_blocked(self):
        x, g, u, j, options = self.task()
        gain, b = measure(x[:3], g, u, j)
        self.assertLess(float(gain.abs().min()), 1.0e-6)
        trial = refactor(x[:3], g, u, j, 1.0, 2.0, **options)
        self.assertEqual(trial.report["status"], "accepted")
        G, U = trial.gate.weight, trial.value.weight
        self.assertTrue(((x @ G.T) <= options["gate_high"]).all())
        _, out = measure(x[:3], G, U, j)
        self.assertTrue(((out >= 1.0) & (out <= 2.0)).all())
        m = nn.Module()
        m.register_parameter("g", nn.Parameter(g))
        m.register_parameter("u", nn.Parameter(u))
        self.assertEqual(set(trial.change(m, "g", "u")), {"g", "u"})
        m.u.detach().add_(0.01)
        with self.assertRaises(ValueError):
            trial.change(m, "g", "u")

    def test_unreachable(self):
        x, g, u, j, options = self.task()
        trial = refactor(x[:3], g, u, j, 1.0, 2.0, scale_up=0.0, **options)
        self.assertIsNone(trial.value)
        self.assertEqual(trial.report["status"], "blocked_value")
        trial = refactor(x[:3], g, u, j, 1.0, 2.0, **(options | dict(contexts=x * 0)))
        self.assertEqual(trial.report["status"], "blocked_gate")
        self.assertIsNone(trial.gate)

    def test_real_scales_and_validation(self):
        x, g, u, j, options = self.task()
        X = x[:3]
        scale = torch.tensor([0.5, 1.0])
        r, v = measure(X, g, u + 1, j, scale_gate=scale, scale_up=-2.0)
        expected = -2.0 * torch.nn.functional.silu((X @ g.T) * scale)
        torch.testing.assert_close(v, expected[torch.arange(3), j])
        for w in (j + 2, j.float(), j[:2]):
            with self.assertRaises(ValueError):
                measure(X, g, u, w)
        with self.assertRaises(ValueError):
            refactor(X, g, u, j, 1.0, 2.0, scale_gate=torch.nan, **options)
