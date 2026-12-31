import unittest
import torch
from neuronkit.active_rank import repair
from neuronkit.ranking import gaps


class ActiveTest(unittest.TestCase):
    def test_exact_scaled_and_outside(self):
        x = torch.tensor([[1.0, 2.0]], dtype=torch.double)
        w = torch.zeros(2, 2, dtype=torch.double)
        s = torch.tensor([2.0, 0.25])
        ans = torch.tensor([0])
        a = repair(x, w, ans, 1.0, scale=s, clearance=1.0e-6)
        self.assertEqual(a.report["status"], "accepted")
        p = torch.outer(torch.tensor([2.0, -0.25], dtype=w.dtype), x[0])
        torch.testing.assert_close(a.weight, (1.0 + 1.0e-6) * p / p.square().sum())
        t = repair(x, w, ans, 0.2, scale=s, minimum=2.0, clearance=1.0e-6)
        self.assertAlmostEqual(float(((x @ t.weight.T) * s)[0, 0]), 2.0 + 1.0e-6)
        self.assertEqual(t.weight[1].abs().max(), 0.0)
        self.assertIsNone(repair(x, w, ans, 0.2, scale=s, minimum=2.0, radius=0.1).weight)
        self.assertEqual(w.abs().max(), 0.0)

    def test_initial_and_aliases(self):
        g = torch.Generator().manual_seed(774)
        x = torch.randn(38, 72, dtype=torch.double, generator=g)
        w = torch.randn(6, 72, dtype=torch.double, generator=g)
        init = torch.randn(38, 6, dtype=torch.double, generator=g)
        ok = torch.zeros(38, 6, dtype=torch.bool)
        ok[torch.arange(38), torch.arange(38) % 6] = True
        ok[::2, 3] = True
        s = torch.linspace(-2.0, 1.0, steps=6, dtype=torch.double)
        sol = repair(x, w, ok, 0.15, scale=s, initial=init, clearance=0.001, add=30)
        self.assertEqual(sol.report["status"], "accepted")
        a = init + (x @ (sol.weight - w).T) * s
        self.assertGreaterEqual(float(gaps(a, ok).min()), 0.15)
        self.assertTrue(sol.report["empirical"])

    def test_metric_and_gradual(self):
        x = torch.tensor([[1.0, 1.0]])
        w = torch.zeros(2, 2).half()
        L = torch.tensor([[5.0, 0.0], [2.0, 1.0]])
        y = torch.tensor([0])
        goal = repair(x, w, y, 0.9, metric=L, clearance=0.002)
        p = torch.linalg.solve(L @ L.T, x[0])
        p = p / (x[0] @ p) * 0.451
        torch.testing.assert_close(
            goal.weight, torch.stack((p, -p)).half(), atol=0.0001, rtol=0.0001
        )
        new = repair(x, goal.weight, y, 0.8)
        self.assertTrue(torch.equal(new.weight, goal.weight))
        self.assertEqual(new.report["active"], 0)

    def test_reject(self):
        x = torch.eye(3)
        w = torch.eye(3)
        y = torch.ones(3, dtype=torch.long)
        for kwargs in (
            dict(accepted=y, margin=0.0),
            dict(accepted=y, margin=0.01, max_bytes=2),
            dict(accepted=y, margin=1.0, scale=y),
            dict(accepted=y, margin=0.4, metric=x.T + 1.0),
            dict(accepted=y, margin=0.5, initial=x * float("inf")),
        ):
            with self.assertRaises(ValueError):
                repair(x, w, **kwargs)
        self.assertIsNone(repair(x, w, y, 0.1, limit=1).weight)
        self.assertEqual(repair(x, w, y, 0.1, scale=torch.zeros(3)).report["status"], "silent")
        self.assertIsNone(repair(torch.ones_like(x), w, torch.arange(3), 0.5, passes=2).weight)
