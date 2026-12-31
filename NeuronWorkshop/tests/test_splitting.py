import unittest
import torch
from neuronkit.coupled import Coupled
from neuronkit.splitting import split_fit


class AlternateSolverTests(unittest.TestCase):
    def test_equality(self):
        for seed in (0, 1, 2):
            gen = torch.Generator().manual_seed(seed)
            X = torch.randn(12, 8, dtype=torch.float64, generator=gen)
            Q = torch.randn(12, 6, dtype=X.dtype, generator=gen)
            a = Coupled(X, Q)
            w = torch.randn(6, 8, dtype=X.dtype, generator=gen)
            goal = torch.randn(12, dtype=X.dtype, generator=gen)
            r = split_fit(a, w, goal, goal, tolerance=1.0e-8, threshold=1.0e-13)
            self.assertIsNotNone(r.weight)
            D = (X[:, None, :] * Q[:, :, None]).flatten(1)
            expect = w.flatten() + torch.linalg.pinv(D) @ (goal - D @ w.flatten())
            torch.testing.assert_close(expect, r.weight.flatten(), rtol=1.0e-8, atol=1.0e-8)

    def test_parallel_anchors(self):
        a = Coupled.columns(
            torch.tensor([[1.0, 0.0], [1.0, 0.001], [1.0, -0.001]], dtype=torch.double), 1
        )
        ref = torch.zeros(1, 2, dtype=torch.double)
        low = torch.tensor([[0.0], [0.001], [-0.0011]], dtype=torch.double)
        high = torch.tensor([[0.0], [0.0011], [-0.001]], dtype=torch.double)
        r = split_fit(a, ref, low, high, inv_rho=1.0e-6, tolerance=1.0e-10, add_rows=1)
        self.assertIsNotNone(r.weight)
        self.assertAlmostEqual(float(r.weight[0, 1]), 1.0, places=6)
        self.assertIsNone(split_fit(a, ref, low, high, inv_rho=1.0e-6, radius=0.1).weight)

    def test_no_false_favorable_candidates(self):
        x = torch.tensor([[1.0, 0.0], [1.0, 0.0]])
        s = Coupled.columns(x, 2)
        w = torch.zeros(2, 2, dtype=torch.float16)
        self.assertIsNone(split_fit(s, w, 1.0001, 1.0004, correction=1.0).weight)
        y = torch.tensor([[0.0, 0.0], [1.0, 0.0]])
        self.assertIsNone(split_fit(s, w, y, y).weight)
        trial = split_fit(s, w, 1.0, 1.5, clearance=0.1, correction=0.7)
        self.assertTrue((s.project(trial.weight) >= 1.0).all())
        self.assertEqual(trial.weight.dtype, w.dtype)
        self.assertEqual(float(w.abs().max()), 0.0)

    def test_validation(self):
        x = torch.ones(2, 4)
        w = torch.ones(3, 4)
        c = Coupled.columns(x, 3, borrowed=True)
        for args in (
            dict(inv_rho=0),
            dict(relaxation=2.0),
            dict(correction=2.0),
            dict(radius=-0.1),
            dict(passes=False),
            dict(tolerance=torch.nan),
        ):
            with self.assertRaises(ValueError):
                split_fit(c, w, 0.0, 1.0, **args)
        x.add_(1.0)
        with self.assertRaises(ValueError):
            split_fit(c, w, 0.0, 1.0)

    def test_budget(self):
        x = torch.eye(8)
        w = torch.zeros(1, 8)
        initial = Coupled.columns(x, 1)
        c = Coupled.columns(x, 1, max_bytes=initial._capacity(3))
        trial = split_fit(c, w, 1.0, 2.0)
        self.assertEqual(trial.report["max_active"], 3)
        self.assertEqual(trial.report["status"], "budget")
        self.assertIsNone(trial.weight)
