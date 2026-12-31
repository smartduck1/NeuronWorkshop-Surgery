import unittest
import torch
from neuronkit.coupled import Coupled


class PairedConstraints(unittest.TestCase):
    def panel(self):
        g = torch.Generator().manual_seed(3)
        x = torch.randn(10, 7, dtype=torch.double, generator=g)
        q = torch.randn(10, 4, dtype=torch.double, generator=g)
        w = torch.randn(4, 7, dtype=torch.double, generator=g)
        full = (q[:, :, None] * x[:, None, :]).flatten(1)
        return x, q, w, full

    def test_explicit(self):
        x, q, w, design = self.panel()
        system = Coupled(x, q)
        before = system.project(w)
        self.assertTrue(torch.allclose(before, design @ w.flatten()))
        goal = before + torch.arange(10, dtype=w.dtype) / 10.0
        trial = system.solve(w, goal, goal, tolerance=1.0e-8, iterations=1200, add_rows=15)
        self.assertIsNotNone(trial.weight)
        value = w.flatten() + torch.linalg.pinv(design) @ (goal - before)
        torch.testing.assert_close(trial.weight.flatten(), value, atol=1.0e-8, rtol=1.0e-8)
        self.assertLess(trial.report["gram_elements"], trial.report["explicit_design_elements"])
        self.assertIsNone(system.solve(w, goal, goal, radius=0.001, tolerance=1.0e-5).weight)

    def test_sparse_index(self):
        x, q, w, design = self.panel()
        a = torch.tensor([[0, 0], [0, 1], [5, 1], [6, 7]])
        c = Coupled(x, q, pairs=a)
        z = c.project(w)
        direct = ((x[a[:, 0]] @ w.T) * q[a[:, 1]]).sum(1)
        self.assertTrue(torch.equal(direct, z))
        r = c.solve(w.half(), z + 0.1, z + 0.3, clearance=0.06)
        self.assertIsNotNone(r.weight)
        self.assertTrue(bool(((c.project(r.weight) - z) > 0.099).all()))
        m = torch.nn.Linear(7, 4, bias=False, dtype=torch.half)
        with torch.no_grad():
            m.weight.copy_(w)
        self.assertIn("weight", r.change(m, "weight"))
        with torch.no_grad():
            m.weight.add_(1.0)
        with self.assertRaises(ValueError):
            r.change(m, "weight")

    def test_channels(self):
        x, q, w, _ = self.panel()
        c = Coupled.columns(x, 4)
        z = x @ w.T
        self.assertTrue(torch.allclose(c.project(w), z))
        a = z - 0.35
        b = z + 0.35
        a[0, 1] = z[0, 1] + 0.1
        b[7, 2] = z[7, 2] - 0.1
        trial = c.solve(w.half(), a, b, clearance=0.06)
        self.assertIsNotNone(trial.weight)
        pred = c.project(trial.weight)
        self.assertTrue(((a <= pred) & (b >= pred)).all())
        self.assertTrue(torch.equal(trial.weight[[0, 3]], w.half()[[0, 3]]))
        self.assertIsNone(Coupled.columns(x * 0, 4).solve(w, 1.0, 2.0).weight)

    def test_no_clearance_bypass(self):
        x, q, w, _ = self.panel()
        c = Coupled(x, q, borrowed=True)
        with self.assertRaises(ValueError):
            c.solve(w, 2.0, -1.0)
        with self.assertRaises(ValueError):
            Coupled(x, q, max_bytes=16).solve(w, 1.0, 2.0)
        with self.assertRaises(ValueError):
            Coupled(x, q, pairs=torch.tensor([[1, 10]]))
        x[0].add_(1)
        with self.assertRaises(ValueError):
            c.project(w)
        c = Coupled(torch.ones(1, 1), torch.ones(1, 1))
        self.assertIsNone(c.solve(torch.zeros(1, 1, dtype=torch.half), 1.0001, 1.0004).weight)
