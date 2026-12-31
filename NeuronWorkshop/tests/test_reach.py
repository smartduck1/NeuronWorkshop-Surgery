import unittest
from dataclasses import replace
import torch
from neuronkit.reach import analyze, verify, seed


class TestReach(unittest.TestCase):
    def test_hull(self):
        # Interior is blocked, orthogonal component opens a path.
        a = torch.tensor(
            [[0.0, 1.0, 0.0, -1.0, 0.0], [0.0, 0.0, 1.0, 0.0, -1.0]], dtype=torch.double
        )
        r = analyze(a, 0)
        self.assertEqual(r.status(0.1), "outside")
        self.assertLess(r.upper, 1.0e-7)
        q = analyze(a, 1)
        self.assertAlmostEqual(q.lower, 1.0)
        self.assertAlmostEqual(q.upper, 1.0)
        self.assertEqual(q.status(0.01), "witness")
        self.assertEqual(q.status(1.0), "unresolved")
        column = torch.tensor([[0.6, 0.0, 0.0, 0.0, 0.0]], dtype=torch.double)
        b = torch.cat([a, column])
        p = analyze(b, 0, radius=2.0)
        verify(b, p)
        self.assertAlmostEqual(p.upper, 1.2)
        self.assertAlmostEqual(p.lower, 1.2)
        with self.assertRaises(ValueError):
            verify(b, replace(p, upper=-1.0))
        with self.assertRaises(ValueError):
            verify(b, replace(p, mixture=p.mixture + 1.0))
        with self.assertRaises(ValueError):
            verify(b, replace(p, direction=p.direction * 1.5))

    def test_offsets(self):
        q = torch.tensor([[0.0, 1.0, -1.0]])
        y = torch.tensor([2.0, 1.0, 0.0])
        r = analyze(q, 0, bias=y, tolerance=1.0e-8)
        self.assertAlmostEqual(r.upper, 1.5, places=6)
        self.assertAlmostEqual(r.lower, 1.5, places=6)
        self.assertAlmostEqual(float(r.direction[0]), -0.5, places=6)
        with self.assertRaises(ValueError):
            verify(q, r)
        r = analyze(q, 0, bias=y, radius=0.2)
        self.assertAlmostEqual(r.upper, 1.2)
        self.assertAlmostEqual(r.lower, 1.2)

    def test_numerical_witness(self):
        g = torch.Generator().manual_seed(717)
        m = torch.randn(8, 17, generator=g, dtype=torch.double)
        x = torch.nn.functional.normalize(
            torch.randn(512, 8, generator=g, dtype=torch.double), dim=-1
        )
        bias = torch.randn(17, generator=g, dtype=torch.double) * 0.2
        scores = x @ m + bias
        for j in range(17):
            r = analyze(m, j, bias=bias, steps=100)
            verify(m, r, bias=bias)
            ref = scores[:, j] - scores[:, torch.arange(17) != j].amax(1)
            self.assertLessEqual(float(ref.max()), r.upper + 1.0e-10)
            self.assertLessEqual(r.lower, r.upper + 1.0e-10)

    def test_connect(self):
        w = torch.tensor([[0.0, 1.0, -1.0], [0.0, 0.0, 0.0]])
        x = torch.tensor([[1.0, 0.0], [-1.0, 0.0]])
        before = w.clone()
        q = seed(w, 0, x, 0.7, directions=torch.tensor([[0.0, 1.0]]))
        self.assertEqual(q.report["status"], "witness")
        self.assertGreater(q.report["selected"]["achieved"], 0.7)
        self.assertEqual(q.report["selected"]["lost"], 0)
        self.assertAlmostEqual(q.report["minimum_required_movement"], 0.7)
        self.assertIsNone(seed(w, 0, x, 0.7).column)
        torch.testing.assert_close(before, w)
        with self.assertRaises(ValueError):
            seed(w, 0, 0 * x, 0.01)
        with self.assertRaises(ValueError):
            analyze(w, 3)
        with self.assertRaises(ValueError):
            analyze(w, 1, max_bytes=1)
        with self.assertRaises(ValueError):
            analyze(w, 1, radius=-1.0)

    def test_redirect(self):
        w = torch.tensor([[0.1, 0.0, 0.0], [0.0, 1.0, -1.0]])
        x = torch.tensor([[0.6, 0.8], [0.2, 0.8]])
        self.assertIsNone(seed(w, 0, x, 1.0).column)
        trial = seed(w, 0, x, 1.0, redirect=4)
        self.assertIsNotNone(trial.column)
        self.assertEqual(trial.report["selected"]["corrections"], 1)
        self.assertLess(float(trial.column[1]), 0.0)
        self.assertGreater(float(trial.column[0]), 1.0)
        before = x @ w
        after = x @ trial.column
        self.assertTrue(((before[:, 1] - after) >= 0.7 * (before[:, 1] - before[:, 0])).all())
        y = x.clone()
        y[1] = x[0] * torch.tensor([1.0, -1.0])
        # The proposed witness and both protection constraints conflict.
        self.assertIsNone(seed(w, 0, y, 1.0, redirect=20).column)
        with self.assertRaises(ValueError):
            seed(w, 0, y, 1.0, redirect=-1)

    def test_zero_witness(self):
        w = torch.tensor([[0.0, 1.0, -1.0], [0.0, 0.0, 0.0]])
        x = torch.tensor([[1.0, 1.0], [-1.0, 1.0]])
        trial = seed(w, 0, x, 0.7, redirect=2)
        self.assertIsNotNone(trial.column)
        self.assertGreater(float(-trial.column[1]), 0.7)
