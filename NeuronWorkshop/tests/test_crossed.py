import unittest
import torch
from neuronkit.crossed import design, assess


class TestCrossed(unittest.TestCase):
    def test_balanced(self):
        rng = torch.Generator().manual_seed(113)
        x = torch.randn(5, 11, 33, dtype=torch.double, generator=rng)
        y = torch.randn(5, 3, dtype=torch.double, generator=rng)
        fit = design(x, y)
        w = fit.fit(0.1).weight
        a = x.flatten(0, 1)
        b = y.repeat_interleave(11, dim=0)
        expected = torch.linalg.solve(a.T @ a + 0.1 * torch.eye(33, dtype=torch.double), a.T @ b)
        torch.testing.assert_close(w, expected, rtol=1.0e-10, atol=1.0e-10)
        v = assess(x, y, w)
        self.assertEqual(v["contexts"], 11)
        parts = sum(
            torch.tensor(v[k]) ** 2 for k in ("signal", "context", "interaction", "constant")
        )
        torch.testing.assert_close(parts, (a @ w).square().mean(0).float())

    def test_context(self):
        x = torch.tensor([[[1.0, 1.0], [1.0, -1.0]], [[-1.0, 1.0], [-1.0, -1.0]]])
        y = torch.tensor([[1.0], [-1.0]])
        z = assess(x, y, torch.tensor([[1.0], [0.0]]))
        self.assertEqual(z["all_signs"], 2)
        self.assertEqual(z["context"], [0.0])
        p = assess(x, y, torch.tensor([[0.0], [1.0]]))
        self.assertEqual(p["all_signs"], 0)
        self.assertEqual(p["context"], [1.0])
        with self.assertRaises(ValueError):
            design(x, y * 0)
        with self.assertRaises(ValueError):
            design(x, y, max_bytes=8)
