import unittest
import torch
from neuronkit.refits import Omit


class HoldTogether(unittest.TestCase):
    def test_brute(self):
        rng = torch.Generator().manual_seed(77561)
        for d in (6, 20):
            x = torch.randn(14, d, dtype=torch.double, generator=rng)
            y = torch.randn(14, 3, dtype=torch.double, generator=rng)
            reg = 0.12
            panel = Omit(x, y, ridge=reg)
            labels = torch.tensor([44, 3, 4, -10, 3, 44, 4, 10, 4, -10, 4, 3, 5, 44])
            out = panel.group_predictions(labels, max_bytes=1700)
            for k in labels.unique():
                mask = labels != k
                a = x[mask]
                w = torch.linalg.solve(a.T @ a + torch.eye(d, dtype=a.dtype) * reg, a.T @ y[mask])
                torch.testing.assert_close(out[~mask], x[~mask] @ w, atol=1.0e-10, rtol=1.0e-10)
            torch.testing.assert_close(
                panel.self_predictions(), panel.group_predictions(torch.arange(len(x)))
            )

    def test_duplicates(self):
        x = torch.eye(10).repeat(4, 1)
        panel = Omit(x, x, ridge=0.01)
        self.assertEqual(int((panel.self_predictions().amax(1) > 0.98).sum()), 40)
        self.assertLess(float(panel.group_predictions(x.argmax(1)).abs().max()), 1.0e-7)
        with self.assertRaises(ValueError):
            panel.group_predictions(torch.zeros(40, dtype=torch.long))
        with self.assertRaises(ValueError):
            panel.group_predictions(x.argmax(1), max_bytes=7)
        with self.assertRaises(ValueError):
            panel.group_predictions(x[:, 0].float())
        panel.Q[0, 0] += 1.0
        with self.assertRaises(ValueError):
            panel.group_predictions(x.argmax(1))
