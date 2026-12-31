import unittest
import torch
from neuronkit.environments import verify, expose
from neuronkit.marginal_hull import fit, _couple


class Marginals(unittest.TestCase):
    def test_one_curve_per_arm(self):
        z = torch.tensor([0, 1, 2, 3, 0, 2, 1, 2, 3])
        ids = torch.tensor([1, 2, 3, 4, 5, 6, 7, 8, 9])
        weights = torch.tensor([0.25, 0.5, 0.3, 0.1, 0.75, 0.3, 0.5, 0.4, 0.9], dtype=torch.double)
        states, m = _couple(z, ids, weights, 4)
        self.assertLessEqual(len(m), len(z) - 2)
        for j in range(len(z)):
            q = states[:, z[j] // 2] == ids[j]
            self.assertAlmostEqual(float(m[q].sum()), float(weights[j]) * (-1) ** int(z[j]))

    def test_cartesian(self):
        g = torch.Generator().manual_seed(161)
        x = torch.randn(13, 7, generator=g)
        y = torch.arange(13) < 5
        x[y, 5] += 4.0
        f = [0.1 * torch.randn(n, 7, generator=g) for n in (4, 3, 12)]
        r = fit(x, y, f, rounds=10, steps=120)
        self.assertTrue(verify(x, y, f, r))
        q = expose(x, y, f, r.direction[None])
        self.assertLessEqual(r.lower, r.upper + 1.0e-7)
        self.assertGreater(r.lower, 0.0)
        self.assertAlmostEqual(r.lower, float(q.gap), places=5)
        self.assertLessEqual(len(r.cases), 13 + 2 * (4 + 3 + 12))

    def test_many_factors(self):
        x = torch.tensor([[1.0, 1.0], [-1.0, -1.0]])
        y = torch.tensor([True, False])
        f = [torch.tensor([[0.0, 0.0], [1.0, 0.0], [-1.0, 0.0]])] * 10
        z = fit(x, y, f, rounds=20, steps=100)
        self.assertTrue(verify(x, y, f, z))
        self.assertAlmostEqual(z.upper, 2.0, places=4)
        self.assertAlmostEqual(z.lower, 2.0, places=4)
        self.assertLess(len(z.cases), 30)
        self.assertEqual(expose(x, y, f, z.direction[None]).count, 2 * 3**10)
        with self.assertRaises(ValueError):
            fit(x, y, f, max_bytes=128)
        with self.assertRaises(ValueError):
            fit(x, y, f, engine="wrong")
