import unittest
from itertools import combinations

import torch
from neuronkit.common_bands import radii, fit


class Tests(unittest.TestCase):
    def test_local_feasibility_is_not_enough(self):
        p = torch.tensor([[[1.0]], [[3.0]]])
        q = torch.tensor([[[0.0]], [[2.0]]])
        scales = torch.ones(2, 1)
        self.assertTrue((p > q).all())
        r = fit(p, q, scales)
        self.assertIsNone(r.bands)
        self.assertEqual(r.report["status"], "blocked")
        self.assertEqual(r.proof.upper, -0.5)

    def test_complementary(self):
        p = torch.tensor([[[3.0, -1.0], [0.0, 3.0]], [[2.0, 0.0], [0.0, 6.0]]])
        q = torch.tensor([[[-1.0, 0.0], [0.0, -1.0]], [[0.0, -1.0], [-1.0, 0.0]]])
        scales = torch.tensor([[1.0, 2.0], [1.0, 1.0]])
        r = fit(p, q, scales, limit=2)
        self.assertIsNotNone(r.bands)
        self.assertEqual(r.proof.lower, 0.75)
        self.assertGreaterEqual(r.report["radius"], 0.59999)
        self.assertEqual(set(r.proof.chosen), {0, 1})
        self.assertIsNone(fit(p, q, scales, limit=1).bands)
        self.assertIsNone(fit(p, q, scales, minimum=0.8).bands)

    def test_oracle(self):
        g = torch.Generator().manual_seed(3648)
        p = torch.randn(4, 6, 9, generator=g).double() + 3.0
        q = torch.randn(4, 7, 9, generator=g).double()
        r = torch.rand(4, 9, generator=g).double() + 0.02
        reference = (p[:, None, :, None, :] - q[None, :, None, :, :]) / (
            r[:, None, None, None, :] + r[None, :, None, None, :]
        )
        distance = reference.amin((1, 3))
        torch.testing.assert_close(radii(p, q, r), distance)
        for k in (1, 2, 3):
            optimum = max(
                float(distance[:, :, s].amax(-1).min()) for s in combinations(range(9), k)
            )
            z = fit(p, q, r, limit=k)
            self.assertEqual(optimum, z.proof.lower)
            self.assertEqual(optimum, z.proof.upper)
            if optimum > 0:
                self.assertIsNotNone(z.bands)
                idx = list(z.proof.chosen)
                a, b = z.bands.double().unbind(1)
                epsilon = 0.7999 * optimum
                self.assertTrue((p[:, :, idx] >= b + r[:, None, idx] * epsilon).any(-1).all())
                self.assertTrue((q[:, :, idx] <= a - r[:, None, idx] * epsilon).all())
        with self.assertRaises(ValueError):
            fit(p, q, r * 0)
        with self.assertRaises(ValueError):
            fit(p / 0.0, q, r)
        with self.assertRaises(ValueError):
            fit(p, q, r, max_bytes=4)

    def test_storage_precision(self):
        p = torch.ones(1, 1, 1, dtype=torch.float64)
        q = p - 1.0e-10
        self.assertEqual(fit(p, q, torch.ones(1, 1)).report["status"], "precision")
