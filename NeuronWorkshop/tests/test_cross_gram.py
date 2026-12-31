import torch
import unittest
from neuronkit.cross_gram import CrossGram


class CrossTests(unittest.TestCase):
    def test_fit_and_restore(self):
        e = torch.eye(10, dtype=torch.double)
        a = e[:, :2]
        b = e[:, 2:4]
        x = torch.eye(2)
        bank = CrossGram(a, b)
        result = bank.fit(x, x, torch.tensor([0.4, 0.7]), limit=0.91, anchor=0.1, tolerance=1.0e-12)
        self.assertLess(result.report["duality_gap"], 1.0e-9)
        self.assertAlmostEqual(float(result.predicted[0]), 0.4 * 0.5 / 0.6, places=5)
        self.assertAlmostEqual(float(result.predicted[1]), 0.7 * 0.5 / 0.6, places=5)
        v = bank.realize(result.projection)
        # Basis vectors can be permuted or sign-flipped by SVD.
        torch.testing.assert_close(a.T @ v.weight, bank.A.T @ result.projection @ bank.B)
        torch.testing.assert_close(a.T @ v.weight, torch.diag(result.predicted))
        torch.testing.assert_close(bank.U.T @ v.weight, result.projection @ bank.B)
        torch.testing.assert_close(v.weight.T @ v.weight, b.T @ b)
        reads = v.read((a + v.weight).T)
        torch.testing.assert_close(reads.incoming, v.weight.T)
        torch.testing.assert_close(reads.earlier, a.T)

    def test_cap_and_silence(self):
        e = torch.eye(12, dtype=torch.double)
        a = e[:, :3]
        b = e[:, [3, 4, 3]]
        bank = CrossGram(a, b)
        x = torch.eye(3)
        z = x.clone()
        z[1] = 0.0
        fit = bank.fit(x, z, torch.ones(3), limit=0.4, anchor=0.01)
        self.assertEqual(fit.report["active"], 2)
        self.assertLessEqual(float(torch.linalg.svdvals(fit.projection).max()), 0.40000001)
        with self.assertRaises(ValueError):
            bank.fit(x, x, torch.full((3,), 2.0))
        with self.assertRaises(ValueError):
            bank.realize(torch.ones_like(fit.projection) * 2.0)
        with self.assertRaises(ValueError):
            bank.fit(x, z, torch.ones(3), weight=torch.zeros(3))
        with self.assertRaises(ValueError):
            CrossGram(a, a)

    def test_store(self):
        q = torch.Generator().manual_seed(3421)
        a = torch.randn(30, 6, generator=q)
        b = torch.randn(30, 4, generator=q)
        p = CrossGram(a, b)
        self.assertLess(p.realize(p.original).report["travel"], 1.0e-6)
        self.assertTrue(torch.equal(p.realize(p.original, storage=torch.float16).weight, b.half()))
        with self.assertRaises(ValueError):
            CrossGram(a, b, max_bytes=1)
        with self.assertRaises(ValueError):
            p.fit(a.T, b.T, torch.zeros(4))
