import unittest
import torch
from neuronkit.outer_bound import fit
from neuronkit.dual import solve


class RankOne(unittest.TestCase):
    def test_dense_reference(self):
        for seed in range(10):
            g = torch.Generator().manual_seed(seed)
            a = torch.randn(20, 11, generator=g, dtype=torch.double)
            b = torch.randn(20, 17, generator=g, dtype=torch.double)
            gap = torch.randn(20, generator=g, dtype=torch.double)
            x = (a[:, :, None] * b[:, None, :]).flatten(1)
            low = gap - 0.4
            high = gap + 0.4
            coeff, record = solve(x @ x.T, low, high, iterations=1000)
            self.assertTrue(record["stationary"])
            expected = (x.T @ coeff).reshape(11, 17)
            r = fit(a, b, low, high, storage=torch.float64, add=4)
            self.assertEqual(r.report["status"], "verified")
            stored = r.merged(torch.zeros_like(expected))
            torch.testing.assert_close(stored, expected, rtol=1.0e-8, atol=1.0e-9)
            torch.testing.assert_close(r.response, x @ stored.flatten())
            self.assertAlmostEqual(float(stored.norm()), r.report["movement"], places=11)

    def test_protected(self):
        a = torch.tensor([[1.0, 1.0, 0.0], [0.0, 0.0, 1.0], [1.0, 1.0, 1.0]])
        b = torch.tensor([[1.0, 1.0], [1.0, 2.0], [2.0, -1.0]])
        r = fit(
            a,
            b,
            torch.tensor([0.4, 0.3, -1.3]),
            keep_output=torch.tensor([[1.0, 0.0, 0.0]]),
            keep_source=torch.tensor([[1.0, 0.0]]),
            clearance=0.01,
        )
        self.assertEqual(r.report["status"], "verified")
        step = r.merged(torch.zeros(3, 2))
        self.assertTrue(torch.equal(step[0], torch.zeros(2)))
        self.assertTrue(torch.equal(step[:, 0], torch.zeros(3)))
        self.assertTrue((r.response >= torch.tensor([0.4, 0.3, -1.3])).all())
        clipped = fit(a, b, 0.25, radius=0.0001)
        self.assertEqual(clipped.report["status"], "budget")

    def test_contradiction(self):
        a = torch.tensor([[1.0], [1.0]])
        r = fit(a, a, torch.tensor([1.0, -3.0]), torch.tensor([2.0, -1.0]))
        self.assertNotEqual(r.report["status"], "verified")
        q = fit(a, a, 1.0, keep_source=torch.ones(1, 1))
        self.assertEqual(q.report["status"], "silent")
        same = fit(a, a, -0.2, 0.5)
        self.assertEqual(same.report["terms"], 0)
        self.assertTrue(torch.equal(same.merged(a[:1]), a[:1]))

    def test_controls(self):
        a = torch.eye(12)
        for bad in [
            dict(active=0),
            dict(max_bytes=1),
            dict(leak=-1),
            dict(keep_source=torch.ones(1, 12)),
            dict(clearance=float("inf")),
        ]:
            with self.assertRaises(ValueError):
                fit(a, a, 0.5, **bad)
        with self.assertRaises(ValueError):
            fit(a, a, 0.4, 0.1)
        r = fit(a, a, 0.4, clearance=0.01, storage=torch.float16)
        self.assertEqual(r.report["status"], "verified")
        with self.assertRaises(ValueError):
            r.merged(a, max_bytes=1)

    def test_budgets(self):
        # A compact system that would need hundreds of MiB to expand.
        a = torch.zeros(24, 2048)
        b = torch.zeros_like(a)
        for i in range(len(a)):
            a[i, i] = 1.0
            b[i, 31 + i] = 1.0
        lo = torch.zeros(len(a))
        lo[:3] = 1.0
        r = fit(a, b, lo, max_bytes=16 * 1024**2)
        self.assertEqual(r.report["terms"], 3)
        self.assertEqual(r.report["status"], "verified")
        self.assertTrue(torch.equal(r.response, lo.double()))


if __name__ == "__main__":
    unittest.main()
