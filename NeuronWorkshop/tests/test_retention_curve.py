import unittest
import torch

from neuronkit.retention_curve import intervals, fit
from neuronkit.selective import fit as separate


class RetentionCurve(unittest.TestCase):
    def test_lines(self):
        g = torch.Generator().manual_seed(1548)
        positives = torch.randn(120, 2, dtype=torch.double, generator=g) + torch.tensor([1.0, 1.0])
        negatives = torch.randn(101, 2, dtype=torch.double, generator=g)
        z = intervals(positives, negatives, bounds=(-2.0, 7.0), margin=0.2)
        grid = torch.linspace(-2.0, 7.0, 400, dtype=torch.double)
        axis = torch.stack([torch.ones_like(grid), grid])
        truth = positives @ axis >= (negatives @ axis).amax(0) + 0.2
        keep = z.valid[:, None] & (z.lower[:, None] <= grid) & (z.upper[:, None] >= grid)
        self.assertTrue(torch.equal(truth, keep))
        best = z.select()
        self.assertGreaterEqual(best["covered"], int(truth.sum(0).max()))
        self.assertLess(len(z.envelope), len(negatives))
        ids, q = z.grouped(torch.arange(120) // 2)
        self.assertTrue(
            torch.equal(
                q.valid[:, None] & (q.lower[:, None] <= grid) & (q.upper[:, None] >= grid),
                truth.unflatten(0, (-1, 2)).all(1),
            )
        )

    def test_contacts(self):
        v = torch.tensor([[0.0, 0.0], [0.5, 0.0], [0.0, 0.0]])
        on = torch.tensor([[-1.0, 1.0], [3.0, -1.0], [0.5, 0.0]])
        z = intervals(on, v, margin=0.5)
        self.assertEqual(z.select()["strength"], 2.0)
        self.assertEqual(z.select()["covered"], 2)
        self.assertIsNone(z.select(torch.ones(3, dtype=torch.bool)))
        a = intervals(on[:1], v, bounds=(1.0, 2.0), margin=0.5)
        self.assertEqual(a.select()["room"], 0.0)
        with self.assertRaises(ValueError):
            intervals(on, v, margin=0.0)
        with self.assertRaises(ValueError):
            intervals(on, v, max_bytes=1)

    def test_matched_fit(self):
        g = torch.Generator().manual_seed(772)
        u = torch.randn(8, 15, generator=g)
        v = torch.randn(8, 15, generator=g)
        w = torch.randn(14, 15, generator=g)
        groups = torch.arange(8) // 2
        r = fit(u, v, groups, w, ridge=0.1, shared=0.25, weight=0.3)
        one = separate(u, v, groups, rehearsal=w, ridge=0.1, shared=0.25, influence=0.3)
        torch.testing.assert_close(r.weight.sum(1).float(), one.weight)
        torch.testing.assert_close(r.withheld.sum(1), one.held)
        torch.testing.assert_close(r.observe(w), w.double() @ r.weight)
        m = r.propose(r.fitted[~r.positive], 1.0)
        self.assertFalse(bool(m(v[:, None, :]).any()))
        with self.assertRaises(ValueError):
            fit(u, v, groups, w, max_bytes=1)
