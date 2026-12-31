import unittest
import torch
from neuronkit.committee import separate, cover, Committee, basis


class TestCommittee(unittest.TestCase):
    def test_witnesses(self):
        pos = torch.tensor([[3.0, -1.0], [3.0, 1.0], [0.0, 4.0], [-1.0, 5.0], [1.0, 5.0]])
        neg = torch.tensor([[0.0, 0.0], [1.0, 1.0], [1.0, -1.0]])
        groups = torch.tensor([2, 2, 7, 7, 7])
        fit = separate(pos, neg, groups, steps=512)
        self.assertEqual(fit.labels.tolist(), [2, 7])
        self.assertEqual(fit.count.tolist(), [2, 3])
        self.assertTrue((fit.separation > torch.tensor([1.99, 2.99])).all())
        self.assertTrue((fit.ceiling >= torch.tensor([2.0, 3.0]) - 1.0e-6).all())
        w = fit.directions
        bounds = fit.negative[:, None] + torch.tensor([0.2, 0.9])
        v = Committee(w, bounds)
        self.assertTrue((v(pos[None]) == 1).all())
        self.assertFalse(v(neg[None]).any())
        with self.assertRaises(ValueError):
            separate(pos, neg, groups, max_bytes=1)

    def test_cover(self):
        active = torch.tensor(
            [[1, 0, 0], [1, 1, 0], [0, 0, 0], [0, 1, 0], [0, 1, 1]], dtype=torch.bool
        )
        chosen, miss = cover(active, required=active[:, 0], limit=1)
        self.assertEqual(chosen, [0])
        self.assertTrue(torch.equal(miss, ~active[:, 0]))
        chosen, miss = cover(active)
        self.assertEqual(chosen, [1, 0])
        self.assertEqual(miss.nonzero().flatten().tolist(), [2])
        with self.assertRaises(ValueError):
            cover(active.long())

    def test_transform(self):
        w = torch.randn(15, 3, dtype=torch.double)
        x = torch.randn(6, 2, 15, dtype=torch.double)
        q = basis(w)
        torch.testing.assert_close(x @ (w @ q), (x @ w) @ q)
        with self.assertRaises(ValueError):
            basis(w * 0)
        with self.assertRaises(ValueError):
            Committee(w.T, torch.ones(3, 2))
