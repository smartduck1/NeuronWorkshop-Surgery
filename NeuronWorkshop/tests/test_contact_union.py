import torch
from unittest import TestCase
from neuronkit import contact_union as u
from neuronkit.cue_confidence import Agreement


class TestUnion(TestCase):
    def test_max(self):
        g = torch.Generator().manual_seed(4339)
        w = torch.randn(4, 8, generator=g)
        bias = torch.randn(4, generator=g)
        bands = torch.tensor([[[0.1, 0.2], [0.05, 0.08]], [[0.3, 0.45], [0.01, 0.2]]])
        params = torch.tensor([[0.1, 0.5], [0.25, 0.7]])
        bank = u.Union(w, bias, bands, params)
        a, b = (Agreement(w, bias, q, z) for q, z in zip(bands, params))
        for shape in [(16, 5, 8), (8, 8)]:
            x = torch.randn(shape, generator=g)
            self.assertTrue(torch.equal(bank(x), torch.maximum(a(x), b(x))))
        with self.assertRaises(ValueError):
            u.Union(w, bias, bands.flip(2), params)

    def test_supplement(self):
        clock = torch.tensor([0.9, 0.8, 0.6, 0.4, 0.3, 0.1, 0.3, 0.9])
        p = torch.tensor(
            [
                [0.1, 0.9],
                [0.1, 0.7],
                [0.4, 0.8],
                [0.3, 0.4],
                [0.2, 0.6],
                [0.2, 0.3],
                [0.5, 0.4],
                [0.9, 0.1],
            ]
        )
        labels = torch.tensor([1, 1, 1, -1, -1, -1, 1, -1])
        group = torch.tensor([0, 1, 2, 3, 4, 5, 6, 7])
        param = torch.tensor([0.0, 1.0])
        prior = torch.zeros_like(p)
        prior[0, 1] = prior[1, 1] = prior[7, 0] = 1.0
        a = torch.tensor([[0.0, 0.2], [0.45, 0.52], [0.55, 0.58], [0.7, 0.8]])
        b = torch.tensor([[0.0, 0.05], [0.2, 0.3], [0.6, 0.7]])
        got = u.supplement(clock, p, labels, group, prior, param, a, b)
        self.assertEqual(got.report["lost"], 0)
        self.assertEqual(got.report["restored"], 1)
        self.assertEqual(got.report["irreparable"], 2)
        self.assertEqual(got.after.tolist(), [True] * 6 + [False] * 2)
        self.assertTrue(got.fixed[2])
        with self.assertRaises(ValueError):
            u.supplement(clock, p, labels, group, prior.flip(1), param, a, b)
        with self.assertRaises(ValueError):
            u.supplement(clock, p, labels, group, prior, param, a, b, max_bytes=10)

    def test_recheck_grouped_union(self):
        g = torch.Generator().manual_seed(7727)
        for seed in range(12):
            x = torch.randn(160, 4, generator=g)
            q = torch.arange(len(x)) // 4
            y = torch.where(torch.rand(len(x), generator=g) > 0.3, -1, x[:, :3].argmax(1))
            p = torch.tensor([0.2, 0.2])
            w = torch.eye(4)
            b = torch.zeros(4)
            first = torch.tensor([[1.0, 1.2], [0.2, 0.4]])
            grid = torch.tensor([[0.2, 0.25], [0.8, 0.9], [0.9, 1.1], [4.0, 4.2]])
            A = Agreement(w, b, first, p, normalize=False)
            z = u.supplement(x[:, -1], x[:, :3], y, q, A(x), p, grid, grid)
            B = u.Union(w, b, torch.stack([first, z.bands]), torch.stack([p, p]), normalize=False)
            truth = y[:, None] == torch.arange(3)
            good = (B(x) == truth.float()).all(1).view(-1, 4).all(1)
            self.assertTrue(torch.equal(z.after, good))
            self.assertEqual(z.report["lost"], 0)
