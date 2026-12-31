from unittest import TestCase
import torch
from neuronkit.phase_surface import select


def brute(s, p, y, g, a, b, weights, hard):
    size = int(g.max()) + 1
    top, rank = p.double().topk(2, 1)
    gap = top[:, 0] - top[:, 1]
    point = weights + hard.long() * (int(weights.sum()) + 1)
    best = None
    for i, (lo, hi) in enumerate(a):
        for j, (first, last) in enumerate(b):
            positive = (s >= hi) & (gap >= last) & (y == rank[:, 0])
            inactive = (s <= lo) | (gap <= first)
            bad = ~torch.where(y < 0, inactive, positive)
            keep = torch.bincount(g[bad], minlength=size) == 0
            result = int(point[keep].sum())
            if best is None or result > best[0]:
                best = result, (i, j), keep, bad
    return best


class TestEvents(TestCase):
    def test_discrete_grid(self):
        rng = torch.Generator().manual_seed(944212)
        for i in range(14):
            n = 3 + i
            m = 6 * n
            g = torch.randperm(m, generator=rng) % n
            p = torch.randint(-4, 5, (m, 3), generator=rng).float()
            s = torch.randint(-3, 9, (m,), generator=rng).double()
            positive = torch.rand(m, generator=rng) < 0.12
            y = torch.where(positive, p.argmax(1), -1)
            if i % 2 == 1:
                y[p[:, 0] == -1] = 0
            w = torch.randint(0, 4, (n,), generator=rng)
            hard = torch.rand(n, generator=rng) < 0.4
            x = torch.arange(-4, 6).float()
            b = torch.arange(7).float()
            u = torch.stack([x, x + min(i + 1, 2)], 1)
            v = torch.stack([b, b + 0.75], 1)
            expected = brute(s, p, y, g, u, v, w, hard)
            for solver in ["auto", "table", "tree", "compact"]:
                k = select(s, p, y, g, u, v, priority=w, protected=hard, method=solver)
                self.assertEqual(k.report["score"], expected[0])
                self.assertEqual(k.index, expected[1])
                self.assertTrue(torch.equal(k.passing, expected[2]))
                self.assertTrue(torch.equal(k.failures, expected[3]))

    def test_compact_very_large(self):
        t = torch.arange(100001).double() / 100000.0
        edges = torch.stack([t, t + 0.25], dim=1)
        p = torch.tensor([[1.0, 0.0], [2.0, 1.0], [0.0, 0.5], [0.5, 0.5]])
        s = torch.tensor([1.0, 0.0, 1.0, 1.0])
        g = torch.tensor([1, 2, 0, 0])
        y = torch.tensor([0, -1, 1, -1])
        r = select(s, p, y, g, edges, edges)
        self.assertEqual(r.report["choices"], 10000200001)
        self.assertTrue(r.passing.all())
        self.assertEqual(r.index, (0, 0))
        self.assertEqual(r.report["method"], "compact")

    def test_impossible_and_empty(self):
        s = torch.tensor([1.0, 1.0])
        p = torch.eye(2)
        g = torch.zeros(2, dtype=torch.long)
        y = torch.tensor([-1, 1])
        a = torch.tensor([[0.0, 1.0], [1.0, 2.0]])
        k = select(s, p, y, g, a, a, protected=torch.tensor([True]))
        self.assertFalse(k.passing.any())
        self.assertEqual(k.report["breaches"], 1)
        for opts in [dict(max_bytes=1), dict(method="bogus"), dict(priority=torch.tensor([-1]))]:
            with self.assertRaises(ValueError):
                select(s, p, y, g, a, a, **opts)
        with self.assertRaises(ValueError):
            select(s, p, y, g, a, a.flip(0))
        with self.assertRaises(ValueError):
            select(s, p, y, g, a, a - 1.0)
        with self.assertRaises(ValueError):
            select(s, p, y, g, a, a.int())
        with self.assertRaises(ValueError):
            select(s, p * float("nan"), y, g, a, a)
