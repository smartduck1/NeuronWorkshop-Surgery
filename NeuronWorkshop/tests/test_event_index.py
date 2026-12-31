import torch
from unittest import TestCase
from neuronkit.phase_surface import select
from neuronkit.event_index import Index


class TestIndex(TestCase):
    def test_repricing(self):
        g = torch.Generator().manual_seed(37771)
        w = torch.linspace(-1.0, 1.0, 77)
        b = torch.linspace(0.0, 1.0, 65)
        clock = torch.stack([w, w + 0.10], 1)
        levels = torch.stack([b, b + 0.1], 1)
        for n in (1, 4, 90, 1000):
            batch = torch.randperm(n * 5, generator=g) % n
            p = torch.randn(n * 5, 4, generator=g)
            y = torch.where(torch.rand(n * 5, generator=g) < 0.25, p.argmax(1), -1)
            signal = torch.randn(n * 5, generator=g)
            tape = Index(signal, p, y, batch, clock, levels)
            for cost in range(4):
                priority = torch.randint(1 + cost * 5, (n,), generator=g)
                hard = torch.rand(n, generator=g) <= 0.25
                args = dict(priority=priority, protected=hard)
                r = select(signal, p, y, batch, clock, levels, **args)
                for method in ["tree", "table", "auto"]:
                    result = tape.search(**args, method=method)
                    self.assertTrue(torch.equal(result.passing, r.passing))
                    self.assertEqual(result.index, r.index)
                    self.assertTrue(torch.equal(result.failures, r.failures))
                    self.assertEqual(result.report["score"], r.report["score"])

    def test_independent(self):
        s = torch.tensor([0.0, 1.0])
        p = torch.eye(2)
        labels = torch.tensor([-1, 1])
        g = torch.tensor([0, 0])
        grid = torch.tensor([[0.0, 1.0]])
        index = Index(s, p, labels, g, grid, grid)
        s.add_(1.0)
        labels.add_(-1)
        grid.add_(4.0)
        r = index.search()
        self.assertTrue(r.passing.all())
        self.assertEqual(r.bands[0, 1], 1.0)
        with self.assertRaises(ValueError):
            index.search(max_bytes=1)
        with self.assertRaises(ValueError):
            index.search(priority=torch.tensor([-1]))
        with self.assertRaises(ValueError):
            Index(s, p, labels, g, grid, grid)

    def test_empty(self):
        edges = torch.tensor([[0.0, 0.1], [0.1, 0.3]])
        idx = Index(
            torch.tensor([-2.0]),
            torch.eye(2)[:1],
            torch.tensor([1]),
            torch.tensor([0]),
            edges,
            edges,
        )
        z = idx.search()
        self.assertEqual(z.report["method"], "empty")
        self.assertFalse(z.passing.any())
