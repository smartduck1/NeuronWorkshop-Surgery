from unittest import TestCase
import torch
from neuronkit.phase_intervals import collect, Trials


class TestIntervals(TestCase):
    def test_endpoints_and_negative_only(self):
        x = torch.tensor([0.0, 2.0, 0.0, -1.0, 5.0, 6.0])
        categories = torch.tensor([[0.0, 1.0]] * 6)
        z = collect(
            x, categories, torch.tensor([-1, 1, -1, -1, 1, 0]), torch.tensor([0, 0, 1, 1, 2, 3])
        )
        p = z.sweep(torch.tensor([[-1.0, 0.0], [0.0, 2.0], [0.0, 2.0], [2.0, 3.0], [3.0, 6.0]]))
        self.assertEqual(p.count.tolist(), [1, 3, 3, 2, 1])
        self.assertEqual(p.choice(), 1)
        self.assertEqual(p.passing(2).tolist(), [True, True, True, False])
        with self.assertRaises(ValueError):
            p.passing(-1)

    def test_exhaustive_groups(self):
        data = torch.Generator().manual_seed(6752001)
        for _ in range(8):
            a, b, c = 928, 24, 4
            x = torch.randn(a, generator=data)
            phase = torch.randn(a, c, generator=data)
            q = torch.randint(4, (a,), generator=data)
            labels = torch.where(q == 3, phase.argmax(1), -1)
            labels[:5] = 2
            groups = (torch.arange(a) // 4).roll(3)
            direction = torch.linspace(-2.0, 2.0, b)
            settings = torch.stack([direction, direction + 0.02], 1).float()
            z = collect(x, phase, labels, groups, gap=0.06)
            pairs = torch.arange(a // 4) // 2
            w = z.combine(pairs)
            one, two = z.sweep(settings), w.sweep(settings)
            values, choice = phase.double().topk(2, 1)
            ok = (choice[:, 0] == labels) & (values[:, 0] - values[:, 1] >= 0.06)
            for j, (s, t) in enumerate(settings):
                bad = ~torch.where(labels >= 0, ok & (x >= t), x <= s)
                trial = torch.bincount(groups[bad], minlength=a // 4) == 0
                self.assertTrue(torch.equal(trial, one.passing(j)))
                self.assertEqual(int(one.count[j]), int(trial.sum()))
                both = trial.view(-1, 2).all(1)
                self.assertTrue(torch.equal(both, two.passing(j)))
                self.assertEqual(int(two.count[j]), int(both.sum()))

    def test_tie_overlap_and_budget(self):
        x = torch.tensor([1.0, 1.0, 1.0])
        p = torch.tensor([[1.0, 1.0], [1.0, 0.0], [0.0, 1.0]])
        y = torch.tensor([1, 0, -1])
        g = torch.tensor([0, 1, 1])
        trials = collect(x, p, y, g)
        self.assertTrue(trials.veto[0])
        self.assertEqual(int(trials.sweep(torch.tensor([[0.0, 1.0], [1.0, 2.0]])).count.sum()), 0)
        for opts in [dict(gap=-1.0), dict(max_bytes=1)]:
            with self.assertRaises(ValueError):
                collect(x, p, y, g, **opts)
        for ix in (g + 1, g * 2, g - 1, g.float()):
            with self.assertRaises(ValueError):
                collect(x, p, y, ix)
        for table in [[[1.0, 0.0]], [[float("-inf"), 1.0]], [[0.0, 3.0], [0.5, 2.0]]]:
            with self.assertRaises(ValueError):
                trials.sweep(torch.tensor(table))
        with self.assertRaises(ValueError):
            trials.combine(torch.tensor([0, 0]), max_bytes=100)
        with self.assertRaises(ValueError):
            collect(x * float("nan"), p, y, g)
        with self.assertRaises(ValueError):
            Trials(x, x, x.bool()).sweep(torch.tensor([[1.0, 2.0]]), max_bytes=1)
