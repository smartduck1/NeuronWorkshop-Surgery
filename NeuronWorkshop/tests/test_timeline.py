from unittest import TestCase
from types import SimpleNamespace
import torch
from neuronkit.example_order import align
from neuronkit.phase_fit import Timed
from neuronkit.cue_confidence import Agreement, shift


class TestOrder(TestCase):
    def test_mixed(self):
        g = torch.Generator().manual_seed(8211)
        for n in (56, 121, 83, 101):
            order = torch.randperm(5928, generator=g)
            vis = tuple(SimpleNamespace(state=z) for z in order.split(n))
            a = align(order, vis)
            result = a.merge([q[:, None] * 2 for q in a.parts()])
            self.assertTrue(torch.equal(result[:, 0], 2 * torch.arange(len(order))))
            with self.assertRaises(ValueError):
                a.merge(list(order.split(n + 1)))
            with self.assertRaises(ValueError):
                align(order, vis[:-1])
            with self.assertRaises(ValueError):
                align(order % 100, vis)
            a.order[0] += 1
            with self.assertRaises(ValueError):
                a.parts()

    def test_arbitrary(self):
        values = (torch.tensor([2, 3]), torch.tensor([0]), torch.tensor([5, 1, 4]))
        g = align(torch.cat(values), values, get=lambda a: a)
        self.assertTrue(torch.equal(g.merge(values), torch.arange(6)))
        with self.assertRaises(ValueError):
            g.merge([values[0].float(), *values[1:]])
        with self.assertRaises(ValueError):
            align(torch.cat(values), values, get=lambda a: a, max_bytes=10)


class TestConfidence(TestCase):
    def test_baseline(self):
        v = torch.randn(4, 8, 4)
        m = torch.eye(4)
        b = torch.arange(4).float() * 0.1
        levels = torch.tensor([[0.0, 0.5], [0.005, 0.045]])
        unit = Timed(m, b, levels)
        other = Agreement(m, b, levels, torch.tensor([0.0, 1.0]))
        self.assertTrue(torch.equal(unit(v), other(v)))
        x = v.clone()
        x[0, 0, 1] = float("nan")
        self.assertFalse(other(x)[0, 0].any())

    def test_interaction(self):
        w = torch.eye(4)
        b = torch.zeros(4)
        bands = torch.tensor([[1.0, 1.25], [0.0, 0.5]])
        param = torch.tensor([0.5, 1.0])
        net = Agreement(w, b, bands, param, normalize=False)
        a = torch.tensor(
            [[1.0, 0.5, 0.0, 1.0], [1.0, 0.0, 0.0, 0.0], [0.0, 0.0, 0.0, 2.0], [0.0, 4.0, 1.0, 1.0]]
        )
        score = shift(a[:, 3], a[:, :3], param)
        self.assertEqual(score.tolist(), [1.25, 0.5, 2.0, 1.5])
        self.assertEqual(
            net(a).tolist(), [[1.0, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, 1.0, 0.0]]
        )
        for bad in [[-1.0, 2.0], [0.5, 0.0], [1.0, float("inf")]]:
            with self.assertRaises(ValueError):
                Agreement(w, b, bands, torch.tensor(bad))
