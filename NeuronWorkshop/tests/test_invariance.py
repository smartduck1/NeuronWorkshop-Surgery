import unittest
import torch
from neuronkit.invariance import learn


class InvarianceTests(unittest.TestCase):
    @staticmethod
    def examples(n, d):
        g = torch.Generator().manual_seed(3748)
        labels = torch.arange(n) % 4
        a = torch.randn(n, d, generator=g, dtype=torch.float64)
        b = torch.randn(n, d, generator=g, dtype=torch.float64)
        return a, b, labels

    def test_generalized_eigenpair(self):
        for n, d in ((19, 4), (11, 96)):
            x, y, t = self.examples(n, d)
            q = learn(x, y, t, ridge=0.02)
            means = []
            res = []
            for k in torch.unique(t):
                u, v = x[t == k], y[t == k]
                means.append((u - v).mean(0))
                res.extend([(w - w.mean(0)) / (len(w) * 2) ** 0.5 for w in (u, v)])
            mat = torch.stack(means)
            rhs = torch.cat(res)
            s = mat.T @ mat / len(mat)
            v = rhs.T @ rhs / len(mat) + torch.eye(d, dtype=x.dtype) * 0.02
            w = q.weight.T
            torch.testing.assert_close(s @ w, (v @ w) * q.energy)
            torch.testing.assert_close(w.T @ v @ w, torch.eye(len(q.energy), dtype=x.dtype))
            self.assertTrue((q.energy[1:] <= q.energy[:-1]).all())
            self.assertEqual(len(q.energy), 4)
            c = torch.arange(12, dtype=x.dtype).view(3, 4)
            torch.testing.assert_close(q.project(x) @ c.T, x @ q.fold(c, dtype=x.dtype).T)
            self.assertLess(q.report["metric_error"], 1.0e-8)

    def test_duplicates_and_offsets(self):
        x, y, t = self.examples(19, 54)
        q = learn(x, y, t, rank=2)
        order = torch.cat([torch.arange(len(t)), torch.where(t == 2)[0]]).flip(0)
        z = learn(x[order] + 100.0, y[order] + 100.0, t[order] + 20, rank=2)
        for a, b in ((q.energy, z.energy), (q.weight.T @ q.weight, z.weight.T @ z.weight)):
            torch.testing.assert_close(a, b)
        self.assertEqual(z.report["solver"]["mode"], "dual")
        with self.assertRaises(ValueError):
            q.fold(torch.ones(1, 3))
        with self.assertRaises(ValueError):
            q.project(x[:, :2])

    def test_nuisance(self):
        a = torch.tensor([[3.0, 1.0], [-1.0, 1.0], [4.0, 1.0], [-2.0, 1.0]])
        b = a - 1.0
        group = torch.tensor([1, 1, 4, 4])
        q = learn(a, b, group, ridge=0.001)
        self.assertEqual(len(q.weight), 1)
        self.assertGreater(abs(float(q.weight[0, 1] / q.weight[0, 0])), 1000.0)
        with self.assertRaises(ValueError):
            learn(a, a, group)
        with self.assertRaises(ValueError):
            learn(a, b, group, max_bytes=100)
        with self.assertRaises(ValueError):
            learn(a, b, group, ridge=0)
        with self.assertRaises(ValueError):
            learn(a, b, torch.arange(4))
        with self.assertRaises(ValueError):
            learn(a / 0.0, b, group)
