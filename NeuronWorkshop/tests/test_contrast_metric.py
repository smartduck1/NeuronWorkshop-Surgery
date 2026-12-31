import unittest
import torch
from neuronkit.contrast_metric import ContrastPenalty, competitors
from neuronkit.active_rank import repair


def design(x, q):
    return (q[:, :, None] * x[:, None, :]).flatten(1)


class ContrastTest(unittest.TestCase):
    def test_dense_reference(self):
        for n, c, d, p in ((17, 3, 7, 9), (8, 5, 4, 24), (35, 3, 2, 4)):
            g = torch.Generator().manual_seed(n + d)

            def sample(*s):
                return torch.randn(*s, dtype=torch.double, generator=g)

            x, q, u, a = sample(n, d), sample(n, c), sample(p, d), sample(p, c)
            for base in (None, sample(d, d)):
                l = None if base is None else torch.linalg.cholesky(base @ base.T + torch.eye(d))
                weights = sample(n).abs() + 0.2
                h = ContrastPenalty(x, q, weight=weights, metric=l)
                terms = design(x, q) * weights[:, None]
                U = design(u, a)
                op = terms.T @ terms
                if l is not None:
                    op += torch.kron(torch.eye(c), l @ l.T)
                else:
                    op += torch.eye(c * d)
                direct = torch.linalg.solve(op, U.T)
                k = h.kernel(u, a)
                torch.testing.assert_close(k.gram, U @ direct, rtol=1e-10, atol=1e-10)
                alpha = sample(p)
                torch.testing.assert_close(
                    k.recovery(alpha).flatten(), direct @ alpha, rtol=1e-10, atol=1e-10
                )
                self.assertTrue(torch.equal(h.kernel(u, a).gram, k.gram))

    def test_prevent(self):
        m = torch.zeros(2, 2, dtype=torch.double)
        x = torch.tensor([[1.0, 1.0]])
        a = torch.tensor([0])
        obs = torch.tensor([[1.0, 0.0]])
        signal = torch.tensor([[1.0, -1.0]])
        h = ContrastPenalty(obs, signal, weight=50.0)
        u = repair(x, m, a, 0.75, clearance=0.01)
        z = repair(x, m, a, 0.75, clearance=0.01, metric=h)
        self.assertIsNotNone(z.weight)
        self.assertGreater(float((signal.double() @ z.weight @ x.double().T).item()), 0.75)
        self.assertLess(z.weight[:, 0].norm(), u.weight[:, 0].norm() * 0.001)
        self.assertGreater(z.weight[:, 1].norm(), u.weight[:, 1].norm())
        with self.assertRaises(ValueError):
            repair(x, m[:, :1], a, 0.75, metric=h)

    def test_competitors(self):
        v = torch.tensor([[9.0, 8.0, 6.0], [8.0, 8.0, 5.0], [6.0, 7.0, 8.0], [6.0, 7.0, 4.0]])
        scale = torch.tensor([0.0, 0.0, -2.0])
        ids, q, g = competitors(v, scale, maximum=3)
        self.assertEqual(ids.tolist(), [2, 0, 1])
        self.assertEqual(q[:, 2].tolist(), [-2.0, 2.0, 2.0])
        self.assertEqual(g.tolist(), [1.0, 3.0, 3.0])
        ids, q, g = competitors(
            v, scale, maximum=4, include=torch.tensor([0, 1, 0, 1], dtype=torch.bool)
        )
        self.assertEqual(ids.tolist(), [1, 3])
        with self.assertRaises(ValueError):
            competitors(v, scale * 0, maximum=3)

    def test_mutation_and_rejection(self):
        x = torch.eye(2)
        c = ContrastPenalty(x, x)
        p = c.kernel(x, x)
        p.gram[0, 0] += 1
        with self.assertRaises(ValueError):
            p.recovery(torch.ones(2))
        x.zero_()
        self.assertTrue(
            torch.equal(
                c.kernel(torch.eye(2), torch.eye(2)).gram.diagonal().float(), torch.full((2,), 0.5)
            )
        )
        c._x.add_(2.0)
        with self.assertRaises(ValueError):
            c.kernel(x, x)
        with self.assertRaises(ValueError):
            ContrastPenalty(x, x)
        with self.assertRaises(ValueError):
            ContrastPenalty(torch.eye(2), torch.eye(2), weight=0)
        with self.assertRaises(ValueError):
            ContrastPenalty(torch.eye(2), torch.eye(2), max_bytes=55)
