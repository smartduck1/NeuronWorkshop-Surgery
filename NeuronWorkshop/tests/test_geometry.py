import unittest
import torch
from torch import nn
from neuronkit.geometry import row_tiles, Shape, fixed, survey


class GeometryTest(unittest.TestCase):
    def test_row_independent(self):
        x = torch.arange(60.0).reshape(5, 3, 4)[::2]
        sizes = []

        def f(z):
            sizes.append(tuple(z.shape))
            return z[:, :2] * 2

        out = row_tiles(f, x, 4, features=2)
        self.assertEqual(sizes, [(4, 4)] * 3)
        self.assertTrue(torch.equal(out, x[..., :2] * 2))
        r = survey(lambda u: u[..., :2] * 2, x, [8, 9], features=2)
        self.assertEqual(r["layouts"][8]["maximum"], 0)
        self.assertEqual(r["repeat"]["cells"], 0)

    def test_scope_and_gradient(self):
        a = nn.Linear(8, 7).eval()
        b = nn.Linear(8, 8).eval()
        x = torch.randn(6, 3, 8, requires_grad=True)
        orig = a(x)
        prior = torch.autograd.grad(orig.sum(), x)[0]
        observed = []
        with a.register_forward_hook(lambda m, args, y: observed.append(tuple(y.shape))):
            with fixed({a: Shape(8), b: Shape(4, 40)}) as count:
                z = a(x)
                b(x)
                after = torch.autograd.grad(z.sum(), x)[0]
                torch.testing.assert_close(z, orig)
                torch.testing.assert_close(after, prior)
                with self.assertRaises(ValueError):
                    with fixed({a: Shape(4)}):
                        pass
        self.assertEqual(observed, [(6, 3, 7)])
        self.assertEqual(count[a], dict(calls=1, bypass=0, real=18, padded=6))
        self.assertEqual(count[b]["bypass"], 1)
        self.assertNotIn("forward", vars(a))
        self.assertNotIn("forward", vars(b))

    def test_reject(self):
        a = nn.Linear(2, 3).eval()
        with self.assertRaises(ValueError):
            with fixed({a: Shape(8, max_bytes=40)}):
                a(torch.ones(1, 2))
        self.assertNotIn("forward", vars(a))
        with self.assertRaises(ValueError):
            row_tiles(lambda x: x, torch.zeros(1, 2), 8, features=4)
        with self.assertRaises(ValueError):
            Shape(0)
        with self.assertRaises(ValueError):
            survey(a, torch.ones(1, 2), [8, 8], features=3)
        with self.assertRaises(ValueError):
            with fixed({a.train(): Shape(8)}):
                pass

    def test_diagnostic(self):
        a = torch.tensor([[0.2, 0.1], [0.1, 0.2]])

        def shape_dependent(z):
            return z if z.size(0) == len(a) else z.flip(-1)

        r = survey(shape_dependent, a, [1, 2, 3], features=2)
        self.assertEqual([k["choices"] for k in r["layouts"].values()], [2, 0, 2])

    def test_functional(self):
        from neuronkit.geometry import linear_calls

        f = nn.functional.linear
        h = torch.randn(3, 5, 8)
        w = torch.randn(4, 8)
        a = nn.Linear(8, 4)
        with linear_calls(lambda s, d: Shape(9) if d == 4 else None) as r:
            z = a(h)
            y = f(h, w)
            k = f(weight=w, input=h)
            q = f(h, w[:1])
        self.assertEqual(r, dict(calls=4, tiled=3, bypass=1, real=45, padded=9))
        torch.testing.assert_close(z, a(h))
        torch.testing.assert_close(y, f(h, w))
        torch.testing.assert_close(k, y)
        torch.testing.assert_close(q, f(h, w[:1]))
        with self.assertRaises(ValueError):
            with linear_calls(lambda s, d: True):
                a(h)

    def test_widths(self):
        from neuronkit.geometry import buckets, unbatch

        q = [[0, 2], [0, 0, 3, 0, 3], [4, 0], [1], [3, 2, 1, 0], [1] * 8]
        for n in (1, 4, 16):
            groups = buckets(q, width=n, pad=0, alignment=4, order=list(reversed(range(len(q)))))
            reads = []
            for g in groups:
                r = []
                for i, k in enumerate(g.original):
                    self.assertEqual(g.ids.size(1), 4 if len(q[k]) <= 4 else 8)
                    r.append(g.ids[i, g.mask[i] == 1].tolist())
                reads.append((g.original, r))
            self.assertEqual(unbatch(len(q), reads), q)
        for cfg in (dict(limit=6), dict(max_bytes=2), dict(order=[0] * 6)):
            with self.assertRaises(ValueError):
                list(buckets(q, width=8, pad=0, **cfg))
        with self.assertRaises(ValueError):
            unbatch(3, [([0, 1, 1], [1, 2, 3])])
        with self.assertRaises(ValueError):
            unbatch(4, [([0, 1], [1, 2])])
