import unittest
import importlib.util
import torch
from neuronkit.needle_index import Index
from neuronkit.needle import Finder


@unittest.skipUnless(importlib.util.find_spec("numba"), "optional compiler")
class Compiled(unittest.TestCase):
    def test_compare(self):
        for i in range(18):
            rng = torch.Generator().manual_seed(i)

            def z(a, b):
                return torch.randn(a, b, generator=rng).half()

            a, b, w = z(32, 23), z(32, 38), z(23, 38)
            margin = torch.rand(32, generator=rng).double()
            if i % 2:
                margin[4:6] = 0.0
            if i % 3 == 0:
                a[a < -0.4] = 0.0
            if i % 4 == 0:
                w[:] = 0.0
            f = Finder(w, a, b, margin)
            u = Index(f, chunk=(1, 7, 35)[i % 3], cache=3)
            for n in [1, 2, 4, 6]:
                t = [*range(n)]
                q = dict(
                    radius=(0.005, 0.1, 0.75, 0.055)[i % 4],
                    importance=[1.01 + v * 0.03 for v in t],
                    k=7,
                )
                A = f.rank(t, tile=96, **q)
                B = u.rank(t, **q)
                self.assertTrue(A.certified and B.certified)
                self.assertEqual(A.choices, B.choices)
                for item in B.choices:
                    self.assertTrue(bool((f.score(item) >= -margin).all()))

    def test_ties(self):
        a = torch.ones(9, 7, dtype=torch.float16)
        w = torch.zeros(7, 7).half()
        f = Finder(w, a, a, torch.ones(9))
        i = Index(f)
        self.assertEqual(i.rank([0], radius=0.3).choices, f.rank([0], radius=0.3).choices)
        self.assertFalse(i.rank([0], radius=0.3, max_cells=7).certified)
        for opts in [dict(max_bytes=20), dict(k=0), dict(importance=[])]:
            with self.assertRaises(ValueError):
                i.rank([0], radius=0.5, **opts)
        with self.assertRaises(ValueError):
            Index(f, max_bytes=20)
        with self.assertRaises(ValueError):
            Index(Finder(w, a.float(), a, torch.ones(9)))

    def test_extremes(self):
        labels = torch.ones(4, 3, dtype=torch.float16)
        labels[2] *= -1
        g = torch.tensor([0.1, 0.1, 1.0, 0.5])
        w = torch.tensor([[65504.0, -65504.0, -0.0], [0.0, 0.7, -0.3], [2**-24, 1.0, -1.0]]).half()
        f = Finder(w, labels, labels, g)
        index = Index(f)
        for r in [1.0e-9, 2.0**-24, 0.1, 500.0, 1.0e50]:
            self.assertEqual(index.rank([1], radius=r).choices, f.rank([1], radius=r).choices)

    def test_prune_guards(self):
        gen = torch.Generator().manual_seed(29)
        x = torch.randn(212, 19, generator=gen).half()
        y = torch.randn(212, 29, generator=gen).half()
        w = torch.randn(19, 29, generator=gen).half()
        x[31] *= 0.0
        for n in [0, 1, 2]:
            g = torch.ones(212, dtype=torch.float64) * 100.0
            if n:
                g[:20] = 0.1
            if n == 2:
                g[:1] = 0.0
            f = Finder(w, x, y, g)
            a = Index(f, chunk=3, radius_limit=0.34)
            self.assertLessEqual(a.guard_rows, 20)
            if n == 0:
                self.assertEqual(a.guard_rows, 0)
            for t in [[1], [3, 5], [10, 22, 33], [31]]:
                for limit in [0.015625, 0.34]:
                    b = a.rank(t, radius=limit)
                    r = f.rank(t, radius=limit, tile=65)
                    self.assertTrue(r.certified and b.certified)
                    self.assertEqual(b.choices, r.choices)
            with self.assertRaises(ValueError):
                a.rank([7], radius=0.34001)

    def test_bound_tie(self):
        x = torch.ones(5, 2, dtype=torch.float16)
        y = x.clone()
        y[0] *= -1.0
        f = Finder(torch.zeros(2, 2).half(), x, y, torch.full((5,), 0.5))
        z = Index(f, radius_limit=0.5)
        self.assertEqual(z.guard_rows, 5)
        r = z.rank([1], radius=0.5)
        self.assertEqual(r.choices[0].blocker, 0)
        self.assertEqual(r.choices, f.rank([1], radius=0.5).choices)

    def test_transpose_and_order(self):
        for i in range(10):
            g = torch.Generator().manual_seed(i)

            def x(p, q):
                return torch.randint(-4, 5, (p, q), generator=g).half() * 0.125

            f = Finder(x(15, 87), x(70, 15), x(70, 87), torch.rand(70, generator=g))
            engine = Index(f, radius_limit=0.1, chunk=4)
            for targets in [[20], [1, 2], [1, 3, 6], [12, 15, 35, 60]]:
                opts = dict(radius=0.06, importance=[2.0**r for r in range(len(targets))])
                value = engine.rank(targets, axis="source", **opts)
                full = f.rank(targets, tile=56, **opts)
                self.assertTrue(full.certified and value.certified)
                self.assertEqual(full.choices, value.choices)
        with self.assertRaises(ValueError):
            engine.rank([1], radius=0.03, axis="source", importance=[0.55])
        with self.assertRaises(AttributeError):
            engine.radius_limit = 0.3
