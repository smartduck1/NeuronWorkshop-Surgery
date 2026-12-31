import unittest
import importlib.util
import numpy as np
import torch
from neuronkit.needle import Finder
from neuronkit.needle_index import Index
from neuronkit.needle_window import compile_window


@unittest.skipUnless(importlib.util.find_spec("numba"), "optional compiler")
class Windows(unittest.TestCase):
    def test_box(self):
        for seed in [0, 1, 2, 3, 4, 5]:
            rng = np.random.default_rng(831 + seed)

            def z(a, b):
                return torch.from_numpy(rng.normal(size=(a, b)).astype("e"))

            A, B, W = z(29, 33), z(29, 47), z(33, 47)
            g = torch.from_numpy(rng.uniform(0.01, 0.5, 29))
            if seed % 2:
                g[11] = 0.0
            f = Finder(W, A, B, g)
            u = Index(f, radius_limit=0.4)
            for n in [1, 2, 5]:
                t = list(range(n))
                w = compile_window(u, t, [0.01, 0.3], priorities=[(0.8, 1.2)] * n, k=5)
                for j in range(16):
                    imp = rng.uniform(0.8, 1.2, n).tolist()
                    r = 0.01 if j == 0 else 0.3 if j == 1 else float(rng.uniform(0.01, 0.3))
                    guess = w.rank(r, imp)
                    actual = u.rank(t, radius=r, k=5, importance=imp)
                    self.assertTrue(actual.certified)
                    self.assertEqual(guess, actual.choices)
                    if j == 3:
                        self.assertEqual(
                            guess, f.rank(t, radius=r, k=5, tile=512, importance=imp).choices
                        )
                self.assertLessEqual(w.retained, w.eligible)
                for a in [0.009, 0.301, float("nan")]:
                    with self.assertRaises(ValueError):
                        w.rank(a)
                with self.assertRaises(ValueError):
                    w.rank(0.2, [0.65] * n)

    def test_ties(self):
        a = torch.tensor([[1.0, 1.0], [-0.5, -0.5]])
        b = torch.ones((2, 5))
        f = Finder(torch.zeros(2, 5).half(), a.half(), b.half(), torch.tensor([0.0, 0.0625]))
        u = Index(f)
        w = compile_window(u, [0], (0.03125, 0.5))
        self.assertEqual(w.retained, 10)
        for h in [0.0625, 0.125, 0.25, 0.5]:
            self.assertEqual(w.rank(h), f.rank([0], radius=h).choices)
        for opts in [
            dict(max_bytes=100),
            dict(max_keep=9),
            dict(max_cells=1),
            dict(priorities=[(0.0, 0.2)]),
        ]:
            with self.assertRaises(ValueError):
                compile_window(u, [0], (0.03125, 0.5), **opts)
        z = compile_window(u, [0, 1], (0.03125, 0.5))
        self.assertEqual(z.rank(0.125), ())
        self.assertEqual(z.floor, 0.0)

    def test_slack(self):
        a = torch.tensor([[1.0], [3.0], [-5.0], [-3.0]]).half()
        b = torch.tensor([[1.0, 0.5, 1.75]] * 4).half()
        f = Finder(
            torch.zeros(1, 3).half(), a, b, torch.tensor([0.5, 0.5, 0.1, 0.15], dtype=torch.float64)
        )
        i = Index(f)
        q = compile_window(i, [0], (0.001, 0.2))
        for c in [0.02, 0.04, 0.1, 0.1 / 8.75, 0.2]:
            for r in [c, float(np.nextafter(c, 0.0))]:
                self.assertEqual(q.rank(r), f.rank([0], radius=r).choices)
