import unittest
import importlib.util
import numpy as np
import torch
from neuronkit.support_series import solve, joint


class SeriesTests(unittest.TestCase):
    def test_folds(self):
        # The best individual direction differs across studies. A common
        # one is strictly worse. The shared third candidate beats both.
        a = np.array([[[3.0, 1.0, 2.0], [3.0, 1.0, 2.0]], [[0.0, 3.0, 2.0], [0.0, 3.0, 2.0]]])
        v = solve(a, limit=1)
        self.assertTrue(v.verify(a, prove=True))
        self.assertEqual([k for k in v.lower], [3.0, 3.0])
        self.assertEqual(v.entry(1).chosen, (1,))
        both = joint(a, limit=1)
        self.assertEqual(both.chosen, (2,))
        self.assertEqual(both.lower, 2.0)
        with self.assertRaises(ValueError):
            v.verify(a + 1.0)
        with self.assertRaises(ValueError):
            v.entry(-1)
        with self.assertRaises(ValueError):
            v.columns[1, 0] = 1

    def test_sparse(self):
        a = torch.eye(3).expand(17, 3, 3)
        sol = solve(a)
        self.assertTrue(sol.verify(a, prove=True))
        self.assertTrue((sol.lower == 1.0).all())
        self.assertTrue((sol.critical == 7).all())
        for bad in [a / 0.0, a[0], a[:, 0:0], torch.ones(1, 64, 1), a.long()]:
            with self.assertRaises(ValueError):
                solve(bad)
        with self.assertRaises(ValueError):
            solve(a, limit=4)
        with self.assertRaises(ValueError):
            solve(a, max_bytes=1)

    @unittest.skipUnless(importlib.util.find_spec("numba"), "optional CPU compiler unavailable")
    def test_fast(self):
        rng = np.random.default_rng(28241)
        for shape in ((2, 1, 1), (6, 4, 8), (2, 11, 17), (2, 63, 12)):
            a = rng.normal(size=shape)
            for b in (a, a.round(), a[:, :, :1]):
                for k in (1, 2, 3):
                    fast = solve(b, limit=k, engine="numba")
                    self.assertTrue(fast.verify(b, prove=True))
                    self.assertTrue(np.all(fast.lower == fast.upper))
                    test = solve(b, limit=k, engine="numba", max_nodes=1)
                    self.assertTrue(test.verify(b, prove=True))
