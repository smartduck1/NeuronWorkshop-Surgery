import unittest
import importlib.util
from itertools import product
from dataclasses import replace
import numpy as np
import torch
from neuronkit.guarded_mix import design, solve, engine, _tree
from neuronkit.mix_guide import guided, _ceiling, _cut, compile_guided


class Guided(unittest.TestCase):
    def make(self, seed, points, dim, n):
        g = torch.Generator().manual_seed(seed)
        rnd = lambda *shape: torch.rand(*shape, generator=g, dtype=torch.float64)
        orig = rnd(dim).half()
        # Round some grid values to exactly the same stored strength.
        dif = orig + (0.002 + 0.1 * rnd(dim)).half()
        main = 0.1 + rnd(2, n)
        f = (rnd(dim, n) - 0.44) * 0.1
        actual = main[:, None] + f + (rnd(2, dim, n) - 0.5) * 0.02
        return design(orig, dif, main, f, actual, intervals=points)

    def test_random(self):
        for i in range(9):
            t, g = self.make(72161 + i, 6, 3, 9)
            best = None
            for q in product(range(g.size(1)), repeat=len(g)):
                p = t.evaluate(torch.tensor(q)).flatten()
                if bool((p < t.lower).any()):
                    continue
                key = (-float(p.min()), sum(float(t.coordinates[j, s]) for j, s in enumerate(q)), q)
                if best is None or key < best:
                    best = key
            x = solve(t, g, method="guided")
            self.assertEqual(x.method, "guided")
            self.assertTrue(x.certified)
            self.assertEqual((-x.floor, sum(x.strength.tolist()), tuple(x.selected.tolist())), best)

    def test_conflicting_rows(self):
        # Both constraints can pass in isolation, but their sum is
        # strictly negative at every point in the box.
        b = np.array([2.0, 3.0])
        u = np.array([[1.0, 2.0], [-1.0, -2.0]])
        h = _ceiling(b, u)
        lo = np.zeros(2)
        hi = np.ones(2)
        idx = np.arange(2)
        self.assertTrue(_cut(h, u, np.array([3.0, 2.25]), lo, hi, idx, np.ones(2)))
        self.assertFalse(_cut(h, u, np.array([3.0, 2.0]), lo, hi, idx, np.ones(2)))
        for p in [np.array([0.5, -0.5]), np.array([np.nan, 1.0]), np.zeros(2)]:
            self.assertFalse(_cut(h, u, np.array([3.0, 2.0]), lo, hi, idx, p))

    def test_budget(self):
        t, w = self.make(2, 41, 3, 14)
        self.assertEqual(engine("auto", False, 3, 42, 18)[0], "guided")
        self.assertEqual(engine("auto", False, 3, 15, 18)[0], "tree")
        with self.assertRaises(ValueError):
            solve(t, w, method="invalid")
        with self.assertRaises(ValueError):
            solve(replace(t, active=t.active.long()), w)
        for n in (1, 4, 14, 31):
            trial = solve(t, w, method="guided", nodes=n)
            self.assertLessEqual(trial.nodes, n)
            self.assertTrue(bool((trial.score.flatten() >= t.lower).all()))
            if n == 1:
                self.assertFalse(trial.certified)

    def test_cancellation(self):
        for e in (-970, -111, -20, 0, 47, 630):
            rng = np.random.default_rng(e + 1177)
            for _ in range(22):
                u = np.ldexp(rng.normal(size=(5, 4)), e)
                y = rng.random(4)
                x = np.ldexp(rng.normal(size=5), e)
                h = _ceiling(x, u)
                result = x.copy()
                for idx in range(4):
                    result += u[:, idx] * y[idx]
                self.assertFalse(_cut(h, u, result, y, y, np.arange(5), rng.random(5)))

    @unittest.skipUnless(importlib.util.find_spec("numba"), "optional fast path")
    def test_compiled(self):
        f = compile_guided()
        for i in range(66):
            t, g = self.make(2781 + i, 8 + i % 12, 1 + i % 4, 16)
            keep = t.active.numpy()
            args = (
                t.origin.numpy()[keep],
                t.changes.numpy()[keep],
                t.lower.numpy()[keep],
                t.coordinates.numpy(),
                100000,
            )
            p = f(*args)
            q = _tree(*args)
            self.assertEqual(p[3], 0)
            self.assertEqual(q[3], 0)
            self.assertTrue(np.array_equal(p[0], q[0]))
            self.assertEqual(p[1], q[1])
            if i % 8 == 0:
                slow = guided(*args)
                self.assertTrue(np.array_equal(p[0], slow[0]))
                self.assertEqual(p[1], slow[1])
