import unittest
from itertools import product
from dataclasses import replace
import torch
from neuronkit import environments as env, polarity


class Environments(unittest.TestCase):
    def setUp(self):
        rng = torch.Generator().manual_seed(7513)
        self.x = torch.randn(19, 8, generator=rng, dtype=torch.double)
        self.y = torch.arange(19) % 2 == 1
        self.x[self.y, 2] += 4.0
        self.w = torch.randn(17, 8, generator=rng, dtype=torch.double)
        self.f = [0.21 * torch.randn(n, 8, generator=rng, dtype=torch.double) for n in (3, 4, 5)]
        self.expanded = torch.cat([sum(parts, self.x) for parts in product(*self.f)])
        self.truth = self.y.repeat(60)

    def test_exact_witness(self):
        trial = env.expose(self.x, self.y, self.f, self.w, max_bytes=14000)
        self.assertEqual(trial.count, len(self.expanded))
        s = self.expanded @ self.w.T
        self.assertTrue(torch.allclose(s[self.truth].amin(0), trial.on))
        self.assertTrue(torch.allclose(s[~self.truth].amax(0), trial.off))
        for idx, v, target in [
            (trial.adjacent, trial.on, True),
            (trial.competing, trial.off, False),
        ]:
            self.assertTrue((self.y[idx[:, 0]] == target).all())
            w = sum(q[idx[:, j]] for j, q in enumerate([self.x, *self.f]))
            self.assertTrue(torch.allclose((w * self.w).sum(1), v))

    def test_bounded(self):
        a = env.fit(self.x, self.y, self.f, steps=140, rounds=12)
        self.assertTrue(env.verify(self.x, self.y, self.f, a))
        b = polarity.separate(self.expanded, self.truth, rounds=16, steps=120)
        self.assertTrue(
            a.lower > 0.0 and a.lower <= b.ceiling + 1.0e-7 and b.floor <= a.upper + 1.0e-7
        )
        self.assertLess(a.upper - a.lower, 0.01)
        with self.assertRaises(ValueError):
            env.verify(self.x, self.y, self.f, replace(a, upper=0.0))
        with self.assertRaises(ValueError):
            env.verify(self.x, self.y, self.f, replace(a, mass=-a.mass))
        with self.assertRaises(ValueError):
            env.verify(self.x, self.y, self.f, replace(a, cases=a.cases + 100))

    def test_rotates(self):
        x = torch.tensor([[1.0, 0.6], [-1.0, -0.6]])
        y = torch.tensor([True, False])
        f = [torch.tensor([[0.0, 0.0], [2.0, 0.0], [-2.0, 0.0]])]
        w = env.fit(x, y, f, storage=torch.float16)
        self.assertTrue(env.verify(x, y, f, w))
        self.assertAlmostEqual(w.upper, 1.2, places=5)
        self.assertAlmostEqual(w.lower, 1.2, places=5)
        self.assertAlmostEqual(float(w.direction[0]), 0.0, places=4)
        f.append(torch.tensor([[0.0, 0.6], [0.0, -0.6]]))
        v = env.fit(x, y, f)
        self.assertTrue(env.verify(x, y, f, v))
        self.assertLessEqual(v.upper, 0.0001)

    def test_guard(self):
        for args in [dict(max_bytes=1), dict(rounds=0), dict(tolerance=0.0), dict(add=True)]:
            with self.assertRaises(ValueError):
                env.fit(self.x, self.y, self.f, **args)
        for factors in [[], self.f + [self.x[:0]], self.f + [self.x * torch.inf]]:
            with self.assertRaises(ValueError):
                env.expose(self.x, self.y, factors, self.w)
        with self.assertRaises(ValueError):
            env.expose(self.x, self.y, self.f, self.w, max_bytes=16)
        with self.assertRaises(ValueError):
            env.expose(self.x, self.y, self.f, self.x.T)
