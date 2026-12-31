import math
import unittest
from dataclasses import replace
import numpy as np
import torch
from neuronkit.needle import Finder


def exhaustive(f, t, step, weights):
    w, a, b, g = f._w, f._a, f._b, f._g
    candidates = []
    ids = np.array(t)
    for r, c in np.ndindex(w.shape):
        h = a[:, r].astype("d") * b[:, c].astype("d")
        orient = np.sign(h[ids[0]])
        if (h[ids] * orient <= 0.0).any():
            continue
        # Binary rational inputs make exact finite enumeration feasible.
        values = np.arange(65536, dtype="uint16").view("e")
        values = values[np.isfinite(values)].astype("d")
        delta = values - w[r, c]
        keep = (delta * orient > 0.0) & (np.abs(delta) <= step)
        delta = delta[keep]
        keep = (h[:, None] * delta >= -g[:, None]).all(0)
        feasible = delta[keep]
        if not len(feasible):
            continue
        d = feasible[np.abs(feasible).argmax()]
        gain = (h[ids] * weights * d).min()
        candidates.append((-float(gain), r, c, float(w[r, c] + d)))
    return sorted(candidates)


class Ranked(unittest.TestCase):
    def make(self, n=12, o=9, c=11, seed=288):
        g = torch.Generator().manual_seed(seed)
        new = lambda *s: torch.randint(-7, 8, s, generator=g).half() / 8
        return new(o, c), new(n, o), new(n, c), new(n).abs().float() / 4

    def test_every_half(self):
        for m in range(1, 5):
            f = Finder(*self.make(7, 5, 6, 401 + m))
            t = list(range(m))
            importance = [2.0**i for i in t]
            r = f.rank(t, radius=0.5, k=6, tile=2, importance=importance)
            self.assertTrue(r.certified)
            ref = exhaustive(f, t, 0.5, importance)
            self.assertEqual([(-s.gain, s.row, s.column, s.value) for s in r.choices], ref[:6])
            for s in r.choices:
                z = f.score(s).numpy()
                self.assertTrue((z >= -f._g).all())
                self.assertEqual(s.gain, (z[t] * importance).min())

    def test_same_as_all(self):
        for typ in [torch.float16, torch.float32, torch.float64]:
            for seed in range(10):
                w, a, b, g = (x.to(typ) for x in self.make(11, 23, 37, seed=seed))
                g = g + 0.01
                f = Finder(w, a, b, g)
                t = [1, 9, 4][: 1 + seed % 3]
                q = f.rank(t, radius=0.035, k=9, tile=5)
                z = f.rank(t, radius=0.035, k=9, tile=2000)
                self.assertTrue(q.certified and z.certified)
                self.assertEqual(q.choices, z.choices)
                self.assertLessEqual(q.examined, q.aligned)
                for s in q.choices:
                    self.assertGreater(s.gain, 0.0)
                    self.assertLessEqual(abs(s.old - s.value), 0.035)
                    self.assertTrue((f.score(s) >= -g.double()).all())

    def test_stop_and_ties(self):
        x = torch.ones((2, 5))
        f = Finder(torch.zeros(5, 5), x, x, torch.zeros(2))
        r = f.rank([0, 1], radius=0.5, k=6, tile=2)
        self.assertEqual(r.examined, 25)
        self.assertEqual(
            [(s.row, s.column) for s in r.choices], [(0, i) for i in range(5)] + [(1, 0)]
        )
        q = f.rank([0], radius=0.5, max_cells=7, tile=3)
        self.assertFalse(q.certified)
        self.assertEqual(q.examined, 7)
        self.assertGreaterEqual(q.remaining, 0.5)
        a = f.rank([0], radius=0.5, max_nodes=2, tile=2)
        self.assertFalse(a.certified)
        self.assertEqual(a.remaining, 0.5)

    def test_mixed_and_blocked(self):
        x = torch.tensor([[1.0], [-1.0]])
        y = torch.ones(2, 3)
        f = Finder(torch.zeros(1, 3), x, y, torch.zeros(2))
        self.assertEqual(f.rank([0, 1], radius=1.0).aligned, 0)
        self.assertFalse(f.rank([0], radius=1.0).choices)
        g = Finder(torch.zeros(1, 3), x, y, torch.tensor([0.0, 0.25]))
        s = g.rank([0], radius=1.0).choices[0]
        self.assertEqual((s.value, s.blocker, s.limiter), (0.25, 1, 0))

    def test_snapshot(self):
        args = self.make()
        f = Finder(*args)
        w = args[0]
        self.assertTrue(f.matches(w))
        self.assertFalse(f.matches(w.float()))
        w.fill_(1.0)
        self.assertFalse(f.matches(w))
        a = f.rank([0], radius=0.03)
        self.assertTrue(a.certified)
        with self.assertRaises(ValueError):
            f.score(replace(a.choices[0], value=math.inf))
        with self.assertRaises(ValueError):
            f.score(replace(a.choices[0], old=8.0))

    def test_invalid(self):
        args = self.make()
        f = Finder(*args)
        for t in [[], [1, 1], [-1], [12], [True], torch.tensor([0])]:
            with self.assertRaises(ValueError):
                f.rank(t, radius=0.5)
        for knobs in [
            dict(importance=[0.0]),
            dict(importance=[True]),
            dict(max_bytes=20),
            dict(k=0),
            dict(max_nodes=False),
        ]:
            with self.assertRaises(ValueError):
                f.rank([0], radius=0.5, **knobs)
        for step in [0.0, -1.0, float("nan"), math.inf]:
            with self.assertRaises(ValueError):
                f.rank([0], radius=step)
        with self.assertRaises(ValueError):
            Finder(*args, max_bytes=20)
        for j in range(4):
            values = list(self.make())
            values[j][0] = float("nan")
            with self.assertRaises(ValueError):
                Finder(*values)
