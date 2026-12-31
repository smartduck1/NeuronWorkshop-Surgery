import unittest
from dataclasses import replace
from itertools import product
import importlib.util
import torch
from neuronkit.guarded_mix import design, solve


class JointMargin(unittest.TestCase):
    def make(self, k, seed=117, grid=4):
        gen = torch.Generator().manual_seed(seed)
        b = torch.rand((3, 12), generator=gen) + 1.5
        z = torch.randn((k, 12), generator=gen) * 0.3
        v = torch.randn((3, k, 12), generator=gen) * 0.035 + z + b[:, None, :]
        raw = torch.randn(k, generator=gen).half()
        return design(raw, raw + 0.01, b, z, v, maximum_loss=0.2, intervals=grid)

    def brute(self, t, w):
        best = None
        for steps in product(range(w.size(1)), repeat=len(w)):
            ix = torch.tensor(steps)
            value = t.evaluate(ix).flatten()
            if not (value >= t.lower).all():
                continue
            ratio = t.coordinates[torch.arange(len(w)), ix].tolist()
            key = (-float(value.min()), sum(ratio), steps)
            if best is None or key < best:
                best = key
        return best

    def test_oracle(self):
        for seed in range(7):
            t, w = self.make(3, seed)
            ref = self.brute(t, w)
            m = solve(t, w)
            self.assertTrue(m.certified)
            self.assertEqual((-m.floor, sum(m.strength.tolist()), tuple(m.selected.tolist())), ref)

    def test_endpoints(self):
        a = torch.tensor([1.0, 2.0]).half()
        p = torch.tensor([[1.0, -0.1], [-0.05, 1.0]])
        b = torch.tensor([[1.0, 1.0]])
        t, w = design(a, a + 0.005, b, p, b[:, None] + p, intervals=100)
        m = solve(t, w)
        self.assertTrue(m.certified)
        self.assertTrue(torch.equal(m.value, a + 0.005))
        self.assertLess(m.nodes, m.options)
        self.assertFalse(solve(t, w, nodes=1).certified)
        self.assertTrue((m.selected < 100).all())

    def test_bad(self):
        t, w = self.make(3)
        with self.assertRaises(ValueError):
            solve(t, w, max_bytes=100)
        with self.assertRaises(ValueError):
            solve(replace(t, active=~t.active), w)
        with self.assertRaises(ValueError):
            solve(t, w + 2.0)
        with self.assertRaises(ValueError):
            solve(t, w, nodes=0)
        with self.assertRaises(ValueError):
            t.evaluate(torch.tensor([3, 4, -3]))
        x = torch.ones(3)
        b = torch.ones((1, 12))
        y = torch.ones((3, 12))
        for z in [x, x * float("nan")]:
            with self.assertRaises(ValueError):
                design(x, z, b, y, y[None])
        for opts in [
            dict(penalty=-1.0),
            dict(intervals=0),
            dict(maximum_loss=2.0),
            dict(max_bytes=6),
        ]:
            with self.assertRaises(ValueError):
                design(x, x * 2.0, b, y, y[None], **opts)

    @unittest.skipUnless(importlib.util.find_spec("numba"), "optional compiler")
    def test_compiled(self):
        for k in (1, 2, 4):
            t, w = self.make(k, seed=233, grid=7)
            a = solve(t, w, compiled=True)
            b = solve(t, w, compiled=False)
            self.assertEqual(a.floor, b.floor)
            self.assertTrue(a.certified and torch.equal(a.value, b.value))
            self.assertEqual(a.nodes, b.nodes)
