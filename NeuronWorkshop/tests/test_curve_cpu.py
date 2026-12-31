from importlib.util import find_spec
import unittest
import torch
from neuronkit.curves import Line
from neuronkit.curve_cpu import histogram


@unittest.skipUnless(find_spec("numba"), "optional Numba extra")
class Sweep(unittest.TestCase):
    def check(self, w, a, m, steps, groups=None, guards=None):
        options = dict(margin=m, steps=steps, group=groups, required=guards)
        x = w.scan(a, **options)
        hits, loss = histogram(w, a, **options)
        for i, j, k, z in x.segments():
            self.assertTrue((hits[i : j + 1] == k).all() and (loss[i : j + 1] == z).all())
        self.assertEqual(len(hits), steps + 1)

    def test_random(self):
        g = torch.Generator().manual_seed(1809)

        def r(*s):
            return torch.randn(*s, dtype=torch.double, generator=g)

        for n, c in [(1, 2), (73, 7), (500, 13)]:
            v = r(n).abs()
            u = r(n)
            q = torch.stack([u.square() + 0.0001, -u * v, v.square()], 1)
            t = Line(r(n, c), r(n, c), r(n, c), q, r(n).abs() + 0.5)
            flags = r(n, c) > 0
            flags[:, :2] = torch.tensor([False, True])
            group = torch.randint(0, n, (n,), generator=g) - 12
            self.check(t, flags, 0.2, 127, group, r(n) > 0.2)
            self.check(t, flags, 0.0, 1024, group)
            self.check(t, torch.arange(n) % c, 0.0, 7)

    def test_end_extremum(self):
        x = torch.tensor([[1.0, 0.0], [-1.0, 0.0]], dtype=torch.double)
        q = torch.tensor([[0.986**2 + 0.00001, -0.986, 1.0]] * 2, dtype=torch.double)
        p = Line(x, -0.011 * x, x * 0, q, x.new_ones(2))
        self.check(p, torch.zeros(2, dtype=torch.long), 0.0, 40)
        self.check(p, torch.zeros(2, dtype=torch.long), 0.0, 90)
        self.check(p, torch.zeros(2, dtype=torch.long), 0.0, 1)

    def test_ties_and_limits(self):
        v = torch.eye(2, dtype=torch.double)
        t = Line(v - v, v, v * -2, v.new_tensor([[1.0, 0.0, 0.0]] * 2), v[:, 0] + 1)
        self.check(t, torch.tensor([0, 1]), 0.0, 800)
        with self.assertRaises(ValueError):
            histogram(t, torch.arange(2), steps=10**9)
