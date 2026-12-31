import unittest
import torch
from torch.nn import functional as F

from neuronkit.transmit import Transmission
from neuronkit.stress_bank import Battery


class TestStressBank(unittest.TestCase):
    def test_exact_submatrix(self):
        g = torch.Generator().manual_seed(9123)

        def rand(*args):
            return torch.randn(*args, generator=g)

        x, z, p, f, r, R, B = (
            rand(32, 20),
            rand(32, 20),
            rand(32).abs(),
            rand(32, 1),
            rand(20),
            rand(20, 9),
            rand(20, 4),
        )
        t = Transmission(x, z, p, f, r, R, B)
        labels = torch.eye(9, dtype=torch.bool)[:6]
        subsets = torch.rand((32, 6), generator=g) > 0.15
        off = rand(32, 9)
        other = rand(32, 3)
        b = Battery(t, labels, permitted=subsets, offset=off, rivals=other)
        cols = rand(4, 6)
        full = b.check(cols)
        i = subsets.nonzero()[::2]
        selected, y, settings = b.trial(i)
        ids, choice = i.T
        actual = Transmission(x[ids], z[ids], p[ids], f[ids] * F.one_hot(choice, 6), r, R, B)
        before = actual.scores(cols)
        torch.testing.assert_close(before, selected.scores(cols))
        torch.testing.assert_close(b.expand(cols), actual.columns(cols))
        values = torch.cat([before + settings["offset"], settings["rivals"]], dim=1)
        targets = F.pad(y, (0, 3))
        diff = values.masked_fill(~targets, -torch.inf).amax(1) - values.masked_fill(
            targets, -torch.inf
        ).amax(1)
        torch.testing.assert_close(diff, full.margin[ids, choice])
        with self.assertRaises(ValueError):
            b.trial((~subsets).nonzero())
        with self.assertRaises(ValueError):
            b.search(minimum=1.0, initial=cols, cap=0.1)

    def test_solve(self):
        g = torch.Generator().manual_seed(47)
        x = torch.randn(40, 4, generator=g) * 0.1
        z = torch.randn(40, 4, generator=g) * 0.04
        p = torch.ones(40)
        t = Transmission(x, z, p, p[:, None], torch.ones(4), torch.eye(4), torch.eye(4))
        b = Battery(t, torch.eye(4, dtype=torch.bool))
        ans = b.search(minimum=0.2, add=8, rounds=5, steps=72, step=0.35, cost=0.0001, cap=3.0)
        self.assertIsNotNone(ans.coefficients)
        report = b.check(ans.coefficients).summary(0.2)
        self.assertEqual(report["cases"], 160)
        self.assertEqual(report["weak"], 0)
        self.assertIsNone(b.search(minimum=3.0, rounds=1, steps=2).coefficients)
        with self.assertRaises(ValueError):
            b.check(torch.ones(4, 1))
        with self.assertRaises(ValueError):
            b.search(minimum=1.0, initial=0)
