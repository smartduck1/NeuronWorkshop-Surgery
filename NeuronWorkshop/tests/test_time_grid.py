import unittest
import torch
from neuronkit.time_grid import design
from neuronkit.paired_focus import Local, Joined
from neuronkit.continuity import Portrayal
from neuronkit.motion_check import Consistent
from neuronkit.bilateral import Transition
from neuronkit.impulse_pair import split


def circuit():
    l = torch.stack([torch.eye(12).roll(i, 0) for i in (1, -1, 3, -3)])
    return Consistent(Transition(l, torch.eye(3).repeat(4, 1, 1)))


class MatchedPhases(unittest.TestCase):
    def test_ceilings(self):
        x = torch.rand(2, 3, 9, 11, generator=torch.Generator().manual_seed(73))
        d = design(x, seed=8381, edge=24, stride=4, sizes=[3, 4])
        self.assertEqual(d.bank.shape, (32, 3, 24, 24))
        self.assertEqual(d.scene.shape, (128, 3))
        self.assertTrue(torch.equal(d.frames(0), d.frames(0, d.partner)))
        self.assertTrue(torch.equal(d.frames(1), d.frames(1, d.alternate)))
        self.assertTrue(torch.equal(d.frames(2), d.frames(0, d.alternate)))
        self.assertTrue(torch.equal(d.corners[:, 2] ^ 3, d.corners[d.partner, 2]))
        self.assertTrue(torch.equal(d.centers[:, 0] + d.offset, d.centers[:, 1]))
        self.assertTrue(torch.equal(d.centers[:, 1] + d.offset, d.centers[:, 2]))
        self.assertEqual(int(d.distinct.sum()), 16)
        self.assertEqual([r["maximum"] for r in d.ceiling().values()], [32, 72, 128])
        self.assertTrue(
            torch.equal(d.bank, design(x, seed=8381, edge=24, stride=4, sizes=[3, 4]).bank)
        )

    def test_reject(self):
        x = torch.rand(1, 1, 8, 8)
        for opts in (
            dict(max_bytes=1),
            dict(edge=41),
            dict(stride=33),
            dict(sizes=(None,)),
            dict(color=-1.0),
        ):
            with self.assertRaises(ValueError):
                design(x, seed=1, **opts)
        d = design(x, seed=3)
        with self.assertRaises(ValueError):
            d.frames(3)
        with self.assertRaises(ValueError):
            d.frames(0, torch.tensor([-1]))
        with self.assertRaises(ValueError):
            d.ceiling(max_bytes=1)

    def test_signed(self):
        m = circuit()
        before = torch.zeros(3, 12, 3)
        before[:, 2, 1] = 1.0
        after = torch.stack([before[0].roll(1, 0), before[1].roll(-1, 0), before[2]])
        s = split(before, after, motion=m)
        self.assertEqual(s.exit.shape, before.shape)
        self.assertEqual(s.locality[:, 0].tolist(), [1.0, 1.0, 0.0])
        self.assertTrue(torch.equal(s.exit[:2], before[:2]))
        self.assertTrue(torch.equal(s.entry[:2], after[:2]))
        self.assertTrue(torch.equal(s.entry - s.exit, after - before))
        votes = s.agreement(m.bank)
        self.assertEqual(
            votes.tolist(), [[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0], [0.0, 0.0, 0.0, 0.0]]
        )
        with self.assertRaises(ValueError):
            split(before, after, motion=m, noise=-1.0)
        with self.assertRaises(ValueError):
            split(before, after, motion=m, max_bytes=30)

    def test_combined(self):
        m = circuit()
        g = torch.Generator().manual_seed(89)
        a = torch.randn(16, 12, 3, generator=g)
        b = torch.randn(16, 12, 3, generator=g)
        b[:3] = a[:3]
        p = torch.arange(len(a)) % 4
        metrics = torch.eye(3).repeat(2, 1, 1)
        axes = Joined(metrics)
        result = axes(a, b, p, motion=m)
        self.assertEqual(result.shape, (len(a), 198))
        self.assertTrue(torch.isfinite(result).all())
        self.assertTrue(torch.equal(result[:, :96], Portrayal(metrics)(a, b, p, motion=m)))
        self.assertTrue(torch.equal(result[:, 96:], Local(metrics)(a, b, p, motion=m)))
        with self.assertRaises(ValueError):
            axes(a, b, p + 4, motion=m)
        with self.assertRaises(ValueError):
            axes(a, b, p, motion=m, max_bytes=48)
