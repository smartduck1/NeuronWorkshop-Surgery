from types import SimpleNamespace
import unittest

import torch
from torch import nn

from neuronkit.contraction import Bounded
from neuronkit.reentry import Return, connect, landing
from neuronkit.chord import Chord, Linked
from neuronkit.optic import Lens
from neuronkit.photorelay import Contrast


class Cache:
    length = 0

    def get_seq_length(self):
        return self.length


class Mini(nn.Module):
    def __init__(self, skip=True):
        super().__init__()
        sensor = Lens(torch.ones(1, 1, 1, 1), torch.zeros(1), torch.ones(1, 1))
        # Move right, delete everything. Deletion has no inverse.
        cell = Bounded(
            torch.stack([torch.eye(4).roll(1, 0), torch.zeros(4, 4)]), torch.ones(2, 1, 1)
        )
        detector = Chord(
            torch.eye(2), torch.tensor([[0.0, 1.0]]).repeat(2, 1), [[(0, 0)], [(1, 0)]]
        )
        self.eye = Linked(
            sensor,
            cell,
            Contrast(torch.eye(4)),
            detector,
            torch.ones(2),
            torch.tensor([0.5, 0.9, 1.0]),
            skip_idle=skip,
        )
        self.control = nn.Identity()
        self.out = nn.Linear(4, 4, bias=False)
        with torch.no_grad():
            self.out.weight.copy_(torch.eye(4))
        self.count = 2
        self.fail = False
        self.eval()

    def forward(self, x, *, cache=None):
        raw, cmd, late = x.split((6, 2, 1), -1)
        y, _ = self.eye(raw, cmd, torch.zeros(*x.shape[:2], 4))
        direct = self.out(y)
        if self.fail:
            raise RuntimeError("test failure")
        for i in range(self.count):
            self.control(late if i else torch.zeros_like(late))
        if cache is not None:
            cache.length += x.size(1)
        return SimpleNamespace(cache=cache, early=direct)


class TestReturn(unittest.TestCase):
    def make(self, skip=True):
        m = Mini(skip)
        read = Chord(torch.eye(1), torch.tensor([[0.0, 1.0]]), [[(0, 0)]])
        u = Return(m.eye, read, [1], radius=0.75)
        x = torch.zeros(4, 9, 9)
        x[:, 1, :6] = m.eye.encode(torch.eye(4).reshape(4, 1, 2, 2))
        x[:, 2, 7] = 1.0
        x[:, 3, 6] = 1.0
        x[:, 5, 8] = 1.0
        x[:, 7, 6] = 1.0
        return m, u, x

    def test_tied(self):
        m, u, x = self.make()
        self.assertIs(m.eye.motion.left, u.branch.left)
        original = m(x).early
        keys = set(m.state_dict())
        readings = []
        with (
            landing(m.out) as tap,
            connect(m, m.eye, m.out, m.control, u, binding="a", visit=2, calls=2),
            tap.register_forward_hook(lambda mod, args, y: readings.append(y.clone())),
        ):
            self.assertFalse(
                any(k.endswith("review_path.branch.cell.left") for k in m.state_dict())
            )
            early = m(x).early
            self.assertTrue(torch.equal(early, original))
            y = readings.pop()
            self.assertTrue(torch.equal(y[:, :5], original[:, :5]))
            self.assertTrue(torch.equal(y[:, 5], 0.75 * torch.eye(4).roll(1, 1)))
            self.assertTrue(torch.equal(y[:, 7], 0.75 * torch.eye(4).roll(2, 1)))
            with u.branch.review.register_forward_hook(lambda mod, args, z: z * 0):
                m(x)
            self.assertTrue(torch.equal(readings.pop(), original))
            with u.merge.register_forward_hook(lambda mod, args, z: z * 0):
                m(x)
            self.assertTrue(torch.equal(readings.pop(), original))
            # Interchange the retained latent only at the review position.
            seen = []

            def change(mod, args, value):
                seen.append(1)
                if len(seen) == 6:
                    return value.flip(0)

            with u.branch.alternative.register_forward_hook(change):
                m(x)
            self.assertTrue(torch.equal(readings.pop()[:, 5], y.flip(0)[:, 5]))
            m(x * 0)
            self.assertFalse(readings.pop().any())
        self.assertEqual(set(m.state_dict()), keys)
        self.assertFalse(hasattr(m.out, "review_path"))
        self.assertTrue(torch.equal(m(x).early, original))

    def test_order(self):
        m, u, x = self.make()
        with self.assertRaises(ValueError), connect(m, m.eye, m.out, m.control, u, binding="a"):
            pass
        keep = []
        with (
            landing(m.out) as tap,
            connect(m, m.eye, m.out, m.control, u, binding="b", calls=2),
            tap.register_forward_hook(lambda mod, args, z: keep.append(z)),
        ):
            self.assertTrue(torch.equal(m(x).early, keep.pop()))
            m.count = 1
            with self.assertRaises(ValueError):
                m(x)
            m.count = 2
            m.fail = True
            with self.assertRaises(RuntimeError):
                m(x)
            m.fail = False
            self.assertTrue(torch.equal(m(x).early, keep.pop()))

    def test_stream(self):
        # Mini has no early cache. Use its continuous mode for full
        # controls, then check the independent late path across chunks.
        m, u, x = self.make(False)
        keep = []
        with (
            landing(m.out) as tap,
            connect(m, m.eye, m.out, m.control, u, binding="x", visit=2, calls=2) as sessions,
            tap.register_forward_hook(lambda mod, args, z: keep.append(z)),
        ):
            m(x)
            full = keep.pop()
            cache = Cache()
            m(x[:, :4], cache=cache)
            order = torch.tensor([0, 3, 3, 2, 1])
            sessions.select(cache, order)
            m(x[order, 4:6], cache=cache)
            m(x[order, 6:], cache=cache)
            self.assertTrue(torch.equal(torch.cat(keep[1:], dim=1), full[order, 4:]))
            cache.length += 1
            with self.assertRaises(ValueError):
                m(x[order], cache=cache)
        with self.assertRaises(ValueError):
            sessions.current(cache)

    def test_fresh(self):
        m, u, x = self.make()
        x[:, 4, :6] = x[:, 1, :6]
        keep = []
        with (
            landing(m.out) as tap,
            connect(m, m.eye, m.out, m.control, u, binding="e", visit=2, calls=2),
            tap.register_forward_hook(lambda mod, args, z: keep.append(z)),
        ):
            self.assertTrue(torch.equal(m(x).early, keep.pop()))
            m.eye.motion.left = m.eye.motion.left.clone()
            with self.assertRaises(ValueError):
                m(x)
