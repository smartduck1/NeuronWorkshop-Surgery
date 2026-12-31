import unittest
import torch
from torch import nn
from types import SimpleNamespace

from neuronkit.anticipate import Anticipate
from neuronkit.motion_check import Consistent
from neuronkit.future_wire import Ahead, connect
from neuronkit.pursuit import plates
from neuronkit.bilateral import Transition
from neuronkit.surround import Residual
from neuronkit.chord import Chord, Linked
from neuronkit.optic import Lens
from neuronkit.photorelay import Contrast


def bank(n=6, k=1):
    return Transition(
        torch.stack([torch.eye(n).roll(d, 0) for d in (1, -1)]), torch.eye(k).repeat(2, 1, 1)
    )


class Cache:
    length = 0

    def get_seq_length(self):
        return self.length


class Stream(nn.Module):
    def __init__(self):
        super().__init__()
        lens = Lens(torch.ones(1, 1, 1, 1), torch.zeros(1), torch.ones(1, 1))
        decoder = Chord(torch.eye(2), torch.tensor([[0.0, 1.0]]).repeat(2, 1), [[(0, 0)], [(1, 0)]])
        self.camera = Linked(
            lens,
            bank(),
            Contrast(torch.eye(6)),
            decoder,
            torch.ones(2),
            torch.tensor([0.5, 0.9, 1.0]),
            scale=0.75,
            skip_idle=True,
        )
        self.fail = False
        self.empty = False
        self.eval()

    def forward(self, x, *, cache=None):
        n, t, d = x.shape
        if self.empty:
            return SimpleNamespace(cache=None)
        y, _ = self.camera(x, torch.zeros(n, t, 2), torch.zeros(n, t, 6))
        if self.fail:
            raise RuntimeError("injected")
        if cache is not None:
            cache.length += t
        return SimpleNamespace(data=y, cache=cache)


class Motion(unittest.TestCase):
    def test_latent(self):
        g = torch.Generator().manual_seed(42)
        x = torch.randn((10, 6, 7), generator=g)
        b = bank(k=7)
        m = Anticipate(b, fit=(0.5, 0.99))
        y = x.roll(1, 1)
        nxt = m(x, y)
        torch.testing.assert_close(nxt, y.roll(1, 1))
        torch.testing.assert_close(m(y, x), x.roll(-1, 1))
        self.assertTrue(torch.equal(m(x, x), x))
        self.assertFalse(m(torch.zeros_like(x), torch.zeros_like(y)).any())
        self.assertTrue(torch.equal(m.choose(torch.tensor([[0.2, 0.9, 0.9]])), torch.zeros(1, 2)))

    def test_background(self):
        x = torch.eye(6)[:, :, None]
        y = x.roll(1, 1)
        noise = torch.arange(6.0)[:, None, None] * 3.0
        filt = Residual(torch.ones(1, 6) / 6**0.5)
        m = Consistent(bank(), contrast=filt)
        torch.testing.assert_close(m(x + noise, y + noise), y.roll(1, 1) + noise)
        # Large unmodeled scene cut. The centered appearances alone agree.
        self.assertTrue(m.choose(m.compare(x + 20.0, y - 20.0)).all(-1).logical_not().all())
        self.assertEqual(m.choose(m.compare(x + 20.0, y - 20.0)).sum(), 6.0)
        self.assertTrue(torch.equal(m(x + 20.0, y - 20.0), y - 20.0))
        self.assertTrue(torch.equal(m(x, y.roll(-1, 1)), x))

    def test_bound_and_silence(self):
        x = torch.eye(6)[:, :, None]
        m = Anticipate(bank(), factor=1.0)
        rates = torch.tensor([[1.0, 0.0]]).repeat(6, 1)
        y = x.roll(3, 1)
        out = m.project(x, y, rates)
        self.assertLessEqual(float(out.norm(dim=(-1, -2)).max()), 1.000001)
        off = torch.zeros_like(rates)
        self.assertTrue(torch.equal(m.project(x, y, off), y))
        out = m.project(x, x.roll(1, 1), rates * 0.25)
        torch.testing.assert_close(out, 0.75 * x.roll(1, 1) + 0.25 * x.roll(2, 1))
        u = Consistent(bank(), agreement=(0.3, 0.8), global_fit=(0.8, 0.9), local_limit=(0.2, 0.5))
        with u.accepted.register_forward_hook(lambda mod, args, p: p * 0.0):
            self.assertTrue(torch.equal(u(x, x.roll(1, 1)), x.roll(1, 1)))

    def test_protection(self):
        m = Anticipate(bank())
        x = torch.ones(2, 6, 1)
        for v in [x[:1], x.half(), x.transpose(1, 2), None]:
            with self.assertRaises(ValueError):
                m(x, v)
        with self.assertRaises(ValueError):
            m(x, x, max_bytes=1)
        with self.assertRaises(ValueError):
            Anticipate(bank(), fit=(1.0, 1.0))
        with self.assertRaises(ValueError):
            Anticipate(bank(), factor=5.0)
        with self.assertRaises(ValueError):
            Consistent(bank(), local_limit=(-1.0, 1.0))

    def test_clips(self):
        x = torch.rand(5, 3, 31, 31)
        d = torch.tensor([[0, 10], [10, 0], [10, 10], [-10, 0], [0, -10]])
        for edge in (65, 66):
            t = plates(x, d, seed=62, edge=edge, sizes=(7, 12))
            self.assertTrue(torch.equal(t.present[::2], t.present[1::2]))
            self.assertTrue(torch.equal(t.future[::2], t.past[1::2]))
            label = t.location(edge)
            self.assertTrue((label[::2][d != 0] != label[1::2][d != 0]).all())
            self.assertTrue((t.offset[::2] == d).all())
            self.assertTrue(
                torch.equal(plates(x, d, seed=62, edge=edge, sizes=(7, 12)).size, t.size)
            )
        with self.assertRaises(ValueError):
            plates(x, d * 0, seed=1)
        with self.assertRaises(ValueError):
            plates(x, d, seed=1, max_bytes=1)
        with self.assertRaises(ValueError):
            plates(x, d + 100, seed=1)


class Connection(unittest.TestCase):
    def setup_case(self):
        m = Stream()
        v = Ahead(Consistent(bank()), batch=2)
        x = torch.eye(6)
        seq = torch.stack([x, x.roll(1, 1), x.roll(2, 1), x.roll(3, 1)], 1)
        data = torch.cat([seq * 0.75, torch.ones(len(seq), 4, 2)], -1)
        return m, v, data, seq

    def test_pair_causality(self):
        m, v, x, seq = self.setup_case()
        old = m(x).data
        keys = set(m.state_dict())
        with connect(m, m.camera, v, binding="motion"):
            y = m(x).data
            truth = torch.cat([seq[:, :1], seq[:, 1:].roll(1, 2)], 1)
            self.assertTrue(torch.equal(y, truth))
            self.assertTrue(torch.equal(m(x[:, :2]).data, y[:, :2]))
            self.assertTrue(torch.equal(m(x[:, :1]).data, old[:, :1]))
            # Drop the middle pilot. A later camera must begin a new pair.
            altered = x.clone()
            altered[:, 1, -2:] = 0.0
            out = m(altered).data
            self.assertTrue(torch.equal(out[:, 2], seq[:, 2]))
            self.assertTrue(torch.equal(out[:, 3], truth[:, 3]))
            with v.mechanism.accepted.register_forward_hook(lambda mod, args, value: value * 0):
                self.assertTrue(torch.equal(m(x).data, old))
            self.assertTrue(any("future_path" in k for k in m.state_dict()))
        self.assertEqual(keys, set(m.state_dict()))
        self.assertTrue(torch.equal(m(x).data, old))

    def test_chunks_and_forks(self):
        m, v, x, _ = self.setup_case()
        c = Cache()
        with connect(m, m.camera, v, binding="motion") as records:
            y = m(x).data
            z = torch.cat([m(w, cache=c).data for w in x.split([1, 2, 1], 1)], 1)
            self.assertTrue(torch.equal(y, z))
            self.assertTrue(torch.equal(records.current(c).level, x[:, -1:]))
            d = Cache()
            order = torch.tensor([4, 2, 3, 2])
            d.length = c.length
            records.select(c, order, copy_to=d)
            result = m(x[order, 2:3], cache=d).data
            self.assertTrue(torch.equal(result, x[order, 1:2, :6] / 0.75))
            c.length += 1
            with self.assertRaises(ValueError):
                m(x[:, :1], cache=c)
            self.assertTrue(torch.equal(m(x).data, y))
            self.assertEqual(len(records.current(d).level), 4)
        with self.assertRaises(ValueError):
            records.current(c)

    def test_failure_cleanup(self):
        m, v, x, _ = self.setup_case()
        with connect(m, m.camera, v, binding="motion"):
            m.fail = True
            with self.assertRaises(RuntimeError):
                m(x)
            m.fail = False
            m.empty = True
            with self.assertRaises(ValueError):
                m(x)
            m.empty = False
            self.assertTrue(torch.isfinite(m(x).data).all())
            with self.assertRaises(ValueError):
                with connect(m, m.camera, v, binding="twice"):
                    pass
        self.assertFalse(hasattr(m.camera, "future_path"))

    def test_budget(self):
        m, v, x, _ = self.setup_case()
        a = Ahead(v.mechanism, max_bytes=5)
        with self.assertRaises(ValueError):
            a(x, sensor=m.camera)
        with self.assertRaises(ValueError):
            v(x, sensor=m.camera, previous=x[1:, :1])
        with self.assertRaises(ValueError):
            with connect(m, m.camera, v, binding=""):
                pass
        z = torch.zeros_like(x)
        self.assertTrue(torch.equal(v(z, sensor=m.camera)[0], z))


if __name__ == "__main__":
    unittest.main()
