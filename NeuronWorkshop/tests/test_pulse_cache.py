import unittest
from types import SimpleNamespace

import torch
from torch import nn

from neuronkit.coincidence import Stream, connect
from neuronkit.pulse_cache import track
from neuronkit.coincidence import Coincidence, Drive


def target(m):
    return Drive(m.c, torch.ones(2), 5.0)


def signals():
    x = torch.tensor([[[0.0, 2.0, 4.0], [1.0, 3.0, 5.0], [1.0, 4.0, 6.0], [0.5, 5.0, 7.0]]])
    c = torch.tensor([0.5, 0.0, 0.5, 0.0, 0.0, -0.5, 0.0, 0.5]).repeat(1, 4, 1)
    return x, c


def unit():
    return Coincidence(
        torch.tensor([1.0, 0.0, 0.0]),
        0.0,
        (0.0, 1.0),
        (0.5, 1.0),
        roles=2,
        head_dim=4,
        queries=2,
        amplitude=0.5,
    )


class Cache:
    def __init__(self, n=0):
        self.n = n

    def get_seq_length(self):
        return self.n


class Tiny(nn.Module):
    def __init__(self):
        super().__init__()
        self.a, self.b, self.c = nn.Identity(), nn.Identity(), nn.Identity()
        self.eval()

    def forward(self, x, cache=None, bad=False):
        y = self.a(x)
        z = self.b(signals()[1][:, : x.size(1)].expand(len(x), -1, -1))
        out = self.c(y[..., 1:])
        if cache is not None:
            cache.n += x.size(1)
        if bad:
            raise RuntimeError("failure")
        return SimpleNamespace(cache=cache, features=z, gate=out)


class TestPulseCache(unittest.TestCase):
    def test_branches_and_reorder(self):
        m = Tiny()
        s = Stream()
        a, b, d = Cache(), Cache(), Cache(2)
        x = signals()[0]
        with (
            connect(m, m.a, m.b, [target(m)], unit(), mode="stream", stream=s),
            track(m, s) as table,
        ):
            complete = m(x).gate
            a0 = m(x[:, :2], cache=a)
            b0 = m(x[:, :1], cache=b)
            self.assertIsNone(s.snapshot())
            table.select(a, torch.tensor([0, 0]), copy_to=d)
            with self.assertRaises(ValueError):
                table.select(b, torch.tensor([1]))
            with self.assertRaises(ValueError):
                table.select(b, torch.tensor([0]), max_bytes=0)
            b1 = m(x[:, 1:], cache=b)
            a1 = m(x[:, 2:], cache=a)
            d1 = m(x[:, 2:].repeat(2, 1, 1), cache=d)
            self.assertTrue(torch.equal(torch.cat([a0.gate, a1.gate], 1), complete))
            self.assertTrue(torch.equal(torch.cat([b0.gate, b1.gate], 1), complete))
            self.assertFalse(d1.gate.any())
            a.n += 1
            with self.assertRaises(ValueError):
                m(x, cache=a)
            self.assertTrue(torch.equal(m(x).gate, complete))
        self.assertIsNone(s.snapshot())
        self.assertFalse(table._items)

    def test_failure(self):
        m = Tiny()
        s = Stream()
        x = signals()[0]
        k = Cache()
        with (
            connect(m, m.a, m.b, [target(m)], unit(), mode="stream", stream=s),
            track(m, s) as table,
        ):
            with self.assertRaises(RuntimeError):
                m(x, cache=k, bad=True)
            self.assertFalse(table._items)
            with self.assertRaises(ValueError):
                m(x, cache=k)
            k.n = 0
            y = m(x, cache=k)
            self.assertEqual(len(table._items), 1)
            del y, k
            import gc

            gc.collect()
            self.assertFalse(table._items)

    def test_order(self):
        with self.assertRaises(ValueError):
            m = Tiny()
            s = Stream()
            with track(m, s), connect(m, m.a, m.b, [target(m)], unit(), mode="stream", stream=s):
                m(signals()[0])
