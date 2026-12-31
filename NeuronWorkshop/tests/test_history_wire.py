import unittest
from types import SimpleNamespace

import torch
from torch import nn

from neuronkit.history_wire import History, Receptor, connect


def assembly():
    u = History(
        torch.eye(2),
        torch.eye(2),
        torch.tensor([[1.0], [-1.0]]),
        torch.tensor([[[1.0]], [[-1.0]]]),
        torch.tensor([0.1, 0.8, 0.1, 0.8, 0.2, 0.7, 30.0]),
    )
    r = Receptor(
        torch.diag(torch.tensor([1.0, 0.0])),
        torch.tensor([[2.0, 0.0]]),
        torch.tensor([0.1, 0.8, 0.1, 0.8, 1.0]),
    )
    return u, r


def data():
    # Event during write must not advance it. At time 3 a first transition
    # occurs. At time 5 the opposite cue overwrites. Silence at time 4.
    return torch.tensor(
        [
            [
                [0.0, 1.0, 0.0, 0.0],
                [0.0, 1.0, 1.0, 0.0],
                [0.0, 0.0, 0.0, 0.0],
                [0.0, 1.0, 0.0, 0.0],
                [1.0, 0.0, 0.0, 0.0],
                [0.0, 0.0, 0.0, 1.0],
                [0.0, 1.0, 0.0, 0.0],
            ]
        ]
    )


class Tiny(nn.Module):
    def __init__(self):
        super().__init__()
        self.o, self.a, self.b, self.c = [nn.Identity() for _ in range(4)]
        self.eval()

    def forward(self, x, cache=None, skip=False, bad=False):
        self.o(x[..., :2])
        self.a(x[..., 2:])
        y = self.b(torch.ones_like(x[..., :2]))
        if not skip:
            y = self.c(y)
        if cache is not None:
            cache.n += x.size(1)
        if bad:
            raise RuntimeError
        return SimpleNamespace(y=y, cache=cache)


class Cache:
    def __init__(self, n=0):
        self.n = n

    def get_seq_length(self):
        return self.n


class TestHistoryWire(unittest.TestCase):
    def test_state_and_projection(self):
        x = data()
        u, r = assembly()
        v = u(x[..., :2], x[..., 2:])
        target = torch.tensor([0.0, 1.0, 1.0, -1.0, -1.0, -1.0, 1.0])
        torch.testing.assert_close(v.flatten(), target)
        a = torch.ones(1, 7, 2, dtype=torch.float16)
        a[:, 4] = 0.0
        y = r(a, v)
        self.assertTrue(torch.equal(y[..., 1], a[..., 1]))
        self.assertEqual(y[0, :, 0].tolist(), [1.0, 2.0, 2.0, -2.0, 0.0, -2.0, 2.0])
        self.assertEqual(y.dtype, a.dtype)

    def test_cache_and_cleanup(self):
        u, r = assembly()
        m = Tiny()
        a = Cache()
        b = Cache(3)
        x = data()
        original = m(x).y
        with connect(m, m.o, m.a, u, [(m.b, r), (m.c, r)], binding="A") as table:
            expect = m(x).y
            self.assertFalse(torch.equal(expect, original))
            p = m(x[:, :3], cache=a).y
            table.select(a, torch.tensor([0, 0]), copy_to=b)
            q = m(x[:, 3:].repeat(2, 1, 1), cache=b).y
            w = m(x[:, 3:], cache=a).y
            self.assertTrue(torch.equal(q, w.repeat(2, 1, 1)))
            self.assertTrue(torch.equal(torch.cat([p, w], 1), expect))
            self.assertIn("a.history_edge.0.codes", m.state_dict())
        self.assertFalse(table._items)
        self.assertFalse(hasattr(m.a, "history_edge"))
        self.assertTrue(torch.equal(original, m(x).y))

    def test_failure_and_recovery(self):
        u, r = assembly()
        m = Tiny()
        a = Cache()
        with connect(m, m.o, m.a, u, [(m.c, r)], binding="A") as table:
            with self.assertRaises(ValueError):
                m(data(), skip=True)
            with self.assertRaises(RuntimeError):
                m(data(), cache=a, bad=True)
            self.assertFalse(table._items)
            with self.assertRaises(ValueError):
                m(data(), cache=a)
            self.assertEqual(m(data()).y[0, -1, 0].item(), 2.0)

    def test_malformed(self):
        u, r = assembly()
        m = Tiny()
        with self.assertRaises(ValueError):
            r(data(), torch.ones(1, 7, 1))
        with self.assertRaises(ValueError):
            u(data(), data())
        with self.assertRaises(ValueError):
            Receptor(2 * torch.eye(2), r.write, r.limits)
        with self.assertRaises(ValueError):
            Receptor(r.projection, 1 + r.write, r.limits)
        with self.assertRaises(ValueError):
            with connect(m, m.o, m.o, u, [(m.c, r)], binding="A"):
                pass
