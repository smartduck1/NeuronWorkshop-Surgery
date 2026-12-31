import unittest
import torch
from torch import nn
from neuronkit.synctime import Timing, cue
from neuronkit.history_wire import History, connect
from neuronkit.contestants import scan


def phase():
    return Timing(
        torch.eye(2),
        torch.tensor([[0.0, 1.0], [0.0, 1.0]]),
        torch.tensor([0.2, 0.8, 0.1, 0.8, -8.0, -1.0, -40.0, 35.0, 1.0]),
    )


class Network(nn.Module):
    def __init__(self):
        super().__init__()
        self.a, self.b, self.c = nn.Identity(), nn.Identity(), nn.Identity()
        self.eval()

    def forward(self, q, fail=False):
        self.a(q)
        self.b(q)
        if fail:
            raise RuntimeError
        return self.c(torch.ones_like(q))


class TestCueFlow(unittest.TestCase):
    def test_gate(self):
        g = torch.tensor([[[1.0, -2.0], [1.0, 1.0], [1.0, 1.0], [1.0, -10.0]]])
        v = torch.tensor([[[1.0, 0.0], [0.0, 0.0], [1.0, 0.0], [0.0, 1.0]]])
        z = torch.tensor([[[1.0], [1.0], [0.0], [1.0]]])
        y = phase()(g, z, v)
        self.assertEqual(y[0].tolist(), [[35.0, -40.0], [-40.0, -40.0], [1.0, 1.0], [-40.0, -40.0]])

    def test_order(self):
        m = Network()
        x = torch.tensor([[[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]]])
        u = History(
            torch.eye(2),
            torch.eye(2),
            torch.tensor([[1.0], [-1.0]]),
            torch.tensor([[[1.0]], [[-1.0]]]),
            torch.tensor([0.1, 0.8, 0.1, 0.8, 0.2, 0.7, 30.0]),
        )
        old = m(x)
        with cue(m, m.a, phase()) as timer, connect(m, m.a, m.b, u, [(m.c, timer)], binding="tiny"):
            with self.assertRaises(RuntimeError):
                m(x, fail=True)
            self.assertEqual(m(x)[0].tolist(), [[1.0, 1.0], [35.0, -40.0], [-40.0, 35.0]])
        with self.assertRaises(ValueError):
            with cue(m, m.a, phase()) as timer:
                m(x)
        self.assertTrue(torch.equal(old, m(x)))

    def test_scan(self):
        g = torch.Generator().manual_seed(444)
        w = torch.randn(83, 11, generator=g).half()
        w[27] = w[4]
        a = torch.randn(9, 11, generator=g).double()
        gain = torch.arange(83, dtype=torch.float32) + 0.5
        p = torch.stack([torch.arange(9), torch.arange(9) + 5], 1)
        drop = torch.tensor([8, 13, 25])
        result = scan(w, a, p, gain=gain, omit=drop, count=8, chunk=3)
        ref = (a @ w.double().T) * gain
        best = ref.gather(1, p).amax(1)
        torch.testing.assert_close(result.strength, best)
        ref[:, drop] = -torch.inf
        ref.scatter_(1, p, -torch.inf)
        ranked = ref.argsort(1, descending=True)[:, :8]
        self.assertTrue(torch.equal(result.ids, ranked))
        torch.testing.assert_close(result.margins(), best - ref.amax(1))
        with self.assertRaises(ValueError):
            scan(w, a, p, max_bytes=512)
        with self.assertRaises(ValueError):
            scan(w, a, p, omit=torch.arange(80))

    def test_tie(self):
        y = scan(torch.ones(10, 2), torch.ones(2, 2), torch.tensor([4, 1]), count=4, chunk=1)
        self.assertEqual(y.ids.tolist(), [[0, 1, 2, 3], [0, 2, 3, 4]])
