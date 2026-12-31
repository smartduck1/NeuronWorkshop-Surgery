import unittest
import torch
from torch import nn
from neuronkit.synapse import Gain, Target, connect, modulate, calibrate


class Net(nn.Module):
    def __init__(self):
        super().__init__()
        self.source, self.read, self.second = nn.Identity(), nn.Identity(), nn.Identity()
        self.eval()

    def forward(self, x, *, opt=None):
        if opt == "early":
            return self.read(x)
        y = self.source(x)
        if opt == "fail":
            raise RuntimeError("interrupt")
        if opt == "omit":
            return y
        if opt == "twice":
            self.read(y)
        return self.second(self.read(y))


class TestSynapse(unittest.TestCase):
    def test_explicit_and_link(self):
        m = Net()
        g = Gain(torch.ones(1, 1), 0.0, 1.0)
        x = torch.tensor([[[0.0, 2.0, 3.0], [0.5, 2.0, 3.0], [4.0, 2.0, 3.0]]], requires_grad=True)
        a = m(x)
        gt = torch.tensor([[[0.0, 0.0, 0.0], [0.5, 0.5, 0.75], [4.0, 2.0, 3.0]]])
        t = [Target(m.read, 1, 1), Target(m.second, 2, 1)]
        for before in (False, True):
            with connect(m, m.source, torch.tensor([0]), t, g, before=before):
                with self.assertRaises(RuntimeError):
                    m(x, opt="fail")
                torch.testing.assert_close(m(x), gt)
                for k in ("omit", "early", "twice"):
                    with self.assertRaises(ValueError):
                        m(x, opt=k)
                    torch.testing.assert_close(m(x), gt)
                with self.assertRaises(ValueError):
                    m.second(x)
                m(x)[0, 1, 1].backward()
                self.assertEqual(float(x.grad[0, 1, 0]), 2.0)
                x.grad.zero_()
            torch.testing.assert_close(m(x), a)
            self.assertEqual(len(m._forward_hooks), 0)
        explicit = modulate(x, g(x[:, :, :1]), 1, 2)
        torch.testing.assert_close(explicit, gt)
        self.assertTrue(torch.equal(m(x), x))

    def test_fit(self):
        a = torch.tensor([[0.0, 2.0], [1.0, 1.0], [-1.0, 1.0]])
        b = torch.tensor([[5.0, 0.0], [-1.0, 0.0]])
        g, info = calibrate(a, b, 1)
        self.assertTrue((g(a) == 1).all())
        self.assertTrue((g(b) == 0).all())
        h = Gain.restore(g.payload())
        torch.testing.assert_close(h(torch.cat([a, b])), g(torch.cat([a, b])))
        with self.assertRaises(ValueError):
            calibrate(a, b, 2, max_bytes=1)
        with self.assertRaises(ValueError):
            calibrate(a, a, 1)
        with self.assertRaises(ValueError):
            Gain.restore(g.payload() | {"bad": False})
        with self.assertRaises(ValueError):
            modulate(a, g(b), 0, 1)
        with self.assertRaises(ValueError):
            Gain(a, 1, 1)

    def test_bad_graph(self):
        m = Net()
        g = Gain(torch.ones(1, 1), 0.2, 0.9)
        with self.assertRaises(ValueError):
            with connect(m, m.source, torch.tensor([0]), [Target(m.source, 0, 1)], g):
                pass
        with self.assertRaises(ValueError):
            with connect(m, m.source, torch.tensor([2]), [Target(m.read, 0, 1)], g):
                m(torch.ones(1, 1))
        self.assertEqual(len(m._forward_hooks), 0)

    def test_cover_sparse(self):
        from neuronkit.synapse import cover

        # Rank-2 variance leaves 6 one-hot sources with exactly zero power.
        x = torch.diag(torch.linspace(0.1, 1.0, 8))
        y = torch.zeros(7, 8)
        with self.assertRaises(ValueError):
            calibrate(x, y, 2)
        g, d = cover(x, y, 2, steps=6, trials=3)
        self.assertEqual(d["count"], 21)
        self.assertTrue(torch.equal(g(x), torch.ones(8, 1)))
        self.assertTrue(torch.equal(g(y), torch.zeros(7, 1)))
        with self.assertRaises(ValueError):
            cover(x, x, 2, steps=3, trials=1)
        with self.assertRaises(ValueError):
            cover(y, x, 2)
        with self.assertRaises(ValueError):
            cover(x, y, 2, max_bytes=1)
