import unittest
import torch
from torch import nn
from neuronkit.coincidence import Coincidence, Drive, Stream, connect, first, recenter, witness
from neuronkit.gqa import compile_group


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


def signals():
    x = torch.tensor([[[0.0, 2.0, 4.0], [1.0, 3.0, 5.0], [1.0, 4.0, 6.0], [0.5, 5.0, 7.0]]])
    c = torch.tensor([0.5, 0.0, 0.5, 0.0, 0.0, -0.5, 0.0, 0.5]).repeat(1, 4, 1)
    return x, c


class Tiny(nn.Module):
    def __init__(self):
        super().__init__()
        self.a, self.b, self.c = nn.Identity(), nn.Identity(), nn.Identity()
        self.eval()

    def forward(self, x, c, scenario=""):
        if scenario == "early":
            return self.c(x)
        u = self.a(x)
        w = self.b(c)
        if scenario == "omit":
            return u, w
        z = self.c(u[:, :, 1:])
        if scenario == "twice":
            self.c(z)
        if scenario == "abort":
            raise RuntimeError("abort")
        return w, z


def target(m):
    return Drive(m.c, torch.ones(2), 5.0)


class TestCoincidence(unittest.TestCase):
    def test_coincidence_and_antisymmetry(self):
        x, c = signals()
        u = unit()
        w, f, s = u(x, c)
        self.assertIsNone(s)
        torch.testing.assert_close(f.flatten(), torch.tensor([0.0, 1.0, 1.0, 0.5]))
        self.assertAlmostEqual(float(w.view(1, 4, 2, 4)[..., 2:].abs().max()), 0.0)
        masked = c.clone()
        masked[:, 1, -1] = 0.0
        masked[:, 2, 0] = 0.0
        z = Coincidence.restore(u.payload())(x, masked)[1]
        torch.testing.assert_close(z.flatten(), torch.tensor([0.0, 0.0, 0.0, 0.5]))
        neg = c.view(1, 4, 2, 4).clone()
        neg[..., :2].neg_()
        q, h, _ = u(x, neg.flatten(-2))
        torch.testing.assert_close(h, f)
        torch.testing.assert_close(q, -w)
        with self.assertRaises(ValueError):
            u(x, c[..., :6])
        with self.assertRaises(ValueError):
            Coincidence.restore({"weight": u.weight})

    def test_first_online(self):
        g = torch.Generator().manual_seed(11)
        p = torch.rand(5, 19, 1, generator=g, dtype=torch.double, requires_grad=True)
        whole, end = first(p)
        a, k = first(p[:, :9])
        b, h = first(p[:, 9:], k)
        torch.testing.assert_close(whole, torch.cat([a, b], 1))
        torch.testing.assert_close(end, h)
        torch.testing.assert_close(whole.sum(1) + end[:, 0], torch.ones_like(end[:, 0]))
        whole[:, 0].sum().backward()
        self.assertTrue((p.grad[:, 1:] == 0).all())
        with self.assertRaises(ValueError):
            first(p + 1.0)
        with self.assertRaises(ValueError):
            first(p, end + 1.0)

    def test_recenter(self):
        scale = torch.tensor([2.0, 3.0])
        out = torch.tensor([[[1.0, -3.0], [2.0, 4.0]]])
        a = recenter(out, torch.tensor([[[1.0], [0.0]]]), scale, 4.0) * scale
        self.assertEqual(a[0, 0].mean(), 4.0)
        self.assertEqual(a[0, 0, 1] - a[0, 0, 0], -11.0)
        self.assertEqual(a[0, 1].abs().max(), 0.0)

    def test_temporal_link_and_abort(self):
        x, c = signals()
        m = Tiny()
        before = m(x, c)
        u = unit()
        with connect(m, m.a, m.b, [target(m)], u, mode="prefill"):
            gold = m(x, c)
            torch.testing.assert_close(
                gold[1], torch.tensor([[[0.0, 0.0], [4.0, 6.0], [0.0, 0.0], [0.0, 0.0]]])
            )
            for fault in ("omit", "early", "twice"):
                with self.assertRaises(ValueError):
                    m(x, c, fault)
                torch.testing.assert_close(m(x, c), gold)
            with self.assertRaises(ValueError):
                m.b(c)
        stream = Stream()
        with connect(m, m.a, m.b, [target(m)], u, mode="stream", stream=stream):
            with self.assertRaises(RuntimeError):
                m(x, c, "abort")
            self.assertIsNone(stream.snapshot())
            a = m(x[:, :1], c[:, :1])
            b = m(x[:, 1:2], c[:, 1:2])
            d = m(x[:, 2:], c[:, 2:])
            for i in range(2):
                torch.testing.assert_close(torch.cat((a[i], b[i], d[i]), 1), gold[i])
            stream.select(torch.tensor([0, 0]))
            self.assertEqual(tuple(stream.snapshot().shape), (2, 1, 1))
            with self.assertRaises(ValueError):
                m(x, c)
            stream.reset()
            torch.testing.assert_close(m(x, c), gold)
        torch.testing.assert_close(m(x, c), before)

    def test_bank(self):
        key = torch.eye(6)[:, :2]
        val = torch.eye(6)[:, 2:4]
        a, t = torch.eye(6)[4:]
        bank = compile_group(
            key,
            val,
            a,
            t,
            val,
            head_dim=8,
            queries=5,
            sqk_scale=2.0,
            s_gate_scale=1.0,
            strength=40.0,
            amplitude=0.03,
        )
        v = witness(bank, a, 2, amplitude=0.03)
        self.assertEqual(int(v.gate_proj.count_nonzero()), 0)
        torch.testing.assert_close(v.q_proj.sum(0), 5 * a)
        torch.testing.assert_close(v.v_proj[:2], bank.v_proj[:2] * 2)
        torch.testing.assert_close(v.v_proj[2:4], key.T * 0.06)
        torch.testing.assert_close(bank.gate_proj[0], t)
        self.assertFalse(v.v_proj.data_ptr() == bank.v_proj.data_ptr())
        with self.assertRaises(ValueError):
            witness(v, a, 2, amplitude=0.03)
        with self.assertRaises(ValueError):
            witness(bank, t, 2, amplitude=0.03, max_bytes=1)
        with self.assertRaises(ValueError):
            witness(bank, t, 3, amplitude=0.03)
