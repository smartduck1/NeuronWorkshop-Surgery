import unittest
import torch
from torch import nn
from neuronkit.response import Response, channel
from neuronkit.tiles import TiledMLP


class Responses(unittest.TestCase):
    def setUp(self):
        self.x = torch.tensor([-3.0, -2.0, 1.0, 3.0, 4.0])
        self.y = torch.tensor(
            [
                [1.0, 3.0, -1.0, 3.0, 1.0],
                [-1.0, -2.0, -1.0, -1.0, -1.0],
                [1.0, 2.0, 3.0, 4.0, 5.0],
                [-2.0, 0.0, -2.0, -2.0, -3.0],
            ]
        ).T
        self.curve = Response(self.x, self.y)

    def test_recover_and_clip(self):
        y = self.curve.predict(self.x[:, None].repeat(1, 4))
        self.assertTrue(torch.equal(self.y, y.drive))
        self.assertTrue(torch.equal(self.y == 0, y.uncertain))
        values = torch.tensor([[-4.0, 5.0, 2.0, -2.0], [3.5, 4.0, -3.0, 1.0]])
        r = self.curve.predict(values)
        self.assertTrue(
            torch.equal(r.drive, torch.tensor([[1.0, -1.0, 3.5, 0.0], [2.0, -1.0, 1.0, -2.0]]))
        )
        self.assertEqual(r.uncertain.tolist(), [[True, True, False, True], [False] * 4])
        self.assertTrue(
            torch.equal(
                self.curve.predict(values, minimum=2.0, uncertainty=1.0).uncertain,
                (r.drive - 2).abs().le(1.0)
                | torch.tensor([[True, True, False, False], [False] * 4]),
            )
        )

    def test_nearest_component(self):
        a = self.curve.intervals(0.0)
        self.assertEqual(a.components.tolist(), [2, 0, 1, 1])
        self.assertEqual(a.lower.tolist(), [-3.0, -torch.inf, -3.0, -2.0])
        self.assertEqual(a.upper.tolist(), [0.25, torch.inf, 4.0, -2.0])
        b = self.curve.intervals(2.0)
        self.assertEqual((float(b.lower[0]), float(b.upper[0])), (1.5, 4.0))
        with self.assertRaises(ValueError):
            b.require()
        self.assertEqual(b.require(b.found)[0].tolist(), b.lower.tolist())
        with self.assertRaises(ValueError):
            b.require(torch.zeros_like(b.found))
        q = b.linear(torch.tensor([-2.0, 5.0, 0.0, 1.0]))
        self.assertEqual(q.lower.tolist(), [-2.0, -torch.inf, -torch.inf, -2.0])
        self.assertEqual(q.upper.tolist(), [-0.75, torch.inf, torch.inf, -2.0])
        self.assertEqual(q.found.tolist(), [True, False, False, True])

    def test_proportional(self):
        x = torch.rand(7, 14, dtype=torch.float64).cumsum(0) + torch.arange(7)[:, None]
        y = 2 * x - 3
        a = Response(x, y)
        self.assertLess(float(a.skipped().max()), 1.0e-12)
        v = torch.lerp(x[:3], x[-3:], 0.5)
        r = a.predict(v)
        torch.testing.assert_close(r.drive, 2 * v - 3)
        with torch.inference_mode():
            c = Response(x, y)
            self.assertTrue(torch.equal(c.predict(v).drive, r.drive))

    def test_random_nonmonotonic(self):
        g = torch.Generator().manual_seed(345)
        samples = torch.randn(7, 41, generator=g)
        v = Response(torch.arange(7.0).float(), samples)
        for ref in (0.0, 2.36, 4.0, 9.0):
            margin = 0.1
            bracket = v.intervals(ref, minimum=margin)
            t = torch.linspace(0, 6, 1201)[:, None].expand(-1, 41)
            z = v.predict(t).drive
            feasible = z >= margin
            dist = torch.where(feasible, (t - ref).abs(), torch.inf).min(0).values
            best = torch.maximum(bracket.lower - ref, ref - bracket.upper).clamp_min(0)
            self.assertTrue((best[bracket.found] <= dist[bracket.found] + 1.0e-5).all())
            span = (t >= bracket.lower) & (t <= bracket.upper) & bracket.found
            self.assertTrue((z[span] >= margin - 1.0e-6).all())

    def test_guards(self):
        for x in (self.x.flip(0), self.x * 0.0, self.x[1:], self.x + torch.inf):
            with self.assertRaises(ValueError):
                Response(x, self.y)
        with self.assertRaises(ValueError):
            self.curve.predict(torch.ones(4, 3))
        with self.assertRaises(ValueError):
            self.curve.predict(torch.ones(2, 4), uncertainty=-1.0)
        with self.assertRaises(ValueError):
            Response(self.x, self.y, max_bytes=128)
        with self.assertRaises(ValueError):
            Response(self.x[:2], self.y[:2]).skipped()
        self.x.fill_(1)
        self.y.fill_(0)
        self.assertTrue(self.curve.intervals(0.0).found.any())
        self.curve._x.add_(1.0)
        with self.assertRaises(ValueError):
            self.curve.predict(torch.ones(1, 4))


class Visits(unittest.TestCase):
    def test_values_and_visit(self):
        m = nn.Identity().eval()
        x = torch.randn(4, 3, 7)
        t = torch.tensor([0, 1, 2, 0])
        c = torch.tensor([0, 4, 0, 2])
        w = torch.tensor([0.1, 0.2, 0.3, 0.4], dtype=torch.float64)
        with channel(m, t, c, replacement=w, visit=1, expected=2) as log:
            self.assertIs(m(x), x)
            y = m(x)
        self.assertTrue(torch.equal(log["original"], x[torch.arange(4), t, c]))
        self.assertTrue(torch.equal(y[torch.arange(4), t, c], w.float()))
        self.assertEqual(int((y != x).sum()), 4)
        self.assertIs(m(x), x)
        with channel(m, t, 0) as obs:
            self.assertIs(m(x), x)
        self.assertTrue(torch.equal(obs["original"], x[torch.arange(4), t, 0]))

    def test_cleanup(self):
        m = nn.Identity().eval()
        t = torch.tensor([0])
        x = torch.ones(1, 1, 2).half()
        for idx, pos, v in ((1, 0, None), (0, 2, None), (0, 0, torch.tensor([1.0e8]))):
            with self.assertRaises(ValueError):
                with channel(m, t + idx, pos, replacement=v):
                    m(x)
            self.assertFalse(m._forward_hooks)
        with self.assertRaises(ValueError):
            with channel(m, t, 0):
                pass
        with self.assertRaises(ValueError):
            with channel(m, t, 0):
                m(x)
                m(x)
        with self.assertRaisesRegex(RuntimeError, "unwind"):
            with channel(m, t, 0):
                raise RuntimeError("unwind")
        self.assertFalse(m._forward_hooks)

    def test_shared_normalizer(self):
        # Original neuron points in x. The implant points in y.
        m = nn.Module()
        m.gate_proj = nn.Linear(2, 1, bias=False)
        m.up_proj = nn.Linear(2, 1, bias=False)
        m.down_proj = nn.Linear(1, 2, bias=False)
        m.gate_proj.weight.data.fill_(1.0)
        m.up_proj.weight.data.fill_(1.0)
        m.down_proj.weight.data.copy_(torch.tensor([[1.0], [0.0]]))
        m.act_fn = nn.Identity()
        m.suv_gate = m.suv_up = m.suv_scale = 1.0
        m.ffn_sub_norm = nn.LayerNorm(1, eps=1.0e-6)
        implant = TiledMLP(
            m.eval(),
            torch.zeros(1, 2),
            torch.zeros(1, 2),
            torch.tensor([[0.0], [1.0]]),
            torch.ones(1),
            torch.ones(1),
        )
        x = torch.tensor([[[1.0, 0.0]]])
        y = implant(x)
        with channel(implant.activity, torch.tensor([0]), 0, replacement=torch.tensor([1.0])):
            v = implant(x)
        torch.testing.assert_close(v, torch.ones_like(v) / (2.0 + 1.0e-6) ** 0.5)
        self.assertTrue(y[0, 0, 0] > v[0, 0, 0])
        self.assertTrue(torch.equal(y, implant(x)))
