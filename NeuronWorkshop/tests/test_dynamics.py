from __future__ import annotations
import unittest
import torch
from neuronkit.dynamics import compile_transition, transport, compile_pairs


class Dynamics(unittest.TestCase):
    def setUp(self):
        self.seed = torch.Generator().manual_seed(92251)
        # Start states are a tetrahedron in an unfamiliar orientation.
        z = torch.randn(4, 3, dtype=torch.double, generator=self.seed)
        y = torch.linalg.qr(z - z.mean(0)).Q
        self.s = y.repeat(2, 1).float()
        self.a = torch.arange(2).repeat_interleave(4)
        self.m = torch.linalg.qr(torch.randn(2, 3, 3, generator=self.seed)).Q
        self.f = torch.bmm(self.s[:, None], self.m[self.a])[:, 0]
        truth = torch.cat([self.s, torch.nn.functional.one_hot(self.a, 2).float()], 1)
        self.h = torch.cat([truth, torch.ones(8, 1)], 1)
        self.event = torch.tensor([[0.0, 0.0, 0.0, 0.0, 0.0, 24.0]]).T

    def fit(self, idx, **opts):
        return compile_transition(
            self.h[idx], self.s[idx], self.a[idx], self.f[idx], self.event, ridge=1e-5, **opts
        )

    def test_unseen(self):
        for omit in range(8):
            idx = torch.arange(8) != omit
            for constraint in (True, False):
                t = self.fit(idx, orthogonal=constraint)
                self.assertEqual(t.operators.ranks, (3, 3))
                self.assertEqual(t.gate.shape, (6, 12))
                v = t.project(self.h, dtype=torch.float16)
                torch.testing.assert_close(v, self.f, atol=0.002, rtol=0.002)
                g, u, d = t.rows(torch.eye(3), dtype=torch.float16)
                a, b = t.components(self.h)
                torch.testing.assert_close(t.operators.maps.float(), self.m, rtol=1e-5, atol=1e-5)
                torch.testing.assert_close(a, self.s, rtol=1e-4, atol=1e-4)
                self.assertTrue(torch.equal(b.argmax(1), self.a))
                torch.testing.assert_close(
                    (torch.nn.functional.silu(self.h @ g.float().T) * (self.h @ u.float().T))
                    @ d.float().T,
                    v,
                )
                neg = self.h.clone()
                neg[:, -1] = -1
                self.assertLess(float(t.project(neg).abs().max()), 1.0e-6)

    def test_rectangular(self):
        goal = torch.cat([self.f, self.f], 1)
        w = torch.linspace(0.1, 2.0, len(self.h))
        a = transport(self.s, self.a, goal, weight=w)
        self.assertEqual(a.maps.shape, (2, 3, 6))
        torch.testing.assert_close(a.maps.float(), self.m.repeat(1, 1, 2))
        with self.assertRaises(ValueError):
            transport(self.s, self.a, goal, orthogonal=True)
        with self.assertRaises(ValueError):
            transport(self.s, self.a, goal, weight=w * 0)
        with self.assertRaises(ValueError):
            transport(self.s, self.a, goal, weight=w[1:])

    def test_invalid(self):
        with self.assertRaisesRegex(ValueError, "span"):
            self.fit(slice(2, None))
        with self.assertRaises(ValueError):
            self.fit(slice(None), max_rows=11)
        with self.assertRaises(ValueError):
            transport(self.s, self.a + 1, self.f)
        with self.assertRaises(ValueError):
            transport(self.s, self.a.long(), self.f * float("nan"))
        with self.assertRaisesRegex(ValueError, "ambiguous"):
            transport(self.s, self.a, self.f * 0, orthogonal=True)
        t = self.fit(slice(None), weight=torch.ones(8))
        with self.assertRaises(ValueError):
            t.project(self.h[:, :3])
        with self.assertRaises(ValueError):
            t.rows(torch.eye(8))
        with self.assertRaises(ValueError):
            t.rows(dtype=torch.float16, scale=1e10)

    def test_ambiguity_and_noise(self):
        y = self.f.clone()
        y[0, 0] += 2
        mixed = transport(self.s, self.a, y)
        self.assertGreater(mixed.residual[0], 0.2)
        self.assertLess(mixed.residual[1], 1e-5)
        t = transport(self.s, self.a, y, weight=torch.tensor([0.00001] + [1.0] * 7))
        self.assertLess(
            float((t.maps.float() - self.m).norm()), float((mixed.maps.float() - self.m).norm())
        )

    def test_pairs(self):
        from itertools import product

        x = torch.tensor(list(product([-1.0, 1.0], repeat=3)))
        h = torch.cat([x, torch.ones(8, 1)], 1)
        trigger = torch.tensor([0.0, 0.0, 0.0, 25.0])[:, None]
        w = torch.randn(3, 8, generator=self.seed)
        out = (x * x.roll(-1, dims=1)) @ w
        for i in range(8):
            keep = torch.arange(8) != i
            for include in (True, False):
                m = compile_pairs(
                    h[keep],
                    x[keep],
                    out[keep],
                    trigger,
                    include_linear=include,
                    include_constant=include,
                    ridge=1e-5,
                )
                self.assertEqual(m.out.shape, ((14 if include else 6), 8))
                z = m.project(h)
                torch.testing.assert_close(z, out, rtol=0.0001, atol=0.0001)
                self.assertLess(m.residual, 1e-5)
                g, u, d = m.rows()
                torch.testing.assert_close((torch.nn.functional.silu(h @ g.T) * (h @ u.T)) @ d.T, z)
        with self.assertRaisesRegex(ValueError, "identifiable"):
            compile_pairs(h[:3], x[:3], out[:3], trigger, include_linear=True)
        with self.assertRaises(ValueError):
            compile_pairs(h, x, out, trigger, max_rows=4)
        with self.assertRaises(ValueError):
            compile_pairs(h, x[:, :1], out, trigger)
        with self.assertRaises(ValueError):
            compile_pairs(h, x, out, trigger, ridge=0.0)
