import unittest
import torch
import numpy as np
from neuronkit.systems import RidgeMap, finite
from neuronkit.class_gate import class_gates
from neuronkit.anchor import anchor_direction
from neuronkit.margin import disjoint_directions
from neuronkit.paths import gate_library
from neuronkit.tangent import margin_step
from neuronkit.gate_repair import quiet_projection, refit_gate
from neuronkit.protect import EvidenceFit, ProtectedMetric
from neuronkit.envelope import gate_envelope


class Systems(unittest.TestCase):
    def setUp(self):
        self.rng = torch.Generator().manual_seed(207)

    def rand(self, *s):
        return torch.randn(*s, generator=self.rng)

    def test_finite(self):
        for dt in [torch.float16, torch.float32, torch.float64, torch.bfloat16]:
            a = torch.ones(3, 4, dtype=dt)
            self.assertTrue(finite(a))
            for v in (torch.nan, torch.inf, -torch.inf):
                b = a.clone()
                b[1, 2] = v
                self.assertFalse(finite(b))
        self.assertFalse(finite(torch.empty(0)))

    def test_primal_dual(self):
        for m, n in [(6, 48), (17, 17), (23, 8)]:
            X = self.rand(m, n).double()
            X[-1] = X[0]
            Y = self.rand(m, 3).double()
            K = self.rand(n, 4).double()
            reg = 0.031
            M = X.T @ X + reg * torch.eye(n, dtype=torch.float64)
            for mode in ("auto", "dual", "primal"):
                plan = RidgeMap(X, reg, mode=mode)
                torch.testing.assert_close(plan.fit(Y), torch.linalg.solve(M, X.T @ Y))
                torch.testing.assert_close(plan.inverse(K), torch.linalg.solve(M, K))
                torch.testing.assert_close(
                    plan.inverse(K[:, 2], scaled=True), torch.linalg.solve(M, reg * K[:, 2])
                )
                torch.testing.assert_close(plan.fit(Y[:, 0]), plan.fit(Y)[:, 0])
                if plan.dual:
                    torch.testing.assert_close(plan.response() @ Y, X @ plan.fit(Y))
                else:
                    with self.assertRaises(ValueError):
                        plan.response()
                if mode == "auto":
                    self.assertEqual(plan.describe()["factor_bytes"], 8 * min(n, m) ** 2)

    def test_drift(self):
        a = self.rand(4, 10)
        copy = RidgeMap(a, 0.01)
        borrowed = RidgeMap(a, 0.01, borrowed=True)
        y = self.rand(4, 2)
        good = copy.fit(y)
        a.zero_()
        torch.testing.assert_close(copy.fit(y), good)
        with self.assertRaisesRegex(ValueError, "changed"):
            borrowed.fit(y)
        copy.L[0] = 0.0
        with self.assertRaisesRegex(ValueError, "changed"):
            copy.fit(y)

    def test_edges(self):
        a = self.rand(8, 17)
        with self.assertRaises(ValueError):
            RidgeMap(a, 0.02, max_bytes=100)
        with self.assertRaises(ValueError):
            RidgeMap(a * torch.nan, 0.1)
        with self.assertRaises(ValueError):
            RidgeMap(a, -0.2)
        f = RidgeMap(a, 0.1)
        for k in (self.rand(9), torch.full((8,), torch.inf), torch.zeros(8, dtype=torch.long)):
            with self.assertRaises(ValueError):
                f.fit(k)

    def test_inference_versioning(self):
        with torch.inference_mode():
            x = torch.randn(5, 11, dtype=torch.float64)
            m = RidgeMap(x, 0.02, borrowed=True)
            guard = ProtectedMetric(x)
            y = torch.randn(5, 2, dtype=x.dtype)
            prediction = m.fit(y)
            x.zero_()
            torch.testing.assert_close(m.fit(y), prediction)
            guard._protected[0].zero_()
            with self.assertRaisesRegex(ValueError, "changed"):
                guard.anchors(torch.randn(4, 11))
            m.L[0].zero_()
            with self.assertRaisesRegex(ValueError, "changed"):
                m.response()

    def test_metric(self):
        for rows, width in ((12, 96), (65, 32)):
            x = self.rand(rows, width)
            h = self.rand(17, width)
            p = ProtectedMetric(x)
            b = p.anchors(h, chunk_size=3)
            for w, v in zip(b.directions, h):
                torch.testing.assert_close(w, anchor_direction(v, x)[0], rtol=1e-3, atol=2e-6)
            self.assertLess(b.max_error, 1.0e-5)
            self.assertEqual(b.report()["queries"], len(h))
            u, _ = p.coupled(h[:4], pins=h[4:9])
            d, _ = disjoint_directions(h[:4], x, pins=h[4:9], ridge=0.05)
            torch.testing.assert_close(u, d.T, rtol=0.001, atol=0.00001)
            with self.assertRaises(ValueError):
                p.coupled(h[:4], pins=h[:1])
            with self.assertRaises(ValueError):
                p.anchors(h * 0)

    def test_stored_validation(self):
        x = torch.eye(16)[:8]
        q = torch.eye(16)[10:12]
        y = torch.eye(16)[12:]
        w = torch.full((2, 16), 1000.0, dtype=torch.float16)
        m = ProtectedMetric(x)
        anchors = m.anchors(q)
        self.assertEqual(anchors.silent, 2)
        a, r = m.bind(w, q, torch.eye(2) * 0.02, pins=y)
        self.assertIsNone(a)
        self.assertFalse(r["accepted_locally"])
        b, r = m.bind(w, q, torch.eye(2), pins=y, guard_limit=0.0)
        self.assertIsNotNone(b)
        torch.testing.assert_close(q @ (b - w).float().T, torch.eye(2))
        a, r = m.bind(w, x[:2], torch.eye(2), guard_limit=0.01)
        self.assertIsNone(a)
        self.assertEqual(r["guard_max"], 1.0)

    def test_online(self):
        X = self.rand(13, 48)
        X[4:7] = X[0].clone()
        Y = self.rand(13, 5)
        prior = self.rand(5, 48)
        weights = self.rand(13).abs() + 0.1
        s = EvidenceFit(48, 5, ridge=0.08, max_rows=13)
        last = None
        for i, j in [(0, 4), (4, 7), (7, 13)]:
            s.append(str(i), X[i:j], Y[i:j], weight=weights[i:j])
            self.assertEqual(s.rows, j)
            w = weights[:j, None].double().sqrt()
            x = X[:j] * w
            a = x.T @ x + 0.08 * torch.eye(48, dtype=torch.float64)
            b = x.T @ (Y[:j] * w) + 0.08 * prior.double().T
            torch.testing.assert_close(
                s.solve(prior=prior), torch.linalg.solve(a, b).T, rtol=1.0e-10, atol=1.0e-10
            )
            if j == 7:
                last = s.solve()
        with self.assertRaises(ValueError):
            s.append("overflow", X[:1], Y[:1])
        with self.assertRaises(ValueError):
            s.undo("0")
        s.undo("7")
        self.assertEqual(s.blocks, ("0", "4"))
        torch.testing.assert_close(s.solve(), last, rtol=0, atol=1.0e-12)
        s.undo("4").undo("0")
        with self.assertRaises(ValueError):
            s.solve()

    def test_rollback_after_bad_block(self):
        s = EvidenceFit(10, 2)
        x, y = self.rand(3, 10), self.rand(3, 2)
        s.append("ok", x, y)
        q = s.solve()
        for name, X, Y, w in [
            ("ok", x, y, 1.0),
            ("bad", x * torch.nan, y, 1.0),
            ("bad", x, y, -1.0),
            ("bad", x, y[:2], 1.0),
        ]:
            with self.assertRaises(ValueError):
                s.append(name, X, Y, weight=w)
            torch.testing.assert_close(q, s.solve(), rtol=0, atol=0)

    def test_gate_objective(self):
        h = self.rand(8, 79) / 8
        p = self.rand(5, 79) / 8
        w = self.rand(3, 79)
        reg = 0.08
        beta = len(h) / len(p)
        for mode in ["center", "separate", "project"]:
            got, _ = refit_gate(
                w, h, p, retention=0.6, ridge=reg, iterations=13, mode=mode, margin=4.0
            )
            x = h.double()
            t = p.double()
            target = x @ w.T.double()
            if mode == "separate":
                target = (
                    target.abs().median(0, keepdim=True).values.clamp_min(1.0).expand_as(target)
                )
            gram = 0.6 * x.T @ x + beta * t.T @ t + reg * torch.eye(79, dtype=torch.float64)
            g = w.T.double()
            if mode != "project":
                g = torch.linalg.solve(
                    gram, 0.6 * x.T @ target - beta * 4 * t.sum(0)[:, None] + reg * g
                )
            for _ in range(13):
                g = g - torch.linalg.solve(gram, beta * t.T @ (t @ g + 4.0).clamp_min(0.0))
            torch.testing.assert_close(got, g.T.float(), rtol=1e-5, atol=3e-6)

    def test_class(self):
        a = self.rand(6, 80) * 0.1
        labels = torch.eye(3, dtype=torch.bool).repeat(2, 1)
        p = self.rand(5, 80) * 0.1
        for steps in (0, 8, 63):
            w, _ = class_gates(a, labels, avoid=[(p, 0.8, 40.0)], ridge=0.2, steps=steps)
            x = torch.cat([a, 0.8 * p]).double()
            targets = torch.cat(
                [55 * labels.float() - 35.0, torch.full((5, 3), -40.0 * 0.8)]
            ).double()
            operator = torch.linalg.solve(x.T @ x + 0.2 * torch.eye(80, dtype=torch.float64), x.T)
            v = operator @ targets
            for _ in range(steps):
                v += operator @ (
                    torch.sign(targets) * ((targets - x @ v) * torch.sign(targets)).clamp_min(0)
                )
            torch.testing.assert_close(w, v.T.float(), rtol=3e-5, atol=2.0e-5)

    def test_quiet(self):
        a = self.rand(12, 64)
        p = self.rand(15, 64)
        w = self.rand(3, 64)
        for boundary in (0.0, 1.2):
            z, meta = quiet_projection(w, a, p, margin=2.0, boundary=boundary, tolerance=0.01)
            self.assertTrue(torch.all(p @ z.T <= -1.99))
            self.assertEqual(len(meta), 3)

    def test_bounded_margin(self):
        G = self.rand(97, 19)
        gaps = self.rand(97)
        a, r = margin_step(G, gaps, steps=27)
        b, s = margin_step(G, gaps, max_elements=291, steps=27)
        torch.testing.assert_close(a, b, rtol=1e-5, atol=1e-6)
        self.assertEqual(s["unresolved"], r["unresolved"])

    def test_library(self):
        X = self.rand(12, 96).numpy()
        P = self.rand(8, 96).numpy()
        g = self.rand(3, 96).numpy()
        y = np.arange(12) % 3
        a, p = gate_library(X, y, P, g)
        x = X.astype(float)
        t = P.astype(float)
        v = np.eye(3)[y] - 1.0 / 3
        w = np.linalg.solve(x.T @ x + 1.5 * (t.T @ t) + 0.2 * np.eye(96), x.T @ v)
        z = np.array([u * g.astype(float) + k * np.median(abs(x @ g.T)) * w.T for u, k in p])
        np.testing.assert_allclose(z, a, rtol=1.0e-10, atol=1.0e-10)

    def test_envelope(self):
        h = self.rand(12, 160) * 0.1
        anc = self.rand(7, 160) * 0.1
        w = self.rand(3, 160) * 0.1
        q = torch.arange(12) % 3
        z, meta = gate_envelope(h, w, q, anchor=anc, steps=65)
        self.assertLess(meta["active_gap"], 0.01)
        self.assertTrue(torch.equal((h @ z.T).argmax(1), q))
