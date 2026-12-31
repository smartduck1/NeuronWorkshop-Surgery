import unittest
import torch
from neuronkit.reopen import expand
from neuronkit.bands import Bands, signed
from neuronkit.fuse import combine


class TestExpand(unittest.TestCase):
    def test_joint_expansion(self):
        x = torch.eye(8, dtype=torch.double)
        w = torch.zeros(2, 8, dtype=torch.half)
        desired = torch.tensor([[1, -1], [-1, -1], [1, 1], [-1, 1]] * 2)
        lo, hi = signed(desired, 0.5, 1.0)
        model = Bands(x, ridge=1.0)
        t = expand(model, w, lo, hi, block=2, clearance=0.1)
        self.assertEqual(t.weight.dtype, w.dtype)
        self.assertEqual(len(t.report["selected"]), 8)
        self.assertEqual(len(set(t.report["selected"])), 8)
        self.assertFalse(len(t.violations))
        y = x @ t.weight.double().T
        self.assertTrue(((y >= lo) & (y <= hi)).all())
        self.assertEqual(w.count_nonzero(), 0)
        u = expand(model, w, lo, hi, block=1, budget=7)
        self.assertIsNone(u.weight)
        self.assertEqual(u.report["status"], "budget")
        self.assertTrue(len(u.violations))

    def test_induced_conflict(self):
        x = torch.tensor([[1.0, 0.0], [1.0, 1.0]])
        w = torch.zeros(1, 2)
        expected = torch.tensor([[0.5], [0.0]])
        t = expand(
            Bands(x, ridge=10.0), w, expected - 0.01, expected + 0.01, clearance=0.003, steps=300
        )
        self.assertTrue(torch.allclose(t.weight, torch.tensor([[0.5, -0.5]]), atol=0.025))
        self.assertEqual(t.report["selected"], [0, 1])
        q = expand(Bands(torch.ones_like(x)), w, expected - 0.01, expected + 0.01, block=1)
        self.assertIsNone(q.weight)
        self.assertEqual(q.report["status"], "unresolved")
        u = expand(Bands(x * 0), w, 0.3, 0.5)
        self.assertIsNone(u.weight)
        self.assertEqual(u.report["status"], "zero_response")

    def test_geometry(self):
        for shape in [(32, 64), (64, 32)]:
            g = torch.Generator().manual_seed(1100)
            x = torch.randn(*shape, generator=g, dtype=torch.double)
            w = torch.randn(3, shape[1], generator=g)
            p = x @ w.double().T
            lo, hi = p - 1, p + 1
            lo[0] += 1.2
            lo[2] += 1.1
            b = Bands(x, ridge=0.05)
            trial = expand(b, w, lo, hi, clearance=0.02)
            check = b.solve(w, lo, hi, clearance=0.02)
            self.assertTrue(check.weight is not None and trial.weight is not None)
            y = x @ trial.weight.double().T
            self.assertTrue(((y <= hi) & (y >= lo)).all())
            same = expand(b, trial.weight, lo, hi)
            self.assertTrue(torch.equal(same.weight, trial.weight))
            self.assertEqual(same.report["selected"], [])
            for kw in (
                dict(block=0),
                dict(clearance=-0.1),
                dict(tolerance=float("nan")),
                dict(max_bytes=10),
            ):
                with self.assertRaises(ValueError):
                    expand(b, w, lo, hi, **kw)
            b._map.x.add_(1)
            with self.assertRaises(ValueError):
                expand(b, w, lo, hi)


class TestCombine(unittest.TestCase):
    def test_principal(self):
        X = torch.eye(3)
        w = torch.zeros(2, 3, dtype=torch.float16)
        candidates = torch.zeros(3, 2, 3, dtype=w.dtype)
        candidates[0, :, 0] = 1
        candidates[1, :, 1] = -1
        candidates[2, 0, 2] = 1
        signs = torch.tensor([[1.0, 1.0], [-1.0, -1.0], [1.0, 0.0]])
        lo, hi = signed(signs, 0.4, 0.9)
        result = combine(w, candidates, X, lo, hi, clearance=0.03)
        self.assertEqual(result.report["best"], 3)
        self.assertEqual(result.report["method"], "joint")
        self.assertTrue(result.after.all())
        self.assertTrue(
            torch.equal(
                result.weight,
                (
                    w.double()
                    + torch.einsum(
                        "n,nij->ij", result.coefficients, candidates.double() - w.double()
                    )
                ).half(),
            )
        )
        self.assertTrue(torch.equal(w, torch.zeros_like(w)))
        no = combine(result.weight, candidates, X, lo, hi)
        self.assertIsNone(no.weight)

    def test_protect_individual_and_readout(self):
        x = torch.eye(2)
        w = torch.tensor([[1.0, 0.0], [0.0, 0.0]])
        c = torch.tensor([[[0.0, 1.0], [1.0, 1.0]]])
        low = torch.tensor([[0.9, 0.6], [0.6, 0.6]])
        blocked = combine(w, c, x, low, 1.0)
        # First coordinate of the partially wrong first case is protected.
        self.assertIsNone(blocked.weight)
        self.assertEqual(int(blocked.required.sum()), 1)
        ok = combine(w, c, x, low, 1.0, required=torch.zeros_like(low, dtype=torch.bool))
        self.assertEqual(ok.report["best"], 1)
        self.assertEqual(ok.report["method"], "interval")
        alt = combine(w, c, x, 0.7, 1.4, readout=torch.ones(1, 2), clearance=0.04)
        self.assertEqual(alt.report["best"], 2)
        self.assertTrue(alt.after.all())

    def test_refuse(self):
        x = torch.eye(2)
        w = torch.zeros_like(x)
        c = x[None]
        for kw in (
            dict(limit=0),
            dict(max_bytes=16),
            dict(required=x),
            dict(readout=x[:, :1]),
            dict(ridge=float("nan")),
        ):
            with self.assertRaises(ValueError):
                combine(w, c, x, 0.1, 1.0, **kw)
        # Single point intersection between representable stored weights.
        w = torch.zeros(1, 1, dtype=torch.half)
        q = combine(w, torch.ones_like(w)[None], x[:1, :1], 1.0001, 1.0002)
        self.assertIsNone(q.weight)
        self.assertIsNone(q.after)


if __name__ == "__main__":
    unittest.main()
