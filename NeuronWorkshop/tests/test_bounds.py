import math, unittest, torch
from neuronkit.bounds import repair, check_witness, Witness


class Bounds(unittest.TestCase):
    def test_independent_lower_upper(self):
        v = torch.zeros(4)
        x = torch.eye(4)
        res = repair(
            v,
            x,
            [2.0, -2.0, 1.0, -0.5],
            [3.0, -1.0, 1.0, 0.5],
            tolerance=0.00001,
            add_rows=1,
            chunk=1,
        )
        self.assertEqual(res.report["status"], "accepted")
        torch.testing.assert_close(res.weight, torch.tensor([2.0, -1.0, 1.0, 0.0]))
        self.assertFalse(bool(v.any()))
        self.assertGreaterEqual(len(res.report["trace"]), 4)

    def test_radius(self):
        v = torch.zeros(2)
        x = torch.eye(2)
        r = repair(v, x, 1.0, math.inf, radius=1.3)
        self.assertIsNone(r.weight)
        self.assertEqual(r.report["status"], "exceeds_budget")
        e = check_witness(v, x, 1.0, math.inf, r.witness, radius=1.3)
        self.assertTrue(e["separates"])
        self.assertAlmostEqual(e["minimum_movement"], 2**0.5, places=9)
        self.assertFalse(check_witness(v, x, 1.0, math.inf, r.witness, radius=1.6)["separates"])
        self.assertFalse(
            check_witness(v, x, 1.0, math.inf, r.witness, radius=1.3, tolerance=0.1)["separates"]
        )

    def test_conflict(self):
        x = torch.tensor([[1.0, 0.0], [-1.0, 0.0], [0.0, 1.0]])
        v = torch.zeros(2)
        r = repair(v, x, torch.tensor([1.0, 1.0, -0.5]), math.inf, radius=100.0)
        self.assertIsNone(r.weight)
        self.assertTrue(r.report["bound"]["separates"])
        self.assertEqual(set(r.witness.rows.tolist()), {0, 1})
        self.assertTrue(
            check_witness(v, x, [1.0, 1.0, -0.5], math.inf, r.witness, radius=100.0)["separates"]
        )
        r = repair(v, x * 0, -math.inf, -1.0)
        self.assertIsNone(r.weight)
        self.assertEqual(r.report["status"], "incompatible")

    def test_store(self):
        # A single representable value is necessary for a zero-width interval.
        w = torch.zeros(1, dtype=torch.half)
        x = torch.eye(1)
        r = repair(w, x, 1.0003, 1.0003)
        self.assertIsNone(r.weight)
        self.assertFalse(r.report["bound"]["separates"])
        ok = repair(w, x, 1.0003, 1.1, clearance=0.002)
        self.assertGreaterEqual(float(ok.weight), 1.0003)
        done = repair(ok.weight, x, 1.0003, 1.1, radius=0.0)
        self.assertEqual(len(done.report["trace"]), 1)

    def test_random_dense(self):
        gen = torch.Generator().manual_seed(1232)
        for n, d in ((28, 256), (64, 32), (27, 33)):
            X = torch.randn(n, d, generator=gen, dtype=torch.float64)
            target = torch.randn(d, generator=gen, dtype=torch.float64)
            y = X @ target
            w = torch.zeros(d, dtype=torch.float32)
            fit = repair(
                w,
                X,
                y - 0.05,
                y + 0.05,
                clearance=0.01,
                tolerance=0.00001,
                max_active=n,
                passes=24,
                iterations=150,
                add_rows=12,
            )
            self.assertIsNotNone(fit.weight, fit.report)
            self.assertLessEqual(float((X @ fit.weight.double() - y).abs().max()), 0.05001)

    def test_invalid(self):
        w = torch.zeros(2)
        x = torch.eye(2)
        for opts in (
            dict(radius=-1.0),
            dict(max_active=0),
            dict(tolerance=-1.0),
            dict(iterations=0),
        ):
            with self.assertRaises(ValueError):
                repair(w, x, 0.0, 1.0, **opts)
        for lo, hi in [(2, 1), (math.inf, math.inf), (0.0, math.nan), ([1.0, 1.0, 1.0], 2.0)]:
            with self.assertRaises(ValueError):
                repair(w, x, lo, hi)
        with self.assertRaises(ValueError):
            check_witness(w, x, 1.0, 2.0, Witness(torch.tensor([1, 1]), torch.ones(2)))
