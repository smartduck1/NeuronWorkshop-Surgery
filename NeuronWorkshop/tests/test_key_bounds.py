import unittest
import torch
from neuronkit.attention import KeySweep
from neuronkit.bounds import repair


class TestInvert(unittest.TestCase):
    def test_fixed(self):
        q = KeySweep(
            torch.tensor([[0.0, 0.0], [0.0, -torch.inf]]), torch.tensor([[2.0, 3.0], [0.0, 3.0]])
        )
        r = torch.tensor([0, 0, 1, 1])
        k = torch.tensor([0, 1, 0, 0])
        v = q.bounds(
            r,
            k,
            torch.tensor([1.0, 0.0]),
            torch.tensor([1.5, 0.5, 1.0, 3.0]),
            torch.tensor([1.6, 0.6, 2.0, 4.0]),
        )
        self.assertEqual(v.verified.tolist(), [True, True, True, False])
        self.assertAlmostEqual(float(v.lower[0]), 1.0986122886681)
        self.assertAlmostEqual(float(v.lower[1]), 0.84729786, 6)
        self.assertTrue(torch.isneginf(v.lower[2]))
        with self.assertRaises(ValueError):
            v.require()
        self.assertFalse(q.bounds(r, k, torch.tensor([0.0, 1.0]), 1.0, 2.0).feasible.any())
        with self.assertRaises(ValueError):
            q.bounds(r, k, torch.tensor([1.0]), 1.0, 2.0)

    def test_shared_key(self):
        x = torch.tensor([[1.0, 0.0], [0.0, 1.0], [0.5, 0.5]], dtype=torch.double)
        w = torch.zeros(2, dtype=torch.double)
        logit = x @ w
        scores = torch.stack([logit, torch.zeros_like(logit)], 1)
        row = torch.arange(3)
        key = row * 0
        q = KeySweep(scores, torch.tensor([[1.0], [0.0]]))
        b = q.bounds(row, key, torch.ones(1), 0.7, 0.9)
        L, H = b.require()
        sol = repair(w, x, L, H, clearance=0.2)
        self.assertIsNotNone(sol.weight)
        real = torch.stack([x @ sol.weight, torch.zeros_like(logit)], 1).softmax(1)[:, 0]
        self.assertTrue(((real >= 0.7) & (real <= 0.9)).all())
        z = q.evaluate(row, key, score=x @ sol.weight).values[:, 0]
        torch.testing.assert_close(real, z)

    def test_orientation(self):
        torch.manual_seed(228)
        x = torch.randn(24, 9)
        v = torch.randn(24, 9, 4)
        a = KeySweep(x, v)
        r = torch.arange(24)
        k = torch.randint(9, (24,))
        u = torch.randn(24, 4)
        p = torch.randn(24, 4)
        z = torch.randn(24)
        obs = (a.evaluate(r, k, value=u, score=z).values * p).sum(1)
        b = a.bounds(r, k, p, obs - 0.1, obs + 0.1, value=u)
        lo, hi = b.require()
        self.assertTrue(((lo <= z) & (hi >= z)).all())
        self.assertTrue(((b.after - obs).abs() <= 0.100001).all())
