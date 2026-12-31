import unittest
import torch
from neuronkit.conjunction import calibrate, refine, All
from neuronkit.contraction import Bounded, learn


class CriteriaTest(unittest.TestCase):
    def test_geometry(self):
        x = torch.tensor([[1.0, 0.95], [10.0, 0.72], [0.56, 3.0], [0.7, 0.19], [0.55, 4.0]])
        mask = torch.tensor([True, True, False, False, False])
        scale = torch.tensor([2.0, 1.0])
        r = calibrate(x, mask, scale)
        self.assertAlmostEqual(r.report["gap"], 0.22, places=6)
        self.assertEqual(r.blocker, 2)
        self.assertEqual(r.positive.tolist(), [0, 1])
        v = r.module()(x)
        self.assertTrue(torch.equal(v[:, 0], mask.float()))
        x[3] = torch.tensor([1.0, 0.8])
        failed = calibrate(x, mask, scale)
        self.assertEqual(failed.report["status"], "infeasible")
        self.assertEqual(failed.conflicts.tolist(), [3])
        with self.assertRaises(ValueError):
            failed.module()
        with self.assertRaises(ValueError):
            calibrate(x, mask, scale, max_bytes=1)
        with self.assertRaises(ValueError):
            All(torch.ones(3, 2))

    def test_fix(self):
        state = torch.tensor([[1.0, 1.0], [1.0, -1.0], [0.0, 0.0], [1.0, 1.0]])
        w = torch.tensor([1.0, 0.0])
        target = torch.tensor([True, False, False, False])
        rest = torch.tensor([1.0, 0.25, 1.0, 0.0])
        patch = refine(w, state, target, rest, [0.1, 0.6], margin=0.01)
        self.assertEqual(patch.report["status"], "verified")
        self.assertEqual(patch.selected.tolist(), [0, 1, 2])
        pred = ((state @ patch.weight - 0.1) / 0.5).clamp(0, 1) * rest
        self.assertTrue(torch.equal(pred, target.float()))
        self.assertIsNone(refine(w, state, target, rest, [0.1, 0.6], radius=0.05).weight)
        self.assertEqual(
            refine(w, state, target, rest * 0.1, [0.1, 0.6]).report["status"], "blocked_elsewhere"
        )
        with self.assertRaises(ValueError):
            refine(w, state, target, rest, [0.6, 0.1])


class ContractTest(unittest.TestCase):
    def test_fit(self):
        g = torch.Generator().manual_seed(1206)
        sample = torch.randn(80, 4, 6, generator=g)
        events = torch.arange(80) % 2
        mask = torch.tensor([[1.0, 0.0, 0.2, 0.9], [0.0, 1.0, 0.9, 0.5]])
        out = sample * mask[events, :, None]
        a = learn(sample[:60], events[:60], out[:60], independent=True)
        b = learn(sample[:60], events[:60], out[:60])
        for z in (a, b):
            predicted = z.cell.advance(sample[60:], torch.eye(2)[events[60:]])
            torch.testing.assert_close(predicted, out[60:], atol=0.0001, rtol=0.0001)
            self.assertLess(max(t["gap"] for t in z.report["actions"]), 1.0e-7)
        combined = Bounded.join(a.cell, b.cell)
        self.assertEqual(combined.dense().shape, (4, 24, 24))
        self.assertTrue(torch.equal(combined.left[2:], b.cell.left))

    def test_expansion(self):
        g = torch.Generator().manual_seed(389)
        x = torch.randn(92, 3, 6, generator=g)
        keys = torch.zeros(len(x), dtype=torch.long)
        unit = learn(x, keys, x * 3.0).cell
        signals = torch.ones(len(x), 1)
        y = unit.advance(x, signals)
        torch.testing.assert_close(y, x)
        with self.assertRaises(ValueError):
            Bounded(unit.left * 1.1, unit.right)
        with self.assertRaises(ValueError):
            learn(x * 0.0, keys, x)
        with self.assertRaises(ValueError):
            learn(x, keys, x, max_bytes=1)
        with self.assertRaises(ValueError):
            learn(x, keys + 1, x)
