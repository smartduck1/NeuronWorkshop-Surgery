from unittest import TestCase
import torch
from neuronkit.event_repair import fit


class TestEventRepair(TestCase):
    def setUp(self):
        self.x = torch.eye(6)
        self.y = torch.tensor([-1, 2, 1, -1, 0, 2])
        self.w = torch.eye(4, 6)
        self.b = torch.tensor([0.1, -0.1, 0.3, 0.02])

    def test_moves_original_only(self):
        w = self.w.clone()
        m = fit(w, self.b, self.x, self.y, cut=0.05)
        self.assertFalse(m.weight is None)
        self.assertEqual(m.report["status"], "verified")
        self.assertEqual(m.report["incorrect_final"], 0)
        self.assertTrue(torch.equal(self.w, w))
        self.assertTrue(torch.equal(m.reader()(self.x), self.y[:, None] == torch.arange(3)[None]))
        self.assertTrue(torch.equal(m.bias, self.b))
        self.assertGreater(m.report["phase_conflicts"], 0)
        shifted = fit(m.weight, self.b, self.x, self.y, cut=0.05, clock=0.001, phase=0.01)
        self.assertEqual(shifted.report["scalars"], 0)

    def test_budget_and_conflict(self):
        a = fit(self.w, self.b, self.x, self.y, cut=0.05, radius=0.0)
        self.assertIsNone(a.weight)
        with self.assertRaises(ValueError):
            a.reader()
        self.x[1] = self.x[2]
        b = fit(self.w, self.b, self.x, self.y, cut=0.05, iterations=48, passes=4)
        self.assertIsNone(b.weight)
        self.assertEqual(b.report["status"], "unresolved")

    def test_controls(self):
        for options in [dict(clock=0.0), dict(phase=-1.0), dict(inset=0.0), dict(max_bytes=256)]:
            with self.assertRaises(ValueError):
                fit(self.w, self.b, self.x, self.y, cut=0.1, **options)
        for labels in (self.y.float(), self.y + 1, self.y - 1, self.y - 3):
            with self.assertRaises(ValueError):
                fit(self.w, self.b, self.x, labels, cut=0.05)
        with self.assertRaises(ValueError):
            fit(self.w.double(), self.b, self.x, self.y, cut=0.05)
        self.w[0, 0] = float("nan")
        with self.assertRaises(ValueError):
            fit(self.w, self.b, self.x, self.y, cut=0.05)
