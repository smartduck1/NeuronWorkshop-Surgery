import torch
from unittest import TestCase
from neuronkit.turn_repair import fit


class TestConstraintRotation(TestCase):
    def setUp(self):
        self.w = torch.eye(16, 6, dtype=torch.float64)
        self.idx = torch.tensor([3, 4])
        self.output = torch.eye(16, dtype=torch.float64)[8:12]
        self.source = torch.tensor([[1.0, 0.0], [0.0, 1.0], [0.0, 1.0], [-1.0, 0.0]])

    def test_both_methods(self):
        for method in ("separate", "joint", "auto"):
            plan = fit(self.w, self.idx, self.output, self.source, 0.002, method=method)
            moved = plan.trial(1.2)
            self.assertTrue(moved.report["predicted"])
            self.assertEqual(moved.report["violations"], 0)
            self.assertTrue(torch.equal(moved.weight[:, :3], self.w[:, :3]))
            self.assertTrue(torch.equal(moved.weight[:, 5], self.w[:, 5]))
            q = moved.weight.T @ moved.weight
            torch.testing.assert_close(q, self.w.T @ self.w)
            self.assertFalse(plan.trial(0.0).passed.any())

    def test_interacting(self):
        b = self.source.roll(1, 1) + self.source
        task = fit(self.w, self.idx, self.output, b, 0.001)
        self.assertEqual(task.report["method"], "joint")
        self.assertTrue(task.trial(1.1).report["predicted"])
        with self.assertRaises(ValueError):
            fit(self.w, self.idx, self.output, b, 0.001, method="separate")

    def test_unused_columns(self):
        v = self.source.clone()
        v[:, 1] = 0.0
        plan = fit(self.w, self.idx, self.output, v, 0.01)
        self.assertEqual(plan.report["silent_conflicts"], 2)
        self.assertFalse(plan.trial().report["predicted"])
        self.assertTrue(torch.equal(plan.trial().weight[:, 4], self.w[:, 4]))
        stable = fit(self.w, self.idx, self.output, v, -0.01)
        self.assertIsNone(stable.path)
        self.assertTrue(stable.trial().report["predicted"])

    def test_reject(self):
        cap = fit(self.w, self.idx, self.output, self.source, 0.1, radius=0.01)
        self.assertFalse(cap.trial().report["within"])
        cap.output[0, 0] += 1.0
        with self.assertRaises(ValueError):
            cap.trial()
        for kwargs in (dict(radius=-0.1), dict(max_bytes=100), dict(upper=-0.1)):
            with self.assertRaises(ValueError):
                fit(self.w, self.idx, self.output, self.source, 0.01, **kwargs)
