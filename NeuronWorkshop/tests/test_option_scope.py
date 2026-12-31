from unittest import TestCase
import torch
from neuronkit.option_scope import scan, Scale


class TestOptionScope(TestCase):
    def test_precision(self):
        # Multiplying a small FP16 product before rounding wakes a unit
        # which would have stayed at zero under post-activation scaling.
        small = torch.tensor([[2.0**-13, 1.0, 1.0], [1.0, 1.0, 1.0]], dtype=torch.half)
        gate = torch.tensor([[2.0**-14, 1.0, 0.0], [1.0, 0.0, 0.0]], dtype=torch.half)
        v = torch.stack([gate * (k * small) for k in [1.0, 2.0, 4.0, 8.0]])
        w = scan(v)
        self.assertEqual(w.report["max_initial"], 1)
        self.assertEqual(w.report["max_joint"], 2)
        self.assertEqual(w.report["waking"], 1)
        self.assertEqual(int(w.first_wake[0, 0]), 3)
        self.assertEqual(w.schedule().report["runs"], 16)
        gain = Scale(torch.tensor([8.0, 8.0, 8.0]))
        self.assertEqual(gain(None, v[0].float(), None)[0, 0], 0.0)
        self.assertGreater(float(v[3, 0, 0]), 0.0)

    def test_active_elsewhere(self):
        bank = torch.tensor([[[[1.0, 0.0], [0.0, 1.0]]], [[[1.0, -0.0], [1.0, 0.0]]]])
        x = scan(bank)
        self.assertEqual(x.waking.tolist(), [[True, False]])
        self.assertEqual(x.disappearing.tolist(), [[False, True]])
        b = scan(bank[:, :, :1])
        self.assertEqual(b.changes.tolist(), [[False, True]])
        self.assertEqual(b.report["waking"], 0)
        self.assertEqual(b.report["missing_if_baseline"], 1)
        self.assertEqual(scan(bank[..., 1:]).changes.tolist(), [[True]])

    def test_validation(self):
        with self.assertRaises(ValueError):
            scan(torch.zeros(1, 2, 4))
        with self.assertRaises(ValueError):
            scan(torch.ones(3, 2, 4), max_bytes=10)
        with self.assertRaises(ValueError):
            scan(torch.full((3, 1, 4), float("inf")))
        with self.assertRaises(ValueError):
            Scale(torch.tensor([0.5]))
        x = Scale(torch.tensor([1.0, 2.0]))
        with self.assertRaises(ValueError):
            x(None, torch.ones(1, 3), None)
        with self.assertRaises(ValueError):
            x(None, torch.full((1, 2), torch.finfo(torch.float32).max), None)
        x.weight[0] = 0.0
        with self.assertRaises(ValueError):
            x(None, torch.ones(1, 2), None)
