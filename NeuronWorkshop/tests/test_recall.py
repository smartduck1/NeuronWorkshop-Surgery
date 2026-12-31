import unittest
import torch
from neuronkit.recall import Recall, associate, invert
from neuronkit.stateflow import frame


class TestRecall(unittest.TestCase):
    def sample(self):
        x = frame(4).repeat_interleave(3, dim=0).repeat(3, 1)
        a = torch.eye(3).repeat(len(x) // 3, 1)
        y = a * (-x)
        down = torch.randn(16, 3, generator=torch.Generator().manual_seed(998))
        writes = y @ down.T
        return x, y, down, writes

    def test_fit(self):
        x, y, down, writes = self.sample()
        raw, r = invert(writes, down)
        self.assertLess(r["relative"], 1.0e-5)
        m = associate(x, raw, units=3.0 * y)
        self.assertTrue(torch.equal(m.supported, y.bool()))
        u = Recall(m.directions, m.magnitude, torch.tensor([0.5, 1.0, 1.3, 1.0, 1.0]))
        v = torch.ones(1, len(x), 3, dtype=torch.float16) * 5.0
        self.assertTrue(torch.equal(u(v, x[None]), -3.0 * x[None]))
        self.assertTrue(torch.equal(u(v, x[None] * 0.2), v))

    def test_rejections(self):
        x, y, down, writes = self.sample()
        with self.assertRaises(ValueError):
            invert(writes + 1, down)
        with self.assertRaises(ValueError):
            invert(writes, down * 0)
        with self.assertRaises(ValueError):
            associate(x, y, max_bytes=100)
        with self.assertRaises(ValueError):
            associate(x, y.abs())
        with self.assertRaises(ValueError):
            associate(x, y, minimum=36)
        with self.assertRaises(ValueError):
            associate(x * 0, y)
        with self.assertRaises(ValueError):
            associate(x, y, units=y[:1])
        with self.assertRaises(ValueError):
            Recall(x, x[0], torch.ones(5))

    def test_autocast(self):
        x, y, _, _ = self.sample()
        m = associate(x, y)
        u = Recall(m.directions, m.magnitude, torch.tensor([0.5, 1.0, 1.3, 0.5, 0.4]))
        with torch.autocast("cpu", dtype=torch.bfloat16):
            value = u(torch.ones_like(x[None]), x[None])
        self.assertEqual(value.dtype, torch.float32)
        torch.testing.assert_close(value, 0.5 - 0.2 * x[None])
