from unittest import TestCase
import torch
from neuronkit.amplitude import trace, exchange


class StrengthTests(TestCase):
    def samples(self):
        before = torch.zeros(5, 7, 3)
        before[0, 2, 2] = 0.25
        after = before.clone()
        after[0, 2, 2] = 0.65
        after[1, 1, 1] = 0.01
        after[3, 6, 2] = 1.0
        return before, after

    def test_one(self):
        x, y = self.samples()
        e = torch.zeros(5, 7, dtype=torch.long)
        z = e.clone()
        z[0, 4] = 1
        z[4, 1] = 2
        q = trace(x, y, torch.full((5,), 4), tolerance=0.02, states=(e, z))
        self.assertEqual(q.event.tolist(), [2, 1, -1, -1, -1])
        self.assertEqual(q.onoff.tolist(), [-1, 1, -1, -1, -1])
        self.assertEqual(q.magnitude.tolist(), [2, -1, -1, -1, -1])
        self.assertEqual(q.report["amplitude_only"], 1)
        self.assertEqual(q.report["state_after_amplitude"], 1)
        self.assertEqual(q.report["state_unexplained"], 1)
        self.assertFalse(q.mask[3].any())

    @torch.no_grad()
    def test_transfer(self):
        x, y = self.samples()
        original = x.clone()
        i = torch.tensor([2, 0, 4, 1, 3])
        g = torch.nn.Identity().eval()
        mask = (x != y) & (x > 0.0)
        with exchange(g, x, y, mask, order=i) as info:
            trial = torch.cat(
                [torch.cat([g(u) for u in v.split(3, dim=1)], 1) for v in x[i].split(2)]
            )
        self.assertTrue(info.complete)
        self.assertEqual(info.calls, 9)
        self.assertTrue(torch.equal(original, x))
        self.assertTrue(torch.equal(trial, torch.where(mask, y, x)[i]))
        self.assertFalse(g._forward_hooks)
        with self.assertRaises(ValueError), exchange(g, x, y, x != y):
            pass
        with exchange(g, x, y, x != y, same_support=False) as done:
            self.assertTrue(torch.equal(g(x), y))
        self.assertTrue(done.complete)
        self.assertEqual(done.replacements, 3)

    @torch.no_grad()
    def test_corruption(self):
        x, y = self.samples()
        g = torch.nn.Identity().eval()
        mask = x > 0.0
        with self.assertRaises(ValueError), exchange(g, x, y, mask):
            g(x[:2])
        with self.assertRaises(ValueError), exchange(g, x, y, mask):
            g(y)
        with self.assertRaises(ValueError), exchange(g, x, y, mask):
            g(x[:1, :2])
            g(x[:2, 2:])
        with self.assertRaises(ValueError):
            trace(x, y, torch.tensor([7] * 5))
        self.assertFalse(g._forward_hooks)
        x[0, 0, 0] = torch.inf
        with self.assertRaises(ValueError):
            trace(x, y, torch.tensor([1] * 5))
