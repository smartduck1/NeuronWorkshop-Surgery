import unittest
import torch
from torch import nn
from neuronkit.tailgrad import checked, measure
from neuronkit.grad_scaling import certify


class ScaledCases(unittest.TestCase):
    def test_salvages_individual(self):
        layer = nn.Linear(2, 2, bias=False).eval().half()
        with torch.no_grad():
            layer.weight.copy_(torch.eye(2))
        x = torch.tensor([[[0.0, 0.0]], [[0.25, 0.5]], [[0.0, 0.0]]], dtype=torch.float16)
        calls = []

        def run():
            calls.append(1)
            return layer(x)

        def score(y):
            # Large *intermediate* sensitivity. The final VJP is finite.
            z = (y * 0.25).float() * torch.tensor([126464.0, 0.5, 0.0]).view(3, 1, 1)
            return z.sum(1)

        with self.assertRaisesRegex(ValueError, "nonfinite derivative"):
            measure(layer, run, score)
        with torch.no_grad():
            factors, info = checked(layer, run, score)
        self.assertEqual(len(calls), 2)
        self.assertTrue(torch.equal(info.scale[:, 0], torch.tensor([0.125, 1.0, 1.0])))
        self.assertTrue(torch.equal(info.witness[:, 0], torch.tensor([0.015625, 0.125, 0.125])))
        self.assertEqual(info.backward_calls, 6)
        self.assertEqual(info.overflow[:, 1].tolist(), [1, 0, 0])
        self.assertEqual(info.silent[:, 0].tolist(), [False, False, True])
        self.assertEqual(factors.upstream[:, 1, 0, 1].tolist(), [31616.0, 0.125, 0.0])
        self.assertEqual(info.relative.max().item(), 0.0)
        self.assertIsNone(layer.weight.grad)
        self.assertEqual(len(layer._forward_hooks), 0)

    def test_recovery_to_float(self):
        raw = torch.zeros((1, 2), dtype=torch.float16, requires_grad=True)
        y = raw.float() * 1.0e5
        v, r = certify(y, raw, (1.0, 0.5, 0.25), 0.01, 1.0e-8, max_bytes=2**20)
        self.assertGreater(v.max(), 65504)
        self.assertEqual(v.dtype, torch.float32)
        self.assertEqual(r.backward_calls, 6)
        self.assertEqual(r.scale.tolist(), [[0.5, 0.5]])

    def test_agree(self):
        m = nn.Sequential(nn.Linear(5, 4), nn.GELU(), nn.Linear(4, 2)).double().eval()
        z = torch.randn(11, 2, 5, dtype=torch.double)
        f = lambda q: q.sum(1)
        a = measure(m[0], lambda: m(z), f)
        b, stats = checked(m[0], lambda: m(z), f)
        self.assertTrue(torch.equal(a.upstream, b.upstream))
        self.assertTrue(torch.equal(a.entry, b.entry))
        self.assertEqual(stats.backward_calls, 4)
        self.assertTrue(torch.equal(a.scores, b.scores))

    def test_fail(self):
        m = nn.Linear(3, 1).half().eval()
        x = torch.zeros(4, 1, 3, dtype=torch.float16)
        z = lambda: m(x)
        with self.assertRaisesRegex(ValueError, "no second"):
            checked(m, z, lambda q: q.float().sum(1) * 1.0e8)
        with self.assertRaisesRegex(ValueError, "inconsistent"):
            checked(m, z, lambda q: q.float().sum(1) * 2.0**-24, atol=0.0)
        for opts in [
            dict(max_bytes=120),
            dict(scales=[1, 1]),
            dict(scales=[1, 0.3]),
            dict(atol=-0.1),
            dict(scales=[128]),
            dict(scales=4),
            dict(scales=[1, 0.25, 1]),
            dict(rtol=1.0),
        ]:
            with self.assertRaises(ValueError):
                checked(m, z, lambda q: q.sum(1), **opts)
        self.assertFalse(m._forward_hooks)
        self.assertTrue(torch.is_grad_enabled())
