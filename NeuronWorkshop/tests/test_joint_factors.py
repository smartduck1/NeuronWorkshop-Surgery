import torch
import unittest
from neuronkit.gqa import _Split
from neuronkit.joint_factors import measure


class TestTail(unittest.TestCase):
    def setUp(self):
        g = torch.Generator().manual_seed(7837)
        self.x = torch.randn(9, 5, 11, generator=g)
        self.w = torch.randn(7, 11, generator=g)
        self.m = _Split(self.w.clone(), 7, 1)

    def test_compare(self):
        def objectives(z):
            return z.tanh().sum(1)[:, :3]

        for width in (1, 4, 8, 11):
            with torch.no_grad():
                f, audit = measure(
                    self.m, lambda: self.m(self.x), objectives, width=width, verify=True
                )
            self.assertIsNotNone(audit)
            self.assertTrue(torch.equal(f.entry, self.x[:, :, -width:]))
            q = torch.einsum("bmtd,btk->mdk", f.upstream.double(), f.entry.double())
            self.assertEqual(len(self.m._forward_hooks), 0)
            self.assertIsNone(self.m.weight.grad)
            w = self.w.clone().requires_grad_()
            y = objectives(self.x[..., :7] @ w[:, :7].T + self.x[..., 7:] @ w[:, 7:].T)
            for i in range(3):
                g = torch.autograd.grad(y[:, i].sum(), w, retain_graph=True)[0]
                torch.testing.assert_close(q[i], g[:, -width:].double(), atol=2.0e-5, rtol=1.0e-5)

    def test_errors_restore(self):
        active = torch.is_grad_enabled()
        for invalid in [lambda: None, lambda: self.m(self.x) + self.m(self.x)]:
            with self.assertRaises(ValueError):
                measure(self.m, invalid, lambda v: v.sum(1))
        for opts in [dict(width=0), dict(width=12), dict(max_bytes=1)]:
            with self.assertRaises(ValueError):
                measure(self.m, lambda: self.m(self.x), lambda v: v.sum(1), **opts)
        with self.assertRaises(ValueError):
            measure(self.m, lambda: self.m(self.x), lambda v: v[:, 0].detach())
        self.assertEqual(len(self.m._forward_hooks), 0)
        self.assertEqual(active, torch.is_grad_enabled())
