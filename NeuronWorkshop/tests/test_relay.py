import unittest
import torch
from neuronkit.relay import relay, normalized


class RelayTests(unittest.TestCase):
    def inputs(self):
        g = torch.Generator().manual_seed(4555)

        def v(*s):
            return torch.randn(*s, generator=g, dtype=torch.float64)

        return v(19, 11), v(19, 11), v(11).abs(), v(11, 4)

    def test_jacobian(self):
        x, z, r, w = self.inputs()
        for eps in (0.0, 1e-6, 0.6):
            out = relay(x, z, r, w[:, :3], quiet=w[:, 3:], chunk=4, eps=eps)
            z1 = z.detach().requires_grad_()
            h = normalized(x, z1, r, eps=eps) @ w
            reference = torch.stack(
                [
                    torch.autograd.grad(t, z1, retain_graph=True)[0].sum(0)
                    for t in h.mean(0).unbind()
                ],
                dim=1,
            )
            self.assertTrue(torch.allclose(out.mean_gradient, reference, atol=1e-12, rtol=1e-12))
            self.assertLess(out.residual, 1e-12)
            self.assertTrue(
                torch.allclose(
                    out.weight, torch.linalg.pinv(reference.T)[:, :3], atol=1e-10, rtol=1e-10
                )
            )
            for i in range(3):
                a = out.weight[:, i] * 1e-6
                d = (
                    (normalized(x, z + a, r, eps=eps) - normalized(x, z - a, r, eps=eps)) @ w
                ).mean(0) / 2e-6
                self.assertTrue(
                    torch.allclose(d, torch.eye(4, dtype=d.dtype)[i], atol=1e-7, rtol=1e-6)
                )

    def test_scale_and_budget(self):
        x, z, r, w = self.inputs()
        a = relay(x, z, r, w, chunk=1)
        b = relay(x, z, r, w * 10, max_bytes=12345)
        self.assertTrue(torch.allclose(a.weight, b.weight * 10))
        for kw in (dict(quiet=w[:, :2]), dict(chunk=0), dict(max_bytes=5), dict(eps=-1)):
            with self.assertRaises(ValueError):
                relay(x, z, r, w, **kw)
        with self.assertRaises(ValueError):
            relay(x, z, r * 0, w)
        with self.assertRaises(ValueError):
            relay(x, z * 0, r, w, eps=0)
