import unittest
import torch
from neuronkit.transmit import Transmission, fit
from neuronkit.imprint import transfer


def unit(x, eps):
    return x * torch.rsqrt(x.square().sum(-1, keepdim=True) + eps)


class TestTransmission(unittest.TestCase):
    def test_equivalence_and_gradients(self):
        g = torch.Generator().manual_seed(19)

        def draw(*shape):
            return torch.randn(*shape, dtype=torch.double, generator=g)

        n, d, k, h, c = 17, 21, 6, 4, 9
        x = draw(n, d)
        pre = draw(n, d)
        rate = draw(d)
        power = draw(n).square()
        f = draw(n, h)
        a, b = draw(d, c), draw(d, k)
        # Large epsilons make incorrect treatment of column and
        # activation changes easy to detect.
        e1, e2, e3 = 0.3, 0.2, 0.05
        z = pre * torch.rsqrt(power[:, None] + e1)
        system = Transmission(x, z, power, f, rate, a, b, chunk=3, inner=e1, post=e2, final=e3)
        want = unit(x + rate * (unit(z, e2) - x), e3) @ a
        torch.testing.assert_close(system.baseline, want, atol=1.0e-12, rtol=1.0e-12)
        for coeff in [draw(k, h), draw(5, k, h)]:
            coeff.requires_grad_(True)
            columns = system.columns(coeff)
            whole = (pre + f @ columns.transpose(-1, -2)) * torch.rsqrt(
                (power + f.square().sum(1) + e1)[:, None]
            )
            direct = unit((1 - rate) * x + rate * unit(whole, e2), e3) @ a
            expected = torch.autograd.grad(direct.square().sum(), coeff)[0]
            found = system.scores(coeff)
            observed = torch.autograd.grad(found.square().sum(), coeff)[0]
            torch.testing.assert_close(found, direct, atol=1.0e-12, rtol=1.0e-12)
            torch.testing.assert_close(observed, expected, atol=1.0e-10, rtol=1.0e-10)
            change = (f @ columns.transpose(-1, -2)).norm(dim=-1) / pre.norm(dim=-1)
            torch.testing.assert_close(system.movement(coeff), change, atol=1.0e-12, rtol=1.0e-12)
        with self.assertRaises(ValueError):
            system.scores(draw(k, h + 1))
        with self.assertRaises(ValueError):
            Transmission(x, z, power, f, rate, a, b, max_bytes=512)

    def test_fixed_geometry_and_fit(self):
        y = torch.eye(4)

        def prepare(f):
            return Transmission(y, -y, torch.ones(4), f, torch.ones(4), y, y)

        with torch.inference_mode():
            p = prepare(y)
            target = y == 1
            q = fit(p, target, steps=64, margin=0.5, step=0.1, cap=3.0)
        self.assertEqual(q.report["status"], "feasible")
        self.assertTrue(torch.equal(p.scores(q.coefficients).argmax(1), torch.arange(4)))
        bad = prepare(0 * y)
        self.assertIsNone(fit(bad, target, steps=5, margin=0.1).coefficients)
        self.assertIsNone(fit(p, target, rivals=torch.full((4, 2), 10.0), steps=5).coefficients)
        with self.assertRaises(ValueError):
            fit(p, target, margin=-1.0)
        with self.assertRaises(ValueError):
            fit(p, ~(y < 0))
        with self.assertRaises(ValueError):
            p.columns(y[:3])

    def test_native_transfer(self):
        g = torch.Generator().manual_seed(17)
        f = torch.randn(32, 8, generator=g)
        a = torch.randn(8, 50, generator=g)
        z = f @ a
        expected = transfer(f, z, method="forward", ridge=1.0e-5, unit=False)
        torch.testing.assert_close(expected.columns, a.T, rtol=1.0e-5, atol=1.0e-5)
        b = transfer(f, z, method="reverse", relay="project", rate=torch.ones(50))
        self.assertEqual(b.columns.shape, (50, 8))
        torch.testing.assert_close(b.columns.norm(dim=0), torch.ones(8))
        with self.assertRaises(ValueError):
            transfer(f, z, max_bytes=100)
        with self.assertRaises(ValueError):
            transfer(f, z, relay="invert")
        with self.assertRaises(ValueError):
            transfer(0 * f, z)
