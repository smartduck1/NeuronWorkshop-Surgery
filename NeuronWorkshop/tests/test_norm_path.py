import unittest
import torch
from neuronkit.norm_path import NormPath
from neuronkit.relay import transport


class Norms(unittest.TestCase):
    def setUp(self):
        g = torch.Generator().manual_seed(3951)

        def r(*shape):
            return torch.randn(*shape, dtype=torch.double, generator=g)

        n, d, c, h = 13, 72, 9, 7
        self.inner, self.post, self.final = 0.28, 0.71, 0.42
        x, z, rate, read, send = r(n, d), r(n, d), r(d), r(d, c), r(d, h)
        a = r(n, h)
        p = a.square().sum(1) + r(n).square()
        self.gate = r(n, h)
        self.args = x, z, p, a, rate, read, send
        self.tryouts = torch.stack([a, a * 0, r(n, h), r(n, h) * 13, r(n, h) * -0.125])

    def test_dense(self):
        x, z, p, a, rate, read, send = self.args
        obj = NormPath(*self.args, inner=self.inner, post=self.post, final=self.final, chunk=4)

        def score(q):
            sy = (q * q - a * a).sum(1) + p + self.inner
            c = z * (p + self.inner).sqrt()[:, None] + (q - a) @ send.T
            u = c / sy.sqrt()[:, None]
            b = u / (u.square().sum(1, keepdim=True) + self.post).sqrt()
            v = x + rate * (b - x)
            return (v / (v.square().sum(1, keepdim=True) + self.final).sqrt()) @ read

        baseline = obj.scores()
        torch.testing.assert_close(baseline, score(a), atol=1e-12, rtol=1e-12)
        reply, gradient = obj.linearize(self.tryouts, gate=self.gate)
        torch.testing.assert_close(obj.scores(self.tryouts), reply)
        for i, q in enumerate(self.tryouts):
            torch.testing.assert_close(score(q), reply[i], atol=1.0e-12, rtol=1.0e-11)
            J = torch.autograd.functional.jacobian(lambda w: score(w).sum(0), q).transpose(0, 1)
            torch.testing.assert_close(J * self.gate[:, None], gradient[i], atol=1e-11, rtol=1e-10)
        x.zero_()
        z.zero_()
        a.zero_()
        self.assertTrue(torch.equal(obj.scores(), baseline))

    def test_vs_original_implementation(self):
        x, z, p, a, rate, read, send = self.args
        k = NormPath(*self.args)
        old = transport(x, z, rate, read, send, power=p, activation=a, gate=self.gate)
        torch.testing.assert_close(k.linearize(gate=self.gate)[1], old, atol=1e-12, rtol=1e-11)
        with self.assertRaises(ValueError):
            k.scores(a[:4])
        with self.assertRaises(ValueError):
            k.linearize(gate=self.gate * float("inf"))

    def test_range(self):
        x, z, p, a, rate, read, send = self.args
        for kwargs in (dict(chunk=0), dict(max_bytes=30), dict(inner=0), dict(final=False)):
            with self.assertRaises(ValueError):
                NormPath(*self.args, **kwargs)
        with self.assertRaises(ValueError):
            NormPath(x, z, p * 0, a, rate, read, send)
        k = NormPath(*self.args, max_bytes=100000)
        with self.assertRaises(ValueError):
            k.linearize(self.tryouts)
