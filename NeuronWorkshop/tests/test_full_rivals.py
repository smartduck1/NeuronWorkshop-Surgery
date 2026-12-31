import unittest
from dataclasses import replace
import torch

from neuronkit.full_rivals import response


class TestFullRivals(unittest.TestCase):
    def example(self, n=19, d=13, k=4):
        g = torch.Generator().manual_seed(94901)

        def random(*a):
            return torch.randn(*a, dtype=torch.double, generator=g)

        return random(n, d), random(n, d), random(n).abs(), random(n, k), random(d), random(d, k)

    def test_dense(self):
        x, z, p, y, r, w = self.example()

        def norm(t):
            return t * (t.square().sum(-1, keepdim=True) + 1.0e-6).rsqrt()

        offset = torch.arange(len(x)).view(-1, 1) * 0.002
        before = norm(x * (1.0 - r) + norm(z) * r)
        for signals in (y, y[:, 0]):
            v = response(x, z, p, signals, r, w, native=before + offset, rows=5)
            expected = []
            for j in range(len(x)):
                a = signals[j].reshape(-1, 1)
                u = (z[j] * (p[j] + 1.0e-6).sqrt() + a * w.T) * (p[j] + 1.0e-6 + a.square()).rsqrt()
                t = norm(x[j] * (1.0 - r) + norm(u) * r)
                expected.append(t + offset[j])
            torch.testing.assert_close(v.dense(), torch.stack(expected), rtol=1.0e-10, atol=1.0e-11)

    def test_chunk_and_mixed(self):
        v = response(*self.example())
        w = torch.randn(93, 13, generator=torch.Generator().manual_seed(3))
        target = torch.tensor([92, 0, 5, 4])
        gain = torch.linspace(0.1, 1.0, len(w), dtype=torch.double)
        q = v.dense() @ w.double().T * gain
        desired = q[:, torch.arange(4), target].clone()
        q[:, torch.arange(4), target] = -torch.inf
        for j in [1, 11, 93]:
            measured = v.compare(w, target, gain=gain, chunk=j, rows=6)
            self.assertTrue(torch.equal(measured.rival, q.argmax(2)))
            torch.testing.assert_close(measured.margin, desired - q.amax(2))
        approx = v.compare(w, target, gain=gain, chunk=19, rows=4, multiply=torch.float16)
        self.assertLess((approx.margin - measured.margin).abs().max(), 0.02)
        self.assertEqual(approx.trials, 19 * 4 * 92)

    def test_ties_and_bounds(self):
        v = response(*self.example())
        w = torch.zeros(9, 13)
        target = torch.tensor([0, 1, 2, 3])
        q = v.compare(w, target, chunk=1)
        self.assertFalse(q.margin.any())
        self.assertTrue(torch.equal(q.rival[0], torch.tensor([1, 0, 0, 0])))
        with self.assertRaises(ValueError):
            v.dense(max_bytes=1)
        with self.assertRaises(ValueError):
            v.compare(w, target, max_bytes=1)
        with self.assertRaises(ValueError):
            v.compare(w / 0.0, target)
        with self.assertRaises(ValueError):
            v.compare(w, target + 6)
        with self.assertRaises(ValueError):
            response(*self.example(), max_bytes=1)
        with self.assertRaises(ValueError):
            replace(v, scale=v.scale / 0.0).compare(w, target)
