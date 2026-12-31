import unittest
import torch
from neuronkit.subspace import Span


class OutputLiftTests(unittest.TestCase):
    def test_movement(self):
        rng = torch.Generator().manual_seed(3000)

        def rand(*shape):
            return torch.randn(*shape, generator=rng, dtype=torch.double)

        a = rand(3, 8)
        b = rand(2, 8)
        w = rand(8, 4)
        target = rand(3, 4)
        c = Span.of(a, protect=torch.cat([b, b]))
        q = c.lift(w, target)
        self.assertEqual(q.report["rank"], 2)
        reference = w + torch.linalg.pinv(torch.cat([a, b])) @ torch.cat(
            [target - a @ w, 0.0 * (b @ w)]
        )
        torch.testing.assert_close(q.weight, reference)
        torch.testing.assert_close(b @ q.weight, b @ w)
        torch.testing.assert_close(c.observe(q.weight), target)
        self.assertIsNone(c.lift(w, target, radius=0.0).weight)
        c.inverse[0, 0] += 1
        with self.assertRaises(ValueError):
            c.observe(w)

    def test_blocked(self):
        eye = torch.eye(5)
        with self.assertRaises(ValueError):
            Span.of(eye[:2], protect=eye[1:3])
        with self.assertRaises(ValueError):
            Span.of(eye[:2], max_bytes=7)
        with self.assertRaises(ValueError):
            Span.of(torch.zeros(2, 8))
        with self.assertRaises(ValueError):
            Span.of(eye[:2], protect=eye[:, 0:2])

    def test_rounding(self):
        p = Span.of(torch.eye(3)[:1])
        w = torch.zeros(3, 1, dtype=torch.float16)
        y = torch.tensor([[1.0002]])
        self.assertIsNone(p.lift(w, y).weight)
        r = p.lift(w, y, target_error=0.001)
        self.assertEqual(r.weight.dtype, torch.float16)
        self.assertEqual(float(r.weight[0]), 1.0)
        self.assertTrue(torch.equal(w[1:], r.weight[1:]))
