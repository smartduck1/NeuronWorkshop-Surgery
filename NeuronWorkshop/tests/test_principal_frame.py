import math
import unittest
import torch
from neuronkit.principal_frame import separate


class PrincipalTests(unittest.TestCase):
    def test_recover(self):
        g = torch.Generator().manual_seed(93718)
        u = torch.randn(30, 4, dtype=torch.double, generator=g)
        v = torch.randn(30, 5, dtype=torch.double, generator=g)
        v[:, :3] += u[:, :3] * 5
        u = torch.cat([u, u[:, :2]], 1)
        for theta in (0.07, 0.4, 1.4, math.pi / 2):
            w = separate(u, v, theta)
            self.assertEqual(w.report["earlier_rank"], 4)
            self.assertGreaterEqual(w.report["after"], theta - 1.0e-6)
            a = torch.randn(10, 6, dtype=torch.double, generator=g) @ u.T
            b = torch.randn(10, 5, dtype=torch.double, generator=g) @ w.weight.T
            t = w.read(a + b)
            torch.testing.assert_close(t.earlier, a)
            torch.testing.assert_close(t.incoming, b)
            torch.testing.assert_close(t.remainder, torch.zeros_like(b))
            torch.testing.assert_close(w.weight.T @ w.weight, v.T @ v)

    def test_collision(self):
        e = torch.eye(8, dtype=torch.double)
        a = e[:, [0, 1]]
        b = e[:, [0, 2, 3, 2]]
        with self.assertRaisesRegex(ValueError, "reserve"):
            separate(a, b, 0.9)
        with self.assertRaises(ValueError):
            separate(a, b, 0.9, reserve=b)
        q = separate(a, b, 0.9, reserve=e[:, 4:5])
        self.assertEqual(q.report["reserve_used"], 1)
        self.assertEqual(q.report["incoming_rank"], 3)
        self.assertAlmostEqual(q.report["after"], 0.9, places=7)
        torch.testing.assert_close(q.weight.T @ q.weight, b.T @ b)
        self.assertTrue(torch.equal(b, e[:, [0, 2, 3, 2]]))

    def test_storage_and_budget(self):
        g = torch.Generator().manual_seed(81)
        a, b = [torch.randn(28, 4, generator=g) for _ in range(2)]
        q = separate(a, b, 0.97, storage=torch.float16)
        self.assertEqual(q.weight.dtype, torch.float16)
        self.assertLess(q.report["distortion"], 0.005)
        with self.assertRaises(ValueError):
            separate(a, b, 0.5, max_bytes=256)
        with self.assertRaises(ValueError):
            separate(a, b, 0.6, storage=torch.float16, distortion=1.0e-10)
        with self.assertRaises(ValueError):
            q.read(a.T, max_bytes=42)
        with self.assertRaises(ValueError):
            separate(a[:5], b[:5], 0.81)
        with self.assertRaises(ValueError):
            separate(a, b, 0.0)

    def test_no_excess(self):
        e = torch.eye(6)
        a = e[:, :2]
        b = e[:, 2:4]
        w = separate(a, b, 1.5)
        torch.testing.assert_close(w.weight, b)
        self.assertEqual(w.report["moved"], 0)
