import unittest
import torch
from neuronkit.steer import frame, advance, redirect


class TestSteer(unittest.TestCase):
    def setUp(self):
        self.rng = torch.Generator().manual_seed(2541)
        self.rand = lambda n, d: torch.randn(n, d, dtype=torch.float64, generator=self.rng)

    def test_nearest_isometry(self):
        a = self.rand(7, 77)
        u, _, vh = torch.linalg.svd(a, full_matrices=False)
        q = frame(a)
        torch.testing.assert_close(q, u @ vh)
        torch.testing.assert_close(frame(q), q)
        self.assertEqual(frame(a.half()).dtype, torch.float32)
        torch.testing.assert_close(q @ q.T, torch.eye(7, dtype=q.dtype))

    def test_gradient(self):
        p = frame(self.rand(5, 23))
        target = frame(self.rand(3, 23), avoid=p)
        q = frame(self.rand(3, 23), avoid=p)
        first = float((q * target).sum())
        for _ in range(50):
            old = q
            q, info = advance(q, target, step=0.06, avoid=p)
            self.assertLessEqual(info["movement"], 0.060001)
            self.assertAlmostEqual(info["predicted"], float(((q - old) * target).sum()))
            self.assertLess(float((q @ p.T).norm()), 1e-10)
        self.assertGreater(float((q * target).sum()), first + 1.0)
        q2, info = advance(q, q, step=0.2, avoid=p)
        self.assertTrue(info["stationary"])
        torch.testing.assert_close(q2, q)

    def test_rotation_in_place_preserves_signal(self):
        old = frame(self.rand(3, 15))
        new = frame(self.rand(3, 15))
        w = old.T @ self.rand(3, 19)
        before = w.clone()
        r, info = redirect(w, old, new)
        torch.testing.assert_close(r.T @ r, w.T @ w)
        torch.testing.assert_close(w, before)
        torch.testing.assert_close(new @ r, old @ w)
        self.assertLess(info["leakage"], 1e-12)
        fp16, z = redirect(w.half(), old, new, relative=0.001)
        self.assertEqual(fp16.dtype, torch.float16)
        self.assertGreater(z["rounding"], 0)

    def test_fails_closed(self):
        eye = torch.eye(8)
        q = eye[:2]
        for broken in (q * 0, q.repeat(3, 1), q * torch.nan):
            with self.assertRaises(ValueError):
                frame(broken)
        with self.assertRaises(ValueError):
            frame(q, avoid=q)
        with self.assertRaises(ValueError):
            advance(q, q, step=0)
        with self.assertRaises(ValueError):
            advance(q, q, step=0.5, avoid=q)
        with self.assertRaises(ValueError):
            redirect(eye, q, eye[3:5])
        with self.assertRaises(ValueError):
            redirect(torch.zeros(8, 4), q, q)
        with self.assertRaises(ValueError):
            redirect(eye[:, :2], q, q * 2)
        with self.assertRaises(ValueError):
            redirect(eye[:, :2], q, q, relative=2)
