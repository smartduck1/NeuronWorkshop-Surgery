import unittest
import torch
from neuronkit.orbit import orbit, Rotation


class RotationCases(unittest.TestCase):
    def setUp(self):
        rng = torch.Generator().manual_seed(113)
        self.x, self.z = torch.randn(2, 101, 5, generator=rng, dtype=torch.float64)
        self.inc = torch.tensor([0.3, 0.0, -0.6, 1.0, 0.2], dtype=torch.float64)

    def test_full(self):
        v = orbit(self.x, self.z, self.inc)
        inv = torch.linalg.pinv(self.x)
        k = self.z - self.x @ (inv @ self.z)
        k = k * (self.inc / k.norm(dim=0))
        op = k @ inv
        for amt in (1.0, -4.0, 0.02):
            y = v.turn(self.x, amt)
            self.assertEqual(y.dtype, torch.float64)
            self.assertTrue(
                torch.allclose(
                    y, torch.matrix_exp((op - op.T) * amt) @ self.x, atol=1.0e-10, rtol=0.0
                )
            )
            self.assertTrue(torch.allclose(y.T @ y, self.x.T @ self.x, atol=1.0e-10, rtol=0.0))
            self.assertTrue(torch.allclose(y[:, 1], self.x[:, 1], atol=1.0e-10, rtol=0.0))

    def test_inverse_and_speed(self):
        v = orbit(self.x, self.z, self.inc)
        self.assertTrue(torch.allclose(v.speed, self.inc.abs(), atol=1.0e-12))
        moved = v.turn(self.z[:, ::2], 2.0)
        self.assertTrue(torch.allclose(v.turn(moved, -2.0), self.z[:, ::2], rtol=0.0, atol=1.0e-10))
        self.assertEqual(v.basis.shape, (101, 10))

    def test_stored(self):
        x = self.x.half()
        v = orbit(x, self.z, self.inc)
        out, d = v.trial(x)
        self.assertEqual(out.dtype, x.dtype)
        self.assertTrue(torch.equal(out[:, 1], x[:, 1]))
        self.assertGreater(d["gram"], 0.0)
        self.assertLess(d["scaled_gram"], 0.001)
        self.assertEqual(d["distance"], (out.double() - x.double()).norm(dim=0).tolist())
        self.assertTrue(torch.equal(v.turn(x, 0.0, cast=True), x))

    def test_redundant(self):
        x = self.x[:7]
        v = orbit(x, self.z[:7], self.inc)
        self.assertEqual(v.basis.shape, (7, 7))
        self.assertTrue(torch.allclose(v.turn(x).T @ v.turn(x), x.T @ x, atol=1.0e-12))
        v = orbit(x, x, self.inc * 0.0)
        self.assertTrue(torch.equal(v.turn(x), x))

    def test_reject(self):
        x, z, u = self.x, self.z, self.inc
        for args in [
            (x, x, u),
            (x * 0.0, z, u),
            (x, z[:, 1:], u),
            (x, z, u[:2]),
            (x, z, u * float("inf")),
            (x, z * float("nan"), u),
            (x[:3], z[:3], u),
            (x[:, :1].expand_as(x), z, u),
        ]:
            with self.assertRaises(ValueError):
                orbit(*args)
        with self.assertRaises(ValueError):
            orbit(x, z, u, max_bytes=200)
        v = orbit(x, z, u)
        for args in [(z[:60], 1.0), (x, float("nan")), (x, "1")]:
            with self.assertRaises(ValueError):
                v.turn(*args)
        with self.assertRaises(ValueError):
            v.trial(x, max_bytes=10)
        with self.assertRaises(ValueError):
            v.turn(z, max_bytes=10)
        with self.assertRaises(ValueError):
            Rotation(v.basis, 2.0 + v.generator, v.speed).turn(z)
