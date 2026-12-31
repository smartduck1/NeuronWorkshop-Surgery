import unittest
import torch
from neuronkit.insulation import design, measure


class Bounds(unittest.TestCase):
    def setUp(self):
        self.x = torch.tensor(
            [[1.0, 0.0, 0.1], [1.0, 0.5, 0.2], [0.9, 0.0, 0.0], [1.1, -0.5, 0.2]],
            dtype=torch.float16,
        )
        self.q = -self.x

    def test_rounded_and_scaled(self):
        for dtype in (torch.float16, torch.float32, torch.bfloat16):
            for gain in (1.0, 256.0):
                saved = self.x.clone()
                result = design(self.x, self.q, low=10.0, high=80.0, gain=gain, dtype=dtype)
                self.assertEqual(result.report["status"], "accepted")
                w = result.weight
                self.assertTrue(w.dtype == dtype and w.shape == (3,) and not w.requires_grad)
                self.assertTrue(torch.equal(self.x, saved))
                good = measure(self.x, w, gain=gain, chunk=1)
                dark = measure(self.q, w, gain=gain)
                self.assertTrue(
                    (good >= 10.0).all() and (good <= 80.0).all() and (dark <= -32.0).all()
                )
                self.assertTrue((torch.nn.functional.silu(dark.half()) == 0).all())
                length = gain * float(w.double().norm())
                self.assertAlmostEqual(
                    result.report["sign_radius"], float(torch.cat([good, -dark]).min()) / length
                )
                self.assertAlmostEqual(
                    result.report["slack_radius"],
                    min(float(good.min()) - 10, 80 - float(good.max()), -32 - float(dark.max()))
                    / length,
                )

    def test_obstruction(self):
        self.assertIsNone(design(self.x, self.x, passes=3).weight)
        self.assertIsNone(design(self.x, self.q, max_norm=0.01).weight)
        z = design(torch.zeros_like(self.x), self.q)
        self.assertIsNone(z.weight)
        self.assertEqual(z.report["status"], "incompatible")

    def test_invalid(self):
        for kwargs in (
            dict(dtype=torch.long),
            dict(max_bytes=1),
            dict(gain=0.0),
            dict(low=80),
            dict(off=float("inf")),
            dict(ridge=-1.0),
            dict(reserve=True),
            dict(chunk=0),
            dict(max_norm=-1),
        ):
            with self.assertRaises(ValueError):
                design(self.x, self.q, **kwargs)
        for q in (self.q[:0], self.q.float(), self.q[:, 1:], self.q * float("nan")):
            with self.assertRaises(ValueError):
                design(self.x, q)
        with self.assertRaises(ValueError):
            measure(self.x, self.x)
        with self.assertRaises(ValueError):
            measure(self.x, self.x[0], gain=False)

    def test_interior_needs_repair(self):
        ans = design(self.x, self.q, low=24.0, high=90.0, off=40.0, ridge=500.0)
        self.assertIsNotNone(ans.weight)
        self.assertGreater(len(ans.report["solve"]["trace"]), 1)
