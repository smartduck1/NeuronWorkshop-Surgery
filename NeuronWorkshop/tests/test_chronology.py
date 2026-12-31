import unittest, torch, math
from neuronkit.chronology import TemporalReceiver, variance_parts


class Chronology(unittest.TestCase):
    def setUp(self):
        self.rng = torch.Generator().manual_seed(473)

    def test_train(self):
        z = torch.randn(5, 3, 7, 12, dtype=torch.double, generator=self.rng)
        y = torch.randn(5, 2, dtype=torch.double, generator=self.rng)
        y -= y.mean(0)
        ref = torch.randn(12, 2, dtype=torch.double, generator=self.rng)
        g = torch.linspace(0.75, 1.5, 7, dtype=torch.double)
        t = TemporalReceiver(z, y, strength=g)
        target = (y[:, None, None, :] * g[None, None, :, None]).expand(-1, 3, -1, -1).reshape(-1, 2)
        center = z.mean((0, 1), keepdim=True)
        last = z.mean(1, keepdim=True)
        noise = z - last
        for b, a in ((1.0, 1.0), (0.0, 1.0), (3.0, 0.25), (10.0, 2.0)):
            x = (noise * math.sqrt(a) + (last - center) + center * math.sqrt(b)).reshape(-1, 12)
            want = torch.linalg.solve(
                x.T @ x + 0.015 * torch.eye(12, dtype=x.dtype), x.T @ target + 0.015 * ref
            )
            got = t.fit(ridge=0.015, prior_weight=a, context_weight=b, reference=ref)
            torch.testing.assert_close(got, want, rtol=1.0e-9, atol=1.0e-9)

    def test_parts_and_generalization(self):
        y = torch.tensor([[-1.0], [1.0]])
        last = y.view(2, 1, 1, 1).expand(2, 2, 3, 1)
        old = last.transpose(0, 1)
        z = torch.cat([last + 3 * old, old, old * last], -1)
        v = variance_parts(z)
        self.assertAlmostEqual(v["last_fraction"], 1 / 12)
        w = TemporalReceiver(z, y).fit(ridge=1.0e-5, prior_weight=15.0)
        self.assertGreater(variance_parts(z.double() @ w)["last_fraction"], 0.99999)
        fresh = last[:, :, :1] - old[:, :, :1] * 4
        self.assertEqual(variance_parts(torch.zeros_like(fresh))["last_fraction"], None)
        new = torch.randn(4, 7, 2, 1, generator=self.rng)
        history = torch.randn(4, 7, 2, 1, generator=self.rng)
        trial = torch.cat([new + 3 * history, history, history * new], -1)
        torch.testing.assert_close(trial @ w.float(), new, atol=1e-4, rtol=1e-4)

    def test_invalid(self):
        x = torch.ones(2, 3, 4, 5)
        y = torch.tensor([[-1.0], [1.0]])
        with self.assertRaises(ValueError):
            TemporalReceiver(x, y + 1)
        with self.assertRaises(ValueError):
            TemporalReceiver(x, y, max_bytes=2)
        with self.assertRaises(ValueError):
            variance_parts(x[:, 0])
        with self.assertRaises(ValueError):
            TemporalReceiver(x, y, strength=y)
        with self.assertRaises(ValueError):
            TemporalReceiver(x, y).fit(prior_weight=-1)
