import unittest
import numpy as np
import torch
from neuronkit.blend_bound import Path
from neuronkit.environments import expose


class BlendBarrier(unittest.TestCase):
    def test_interval(self):
        s = np.array([[2.0, 8.0], [9.0, 3.0], [1.0, 1.0]])
        y = np.array([True, True, False])
        path = Path(s, y, [np.zeros((1, 2))])
        best = path.maximize()
        self.assertTrue(best.resolved)
        self.assertAlmostEqual(best.sample.gap, 4.5)
        self.assertAlmostEqual(best.sample.mix, 7 / 12)
        region = path.range(3.0)
        self.assertEqual(region["status"], "bounded")
        for a, b in zip(region["inner"], [1 / 3, 5 / 6]):
            self.assertAlmostEqual(a, b)
        self.assertEqual(path.range(6.0)["status"], "empty")
        self.assertEqual(path.range(-2.0)["inner"], [0.0, 1.0])
        self.assertFalse(path.maximize(rounds=2).resolved)

    def test_supporting_planes(self):
        rng = np.random.default_rng(987)
        for k in range(40):
            targets = np.arange(20) < 10
            s = rng.normal(size=(20, 2))
            s[targets, :] += 10.0
            d = rng.normal(size=(6, 2))
            extra = rng.normal(size=(6, 2))
            h = rng.normal(size=(8, 2))
            h[:4, :] += 7.0
            p = Path(s, targets, [d, extra], guard=(h, np.arange(8) < 4))
            score = p.maximize()
            self.assertTrue(score.resolved)
            t = np.linspace(0.0, 1.0, 3003)

            def val(m):
                return m[:, 0:1] + (m[:, 1:] - m[:, 0:1]) * t

            states = val(s)
            positive = np.minimum(
                states[:10].min(0) + val(d).min(0) + val(extra).min(0), val(h)[:4].min(0)
            )
            negative = np.maximum(
                states[10:].max(0) + val(d).max(0) + val(extra).max(0), val(h)[4:].max(0)
            )
            g = positive - negative
            self.assertGreaterEqual(score.ceiling + 1.0e-11, float(g.max()))
            self.assertGreaterEqual(score.sample.gap + 1.0e-9, float(g.max()))
            self.assertLess(score.sample.gap - float(g.max()), 0.004)
            for v in score.checked:
                self.assertTrue((v.bound(t) >= g - 1.0e-11).all())

    def test_directions(self):
        rng = torch.Generator().manual_seed(123)
        x = torch.randn(20, 7, generator=rng)
        y = torch.arange(len(x)) < 10
        d = [torch.randn(8, 7, generator=rng)]
        w = torch.randn(2, 7, generator=rng, dtype=torch.double)
        path = Path.project(x, y, d, w)
        q = path.maximize()
        direction = w.lerp(w[1], q.sample.mix)[:1]
        z = expose(x, y, d, direction)
        self.assertAlmostEqual(float(z.gap), q.sample.gap)
        with self.assertRaises(ValueError):
            path.at(1.5)
        with self.assertRaises(ValueError):
            path.maximize(tolerance=-1.0)
        with self.assertRaises(ValueError):
            path.range(float("nan"))
        with self.assertRaises(ValueError):
            Path.project(x, y, d, w, max_bytes=4)
