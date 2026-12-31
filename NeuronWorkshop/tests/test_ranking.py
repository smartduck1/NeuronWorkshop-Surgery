import unittest
import torch
from neuronkit.ranking import RankFit, project, gaps


class Ranking(unittest.TestCase):
    def test_top_versus_rest(self):
        q = torch.tensor([[0.0, 4.0, 4.0, -1.0], [2.0, 5.0, 1.0, 0.0]])
        y = torch.tensor([0, 1])
        result = project(q, y, 2.0)
        self.assertListEqual(result.tolist(), [[4.0, 2.0, 2.0, -1.0], [2.0, 5.0, 1.0, 0.0]])
        self.assertTrue(torch.equal(result, project(result, y, 2.0)))
        self.assertEqual(float(project(result, y, 1.0, minimum=6.0)[1, 1]), 6.0)

    def test_multiple_valid(self):
        y = torch.tensor([[True, True, False], [True, False, True], [False, True, False]])
        off = torch.tensor([[0.0, 2.0, 3.0], [1.0, 3.0, 0.0], [2.0, 1.0, 2.0]])
        fit = RankFit(torch.eye(3)).solve(
            torch.zeros(3, 3, dtype=torch.half), y, 1.0, offset=off, minimum=2.0, clearance=0.05
        )
        self.assertListEqual(fit.report["anchors"], [1, 0, 1])
        self.assertEqual(fit.report["ambiguous"], 2)
        after = fit.weight.T + off
        self.assertEqual(float(after[0, 0]), 0.0)
        self.assertTrue((gaps(after, y) >= 1.0).all())
        self.assertTrue((after.amax(1) >= 2.0).all())

    def test_shapes(self):
        rng = torch.Generator().manual_seed(3691)
        for n, d in [(6, 14), (48, 12)]:
            x = torch.randn(n, d, generator=rng)
            y = (x @ torch.randn(d, 4, generator=rng)).argmax(1)
            m = RankFit(x, ridge=0.001)
            w = torch.zeros(4, d)
            r = m.solve(w, y, 0.4, clearance=0.1)
            self.assertIsNotNone(r.weight)
            self.assertFalse(w.any())
            self.assertTrue((gaps(x @ r.weight.T, y) > 0.39).all())
            self.assertIsNone(m.solve(w, y, 0.4, radius=0.0, steps=15).weight)
            self.assertEqual(m.solve(r.weight, y, 0.4).report["trace"][-1]["step"], 0)

    def test_invalid(self):
        h = torch.ones(2, 3)
        y = torch.tensor([0, 1])
        w = torch.zeros(2, 3)
        self.assertIsNone(RankFit(h).solve(w, y, 0.1, steps=10).weight)
        with self.assertRaises(ValueError):
            RankFit(h, max_bytes=1)
        with self.assertRaises(ValueError):
            RankFit(h).solve(w, y, 0.0)
        with self.assertRaises(ValueError):
            project(h, torch.tensor([0, 3]), 1.0)
        with self.assertRaises(ValueError):
            gaps(h, torch.ones_like(h, dtype=torch.bool))

    def test_projection_enumerated(self):
        gen = torch.Generator().manual_seed(3998)
        for _ in range(25):
            origin = torch.randn(4, generator=gen, dtype=torch.double)
            margin = 0.31
            result = project(origin[None], torch.tensor([0]), margin)[0]
            distances = []
            for mask in range(8):
                active = [i for i in range(1, 4) if mask & (1 << (i - 1))]
                t = (origin[0] + (origin[active] + margin).sum()) / (1 + len(active))
                point = origin.clone()
                point[0] = t
                if active:
                    point[active] = t - margin
                if t + 1.0e-12 >= point[1:].max() + margin:
                    distances.append((point - origin).norm())
            self.assertLess(abs(float((result - origin).norm() - min(distances))), 1.0e-11)
