import unittest
import torch
from neuronkit.frontier import windows


def margins(m):
    return torch.stack(
        (torch.tensor(m, dtype=torch.float64), torch.zeros(len(m), dtype=torch.float64)), dim=1
    )


class FrontierTest(unittest.TestCase):
    def test_exhaustive(self):
        g = torch.Generator().manual_seed(882)
        n, c = 367, 12
        p = torch.randn(n, c, generator=g, dtype=torch.double)
        q = torch.randn(n, c, generator=g, dtype=torch.double)
        y = p.argmax(1)
        y[: n // 3] = q[: n // 3].argmax(1)
        labels = torch.randint(-188, 265, (n,), generator=g)
        r = windows(p, q, y, group=labels, margin=0.00001)
        grid = torch.linspace(0, 1, 1033, dtype=torch.double)
        full = torch.lerp(p, q, grid[:, None, None])
        hits = full.gather(2, y[None, :, None].expand(len(grid), -1, -1)).squeeze(2)
        other = full.scatter(2, y[None, :, None].expand(len(grid), -1, -1), -torch.inf).amax(-1)
        mask = hits >= other + 1.0e-5
        exp = torch.stack([mask[:, labels == v].all(1) for v in r.ids], 1)
        self.assertTrue(torch.equal(r.counts(grid), exp.sum(1)))
        best = r.best()
        self.assertEqual(best["status"], "selected")
        self.assertGreaterEqual(best["correct"], int(exp[exp[:, r.requires].all(1)].sum(1).max()))
        self.assertTrue(r.at(best["strength"])[r.requires].all())

    def test_disjoint(self):
        x = margins([0.8, -0.4, 0.4, 1.0, -2.0])
        y = margins([0.8, 0.6, -0.6, 1.0, -1.0])
        z = torch.zeros(5, dtype=torch.long)
        ids = torch.tensor([3, 2, 3, 4, 5])
        r = windows(
            x, y, z, group=ids, required=torch.tensor([0, 1, 1, 0, 0], dtype=torch.bool), margin=0.1
        )
        b = r.best()
        self.assertEqual(b["status"], "conflict")
        self.assertEqual(b["safe"]["opens"], {"group": 2, "row": 1})
        self.assertEqual(b["safe"]["closes"], {"group": 3, "row": 2})
        self.assertGreater(float(r.lower[-1]), 1)
        self.assertLess(float(r.upper[-1]), 0)

    def test_closed_point(self):
        r = windows(margins([0.0, 1.0]), margins([1.0, 0.0]), torch.tensor([0, 0]), margin=0.5)
        decision = r.best()
        self.assertTrue(decision["fragile"])
        self.assertEqual(decision["strength"], 0.5)
        self.assertEqual(decision["correct"], 2)
        self.assertEqual(r.counts(torch.tensor([0.0, 0.5, 1.0, 0.49])).tolist(), [1, 2, 1, 1])

    def test_pure_window(self):
        a = margins([-1.0, 3.0, -1.0])
        b = margins([3.0, -1.0, 5.0])
        z = torch.zeros(3, dtype=torch.long)
        w = windows(a, b, z, margin=0.25)
        q = w.best()
        self.assertFalse(q["fragile"])
        self.assertEqual(q["correct"], 3)
        self.assertAlmostEqual(q["strength"], 0.5)
        for opts in (dict(group=z[:2]), dict(required=z), dict(max_bytes=10), dict(margin=0.0)):
            with self.assertRaises(ValueError):
                windows(a, b, z, **opts)
        with self.assertRaises(ValueError):
            w.at(1.01)
        with self.assertRaises(ValueError):
            w.counts(torch.tensor([float("nan")]))

    def test_never(self):
        f = windows(margins([-1.0]), margins([-1.0]), torch.tensor([0]), margin=0.12)
        p = f.best()
        self.assertEqual(p["correct"], 0)
        self.assertEqual(p["strength"], 0.5)
        self.assertFalse(p["fragile"])

    def test_compiled(self):
        import importlib.util

        if importlib.util.find_spec("numba") is None:
            self.skipTest("optional numba")
        for dt in [torch.float32, torch.float64, torch.float16]:
            gen = torch.Generator().manual_seed(4619)
            x = torch.randn(32, 71, generator=gen).to(dt).T
            x[:, 2] = x[:, 5]
            z = torch.randn(71, 32, generator=gen).to(dt)
            answer = x.argmax(1)
            answer[::3] = z[::3].argmax(1)
            g = torch.randint(-17, 24, (len(x),), generator=gen)
            u = torch.rand(len(g), generator=gen) > 0.85
            for group, required in [(None, None), (g, u), (g, None), (g.sort().values, u)]:
                for control in (True, False):
                    m = torch.full((len(x),), 0.003) if control else 0.0001
                    standard = windows(x, z, answer, group=group, required=required, margin=m)
                    other = windows(
                        x, z, answer, group=group, required=required, margin=m, engine="numba"
                    )
                    self.assertTrue(
                        all(torch.equal(v, getattr(other, k)) for k, v in vars(standard).items())
                    )
                    self.assertEqual(standard.best(), other.best())
        with self.assertRaises(ValueError):
            windows(x, z, answer, engine="unknown")
