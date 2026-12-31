import unittest
from importlib.util import find_spec
import torch
from neuronkit.mixtures import choose


def make(old, deltas):
    def logits(x):
        y = torch.as_tensor(x, dtype=torch.double)
        return torch.stack((y, torch.zeros_like(y)), -1)

    return logits(old), logits(deltas), torch.zeros(len(old), dtype=torch.long)


class TestMixtures(unittest.TestCase):
    def test_unreachable(self):
        base, d, y = make([1, -2], [[0.1, 1.0]])
        r = choose(base, d, y)
        self.assertTrue(torch.equal(r.coefficients, torch.zeros(1)))
        self.assertEqual(r.report["unreachable"], [1])
        r = choose(base, d, y, require=torch.tensor([False, True]))
        self.assertIsNone(r.coefficients)
        self.assertEqual(r.report["conflicts"], [1])
        with self.assertRaises(ValueError):
            r.combine(base, base[None])

    def test_bad(self):
        base, d, y = make([0.9, -0.2], [[0.2, 0.6]])
        for kw in (
            dict(groups=y[:-1]),
            dict(require=y),
            dict(max_bytes=8),
            dict(nodes=False),
            dict(priority=y - 1),
            dict(margin=0.0),
            dict(budget=float("inf")),
            dict(signed="no"),
        ):
            with self.assertRaises(ValueError):
                choose(base, d, y, **kw)
        with self.assertRaises(ValueError):
            choose(base, d + float("inf"), y)


@unittest.skipUnless(find_spec("scipy.optimize") if find_spec("scipy") else False, "optional SciPy")
class TestSearch(unittest.TestCase):
    def test_two_complementary(self):
        base, d, y = make([0.8, -0.2, -0.25], [[-1.0, 1.0, 0.0], [-0.3, 0.0, 1.0]])
        r = choose(base, d, y, margin=0.1)
        self.assertEqual(r.report["solver"]["status"], 0)
        self.assertEqual(r.report["gained"], [1, 2])
        self.assertEqual(r.report["protected_lost"], [])
        self.assertTrue(
            torch.allclose(r.coefficients, torch.tensor([0.3, 0.35], dtype=torch.double))
        )
        m = r.combine(base, d + base)
        self.assertTrue((m[:, 0] >= 0.1 - 1e-12).all())
        with self.assertRaises(ValueError):
            r.combine(base, d[:1] + base)
        with self.assertRaises(ValueError):
            r.combine(base, d + base, max_bytes=1)

    def test_protection_has_no_slack(self):
        base, d, y = make([0.35, -0.45], [[-1.0, 1.0]])
        q = choose(base, d, y, priority=torch.tensor([1, 1000]))
        self.assertEqual(q.report["protected_lost"], [])
        self.assertEqual(q.report["after"], 1)
        self.assertEqual(q.coefficients.tolist(), [0.0])
        r = choose(base, d, y, require=torch.ones_like(y, dtype=torch.bool))
        self.assertIsNone(r.coefficients)
        self.assertEqual(r.report["solver"]["status"], 2)

    def test_signed(self):
        base, d, y = make([0.4, -0.45], [[0.1, -1.0]])
        self.assertFalse(choose(base, d, y).report["gained"])
        q = choose(base, d, y, signed=True, margin=0.1)
        self.assertEqual(q.report["gained"], [1])
        self.assertAlmostEqual(q.coefficients.item(), -0.55)

    def test_groups_and_priority(self):
        base, d, y = make(
            [-0.7, -0.7, -0.7, -0.3, -0.3], [[1.0, 1.0, 1.0, 0.0, 0.0], [0.0, 0.0, 0.0, 1.0, 1.0]]
        )
        g = torch.tensor([77, 77, 77, 14, 15])
        r = choose(base, d, y, groups=g)
        self.assertEqual(r.report["gained"], [14, 15])
        r = choose(base, d, y, groups=g, priority=torch.tensor([3, 3, 3, 1, 1]))
        self.assertEqual(r.report["gained"], [77])
        a = torch.cat([base, base - 1.0], 1)
        directions = torch.cat([d, d], -1)
        ok = torch.tensor([[True, False, True, False]] * 5)
        u = choose(a, directions, ok, groups=g)
        self.assertEqual(u.report["gained"], [14, 15])

    def test_random_grid_bounds(self):
        from neuronkit.frontier import windows

        for seed in range(10):
            gen = torch.Generator().manual_seed(seed + 798)
            a = torch.randn(42, 5, generator=gen, dtype=torch.double)
            d = torch.randn(1, 42, 5, generator=gen, dtype=torch.double)
            y = torch.randint(0, 5, (42,), generator=gen)
            groups = torch.randint(-100, 100, (42,), generator=gen)
            p = windows(a, a + d[0], y, group=groups, margin=0.025)
            best = p.best()
            q = choose(a, d, y, groups=groups, margin=0.025)
            if best["status"] == "conflict":
                self.assertIsNone(q.coefficients)
            else:
                self.assertIsNotNone(q.coefficients)
                self.assertEqual(q.report["met"], best["correct"])
                self.assertFalse(q.report["protected_lost"])
