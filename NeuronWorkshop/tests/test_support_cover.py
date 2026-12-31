from itertools import combinations
import unittest

import torch

from neuronkit.support_cover import strongest, extend


def brute(data, limit):
    k = min(limit, data.size(1))
    return max(
        float(data[:, subset].amax(1).min()) for subset in combinations(range(data.size(1)), k)
    )


class SupportCoverTests(unittest.TestCase):
    def test_small_exact(self):
        g = torch.Generator().manual_seed(1823)
        for n, m in [(1, 1), (13, 1), (1, 13), (2, 9), (9, 8), (14, 12)]:
            for k in (1, 2, 3, 6):
                for z in [
                    torch.randn(n, m, generator=g),
                    torch.randint(-2, 3, (n, m), generator=g).float(),
                ]:
                    r = strongest(z, limit=k)
                    self.assertEqual(r.lower, brute(z, k))
                    self.assertEqual(r.upper, r.lower)
                    self.assertEqual(r.lower, float(z[:, list(r.chosen)].amax(1).min()))
                    self.assertTrue(r.stats["exact"] and len(r.chosen) <= k)
                    v = strongest(z, limit=k, max_nodes=1)
                    self.assertLessEqual(v.lower, r.lower)
                    self.assertGreaterEqual(v.upper, r.upper)

    def test_complementary(self):
        pos = torch.tensor([[1.0, -1.0], [-1.0, 1.0], [0.2, 0.2]])
        neg = torch.tensor([[-1.0, -0.5], [-1.0, 0.0], [0.0, 0.0]])
        weights = torch.tensor([[1.0, 0.0], [0.0, -1.0], [0.0, 1.0], [0.25, 0.0]])
        failed = extend(pos, neg, weights, limit=1)
        self.assertIsNone(failed.added)
        self.assertEqual("blocked", failed.report["status"])
        q = extend(pos, neg, weights, limit=2)
        self.assertEqual(q.report["status"], "verified")
        self.assertAlmostEqual(q.report["radius"], 0.08, places=6)
        self.assertTrue(q.added(pos[None]).eq(1.0).all())
        self.assertFalse(q.added(neg[None]).any())
        self.assertEqual(set(q.cover.chosen), {0, 2})
        self.assertTrue(q.added(pos[None] - 0.07).eq(1.0).all())
        self.assertFalse(q.added(neg[None] + 0.07).any())
        self.assertIsNone(extend(pos, neg, weights, minimum=0.25).added)

    def test_precision(self):
        neg = torch.tensor([[1.0]], dtype=torch.float64)
        pos = neg + 1.0e-11
        r = extend(pos, neg, torch.ones(1, 1))
        self.assertIsNone(r.added)
        self.assertEqual("precision", r.report["status"])

    def test_limit(self):
        x = torch.eye(11)
        v = strongest(x, limit=11, max_nodes=1)
        self.assertEqual(v.lower, 0.0)
        self.assertEqual(v.upper, 1.0)
        self.assertFalse(v.stats["exact"])
        r = extend(x, torch.zeros(1, 11), x, limit=11, max_nodes=1)
        self.assertIsNone(r.added)
        self.assertEqual("unresolved", r.report["status"])
        self.assertEqual(11, len(strongest(x, limit=11).chosen))
        with self.assertRaises(ValueError):
            strongest(x / 0.0)
        with self.assertRaises(ValueError):
            strongest(x, max_bytes=1)
        with self.assertRaises(ValueError):
            strongest(x, limit=True)
        with self.assertRaises(ValueError):
            extend(x, x, x * 0.0)
        with self.assertRaises(ValueError):
            extend(x, x, x, max_bytes=1)

    def test_compiled(self):
        import importlib.util

        if importlib.util.find_spec("numba") is None:
            self.skipTest("optional CPU compiler unavailable")
        g = torch.Generator().manual_seed(9765)
        for n, m in [(1, 1), (3, 11), (31, 13), (63, 25), (64, 17)]:
            x = torch.randn(n, m, generator=g, dtype=torch.double)
            for table in (x, x.round(), x[:, ::2], x * 0.0):
                for k in (1, 2, 3):
                    result = strongest(table, limit=k, engine="numba")
                    slow = strongest(table, limit=k)
                    self.assertTrue(result.stats["exact"])
                    self.assertEqual(result.lower, slow.lower)
                    actual = table[:, list(result.chosen)].amax(1)
                    self.assertEqual(float(actual.min()), result.lower)
                    self.assertEqual(
                        (actual == result.lower).nonzero().flatten().tolist(),
                        result.stats["bottlenecks"],
                    )
                    small = strongest(table, limit=k, max_nodes=1, engine="numba")
                    self.assertLessEqual(small.lower, result.lower)
                    self.assertGreaterEqual(small.upper, result.upper)
        with self.assertRaises(ValueError):
            strongest(torch.tensor([[float("nan")]]), engine="numba")
        with self.assertRaises(ValueError):
            strongest(x, engine="not a solver")
