import unittest
import numpy as np
from neuronkit.blend_bound import Path
from neuronkit.blend_index import Index


class BlendIndex(unittest.TestCase):
    def test_grid(self):
        rng = np.random.default_rng(1324)
        for i in range(24):
            n = 30
            scores = rng.normal(size=(n, 2))
            src = Path(
                scores,
                np.arange(n) < 8,
                [rng.normal(size=(30, 2)) for _ in range(3)],
                guard=None if i % 2 else (rng.normal(size=(9, 2)), np.arange(9) < 4),
            )
            for trim in (False, True):
                index = Index(src, trim=trim)
                self.assertLessEqual(index.retained, index.original)
                nsteps = 147 + i
                values = np.array([src.at(t / nsteps).gap for t in range(nsteps + 1)])
                for a, b in [(0, nsteps), (1, 11), (21, nsteps - 15), (2, 2)]:
                    answer = index.best(nsteps, first=a, last=b)
                    self.assertEqual(answer.gap, values[a : b + 1].max())
                    self.assertTrue(a <= answer.index <= b and answer.cross_checked)

    def test_ties(self):
        x = np.ones((8, 2), dtype=np.float64)
        y = np.arange(len(x)) < 3
        t = Path(x, y, [x, x, x])
        a = Index(t)
        self.assertEqual(a.retained, a.original)
        self.assertEqual(a.best(65536).gap, 0.0)
        self.assertEqual(a.best(12, first=3, last=4).index, 3)
        with self.assertRaises(ValueError):
            a.best(0)
        with self.assertRaises(ValueError):
            a.best(10, first=11)
        with self.assertRaises(ValueError):
            a.best(10, engine="missing")
        with self.assertRaises(ValueError):
            Index(t, max_bytes=12)

    def test_endpoint_dominance(self):
        t = np.arange(64)
        s = np.stack([t, t], 1)
        path = Path(s, t < 32, [s])
        a = Index(path)
        self.assertEqual(a.retained, 4)
        self.assertEqual(a.original, 128)
        self.assertEqual(a.best(199).gap, -126.0)
        self.assertLess(a.bytes, 1024)

    def test_compiled(self):
        try:
            import numba  # noqa: F401  Check that the compiler imports successfully.
        except ImportError:
            self.skipTest("optional compiler")
        rng = np.random.default_rng(7644)
        for with_guard in (False, True):
            w = rng.normal(size=(400, 2))
            y = np.arange(len(w)) < 201
            p = Path(w, y, [w * 0.2, w * -0.3], guard=(w * 1.5, y) if with_guard else None)
            for trim in (True, False):
                index = Index(p, trim=trim)
                direct = index.best(307, engine="numba")
                best = max(p.at(i / 307).gap for i in range(308))
                self.assertEqual(direct.gap, best)
                self.assertLess(direct.evaluations, 24)
