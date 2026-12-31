import unittest
import torch
from neuronkit.reach import analyze, verify
from neuronkit.receptive import search, project


class TestReceptive(unittest.TestCase):
    def test_dual(self):
        g = torch.Generator().manual_seed(271)
        w = torch.randn(7, 277, dtype=torch.double, generator=g)
        b = torch.randn(277, dtype=torch.double, generator=g) * 0.3
        for j in (0, 5, 71, 121, 256):
            full = analyze(w, j, bias=b, steps=128)
            tiny = search(w, j, bias=b, initial=1, budget=1).result
            v = search(w, j, bias=b, initial=1, budget=20)
            cut = v.result
            verify(w, tiny, bias=b)
            verify(w, cut, bias=b)
            for trial in (tiny, cut):
                self.assertLessEqual(trial.lower, full.upper + 1.0e-10)
                self.assertGreaterEqual(trial.upper, full.lower - 1.0e-10)
            self.assertLessEqual(cut.upper, tiny.upper + 1.0e-10)
            self.assertTrue(v.trace[-1]["rivals"] <= 20)
            self.assertEqual(v.report(0.2)["status"], cut.status(0.2))
            self.assertGreaterEqual(len(v.trace), 2)

    def test_foreign_competitor(self):
        # A one-rival solution would claim a witness behind a different class.
        w = torch.tensor([[0.0, 1.0, -1.0, 0.0, 0.0], [0.0, 0.0, 0.0, 1.0, -1.0]])
        small = search(w, 0, initial=1, budget=1, request=0.1).result
        self.assertLess(small.lower, 0.0)
        self.assertEqual(small.status(0.1), "unresolved")
        large = search(w, 0, initial=1, request=0.1).result
        self.assertEqual(large.status(0.1), "outside")
        self.assertEqual(search(w, 1, initial=1, request=0.2).result.status(0.2), "witness")

    def test_project(self):
        g = torch.Generator().manual_seed(42)
        w = torch.randn(256, 20, generator=g).half()
        c = torch.rand(256, generator=g)
        p = torch.randn(20, 4, generator=g)
        parts = torch.cat([p, p], 1)
        x = project(w, parts, gain=c, block=3)
        self.assertLess(x.mismatch, 1.0e-12)
        self.assertEqual(x.reduced.shape, (4, 256))
        result = search(x.reduced, 0).result
        a = result.direction @ x.reduced
        b = x.lift(result.direction) @ w.double().T * c.double()
        torch.testing.assert_close(a, b)
        self.assertAlmostEqual(result.lower, float(b[0] - b[1:].max()), places=9)
        with self.assertRaises(ValueError):
            project(w, parts, max_bytes=2)
        with self.assertRaises(ValueError):
            project(w, parts * 0.0)
        with self.assertRaises(ValueError):
            search(x.reduced, 256)
        with self.assertRaises(ValueError):
            search(x.reduced, 0, budget=1)
        with self.assertRaises(ValueError):
            search(x.reduced, 0, max_bytes=1)
