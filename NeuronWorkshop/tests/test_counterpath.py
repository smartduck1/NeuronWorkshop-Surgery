import torch
import unittest
from neuronkit.counterpath import correspondence, contrast


class NaturalTrial(unittest.TestCase):
    def setUp(self):
        self.a = torch.randn(12, 7, 3, 4, generator=torch.Generator().manual_seed(872))
        self.index = torch.arange(12) ^ 1
        self.b = self.a[self.index]
        self.windows = torch.arange(7)[None, :].expand(12, -1) > 3

    def test_agreement_and_invariance(self):
        r = correspondence(self.a, self.b, self.index, max_bytes=20000)
        self.assertEqual(r.summary["both"], 6)
        self.assertEqual(r.summary["maximum"], 0.0)
        self.b[0, 2, 0] = 4.0
        self.b[1, 0] = 2.0
        r = correspondence(self.a, self.b, self.index)
        self.assertEqual(r.summary["matched"], 10)
        self.assertEqual(r.summary["both"], 5)
        r = correspondence(self.a, self.b, self.index, mask=self.windows)
        self.assertEqual(r.summary["both_informative"], 6)
        r = correspondence(self.a * 0, self.b * 0, self.index)
        self.assertEqual(r.summary["matched"], 12)
        self.assertEqual(r.summary["informative"], 0)

    def test_tolerance(self):
        r = correspondence(self.a, self.b + 0.01, self.index, atol=0.011)
        self.assertEqual(r.summary["matched"], 12)
        r = correspondence(self.a, self.b + 0.01, self.index, atol=0.009)
        self.assertEqual(r.summary["matched"], 0)
        r = correspondence(self.a, self.b * 1.01, self.index, rtol=0.011)
        self.assertEqual(r.summary["matched"], 12)

    def test_guard(self):
        a = self.a
        b = self.b
        p = self.index
        for q in [torch.arange(12), p[:10], p.roll(1), p * 0]:
            with self.assertRaises(ValueError):
                correspondence(a, b, q)
        for q in [self.windows.clone(), self.windows[:, 1:], self.windows * 1]:
            q[0, 6 if q.size(1) == 7 else 5] = False
            with self.assertRaises(ValueError):
                correspondence(a, b, p, mask=q)
        with self.assertRaises(ValueError):
            correspondence(a, b, p, max_bytes=32)
        with self.assertRaises(ValueError):
            correspondence(a, b * torch.nan, p)

    def test_joint(self):
        a = torch.tensor([0.0, 1.0, 2.0, 3.0])
        b = a + torch.tensor([1.0, 1.0, -1.0, 1.0])
        cut = a * 0.0
        arm = cut + torch.tensor([0.0, 0.25, 0.0, 0.0])
        sham = a.clone()
        sham[-1] -= 1.0
        report, v = contrast(a, b, cut, arm, copy=sham)
        self.assertTrue(torch.equal(v["interaction"], torch.tensor([1.0, 0.75, -1.0, 1.0])))
        self.assertEqual(v["vanishes"].tolist(), [True, False, False, False])
        self.assertEqual(report["selected"]["positive_vanishes"], 1)
        report, _ = contrast(a, b, cut, arm, copy=sham, active=a < 2, tolerance=0.3)
        self.assertEqual(report["selected"]["positive_vanishes"], 2)
        self.assertEqual(report["others"]["stable_copy"], 1)
        with self.assertRaises(ValueError):
            contrast(a, b, cut, arm, copy=sham, active=a < 0)
        with self.assertRaises(ValueError):
            contrast(a, b, cut, arm, copy=sham[:3])
