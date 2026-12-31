import unittest
import torch
from neuronkit.atlas import fit, split_check


class Depth(unittest.TestCase):
    def test_multiple_features(self):
        y = torch.arange(120) % 4
        x = torch.eye(4)[y]
        t = dict(color=y * 7 - 1, side=y % 2)
        probe = fit(x, t, seed=1881)
        q, s = probe.evaluate(x[:20], {k: v[:20] for k, v in t.items()})
        for key in t:
            self.assertTrue(torch.equal(s[key], t[key][:20]))
            self.assertLess(q[key]["permuted"], 20)
            self.assertEqual(q[key]["correct"], 20)
            self.assertTrue(probe.report["changed"][key] > 0)
        other = fit(x, t, strata=y % 2, seed=1881)
        self.assertEqual(other.report["changed"]["side"], 0)
        self.assertGreater(other.report["changed"]["color"], 0)

    def test_hard_controls(self):
        y = torch.arange(8)
        x = torch.eye(8)
        a = dict(y=y)
        for options in [dict(strata=y), dict(max_classes=3), dict(max_bytes=5), dict(seed=-1)]:
            with self.assertRaises(ValueError):
                fit(x, a, **options)
        with self.assertRaises(ValueError):
            fit(x, a).evaluate(x, dict(y=y * 2))
        with self.assertRaises(ValueError):
            fit(x, a).evaluate(x, dict(k=y))

    def test_repeat_ids(self):
        r = split_check([1, 1, 2, 2], [3, 3, 4, 4])
        self.assertEqual(r["train"], 2)
        self.assertEqual(r["train_views"], 4)
        with self.assertRaises(ValueError):
            split_check(["one", "two"], ["three", "one"])
