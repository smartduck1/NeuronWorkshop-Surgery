import unittest
from itertools import product
from neuronkit.transfer_chain import review
from neuronkit.crosscheck import partners


class TestTransferChain(unittest.TestCase):
    def setUp(self):
        cases = list(product((0, 1), repeat=3)) * 2
        g = [i // 8 for i in range(16)]
        out = [list(t[:2]) for t in cases]
        axis = [t[2] for t in cases]
        y = [10 * t[2] + t[t[2]] for t in cases]
        p = partners(g, out, axis)
        t = {k: [y[i] for i in v] for k, v in p.items()}
        t["remove"] = [-1] * len(y)
        self.spec = g, out, axis, y
        self.y = y
        self.a = t

    def test_joint(self):
        import copy

        a = copy.deepcopy(self.a)
        b = copy.deepcopy(self.a)
        a["self"][0] = 78
        b["other1"][10] = 90
        r = review(*self.spec, self.y, dict(early=a, late=b))
        self.assertEqual(r["eligible"], 2)
        self.assertEqual(r["sites"]["early"]["full_groups"], 1)
        self.assertEqual(r["sites"]["late"]["full_groups"], 1)
        self.assertEqual(r["all_sites"], 0)
        self.assertEqual(r["selective"], 14)
        self.assertEqual(r["selective_and_removal_at_every_site"], 14)
        self.assertEqual(len(r["failures"]), 2)
        self.assertEqual(review(*self.spec, [-1] + self.y[1:], dict(m=self.a))["all_sites"], 1)

    def test_rejects_unknown(self):
        with self.assertRaises(ValueError):
            review(*self.spec, self.y, dict(m={}))
        with self.assertRaises(ValueError):
            review(*self.spec, self.y, {})
        self.spec[0][0] = 3
        with self.assertRaises(ValueError):
            review(*self.spec, self.y, dict(m=self.a))
