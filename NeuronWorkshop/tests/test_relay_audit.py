import json
import unittest
import torch
from neuronkit import relay_audit as r


class Audit(unittest.TestCase):
    def test_trajectories(self):
        y = torch.ones(8, dtype=torch.long)
        d = torch.arange(8)
        a, b, c = [(d >> k) & 1 for k in [2, 1, 0]]
        m = r.trail(y, a, b, c)
        self.assertEqual(list(m["trajectory"].values()), [1] * 8)
        self.assertEqual(m["same_mistake_throughout"], 1)
        self.assertEqual(m["early_rescued"], 2)
        self.assertEqual(m["late_right_final_wrong"], 2)
        self.assertEqual(r.trail(y, a, b, c + 3, select=d < 3)["other_than_early"], 3)
        json.dumps(m)
        for bad in [a[1:], a - 1, a.half(), a[None]]:
            with self.assertRaises(ValueError):
                r.trail(y, a, b, bad)
        with self.assertRaises(ValueError):
            r.trail(y, a, b, c, select=d)
        with self.assertRaises(ValueError):
            r.trail(y, a, b, c, max_bytes=10)

    def test_all_sizes(self):
        for j in range(2, 10):
            x = torch.arange(j * 4) % j
            s = torch.arange(4).repeat_interleave(j) // 2
            p = r.design(x, s, seed=99)
            self.assertTrue(torch.equal(p.cross, r.design(x, s, seed=99).cross))
            res = r.transfer(x, s, p, x, x, x[p.sham], x[p.cross])
            self.assertEqual(res["cross"]["followed_signal"], len(x))
            self.assertEqual(res["sham"]["changed"], 0)
            self.assertEqual(res["cross"]["neither"], 0)
            self.assertEqual(
                r.transfer(x, s, p, x, x, x, x + 100, select=s == 1)["cross"]["neither"], 2 * j
            )
            self.assertTrue(torch.equal(s, s[p.cross]))
            json.dumps(res)

    def test_impossible_or_corrupt(self):
        x = torch.tensor([0, 0, 1, 1, 2, 2, 2])
        s = x * 0
        for z in [x[:5], torch.tensor([0, 0, 0, 1, 1]), s]:
            with self.assertRaises(ValueError):
                r.design(z, z * 0)
        p = r.design(x, s)
        with self.assertRaises(ValueError):
            r.transfer(x, s, p, x, x + 1, x, x)
        with self.assertRaises(ValueError):
            r.transfer(x, x, p, x, x, x, x)
        with self.assertRaises(ValueError):
            r.transfer(x, s, r.Partners(p.cross, p.sham, 0), x, x, x, x)
        p.sham[0] = p.sham[1]
        with self.assertRaises(ValueError):
            r.transfer(x, s, p, x, x, x, x)

    def test_distinct_readout(self):
        x = torch.tensor([1, 1, 2, 2, 3, 3])
        p = r.design(x, x * 0)
        base = x + 10
        stats = r.transfer(x, x * 0, p, base, base, base, base[p.cross])
        self.assertEqual(stats["cross"]["followed_output"], 6)
        self.assertEqual(stats["cross"]["followed_signal"], 0)
