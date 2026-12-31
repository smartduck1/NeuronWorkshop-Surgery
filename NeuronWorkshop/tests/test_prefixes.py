import unittest
import torch
from neuronkit.prefixes import before, bits


class PrefixTest(unittest.TestCase):
    def setUp(self):
        self.ids = torch.tensor(
            [[0, 0, 91, 90], [1, 0, 1, 90], [0, 1, 91, 90], [0, 0, 93, 91], [1, 1, 0, 95]]
        )
        self.ends = torch.tensor([1, 2, 1, 1, 2])

    def read(self, b):
        self.assertLess(int(b.max()), 2)
        a = b[:, :2].float() * 2 - 1
        b.fill_(17)
        return {"early": a}

    def test_no_suffix(self):
        obs = before(self.ids, self.ends, self.read)
        self.assertEqual(obs.runs, 2)
        self.assertEqual(len(obs.records["early"]), 4)
        self.assertTrue(torch.equal(obs.expand("early"), self.ids[:, :2].float() * 2 - 1))
        report, coords = bits(obs, "early", torch.eye(2), self.ids[:, :2])
        self.assertEqual(report["complete"], 4)
        self.assertEqual(report["expanded_complete"], 5)
        self.assertEqual(report["matches"], [4, 4])
        q, _ = bits(obs, "early", torch.eye(2), self.ids[:, :2], threshold=1.0)
        self.assertEqual(q["ambiguous"], 4)
        self.assertEqual(q["complete"], 0)
        y = self.ids[:, :2].clone()
        y[3] = 1
        with self.assertRaises(ValueError):
            bits(obs, "early", torch.eye(2), y)

    def test_bad_cases(self):
        with self.assertRaises(ValueError):
            before(self.ids, self.ends, self.read, max_bytes=5)
        with self.assertRaises(ValueError):
            before(self.ids, self.ends + 3, self.read)
        with self.assertRaises(ValueError):
            before(self.ids, self.ends, lambda v: {"r": v.float()})
        with self.assertRaises(ValueError):
            before(self.ids, self.ends, lambda v: {"r": v})
        with self.assertRaises(ValueError):
            before(self.ids, self.ends, lambda v: {"r": v.float() * float("nan")})
        with self.assertRaises(ValueError):
            before(self.ids, self.ends, lambda v: {str(v.size(1)): v.float()})
        with self.assertRaises(ValueError):
            before(self.ids, self.ends, lambda v: {})

    def test_layout(self):
        obs = before(self.ids, self.ends, self.read, batch=1)
        self.assertEqual(obs.runs, 4)
        self.assertEqual(obs.lengths.tolist(), [2, 3, 2, 3])
        self.assertEqual(obs.inverse.tolist(), [0, 1, 2, 0, 3])
