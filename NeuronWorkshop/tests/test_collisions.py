import unittest
import torch
from neuronkit.collisions import Aliases


class TestAliases(unittest.TestCase):
    def test_impossible(self):
        # Every pair of rows shares an answer, the triple does not.
        x = torch.zeros(3, 1)
        x[1, 0] = -0.0
        q = Aliases(x, ~torch.eye(3, dtype=torch.bool), protect=torch.ones(3, dtype=torch.bool))
        a = q.measure()
        self.assertFalse(a.protected_possible)
        self.assertEqual(a.achievable_at_most, 2)
        self.assertEqual(a.impossible, 1)
        self.assertEqual(q.measure(torch.eye(3)).impossible, 0)
        q.grades[0, 0] = True
        with self.assertRaises(ValueError):
            q.measure()

    def test_joint(self):
        a = torch.tensor([0, 0, 1, 1])
        b = torch.tensor([0, 1, 0, 1])
        y = (a ^ b).bool()
        q = Aliases(torch.ones(4, 1), torch.stack((y, ~y), 1))
        r = q.choose({"right": b[:, None], "left": a[:, None]})
        self.assertEqual(set(r["sites"]), {"left", "right"})
        self.assertEqual(r["best"]["impossible"], 0)
        self.assertEqual(r["before"]["impossible"], 2)

    def test_identity(self):
        t = torch.zeros(6, 43, dtype=torch.long)
        t[5, 0] = -(2**63)
        t[4, 0] = -(2**63) + 1
        t[3, 18] = 2**61 + 2
        t[2, 18] = 2**61
        t[1, -1] = 1
        y = torch.eye(len(t), dtype=torch.bool)
        with torch.inference_mode():
            p = Aliases(t, y)
            self.assertEqual(p.measure().distinct, 6)
            self.assertEqual(Aliases(t[:, :32], y).measure().distinct, 5)
            self.assertEqual(Aliases(t[:, :10], y).measure().distinct, 3)
        with self.assertRaises(ValueError):
            Aliases(t, y, max_bytes=1)
        with self.assertRaises(ValueError):
            Aliases(t, ~torch.ones_like(y))
