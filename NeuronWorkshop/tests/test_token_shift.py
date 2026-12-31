import unittest
import torch
from neuronkit.token_shift import audit


class TokenShiftTest(unittest.TestCase):
    def test_flat_total(self):
        x = torch.tensor([[1, 2, 3], [2, 1, 5]])
        y = torch.tensor([[9, 9, 9], [9, 1, 7]])
        t = torch.tensor([[1, 9, 7], [3, 1, -1]])
        q = audit(x, y, t)
        self.assertEqual(q["correct_before"], q["correct_after"])
        self.assertEqual(q["lost_at"], [[0, 0]])
        self.assertEqual(q["gained_at"], [[0, 1]])
        self.assertEqual(q["largest"][0]["token"], 9)
        self.assertEqual(q["displacements"][0]["displaced_correct"], 1)
        self.assertEqual(q["still_wrong_changed"], 2)
        self.assertEqual(q["unscored_changes"], 1)
        self.assertAlmostEqual(q["histogram_distance"], 0.8)

    def test_no_drift(self):
        x = torch.tensor([1, 2, 3, 2])
        q = audit(x, x, x)
        self.assertFalse(q["largest"])
        self.assertEqual(q["changed"], 0)
        for v in (x.float(), x - 3, -torch.ones_like(x), x[:1]):
            with self.assertRaises(ValueError):
                audit(x, x, v)
        with self.assertRaises(ValueError):
            audit(x, x, x, limit=0)
