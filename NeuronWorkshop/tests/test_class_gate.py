import unittest
import torch
from neuronkit.class_gate import class_gates


class Classes(unittest.TestCase):
    def test_roles(self):
        x = torch.eye(6)
        a = torch.tensor([[True, False], [False, True], [False, False], [True, False]])
        w, score = class_gates(x[:4], a, avoid=[(x[4:], 0.65, 8)], steps=12)
        self.assertEqual(score["wrong_side"], 0)
        self.assertTrue(torch.equal((x[:4] @ w.T) > 0, a))
        self.assertTrue((x[4:] @ w.T < 0).all())

    def test_impossible(self):
        _, score = class_gates(
            torch.ones(2, 4), torch.tensor([[True], [False]]), steps=3
        )
        self.assertGreater(score["wrong_side"], 0)
        with self.assertRaises(ValueError):
            class_gates(torch.ones(2, 4), torch.ones(2, 2, dtype=torch.bool))
