import unittest
import torch
from neuronkit.journey import observe


class TestJourney(unittest.TestCase):
    def setUp(self):
        self.x = torch.eye(3)[
            torch.tensor(
                [[2, 0, 1, 0, 0, 0], [2, 1, 1, 0, 1, 0], [2, 0, 1, 0, 0, 2], [1, 0, 1, 1, 1, 1]]
            )
        ]
        self.x[:3, 0] = 0.0
        self.c = torch.eye(3)
        self.times = torch.tensor([[1, 2, 3]]).repeat(4, 1)
        self.a = torch.full((4,), 5)
        self.y = torch.tensor([[0, 1, 0]]).repeat(4, 1)
        self.o = torch.tensor([True, False, False, True])

    def test_diagnosis(self):
        q = observe(self.x, self.c, self.times, self.a, self.y, self.o)
        self.assertEqual(q.info["intact"], [3, 3, 2])
        self.assertEqual(q.info["per_step"], [3, 4, 3])
        self.assertEqual(q.info["recovered"], 1)
        self.assertEqual(q.info["early"], 1)
        self.assertEqual(q.info["persisted"], 2)
        self.assertEqual(q.info["lost_after"], 1)
        self.assertEqual(q.info["lost_at_output"], 1)
        self.assertEqual(q.info["supported"], 1)
        self.assertEqual(q.selection(self.o)["alternative"], 1)

    def test_failure(self):
        v = self.x.clone()
        v[0, 1] = 0.1
        q = observe(v, self.c, self.times, self.a, self.y, self.o, margin=0.0)
        self.assertEqual(q.decoded[0, 0], -1)
        with self.assertRaises(ValueError):
            observe(v, self.c, self.times, self.a, self.y, self.o, max_bytes=1)
        with self.assertRaises(ValueError):
            observe(v, self.c, self.times.flip(1), self.a, self.y, self.o)
        with self.assertRaises(ValueError):
            observe(v, self.c * 0, self.times, self.a, self.y, self.o)
