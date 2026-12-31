import unittest
import torch
from neuronkit.ending import boundary, rivals


class BoundaryTest(unittest.TestCase):
    def test_endpoint(self):
        x = torch.tensor([[1.0, 0.0], [-1.0, 0.0], [2.0, 1.0], [-2.0, -0.4]])
        y = torch.tensor([True, False, True, False])
        scores = torch.zeros(4, 5)
        scores[:, 2] = torch.tensor([-0.2, 0.2, -0.3, 0.3])
        scores[:, 4] = 0.1
        original = scores.clone()
        s, t, i = rivals(scores, 2)
        self.assertTrue((i == 4).all())
        self.assertTrue(torch.equal(scores, original))
        for sign in (2.0, -2.0):
            init = torch.zeros(2, dtype=torch.half)
            a = boundary(init, x, s, t, y, scale=sign, guard=torch.tensor([[0.0, 10.0]]))
            self.assertEqual(a.report["status"], "accepted")
            self.assertTrue(torch.equal(s + sign * (x @ a.weight.float()) > t, y))
            self.assertGreater(a.report["after"]["end_lead"], 0.2)
            self.assertEqual(a.report["after"]["too_early"], 0)
            self.assertLessEqual(a.report["guard_shift"], 0.1)

    def test_bad(self):
        v = torch.zeros(3)
        x = torch.eye(3)
        y = torch.tensor([True, False, True])
        for opt in (
            dict(scale=0.0),
            dict(clearance=-0.1),
            dict(limit=0),
            dict(min_more=0),
            dict(guard=v),
            dict(protect=float("inf")),
            dict(max_bytes=30),
        ):
            with self.assertRaises(ValueError):
                boundary(v, x, v, v, y, **opt)
        self.assertIsNone(boundary(v, x, v, v, y, guard=x, protect=0.01).weight)
        self.assertIsNone(boundary(v, x, v, v, y, radius=0.01).weight)
        with self.assertRaises(ValueError):
            boundary(v, x, v, v, ~v.bool())
        with self.assertRaises(ValueError):
            rivals(x, 3)
