import unittest
from neuronkit.inhibit import suppress
import torch


class TestSuppress(unittest.TestCase):
    def test_one_shared_offset(self):
        w = torch.tensor([[1.0, -0.2, 0.98], [-0.7, 0.8, 0.4]], dtype=torch.float16)
        a = torch.tensor(
            [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [1.0, 1.0, 0.0], [0.7, 0.1, 0.0]],
            dtype=torch.float16,
        )
        q = torch.tensor(
            [[0.0, 0.5, 1.0], [0.0, 0.0, 1.0], [0.2, 0.7, 1.0], [0.2, 0.7, 1.0]],
            dtype=torch.float16,
        )
        old = w.clone()
        r = suppress(w, a, q, add=1, movement=0.04, margin=0.18, clearance=0.006)
        self.assertIsNotNone(r.weight, str(r.report))
        self.assertTrue(torch.equal(old, w))
        self.assertTrue(torch.equal(r.weight, (w.double() + r.offset).half()))
        self.assertTrue((q.double() @ r.weight.T.double() <= -0.18).all())
        l = a.double() @ w.T.double()
        u = a.double() @ r.weight.T.double()
        self.assertTrue(torch.equal(l > 0, u > 0))
        self.assertLessEqual(float((u[l > 0] - l[l > 0]).abs().max()), 0.04)
        self.assertEqual(len(r.report["selected"]), len(set(r.report["selected"])))
        v = suppress(r.weight, a, q, margin=0.18)
        self.assertTrue(torch.equal(v.weight, r.weight))
        self.assertEqual(v.report["selected"], [])

    def test_impossible(self):
        x = torch.eye(2)
        for q in [x, x * 0.0]:
            r = suppress(x, x, q)
            self.assertIsNone(r.weight)
            self.assertIsNone(r.offset)

    def test_invalid(self):
        x = torch.eye(2)
        for arg in [dict(max_bytes=1), dict(limit=0), dict(add=-1), dict(upper=0)]:
            with self.assertRaises((TypeError, ValueError)):
                suppress(x, x, x, **arg)
        with self.assertRaises(ValueError):
            suppress(x, x, x[:, :1])
