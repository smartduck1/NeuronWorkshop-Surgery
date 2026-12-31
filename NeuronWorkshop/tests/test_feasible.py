import unittest
import torch
from torch import nn
from neuronkit.feasible import windows, sparse_repair


class Repairs(unittest.TestCase):
    def test_blockers(self):
        w = torch.tensor([0.0, 0.0, 0.0])
        x = torch.tensor([[1.0, -1.0, 0.0], [1.0, -1.0, 1.0], [1.0, -2.0, 0.0]])
        a = windows(w, x, [1.0, 0.0, 2.0], [4.0, 1.0, 3.0], max_bytes=512)
        self.assertEqual(a.real.tolist(), [False, True, False])
        self.assertEqual(
            a.reasons(0), dict(lower_case=2, upper_case=1, lower=2.0, upper=1.0, status="conflict")
        )
        self.assertEqual(a.reasons(1)["status"], "candidate")
        self.assertEqual(a.smallest[1], -1.0)
        self.assertEqual(a.largest[1], -1.0)
        self.assertFalse(windows(w, x, [1.0, 0.0, 2.0], [4.0, 1.0, 3.0], radius=0.9).real.any())
        self.assertTrue(windows(w, x, -torch.inf, torch.inf).stored.all())

    def test_rounding(self):
        x = torch.ones(1, 1)
        y = windows(torch.ones(1, dtype=torch.half), x, 1.00003, 1.0004)
        self.assertEqual(y.reasons(0)["status"], "rounding")
        with self.assertRaises(ValueError):
            windows(x[0], x, 2.0, 1.0)
        with self.assertRaises(ValueError):
            windows(x[0], x, -1.0, 3.0, max_bytes=1)

    def test_random_grid(self):
        gen = torch.Generator().manual_seed(1089)
        x = torch.randint(-5, 6, (63, 35), generator=gen).float()
        w = torch.randint(-3, 5, (35,), generator=gen).float()
        t = x @ w
        lo = t - torch.randint(1, 9, (len(x),), generator=gen)
        hi = t + torch.randint(1, 9, (len(x),), generator=gen)
        win = windows(w, x, lo, hi, max_bytes=6144)
        self.assertTrue(win.stored.all())
        for step in (-1.5, -0.5, -0.1, 0.0, 1.0, 4.0):
            candidate = w + step
            pred = t[:, None].double() + x.double() * (candidate.double() - w.double())
            hits = ((pred >= lo[:, None]) & (pred <= hi[:, None])).all(0)
            self.assertTrue(
                torch.equal(hits, (candidate >= win.smallest) & (candidate <= win.largest))
            )

    def test_support(self):
        m = nn.Linear(8, 1, bias=False)
        with torch.no_grad():
            m.weight.zero_()
        w = m.weight[0]
        x = torch.eye(8)
        r = sparse_repair(w, x, torch.tensor([1.0] * 3 + [-1.0] * 5), 2.0, clearance=0.1)
        self.assertEqual(r.report["size"], 3)
        self.assertEqual(r.change(m, "weight", 0, w)["weight"][0], [0, 1, 2])
        self.assertTrue((r.weight[:3] >= 1).all())
        self.assertEqual(sparse_repair(w, x, -0.5, 1.0).report["status"], "unchanged")
        with torch.no_grad():
            m.weight[0, 0] = 2.0
        with self.assertRaises(ValueError):
            r.change(m, "weight", 0, w)

    def test_impossible(self):
        x = torch.tensor([[0.0, 1.0], [0.0, 1.0]])
        v = torch.ones(2)
        q = sparse_repair(v, x, [2.0, 1.0], [3.0, 1.0])
        self.assertIsNone(q.weight)
        with self.assertRaises(ValueError):
            sparse_repair(v, x, 2.0, 3.0, order=torch.tensor([0, 0]))
        self.assertIsNone(sparse_repair(v, x, 2.0, 3.0, sizes=[1], order=torch.tensor([0])).weight)
