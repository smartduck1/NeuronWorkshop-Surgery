import torch
import unittest
from neuronkit.grounding import rank_views, embed_views
from neuronkit.forecast import visual_basis
from neuronkit.causal import summarize
from neuronkit.retime import decompose, retime
from neuronkit.holdout import operation_folds


class Grounding(unittest.TestCase):
    def test_unseen_operations(self):
        a = torch.tensor([[0, 0], [0, 1], [1, 0], [0, 0], [1, 0]])
        seen = []
        for key, train, test in operation_folds(a, a):
            self.assertFalse((a[train] == torch.tensor(key)).all(1).any())
            self.assertTrue((a[test] == torch.tensor(key)).all())
            seen.extend(test.tolist())
        self.assertEqual(sorted(seen), list(range(len(a))))
        with self.assertRaises(ValueError):
            list(operation_folds(a, a[:2]))

    def test_retiming(self):
        contrast = torch.tensor([[2.0, 0.0], [0.0, 3.0]])
        g = torch.cat([contrast, -contrast]) + 4.0
        c, r = decompose(g)
        torch.testing.assert_close(c, torch.full_like(c, 4.0))
        n = retime(g, torch.zeros_like(c))
        torch.testing.assert_close(n, r)
        with self.assertRaises(ValueError):
            decompose(g[[0, 1, 3, 2]])

    def test_shuffle(self):
        x = torch.eye(4)
        z, b, center = visual_basis(x[:, None], 3)
        self.assertTrue(torch.allclose(embed_views(x, b, center), z, atol=1.0e-5))
        q = x[[2, 3, 0, 1]].expand(4, -1, -1)
        order, _ = rank_views(z, b, q)
        self.assertEqual(order.tolist(), [2, 3, 0, 1])
        z.fill_(0)
        self.assertEqual(rank_views(z, b, q)[0].tolist(), [-1] * 4)

    def test_degenerate(self):
        with self.assertRaises(ValueError):
            embed_views(torch.eye(3), torch.zeros(3, 3), torch.zeros(3))
        with self.assertRaises(ValueError):
            rank_views(torch.eye(2), torch.eye(2), torch.ones(2, 1, 2))

    def test_counts(self):
        a = dict(
            story="a",
            form=1,
            goal=0,
            signals=dict(early=[1, 0, -1, 0], late=[0, 0, 0, 0]),
            out=dict(
                prior="RT",
                full="LT",
                relevant="RB",
                irrelevant="LB",
                erase="?B",
                rescue="LB",
            ),
        )
        r = summarize([a])
        self.assertEqual(r["failures"]["recovered"]["late_silent_or_tied"], 2)
        self.assertEqual(r["paired"], dict(selective=1, cut_lost=2, rescued=1))
        self.assertEqual(r["runs"]["full"]["won"], 1)
        self.assertEqual(r["signals"]["late"]["silent"], 1)
        with self.assertRaises(ValueError):
            summarize([a, a])
        a["signals"]["early"] = [float("nan")] * 4
        with self.assertRaises(ValueError):
            summarize([a])
