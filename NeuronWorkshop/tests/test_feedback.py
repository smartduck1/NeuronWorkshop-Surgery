import unittest
import torch
from neuronkit.feedback import Edge, intervene, paired_changes


class Visits(unittest.TestCase):
    def setUp(self):
        self.m = torch.nn.Linear(3, 3, bias=False).eval()
        self.m.weight.data.copy_(torch.eye(3))
        self.e = {"A": Edge(self.m, 1, torch.eye(2), torch.eye(3)[1:])}
        self.x = torch.tensor([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]])

    @torch.no_grad()
    def test_order_and_components(self):
        with intervene(self.e, 2, targets=[("A", 0)], action="swap", columns=[1]) as v:
            y = self.m(self.m(self.x))
        self.assertEqual(y.tolist(), [[1.0, 2.0, 6.0], [4.0, 5.0, 3.0]])
        self.assertEqual(v["A", 0].tolist(), [[2.0, 3.0], [5.0, 6.0]])
        self.assertEqual(v["A", 1].tolist(), [[2.0, 6.0], [5.0, 3.0]])
        self.assertTrue(torch.equal(self.m(self.x), self.x))

    @torch.no_grad()
    def test_cut_and_cleanup(self):
        with intervene(self.e, 2, action="cut", targets=[("A", 1)]):
            y = self.m(self.m(self.x))
        self.assertTrue(torch.equal(y[:, 1:], torch.zeros(2, 2)))
        with self.assertRaises(ValueError):
            with intervene(self.e, 2):
                self.m(self.x)
        with self.assertRaises(ValueError):
            with intervene(self.e, 1, action="swap", targets=[("A", 0)]):
                self.m(self.x[:1])
        self.assertFalse(self.m._forward_hooks)

    def test_invalid(self):
        with self.assertRaises(ValueError):
            with intervene(self.e, 1):
                self.m(self.x)
        self.m.weight.data[1, 1] = 2
        with self.assertRaises(ValueError):
            with intervene(self.e, 1):
                pass
        self.assertFalse(self.m._forward_hooks)

    def test_trade(self):
        a, b, y = map(torch.tensor, ([1, 2, 0], [2, 1, 3], [1, 1, 4]))
        self.assertEqual(
            paired_changes(a, b, y),
            dict(n=3, before=1, after=1, changed=3, wins=[1], losses=[0]),
        )
