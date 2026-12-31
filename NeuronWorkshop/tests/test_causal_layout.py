import torch, unittest
from neuronkit.causal_layout import audit


class Invariance(unittest.TestCase):
    def setUp(self):
        self.ids = torch.tensor([[1, 2, 3], [1, 2, 4], [4, 0, 9], [4, 6, 2]])
        self.at = torch.tensor([1, 1, 0, 0])

    def test_prefix(self):
        def obs(a, t):
            return dict(h=a[:, :1].float())

        v = audit(self.ids, self.at, obs, erase=0)
        self.assertEqual(v.summary["status"], "unchanged")
        self.assertFalse(v.changes["erase"]["h"].any())

    def test_leak(self):
        def obs(a, t):
            return dict(h=a.float().sum(1, keepdim=True))

        v = audit(self.ids, self.at, obs, erase=0)
        self.assertEqual(v.summary["status"], "suffix-sensitive")
        self.assertEqual(int(v.changes["suffix_swap"]["h"].sum()), 4)
        self.assertFalse(v.summary["position_change"])

    def test_geometry_and_repeat(self):
        def row(a, t):
            return dict(k=a[:, :1].float() + 0.001 * torch.arange(len(a))[:, None])

        v = audit(self.ids, self.at, row, erase=0, atol=0.01)
        self.assertEqual(v.summary["status"], "position-sensitive")
        self.assertEqual(v.summary["comparisons"]["duplicate_rows"]["k"]["outside"], 0)
        count = []

        def moving(a, t):
            count.append(1)
            return dict(h=a.float() + len(count))

        self.assertEqual(audit(self.ids, self.at, moving).summary["status"], "inconclusive")

    def test_alignment(self):
        def obs(a, t):
            return dict(h=a[:, 0:1].float())

        p = torch.tensor([2, 0, 3, 1])
        r = audit(self.ids[p], self.at[p], obs, mate=torch.tensor([2, 3, 0, 1]))
        self.assertEqual(r.summary["rows"], 4)
        for kwargs in (dict(mate=p), dict(max_bytes=50), dict(atol=-1), dict(erase=True)):
            with self.assertRaises(ValueError):
                audit(self.ids, self.at, obs, **kwargs)
        for inputs in (self.ids[:3], self.ids[[0, 0, 2, 3]], self.ids[[0, 2, 1, 3]]):
            with self.assertRaises(ValueError):
                audit(inputs, self.at, obs)
