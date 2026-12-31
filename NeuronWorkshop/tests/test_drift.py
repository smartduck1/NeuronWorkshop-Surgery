import unittest, tempfile, torch
from torch import nn
from pathlib import Path
from wsp_tools.wsp_weight_lab import WeightVersionTree, ModuleDelta
from wsp_tools.wsp_surgery import WeightPatchTransaction


class Drift(unittest.TestCase):
    def setUp(self):
        self.m = nn.Sequential(nn.Linear(2, 3), nn.Linear(2, 3)).eval()
        self.edit = lambda k: ModuleDelta(k, torch.ones(3, 1), torch.ones(1, 2))
        self.db = WeightVersionTree(self.m)

    def test_alias_single_side(self):
        self.m[1].weight = self.m[0].weight
        with self.assertRaisesRegex(ValueError, "Shared"):
            self.db.commit_deltas("alias", [self.edit("0")])

    def test_buffer_and_replaced(self):
        for mode in ("buffer", "new"):
            m = nn.Linear(2, 3)
            tx = WeightPatchTransaction(m)
            tx.add_rank_k_patch("w", m, torch.ones(3, 1), torch.ones(1, 2))
            if mode == "buffer":
                m.register_buffer("v", m.weight.detach()[:2])
            else:
                m.weight = nn.Parameter(m.weight.detach().clone())
            w = m.weight.clone()
            with self.assertRaises(ValueError):
                tx.apply()
            self.assertTrue(torch.equal(m.weight, w))

    def test_reject_drift_outside_edit(self):
        head = self.db.commit_deltas("a", [self.edit("0")])
        with torch.no_grad():
            self.m[0].weight[0, 0] += 2
        w = self.m[0].weight.clone()
        with self.assertRaisesRegex(ValueError, "outside"):
            self.db.commit_deltas("b", [self.edit("1")])
        with self.assertRaisesRegex(ValueError, "diverge"):
            self.db.checkout("c0_base")
        self.assertEqual(self.db.head_id, head.commit_id)
        self.assertTrue(torch.equal(w, self.m[0].weight))

    def test_sparse_entry(self):
        with tempfile.TemporaryDirectory() as parent:
            x = WeightVersionTree.sparse(self.m, Path(parent) / "sparse", identity="unit test")
            self.assertTrue(x.verify())
