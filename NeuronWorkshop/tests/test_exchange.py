import unittest
from tempfile import TemporaryDirectory
from pathlib import Path
import torch
from torch import nn
from neuronkit.width import exchange
from neuronkit.graft import Surgery
from neuronkit.ledger import Ledger


class TestExchange(unittest.TestCase):
    def test_ledger_any_axis(self):
        m = nn.Module().eval()
        m.weight = nn.Parameter(torch.zeros(3, 5, 1, 7))
        for axis, ids in [(0, [2, 0]), (1, [2, 4, 1]), (2, [0]), (3, [4])]:
            before = m.weight.detach().clone()
            update = before.index_select(axis, torch.tensor(ids))
            update.flatten()[1::7] = -0.0
            update.flatten()[5::9] = 1.0
            plan = Surgery(m).stage("weight", axis, ids, update)
            proposal = plan.changes()
            with plan.trial():
                expected = m.weight.detach().clone()
                with self.assertRaises(ValueError):
                    plan.changes()
            actual = before.clone()
            cells, values = proposal["weight"]
            actual.flatten()[cells] = values
            self.assertTrue(torch.equal(actual.view(torch.int32), expected.view(torch.int32)))
            self.assertTrue(torch.equal(m.weight, before))
            with self.assertRaises(ValueError):
                plan.changes(max_bytes=1)

    def test_end_to_end(self):
        m = nn.Module()
        m.gate_proj = nn.Linear(4, 6, bias=False)
        m.up_proj = nn.Linear(4, 6, bias=False)
        m.down_proj = nn.Linear(6, 4, bias=False)
        m.suv_gate = nn.Parameter(torch.ones(6))
        m.suv_up = nn.Parameter(torch.ones(6))
        net = nn.Sequential(m).eval()
        a, b = torch.randn(2, 2, 4)
        c = torch.randn(4, 2)
        parts = (a, b, c, torch.ones(2), torch.full((2,), 2.0))
        with TemporaryDirectory() as tmp:
            plan = exchange(net, {"0": ([5, 3], parts)})
            with plan.trial():
                self.assertTrue(torch.equal(m.gate_proj.weight[[5, 3]], a))
            db = Ledger.create(net, Path(tmp) / "line", identity="exchange")
            edit = plan.changes()
            self.assertEqual(len(edit), 4)
            with db.trial(edit):
                self.assertTrue(torch.equal(m.down_proj.weight[:, [5, 3]], c))
                self.assertTrue(torch.equal(m.suv_up[[5, 3]], parts[-1]))
            self.assertTrue(db.verify())
            with plan.trial():
                self.assertTrue(torch.equal(m.gate_proj.weight[[5, 3]], a))
            # A direct external trial increments version counters even
            # on rollback. A ledger is exclusive, so it must refuse reuse.
            with self.assertRaisesRegex(ValueError, "outside the ledger"):
                db.verify()
            self.assertTrue(Ledger.open(net, Path(tmp) / "line", identity="exchange").verify())
            with self.assertRaises(ValueError):
                exchange(net, {"0": ([1, 1], parts)})
            with self.assertRaises(ValueError):
                exchange(net, {"0": ([1], parts)})
            with torch.no_grad():
                m.up_proj.weight[3, 2].add_(1.0)
            with self.assertRaises(ValueError):
                plan.changes()
