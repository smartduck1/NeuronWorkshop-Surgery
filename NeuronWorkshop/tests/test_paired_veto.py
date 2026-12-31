import unittest
import torch
from torch import nn
from neuronkit.paired_veto import fit
from wsp_tools.wsp_live_surgery import LiveChain


class Quiet(nn.Module):
    def forward(self, x):
        return x[..., 2:3].clamp(0.0, 1.0)


class TestPairedVeto(unittest.TestCase):
    def setUp(self):
        self.ok = torch.tensor([[0.0, 0.0, 1.0], [0.0, 0.0, 0.8], [0.0, 0.0, 1.0], [0.0, 0.0, 0.8]])
        self.bad = self.ok + torch.tensor(
            [[2.0, 0.0, 0.0], [1.0, 0.0, 0.0], [-2.0, 0.0, 0.0], [-1.0, 0.0, 0.0]]
        )
        self.tag = torch.tensor([10, 10, -9, -9])
        self.guard = torch.tensor([[0.0, 0.0, 1.0], [0.0, 0.0, 0.0], [0.0, 0.1, 0.35]])

    def test_opposing_contrasts(self):
        p = LiveChain.fit_veto(self.ok, self.bad, self.tag, self.guard)
        gate = Quiet().eval()
        q = p.bind(gate)
        self.assertEqual(p.report["accepted"], [-9, 10])
        for original in (self.ok, self.guard):
            self.assertTrue(torch.equal(q(original[None]), gate(original[None])))
        self.assertEqual(int(q(self.bad[None]).count_nonzero()), 0)
        self.assertTrue(torch.all(q(self.bad[None]) <= gate(self.bad[None])))

    def test_skip_family(self):
        self.bad[1] = self.ok[1]
        p = fit(self.ok, self.bad, self.tag, self.guard)
        self.assertEqual(p.report["skipped"], [10])
        self.assertGreaterEqual(p.report["rejected"], 2)
        with self.assertRaises(ValueError):
            fit(self.ok, self.ok, self.tag, self.guard)

    def test_errors(self):
        for setting in [
            {"ridge": 0},
            {"max_bytes": 1},
            {"reserve": 0.76},
            {"steps": True},
            {"ramp": float("nan")},
        ]:
            with self.assertRaises(ValueError):
                fit(self.ok, self.bad, self.tag, self.guard, **setting)
        with self.assertRaises(ValueError):
            fit(self.ok, self.bad, self.tag[:-1], self.guard)
