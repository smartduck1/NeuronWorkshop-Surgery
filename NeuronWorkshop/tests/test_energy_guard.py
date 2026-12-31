import unittest
import torch
from neuronkit.synapse import Gain
from neuronkit.energy_guard import reinforce
from wsp_tools.wsp_live_surgery import LiveChain


class TestEnergyGuard(unittest.TestCase):
    def test_recover_complement(self):
        projection = torch.tensor([[3.0, 0.0, 0.0]])
        old = Gain(projection, 0.25, 1.0)
        live = torch.tensor([[1.0, 0.0, 0.0], [1.0, 1.0, 1.0]])
        quiet = torch.zeros(1, 3)
        data = LiveChain.reinforce_energy(old, live, quiet)
        self.assertTrue(torch.equal(old.projection, projection))
        self.assertTrue(torch.equal(data.gain.projection[:1], projection))
        self.assertEqual(data.report["added_rows"], 2)
        x = torch.eye(3) * 0.5
        self.assertEqual(int(old(x).sum()), 1)
        self.assertEqual(int(data.gain(x).sum()), 3)
        self.assertLess(data.report["measured_radius"], 0.5)
        self.assertEqual(data.gain(quiet).item(), 0.0)

    def test_tall_identity(self):
        old = Gain(torch.tensor([[4.0, 0.0], [0.0, 4.0], [0.0, 1.0]]), 0.0, 1.0)
        bound = reinforce(old, torch.ones(2, 2), torch.zeros(2, 2))
        self.assertEqual(bound.report["added_rows"], 0)
        self.assertTrue(torch.equal(old.projection, bound.gain.projection))

    def test_fail_on_nonquiet(self):
        old = Gain(torch.tensor([[1.0, 0.0]]), 0.01, 1.0)
        with self.assertRaises(ValueError):
            reinforce(old, torch.ones(2, 2), torch.tensor([[0.0, 0.5]]))
        for kw in [
            {"max_bytes": 1},
            {"contraction": 0.9},
            {"reserve": True},
            {"reserve": float("nan")},
        ]:
            with self.assertRaises(ValueError):
                reinforce(old, torch.ones(3, 2), torch.zeros(1, 2), **kw)
        with self.assertRaises(ValueError):
            reinforce(old, torch.zeros(1, 2), torch.zeros(1, 2))

    def test_rotations(self):
        rng = torch.Generator().manual_seed(140)
        for a, b in ((4, 12), (32, 7), (10, 10), (1, 1)):
            old = Gain(torch.randn(a, b, generator=rng), 0.1, 0.9)
            x = torch.randn(19, b, generator=rng)
            result = reinforce(old, x, torch.zeros(1, b))
            z = torch.randn(48, b, generator=rng)
            z = torch.nn.functional.normalize(z, dim=-1) * result.report["requested_radius"]
            self.assertTrue(torch.all(result.gain(z.half()) == 1.0))
            self.assertTrue(torch.all(result.gain.energy(z) + 0.0001 >= old.energy(z)))
