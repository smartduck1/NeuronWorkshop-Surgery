import unittest
import torch
from torch import nn
from neuronkit.history_wire import Receptor
from neuronkit.self_guard import Selective, fit, Concordant


class TestSelfGuard(unittest.TestCase):
    def test_silent_and_aligned(self):
        r = Receptor(
            torch.diag(torch.tensor([1.0, 1.0, 0.0])),
            torch.tensor([[1.0, 0.0, 0.0]]),
            torch.tensor([0.01, 0.1, 0.05, 0.1, 1.0]),
        )
        z = torch.tensor([[1.0, 0.0, 0.0], [3.0, 0.0, 0.0], [1.0, 0.1, 0.0], [0.6, 0.1, 0.0]])
        bands, info = fit(z, z[0].repeat(4, 1))
        self.assertEqual(info["compatible"], 4)
        s = Selective(r, bands)
        v = torch.tensor(
            [
                [
                    [4.0, 0.1, 8.0],
                    [-1.0, 0.0, 9.0],
                    [0.0, -1.0, 11.0],
                    [0.0, 0.00001, 0.00003],
                    [3.0, 1.0, 0.0],
                ]
            ]
        )
        h = torch.ones(1, 5, 1)
        h[0, -1] = 0
        y = s(v, h)
        self.assertTrue(torch.equal(y[:, [0, 3, 4]], v[:, [0, 3, 4]]))
        self.assertEqual(y[0, 1:3].tolist(), [[1.0, 0.0, 9.0], [1.0, 0.0, 11.0]])
        self.assertTrue(torch.equal(v[..., 2], y[..., 2]))
        with self.assertRaises(ValueError):
            fit(z, -z)
        with self.assertRaises(ValueError):
            Selective(r, -bands)

    def test_individual(self):
        class Bank(nn.Module):
            def forward(self, x, y):
                return y

        x = torch.tensor([[[1.0, 0.1, -3.0, -4.0]]])
        y = torch.tensor([[[4.0, 1.0, -1.0, 3.0]]])
        s = Concordant(Bank().eval(), torch.ones(4), torch.tensor([0.15, 0.65]))
        z = s(x, y)
        self.assertEqual(z.tolist(), [[[1.0, 1.0, -3.0, 3.0]]])
        with self.assertRaises(ValueError):
            s(x, y[..., 1:])
        with self.assertRaises(ValueError):
            Concordant(Bank(), torch.ones(4), s.bands)
