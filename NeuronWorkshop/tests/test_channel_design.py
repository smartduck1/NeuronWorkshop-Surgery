import unittest
import torch
from neuronkit.channel_design import ChannelDesign


class TestChannel(unittest.TestCase):
    def test_spectral(self):
        torch.manual_seed(17)
        for n in (4, 24):
            x = torch.randn(n, 9, dtype=torch.double)
            r = torch.randn(9, dtype=torch.double).abs() + 0.5
            protected = torch.randn(9, 2, dtype=torch.double)
            p = ChannelDesign(x, r, quiet=protected, ridge=0.9)
            start = p.fit(3, steps=0)
            result = p.fit(3, steps=18)
            self.assertLess(result.cost, start.cost)
            self.assertLess(result.report()["protected_peak"], 1e-12)
            self.assertLess(result.report()["transfer_error"], 1.0e-10)
            z = torch.linalg.solve(
                x.T @ x + 0.9 * torch.eye(9, dtype=x.dtype), r[:, None] * result.send
            )
            expected = z @ torch.linalg.inv(result.send.T @ (r[:, None] * z))
            torch.testing.assert_close(result.read, expected)
            code = torch.randn(7, 3, dtype=torch.double)
            torch.testing.assert_close(((code @ result.send.T) * r) @ result.read, code)

    def test_select_and_refuse(self):
        x = torch.diag(torch.tensor([0.1, 1.0, 3.0, 10.0]))
        r = torch.ones(4)
        h = ChannelDesign(x, r)
        chosen = h.fit(1, steps=12)
        self.assertGreater(float(chosen.send[0].abs()), 0.9999)
        with self.assertRaises(ValueError):
            ChannelDesign(x, r, max_bytes=1)
        with self.assertRaises(ValueError):
            ChannelDesign(x, r * 0).fit(1)
        with self.assertRaises(ValueError):
            h.fit(2, initial=torch.ones(4, 2))
        q = ChannelDesign(x, r, quiet=x[:, :3])
        with self.assertRaises(ValueError):
            q.fit(2)
        with self.assertRaises(ValueError):
            q.fit(1, initial=x[:, :1])
