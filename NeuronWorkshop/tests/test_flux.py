import unittest
import torch
from torch import nn

from neuronkit.tiles import TiledMLP
from neuronkit.flux import encode, deliver, Budget, attach


class Core(nn.Module):
    def __init__(self):
        super().__init__()
        self.gate_proj = nn.Linear(7, 12, bias=False)
        self.up_proj = nn.Linear(7, 12, bias=False)
        self.down_proj = nn.Linear(12, 7, bias=False)
        self.suv_gate = nn.Parameter(torch.ones(12))
        self.suv_up = nn.Parameter(torch.ones(12))
        self.suv_scale = 1.0
        self.ffn_sub_norm = nn.Identity()
        self.ffn_sub_norm.eps = 1.0e-6
        self.act_fn = nn.SiLU()
        self.eval()


class FluxTest(unittest.TestCase):
    def test_inverse(self):
        g = torch.Generator().manual_seed(38274)
        power = torch.logspace(-11, 12, 100, dtype=torch.double)[:, None]
        q = torch.randn(100, 5, generator=g, dtype=torch.double) * 0.05
        actual = encode(power, deliver(power, q, radius=0.95))
        torch.testing.assert_close(actual, q, atol=1.0e-12, rtol=1.0e-12)
        a = deliver(power, 10 * q, radius=0.1)
        v = encode(power, a)
        self.assertLessEqual(float(v.norm(dim=-1).max()), 0.10000000001)
        torch.testing.assert_close(
            v.square().sum(1, keepdim=True) + power / (power + a.square().sum(1, keepdim=True)),
            torch.ones_like(power),
        )
        with self.assertRaises(ValueError):
            deliver(power, q, radius=1.0)
        with self.assertRaises(ValueError):
            deliver(power[:1], q)
        with self.assertRaises(ValueError):
            Budget(0.0)

    def test_silent(self):
        mod = Budget(1.0e-6)
        raw = torch.tensor([[0.95, 0.1], [0.5, 0.0]])
        core = torch.tensor([[0.0, 0.1], [0.7, -0.5]])

        def intervention(m, a, v):
            v[1] = torch.tensor([0.0, 0.08])
            return v

        with mod.tap.register_forward_hook(intervention):
            z = mod(core, raw)
        self.assertTrue(torch.equal(raw[0], z[0]))
        torch.testing.assert_close(
            encode(core.square().sum(1, keepdim=True) + mod.epsilon, z)[1],
            torch.tensor([0.0, 0.08]),
        )
        self.assertTrue(torch.equal(mod(core, raw), raw))

    def test_tile(self):
        torch.manual_seed(3057)
        tile = TiledMLP(
            Core(),
            torch.randn(4, 7),
            torch.randn(4, 7),
            torch.randn(7, 4),
            torch.ones(4),
            torch.ones(4),
        )
        x = torch.randn(5, 3, 7)
        saved = tile(x)
        state = set(tile.state_dict())
        y = torch.randn(5, 3, 4) * 0.005
        seen = []
        with attach(tile) as tap:
            self.assertTrue(torch.equal(saved, tile(x)))
            with (
                tap.register_forward_hook(lambda m, a, v: y),
                tile.down_proj.register_forward_pre_hook(lambda m, args: seen.append(args[0])),
            ):
                out = tile(x)
            torch.testing.assert_close(y, seen[0])
            self.assertFalse(torch.equal(out, saved))
            with self.assertRaises(ValueError), attach(tile):
                pass
        self.assertTrue(torch.equal(saved, tile(x)))
        self.assertNotIn("_combine", vars(tile))
        self.assertEqual(state, set(tile.state_dict()))
