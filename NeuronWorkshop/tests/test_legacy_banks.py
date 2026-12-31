import unittest
import types
import torch
from torch import nn
from torch.nn import functional as F
from neuronkit.tiles import TiledMLP, tiled


class Legacy(nn.Module):
    def __init__(self):
        super().__init__()
        self.gate_proj = nn.Linear(9, 11, bias=False)
        self.up_proj = nn.Linear(9, 11, bias=False)
        self.down_proj = nn.Linear(11, 9, bias=False)
        self.suv_gate = nn.Parameter(torch.ones(11))
        self.suv_up = nn.Parameter(torch.ones(11))
        self.suv_scale = 1.0
        self.act_fn = nn.SiLU()
        self.ffn_sub_norm = nn.Identity()
        self.ffn_sub_norm.eps = 0.000001
        with torch.no_grad():
            self.gate_proj.weight[-4:] = 0
            self.gate_proj.weight[-4:, 0] = 1
        self.forward = types.MethodType(original, self)
        self.eval()


def original(m, x):
    def calc(width):
        a = F.silu(F.linear(x, m.gate_proj.weight[:width])) * F.linear(x, m.up_proj.weight[:width])
        q = a * torch.rsqrt(a.square().sum(-1, keepdim=True) + 1e-6)
        return F.linear(q, m.down_proj.weight[:, :width].contiguous())

    return torch.where(x[..., 0:1] > 0, calc(11), calc(7))


class TestLegacy(unittest.TestCase):
    def test_earlier_mixed(self):
        torch.manual_seed(113)
        host = Legacy()
        g = torch.zeros(2, 9)
        p = (g, torch.randn_like(g), torch.randn(9, 2), torch.ones(2), torch.ones(2))
        for bad in (None, (11, 1), (7, 3), (1, 0), (-1, 1)):
            with self.assertRaises(ValueError):
                TiledMLP(host, *p, legacy=bad)
        x = torch.randn(9, 4, 9)
        for test in (x, x.abs(), -x.abs(), x * 0.0):
            trial = TiledMLP(host, *p, legacy=(7, 2))
            self.assertTrue(torch.equal(trial(test), host(test)))

        class Block(nn.Module):
            pass

        module = Block()
        module.mlp = host
        with tiled([module], {0: p}, legacy={0: (7, 2)}) as plan:
            self.assertTrue(torch.equal(module.mlp(x), host(x)))
            with torch.no_grad():
                plan[0].gate_proj.weight.fill_(1.0)
            self.assertFalse(torch.equal(module.mlp(x), host(x)))
        self.assertIs(module.mlp, host)

    def test_active_formula(self):
        torch.manual_seed(337)
        host = Legacy()
        x = torch.randn(8, 4, 9)
        p = (torch.rand(3, 9), torch.randn(3, 9), torch.randn(9, 3), torch.ones(3), torch.ones(3))
        y = TiledMLP(host, *p, legacy=(7, 2))(x)

        def calc(n):
            g = torch.cat([host.gate_proj.weight[:n], p[0]])
            u = torch.cat([host.up_proj.weight[:n], p[1]])
            d = torch.cat([host.down_proj.weight[:, :n], p[2]], 1)
            a = F.silu(F.linear(x, g)) * F.linear(x, u)
            return F.linear(a * torch.rsqrt(a.square().sum(-1, keepdim=True) + 1.0e-6), d)

        torch.testing.assert_close(y, torch.where(x[..., 0:1] > 0, calc(11), calc(7)))
