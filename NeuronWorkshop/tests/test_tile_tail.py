"""Silent additions must preserve the shape used by every previous activation."""

import unittest
import torch
from torch import nn
from neuronkit.tiles import TiledMLP, extend


class Host(nn.Module):
    def __init__(self, fn):
        super().__init__()
        self.gate_proj = nn.Linear(5, 7, bias=False)
        self.up_proj = nn.Linear(5, 7, bias=False)
        self.down_proj = nn.Linear(7, 5, bias=False)
        self.suv_gate = nn.Parameter(torch.ones(7))
        self.suv_up = nn.Parameter(torch.ones(7))
        self.suv_scale = 1.0
        self.ffn_sub_norm = nn.Identity()
        self.ffn_sub_norm.eps = 1.0e-6
        self.act_fn = fn
        self.eval()


def block(n):
    return (torch.randn(n, 5), torch.randn(n, 5), torch.randn(5, n), torch.ones(n), torch.ones(n))


class TailTests(unittest.TestCase):
    @torch.no_grad()
    def test_activation_keeps_old_tail(self):
        with torch.random.fork_rng(devices=[]):
            for i, (s, t) in enumerate([(13, 1), (9, 6), (7, 33), (3, 8), (25, 23), (11, 16)]):
                torch.manual_seed(i + 5)
                m = TiledMLP(Host(nn.SiLU()), *block(s))
                x = torch.randn(8 if i == 0 else 11, 1 if i == 0 else 4, 5)
                a = block(t)
                a[0].zero_()
                calls = []

                def hold(module, args, y):
                    calls.append(y.clone())

                with m.original.act_fn.register_forward_hook(hold):
                    target = m(x)
                    self.assertEqual([v.size(-1) for v in calls], [7, s])
                    with extend({m: a}):
                        trial = m(x)
                        self.assertEqual([v.size(-1) for v in calls], [7, s, 7, s, t])
                        self.assertTrue(torch.equal(calls[1], calls[3]))
                        self.assertTrue(torch.equal(target, trial))
                    self.assertTrue(torch.equal(target, m(x)))

    def test_sensitivity_preserved(self):
        # A zero gate has zero forward output, but a nonzero derivative.
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(818)
            m = TiledMLP(Host(nn.SiLU()), *block(9))
            a = block(6)
            a[0].zero_()
            x = torch.randn(11, 4, 5)
            with extend({m: a}):
                m.gate_proj.weight.requires_grad_(True)
                loss = m(x).square().sum()
                dw = torch.autograd.grad(loss, m.gate_proj.weight)[0]
                self.assertTrue(torch.isfinite(dw).all())
                self.assertGreater(float(dw[9:].abs().max()), 0.0)
