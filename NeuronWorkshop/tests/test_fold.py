import unittest
import torch
from torch import nn
from neuronkit.fold import fold_swiglu
from neuronkit.feedback import intervene


class Block(nn.Module):
    def __init__(self):
        super().__init__()
        self.up_proj = nn.Linear(5, 7, bias=False)
        self.gate_proj = nn.Linear(5, 7, bias=False)
        self.down_proj = nn.Linear(7, 5, bias=False)

    def forward(self, x):
        return self.down_proj(
            torch.nn.functional.silu(self.gate_proj(x)) * self.up_proj(x)
        )


class Fold(unittest.TestCase):
    @torch.no_grad()
    def test_native(self):
        x = torch.randn(20, 5)
        m = Block().eval()
        g, u, a, b = (
            torch.randn(3, 5),
            torch.randn(3, 5),
            torch.randn(3, 2),
            torch.randn(2, 5),
        )
        v, e = fold_swiglu(m, g, u, a, b, gain=0.35)
        y = m(x) + 0.35 * (torch.nn.functional.silu(x @ g.T) * (x @ u.T)) @ a @ b
        torch.testing.assert_close(y, v(x))
        self.assertEqual(m.down_proj.in_features, 7)
        self.assertEqual(v.down_proj.in_features, 10)
        with intervene({0: e}, 1, targets=[(0, 0)], action="cut"):
            torch.testing.assert_close(v(x), m(x), atol=1e-5, rtol=1e-5)
        self.assertFalse(v.down_proj._forward_hooks)

    def test_reject(self):
        m = Block().eval()
        m.up_proj = m.gate_proj
        with self.assertRaises(ValueError):
            fold_swiglu(
                m, torch.zeros(2, 5), torch.ones(2, 5), torch.eye(2), torch.ones(2, 5)
            )
