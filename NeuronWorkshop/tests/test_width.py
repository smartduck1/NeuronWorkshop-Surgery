import unittest
import torch
from torch import nn
from neuronkit.graft import Surgery
from neuronkit.width import widen


class Layer(nn.Module):
    def __init__(self, n=8, d=4, scales=True):
        super().__init__()
        self.intermediate_size = n
        self.gate_proj = nn.Linear(d, n, bias=False)
        self.up_proj = nn.Linear(d, n, bias=False)
        self.down_proj = nn.Linear(n, d, bias=False)
        if scales:
            self.suv_gate = nn.Parameter(torch.ones(n))
            self.suv_up = nn.Parameter(torch.ones(n))
        self.eval()

    def forward(self, x):
        return self.down_proj(torch.nn.functional.silu(self.gate_proj(x)) * self.up_proj(x))


def parts(scales=True):
    pieces = (torch.ones(3, 4), torch.ones(3, 4), torch.ones(4, 3))
    return pieces + (torch.ones(3), torch.ones(3)) if scales else pieces


class NativeWidthTests(unittest.TestCase):
    def test_nesting(self):
        model = Layer()
        before = {k: (p, p.detach().clone()) for k, p in model.named_parameters()}
        plan = Surgery(model).stage("gate_proj.weight", 0, [1], torch.zeros(1, 4))
        with plan.trial():
            save = model.gate_proj.weight
            with widen({model: parts()}):
                self.assertEqual(model.intermediate_size, 11)
                self.assertEqual(model.down_proj.weight.shape, (4, 11))
                self.assertEqual(model.up_proj.out_features, 11)
                inner = model.gate_proj.weight
                with widen({model: parts()}):
                    self.assertEqual(model.suv_up.shape, (14,))
                self.assertIs(model.gate_proj.weight, inner)
            self.assertIs(model.gate_proj.weight, save)
            self.assertEqual(model.gate_proj.weight[1].abs().sum(), 0.0)
        self.assertEqual(model.intermediate_size, 8)
        for k, p in model.named_parameters():
            old, stored = before[k]
            self.assertIs(p, old)
            self.assertTrue(torch.equal(p, stored))

    def test_exceptions(self):
        a, b = Layer(), Layer(scales=False)
        old = list(a.parameters()) + list(b.parameters())
        with self.assertRaisesRegex(RuntimeError, "inner failure"):
            with widen({a: parts(), b: parts(False)}):
                raise RuntimeError("inner failure")
        self.assertTrue(
            all(x is y for x, y in zip(old, [*a.parameters(), *b.parameters()], strict=True))
        )
        with self.assertRaisesRegex(ValueError, "drift"):
            with widen({a: parts()}):
                a.gate_proj.weight = nn.Parameter(a.gate_proj.weight.detach().clone())
        self.assertIs(a.gate_proj.weight, old[2])

    def test_silent_control(self):
        m = Layer(scales=False)
        x = torch.randn(8, 4)
        prev = m(x)
        ins = parts(False)
        with widen({m: (ins[0], ins[1], torch.zeros_like(ins[2]))}):
            torch.testing.assert_close(prev, m(x))
        self.assertTrue(torch.equal(prev, m(x)))

    def test_alias_shape_budget(self):
        a, b = Layer(), Layer()
        owner = nn.Sequential(a, b).eval()
        b.register_buffer("other", a.gate_proj.weight.detach())
        with self.assertRaises(ValueError):
            with widen({a: parts()}, owner=owner):
                pass
        for args, k in (
            (parts(), {"max_bytes": 75}),
            (parts(False), {}),
            ((torch.full((3, 4), float("inf")),) + parts()[1:], {}),
        ):
            with self.assertRaises(ValueError):
                with widen({a: args}, **k):
                    pass
        self.assertEqual(a.intermediate_size, 8)
