import unittest, torch
from torch import nn
from neuronkit.tiles import TiledMLP, extend


def bank(n):
    return (torch.randn(n, 5), torch.randn(n, 5), torch.randn(5, n), torch.ones(n), torch.ones(n))


class Initial(nn.Module):
    def __init__(self):
        super().__init__()
        self.gate_proj = nn.Linear(5, 7, bias=False)
        self.up_proj = nn.Linear(5, 7, bias=False)
        self.down_proj = nn.Linear(7, 5, bias=False)
        self.suv_gate = nn.Parameter(torch.ones(7))
        self.suv_up = nn.Parameter(torch.ones(7))
        self.suv_scale = 1.0
        self.ffn_sub_norm = nn.Identity()
        self.ffn_sub_norm.eps = 1.0e-6
        self.act_fn = nn.SiLU()
        self.eval()


class TileTests(unittest.TestCase):
    def test_second(self):
        torch.manual_seed(3321)
        first = Initial()
        a = bank(2)
        b = bank(4)
        merged = tuple(torch.cat([i, j], int(k == 2)) for k, (i, j) in enumerate(zip(a, b)))
        m = TiledMLP(first, *a)
        both = TiledMLP(first, *merged)
        x = torch.randn(3, 8, 5)
        old = m(x)
        ids = list(map(id, m.parameters()))
        with extend({m: b}, owner=m):
            self.assertEqual(m.down_proj.in_features, 6)
            torch.testing.assert_close(m(x), both(x))
            self.assertFalse(torch.equal(old, m(x)))
            with self.assertRaises(ValueError):
                with extend({m: bank(1)}):
                    pass
        self.assertListEqual(ids, list(map(id, m.parameters())))
        self.assertTrue(torch.equal(old, m(x)))

    def test_closed_restore(self):
        m = TiledMLP(Initial(), *bank(9))
        x = torch.randn(11, 4, 5)
        expected = m(x)
        b = bank(6)
        b[0].zero_()
        with self.assertRaises(KeyError):
            with extend({m: b}):
                self.assertTrue(torch.equal(m(x), expected))
                raise KeyError()
        self.assertTrue(torch.equal(m(x), expected))
        with m.up_proj.register_forward_hook(lambda *a: None):
            with self.assertRaises(ValueError):
                with extend({m: b}):
                    pass
