import unittest
from types import SimpleNamespace
import torch
from torch import nn
from neuronkit.interchange import exchange, fit_interchange, donors
from neuronkit.forecast import forecast_rows, visual_basis
from neuronkit.rotation import make_cases
from neuronkit.imagination import demo
from neuronkit.tiles import tiled


class Checks(unittest.TestCase):
    def test_ground(self):
        x = torch.eye(4)[:, None].repeat(1, 3, 1)
        code, axes, center = visual_basis(x, 3)
        torch.testing.assert_close(code @ axes + center, x[:, 0])
        with self.assertRaises(ValueError):
            visual_basis(x * 0, 3)

    def test_reject(self):
        z = torch.eye(3)
        with self.assertRaisesRegex(ValueError, "budget"):
            forecast_rows(z, z, z, z, z[:, :1], max_rows=97)
        with self.assertRaises(ValueError):
            forecast_rows(z, z, z, z, z)
        with self.assertRaises(ValueError):
            forecast_rows(z, z, z, z * float("nan"), z[:, :1])
        with self.assertRaises(ValueError):
            fit_interchange(z[:, None, :], z)
        with self.assertRaises(ValueError):
            fit_interchange(z[:, None, :], z * 0)

    def test_receiver(self):
        for size in (3, 48):
            x = torch.eye(size)[:3].unsqueeze(1).repeat(1, 3, 1)
            q = torch.tensor([[1.0, -1.0], [0.0, 1.0], [-1.0, 0.0]])
            y = fit_interchange(x, q, ridge=1e-7)
            torch.testing.assert_close(x[:, 0] @ y, q)

    def test_nouns(self):
        seen = set()
        for split in ["train", "dev", "novel", "transfer"]:
            group = make_cases(split)
            new = {x["noun"] for x in group}
            self.assertFalse(new & seen)
            seen |= new
            self.assertTrue(
                all(x["prefix"] == y["prefix"] for x, y in zip(group[::2], group[1::2]))
            )

    def test_swap(self):
        g = make_cases("transfer")
        for mode in ["irrelevant", "relevant", "same"]:
            for row, i in zip(g, donors(g, mode)):
                d = g[i]
                self.assertNotEqual(row["axis"], d["axis"])
                for j, name in enumerate(("final_x", "final_y")):
                    self.assertEqual(
                        row[name] != d[name],
                        mode != "same" and (j == row["axis"]) == (mode == "relevant"),
                    )
        with self.assertRaises(ValueError):
            donors(g[1:], "same")

    @torch.no_grad()
    def test_hook(self):
        seq = torch.arange(18.0).view(2, 3, 3)
        m = nn.Linear(3, 3, bias=False).eval()
        m.weight.copy_(torch.eye(3))
        idx = torch.tensor([0, 2])
        expected = seq.clone()
        expected[0, 0, 1:] = 0
        expected[1, 2, 1:] = 0
        with exchange(m, 1, idx, visit=1, expected=2, remove=True) as result:
            torch.testing.assert_close(m(seq), seq)
            torch.testing.assert_close(m(seq), expected)
        torch.testing.assert_close(result["write"], (seq - expected)[[0, 1], idx])
        with exchange(m, 1, idx, replacement=result["write"]):
            torch.testing.assert_close(m(seq), seq)
        with self.assertRaises(ValueError):
            with exchange(m, 1, idx, expected=2, remove=True):
                m(seq)
        self.assertFalse(m._forward_hooks)
        torch.testing.assert_close(m(seq), seq)

    def test_learning(self):
        for n in [5, 41]:
            a = demo(n)
            self.assertEqual(a["correct"], a["questions"])
            self.assertLess(a["removed"], a["correct"])
            self.assertEqual(a["irrelevant"]["changed"], 0)
            self.assertEqual(a["relevant"]["changed"], a["questions"])

    @torch.no_grad()
    def test_tile(self):
        m = nn.Module()
        m.gate_proj = nn.Linear(5, 7, bias=False)
        m.up_proj = nn.Linear(5, 7, bias=False)
        m.down_proj = nn.Linear(7, 5, bias=False)
        m.suv_gate = m.suv_up = torch.ones(7)
        m.suv_scale = 1.0
        m.act_fn = nn.SiLU()
        m.ffn_sub_norm = SimpleNamespace(eps=1e-6)
        m.eval()
        layer = SimpleNamespace(mlp=m)
        x = torch.arange(30.0).reshape(2, 3, 5) / 10
        t = torch.eye(5)[:2]

        def ref(g):
            a = m.act_fn(m.gate_proj(x)) * m.up_proj(x)
            b = m.act_fn(x @ g.T) * (x @ t.T)
            h = torch.cat([a, b], -1)
            return (
                h * torch.rsqrt(h.square().sum(-1, keepdim=True) + 1e-6)
            ) @ torch.cat([m.down_proj.weight, t.T], 1).T

        for g in (t, t * 0):
            with tiled([layer], {0: (g, t, t.T, torch.ones(2), torch.ones(2))}):
                torch.testing.assert_close(layer.mlp(x), ref(g))
            self.assertIs(layer.mlp, m)
        with self.assertRaises(RuntimeError):
            with tiled([layer], {0: (t, t, t.T, torch.ones(2), torch.ones(2))}):
                raise RuntimeError()
        self.assertIs(layer.mlp, m)
