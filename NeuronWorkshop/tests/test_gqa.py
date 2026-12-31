import unittest
import math
import torch
from torch import nn
from neuronkit.gqa import compile_group, append, HeadBank


class Unit(nn.Module):
    eps = 1.0e-6

    def forward(self, x):
        return (x.float() * torch.rsqrt(x.float().square().sum(-1, keepdim=True) + self.eps)).to(x)


class Attention(nn.Module):
    def __init__(self):
        super().__init__()
        self.head_dim = 8
        self.num_key_value_groups = 2
        self.q_proj = nn.Linear(6, 16, bias=False)
        self.k_proj = nn.Linear(6, 8, bias=False)
        self.v_proj = nn.Linear(6, 8, bias=False)
        self.o_proj = nn.Linear(16, 6, bias=False)
        self.gate_proj = nn.Linear(6, 16, bias=False)
        self.sqk = nn.Parameter(torch.ones(16))
        self.s_gate = nn.Parameter(torch.ones(16))
        self.attn_sub_norm = Unit()
        self.eval()

    def forward(self, x):
        n, t, _ = x.shape
        d = self.head_dim

        def heads(v):
            return v.view(n, t, -1, d).transpose(1, 2)

        q = self.attn_sub_norm(heads(self.q_proj(x))) * self.sqk.view(1, -1, 1, d).square()
        k = self.attn_sub_norm(heads(self.k_proj(x))).repeat_interleave(2, dim=1)
        v = heads(self.v_proj(x)).repeat_interleave(2, dim=1)
        a = (q @ k.transpose(-1, -2)) / math.sqrt(d)
        mask = torch.ones(t, t, dtype=torch.bool, device=a.device).triu(1)
        a = a.masked_fill(mask, -torch.inf).softmax(-1)
        output = (a @ v).transpose(1, 2).reshape(n, t, -1)
        output = output * torch.sigmoid(self.gate_proj(x) * self.s_gate.square())
        return self.o_proj(self.attn_sub_norm(output))


def directions(amp):
    v = torch.eye(6)
    return compile_group(
        v[:, :2],
        v[:, 2:4] * amp,
        v[:, 4],
        v[:, 5] * 20,
        v[:, 2:4],
        head_dim=8,
        queries=2,
        sqk_scale=1.0,
        s_gate_scale=1.0,
        amplitude=0.3,
    )


class Widen(unittest.TestCase):
    def test_sharing(self):
        torch.manual_seed(88)
        model = Attention()
        z = torch.randn(7, 4, 6)
        y = model(z)
        keys = list(model.parameters())
        with append(model, directions(0.0)) as report:
            self.assertEqual(report["query_heads"], 4)
            self.assertEqual(model.k_proj.weight.shape, (16, 6))
            self.assertTrue(torch.equal(y, model(z)))
        self.assertEqual([id(w) for w in model.parameters()], list(map(id, keys)))
        v = directions(1.0)
        with append(model, v):
            a = model(z)
            self.assertFalse(torch.equal(y, a))
        with append(model, v, tiled=False):
            torch.testing.assert_close(model(z), a, atol=1e-5, rtol=1e-5)
        self.assertTrue(torch.equal(y, model(z)))

    def test_reads_everywhere(self):
        m = Attention()
        with torch.no_grad():
            for q in m.parameters():
                q.zero_()
        with append(m, directions(1.0)):
            x = torch.tensor(
                [
                    [
                        [1.0, 0.0, -1.0, 0.0, 1.0, 0.0],
                        [0.0, 1.0, 0.0, 1.0, 1.0, 0.0],
                        [0.0, 0.0, 0.0, 0.0, 1.0, 1.0],
                    ]
                ]
            )
            a = m(x)
            self.assertLess(float(a[0, 2, 2].detach()), -0.5)
            self.assertGreater(float(a[0, 2, 3].detach()), 0.5)
            x[0, 1, 3] = -1.0
            b = m(x)
            self.assertLess(float(b[0, 2, 3].detach()), -0.5)
            torch.testing.assert_close(a[0, 0], b[0, 0])

    def test_restore(self):
        a = Attention()
        z = a.v_proj
        with self.assertRaisesRegex(RuntimeError, "unwind"):
            with append(a, directions(1.0)):
                raise RuntimeError("unwind")
        self.assertIs(a.v_proj, z)
        with self.assertRaises(ValueError):
            with append(a, directions(1.0), max_bytes=1):
                pass
        with self.assertRaises(ValueError):
            with append(a.train(), directions(1.0)):
                pass
        payload = directions(1.0).payload()
        payload["v_proj"][0, 0] = torch.nan
        with self.assertRaises(ValueError):
            with append(a.eval(), HeadBank(**payload)):
                pass
        self.assertIs(a.v_proj, z)
