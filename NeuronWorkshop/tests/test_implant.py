import unittest
import torch
from torch import nn
from neuronkit.implant import fit, forecast
from neuronkit.relay import normalized
from neuronkit.tiles import TiledMLP
from neuronkit.ranking import gaps


class Small(nn.Module):
    def __init__(self, d):
        super().__init__()
        self.gate_proj = nn.Linear(d, 17, bias=False)
        self.up_proj = nn.Linear(d, 17, bias=False)
        self.down_proj = nn.Linear(17, d, bias=False)
        self.suv_gate = nn.Parameter(torch.ones(17))
        self.suv_up = nn.Parameter(torch.ones(17))
        self.suv_scale = 2.3
        self.ffn_sub_norm = nn.Identity()
        self.ffn_sub_norm.eps = 1e-6
        self.act_fn = nn.SiLU()
        self.eval()

    def panel(self, x):
        g = self.act_fn(self.gate_proj(x) * (self.suv_gate * self.suv_scale))
        a = g * (self.up_proj(x) * (self.suv_up * self.suv_scale))
        p = a.square().sum(1)
        return self.down_proj(a * (p[:, None] + 1e-6).rsqrt()), p


class Check(unittest.TestCase):
    def setUp(self):
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(8970)
            self.m = Small(36)

            def points(n, k):
                a = torch.randn(n, 36)
                a[:, 0] = k
                return torch.nn.functional.normalize(a)

            x = points(9, 9.0)
            q = points(31, -10.0)
            w = torch.randn(36, 4) * 3.0
            r = torch.full((36,), 0.68)
            with torch.no_grad():
                z, p = self.m.panel(x)
            s = normalized(x, z, r) @ w
            y = s.argmax(1)
            i = (s.topk(2, dim=1).values.diff(dim=1)).flatten().argmax()
            y[i] = s[i].topk(2).indices[1]
            self.args = (x, z, p, r, w, s, y, q)

    def test_stored_actual_kernel(self):
        x, z, p, r, w, s, y, q = self.args
        for dtype in (torch.float16, torch.float32, torch.float64):
            proposal = fit(*self.args, host_scale=2.3, dtype=dtype, margin=0.20, clearance=0.06)
            self.assertEqual(proposal.report["status"], "candidate")
            self.assertEqual(proposal.report["awake"], 0)
            self.assertTrue(all(t.dtype == dtype for t in proposal.parts))
            effect, note = forecast(x, z, p, r, w, proposal.parts, host_scale=2.3)
            self.assertGreaterEqual(float(gaps(s + effect, y).min()), 0.2)
            self.assertGreater(note["peak_energy_share"], 0.0)
            if dtype != torch.float32:
                continue
            before = self.m.panel(q)[0]
            with torch.no_grad():
                wide = TiledMLP(self.m, *proposal.parts)
                scores = normalized(x, wide(x), r) @ w
                torch.testing.assert_close(scores.double(), s + effect, atol=5e-6, rtol=5e-6)
                self.assertTrue(torch.equal(wide(q), before))
                self.assertTrue(torch.equal(y, scores.argmax(1)))

    def test_failed_paths_hidden(self):
        x, *_ = self.args
        same = fit(*self.args[:-1], x, gate_options={"passes": 4})
        self.assertIsNone(same.parts)
        self.assertEqual(same.report["status"], "gate")
        self.assertIsNone(fit(*self.args, max_shift=1e-6).parts)
        self.assertIsNone(fit(*self.args, rank_options={"radius": 1e-12}).parts)

    def test_partial_inverse(self):
        result = fit(*self.args, columns=[0, 2, 3], host_scale=2.3, margin=0.1)
        self.assertEqual(result.report["status"], "candidate")
        self.assertEqual(result.parts[0].shape, (3, 36))
        effect, _ = forecast(*self.args[:5], result.parts, host_scale=2.3)
        self.assertGreaterEqual(float(gaps(self.args[5] + effect, self.args[6]).min()), 0.1)

    def test_bad_inputs(self):
        for opts in (
            dict(gate_gain=0),
            dict(iterations=False),
            dict(gate_options={"gain": 7}),
            dict(columns=[1, 1]),
            dict(rank_options={"store": 0}),
            dict(max_bytes=20),
            dict(dtype=torch.long),
            dict(host_scale=float("nan")),
        ):
            with self.assertRaises(ValueError):
                fit(*self.args, **opts)
        with self.assertRaises(ValueError):
            forecast(*self.args[:5], [])
