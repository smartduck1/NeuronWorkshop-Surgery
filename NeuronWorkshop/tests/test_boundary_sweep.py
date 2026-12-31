"""Two model versions can use the same module many times."""

import unittest
import torch
from torch import nn
from neuronkit import visits, boundary_sweep as bounds
from wsp_tools.wsp_live_surgery import LiveChain


def setup():
    ids = torch.tensor([[1, 3, 5], [2, 4, 6]])
    shared = nn.Identity().eval()
    sites = {"tap": (shared, "out")}

    def model(sign):
        def execute(x):
            h = shared(x.float().unsqueeze(-1))
            h = shared(h * sign)
            h = shared(h + 1.0)
            return torch.cat([h[:, -1], -h[:, -1]], 1)

        return execute

    old = model(1.0)
    new = model(-1.0)
    _, early = visits.trace(sites, old, ids, 1, 3)
    _, late = visits.trace(sites, new, ids, 1, 3)
    return sites, ids, old, new, early, late


class TestSweep(unittest.TestCase):
    def test_paired_recurrent(self):
        sites, ids, old, new, a, b = setup()
        with torch.inference_mode():
            x = LiveChain.sweep_boundary(sites, old, ids, 1, a, b)
            y = LiveChain.sweep_boundary(sites, new, ids, 1, b, a)
        r = LiveChain.pair_boundaries(x, y)
        self.assertEqual([d["reciprocal"] for d in r["trials"]], [False, True, True])
        self.assertEqual(r["complete"], 2)
        self.assertEqual(r["other"], 0)
        self.assertEqual(r["before"]["preference"], -14.0)
        self.assertEqual(r["after"]["preference"], 10.0)
        with self.assertRaises(ValueError):
            bounds.pair(y, y)
        x.transferred[0, 0] += 1.0
        with self.assertRaises(ValueError):
            bounds.pair(x, y)
        self.assertFalse(sites["tap"][0]._forward_hooks)

    def test_positions(self):
        s, i, f, g, a, b = setup()
        x = bounds.sweep(s, f, i, 1, a, b, positions=[1])
        y = bounds.sweep(s, g, i, 1, b, a, positions=[1])
        self.assertEqual(bounds.pair(x, y)["complete"], 0)
        z = bounds.sweep(s, g, i, 1, b, a, positions=[2])
        with self.assertRaises(ValueError):
            bounds.pair(x, z)

    def test_reject_stale_or_invalid(self):
        s, i, f, g, a, b = setup()
        for kw in [
            dict(events=[]),
            dict(events=list(b.events)[::-1]),
            dict(max_bytes=4),
            dict(positions=[3]),
        ]:
            with self.assertRaises(ValueError):
                bounds.sweep(s, f, i, 1, a, b, **kw)
        with self.assertRaises(ValueError):
            bounds.sweep(s, f, i, 1, b, a)
        with self.assertRaises(ValueError):
            bounds.sweep(s, f, i + 3, 1, a, b)
        with self.assertRaises(ValueError):
            bounds.sweep(s, lambda v: f(v) * float("nan"), i, 1, a, b)
        self.assertFalse(s["tap"][0]._forward_hooks)
