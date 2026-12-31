import unittest
import torch
from torch import nn
from neuronkit.channel_report import arrays, audit, Activity
from neuronkit.width import widen


class Model(nn.Module):
    def __init__(self):
        super().__init__()
        self.gate_proj = nn.Linear(3, 5, bias=False)
        self.up_proj = nn.Linear(3, 5, bias=False)
        self.down_proj = nn.Linear(5, 3, bias=False)
        self.suv_gate = nn.Parameter(torch.ones(5))
        self.suv_up = nn.Parameter(torch.ones(5))
        self.eval()


def parts(c):
    return (torch.ones(c, 3), torch.ones(c, 3), torch.ones(3, c), torch.ones(c), torch.ones(c))


class AuditTests(unittest.TestCase):
    def test_real_expansion(self):
        m = Model()
        saved = arrays(m)
        with widen({m: parts(4)}, owner=m):
            res = audit(m, before=saved, max_bytes=3000)
            self.assertEqual(res.require_addition().report()["same_prefix"], 5)
            with torch.no_grad():
                m.suv_up[6] = 0.0
            bad = audit(m, before=saved)
            self.assertEqual(bad.report()["blocked"], [6])
            self.assertEqual(bad.report()["missing"]["up_scale"], [6])
            with self.assertRaises(ValueError):
                bad.require_addition()
        self.assertTrue(m.suv_up is saved[-1])

    def test_alias_signed_and_small(self):
        before = parts(2)
        p = parts(4)
        before[2][0, 1] = -0.0
        p[2][0, 1] = 0.0
        r = audit(p, before=before)
        self.assertEqual(r.report()["altered_prefix"], [1])
        with self.assertRaises(ValueError):
            r.require_addition()
        with self.assertRaises(ValueError):
            audit(before, before=before)
        with self.assertRaises(ValueError):
            audit(p, before=before, max_bytes=15)
        z = tuple(t[:1] if j != 2 else t[:, :1] for j, t in enumerate(parts(3)))
        self.assertTrue(audit(p, before=z).retained.all())

    def test_disabled(self):
        p = parts(4)
        for i, t in enumerate(p[:3]):
            if i == 2:
                t[:, i] = 0.0
            else:
                t[i] = 0.0
        self.assertEqual(audit(p).report()["blocked"], [0, 1, 2])
        p[0][3, 0] = float("nan")
        with self.assertRaises(ValueError):
            audit(p)
        with self.assertRaises(ValueError):
            audit((p[1], p[2], p[0]))

    def test_calls(self):
        log = Activity(threshold=0.5)
        unit = nn.Identity()
        with log.watch(unit, lambda m, args, v: v[..., 1:]):
            for i in range(3):
                unit(torch.tensor([[[1.0, -1.0, 0.0, float("inf")], [0.6, 0.5, 0.0, 2.0]]]))
        unit(torch.ones(2, 4))
        s = log.report()
        self.assertEqual(s["negative"], [3, 0, 0])
        self.assertEqual(s["positive"], [0, 0, 3])
        self.assertEqual(s["peak"], [1.0, 0.0, 2.0])
        self.assertEqual(s["quiet"], [1])
        self.assertEqual(s["nonfinite"], 3)
        self.assertEqual(s["steps"], 6)
        with self.assertRaises(ValueError):
            log.add(torch.zeros(1, 1, 4))
        with self.assertRaises(ValueError):
            Activity(max_bytes=1).add(torch.zeros(1, 1, 4))
        with self.assertRaises(ValueError):
            Activity().report()
