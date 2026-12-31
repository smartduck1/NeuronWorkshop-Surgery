import unittest
import itertools
from dataclasses import replace
import importlib.util
import torch
from neuronkit.needle import Finder, Choice
from neuronkit.cooperate import cooperate


@unittest.skipUnless(importlib.util.find_spec("scipy"), "optional sparse solver")
class Cooperative(unittest.TestCase):
    def setUp(self):
        self.layer = torch.nn.Linear(3, 3, bias=False).half().eval()
        with torch.no_grad():
            self.layer.weight.zero_()
        self.output = torch.tensor(
            [[1.0, 0.1, -0.1], [0.1, -0.1, 1.0], [-0.25, 0.18, -0.25], [0.17, -0.55, 0.15]]
        )
        self.source = torch.tensor(
            [[1.0, 1.0, 0.3], [0.2, 1.0, 1.0], [1.0, 0.8, 1.0], [0.2, 0.2, 0.1]]
        )
        self.slack = torch.tensor([0.0, 0.0, 0.31, 0.11])
        self.bank = Finder(self.layer.weight, self.output, self.source, self.slack)
        self.choices = [Choice(i, j, 0.0, 1.0, -10.0, -1, 0) for i in range(3) for j in range(3)]

    def test_optimum(self):
        for b in (1, 2, 3):
            for ix, iy in [(None, None), (1, None), (1, 1)]:
                opts = dict(
                    budget=b,
                    fanout=ix,
                    fanin=iy,
                    scales=[0.5, 1.0],
                    goal=[1.0, 0.65],
                    discount=0.15,
                    retention=0.74,
                )
                best = 0.0
                for size in range(1, b + 1):
                    for q in itertools.combinations(self.choices, size):
                        if (ix and len({a.column for a in q}) != size) or (
                            iy and len({a.row for a in q}) != size
                        ):
                            continue
                        moves = torch.stack([self.bank.score(z) for z in q])
                        for weights in itertools.product((0.5, 1.0), repeat=size):
                            vv = moves * torch.tensor(weights)[:, None]
                            p = (vv - 0.15 * vv.abs()).sum(0)
                            if (p < -0.74 * self.slack.double()).any():
                                continue
                            best = max(best, min(float(p[0]), float(p[1]) / 0.65))
                r = cooperate(self.bank, self.choices, [0, 1], **opts)
                self.assertAlmostEqual(best, r.gain, places=10)
                if r.selected:
                    self.assertTrue(r.report["optimal"])
                    self.assertTrue((r.discounted >= -0.74 * self.slack.double()).all())
                    upd = r.patch(self.layer, "weight", self.bank)
                    self.assertEqual(len(upd["weight"][0]), len(r.selected))
                    self.assertLessEqual(len(r.selected), b)
                    self.assertEqual(upd["weight"][1].dtype, self.layer.weight.dtype)

    def test_repeat(self):
        r = cooperate(self.bank, self.choices + self.choices, [0, 1], scales=[0.5, 0.5, 1.0])
        self.assertGreater(r.gain, 0.0)
        self.assertEqual(r.report["choices"], 18)
        self.assertEqual(len(set((v.row, v.column) for v in r.selected)), len(r.selected))
        y = torch.stack([self.bank.score(z) for z in r.selected]).sum(0)
        self.assertTrue(torch.allclose(r.nominal, y, atol=1.0e-14, rtol=1.0e-14))
        with torch.no_grad():
            self.layer.weight[0, 0] = 1
        with self.assertRaises(ValueError):
            r.patch(self.layer, "weight", self.bank)

    def test_invalid(self):
        for rules in [
            dict(scales=[0.5, 1.1]),
            dict(budget=True),
            dict(fanin=0),
            dict(retention=-1.0),
            dict(discount=1.0),
            dict(seconds=0.0),
            dict(nodes=0),
            dict(goal=[0.1]),
            dict(max_bytes=3),
        ]:
            with self.assertRaises(ValueError):
                cooperate(self.bank, self.choices, [0, 1], **rules)
        for xy in [
            dict(old=1.0),
            dict(row=True),
            dict(column=0.0),
            dict(value=float("nan")),
            dict(row=-1),
        ]:
            with self.assertRaises(ValueError):
                cooperate(self.bank, [replace(self.choices[0], **xy)], [0, 1])

    def test_abstain(self):
        n = Finder(
            torch.ones(1, 1), torch.ones(2, 1), torch.tensor([[1.0], [-1.0]]), torch.zeros(2)
        )
        r = cooperate(n, [Choice(0, 0, 1.0, 0.5, 0.5, -1, 0)], [0, 1])
        self.assertFalse(r.selected)
        self.assertEqual(r.gain, 0.0)
        self.assertNotEqual(r.report["status"], "verified")

    def test_crosscheck(self):
        r = cooperate(self.bank, self.choices, [0, 1], scales=[0.5, 1.0])
        for q in (
            replace(r, nominal=r.nominal + 1.0),
            replace(r, discounted=r.discounted + 0.25),
            replace(r, gain=r.gain + 0.5),
            replace(r, selected=r.selected + r.selected),
        ):
            with self.assertRaises(ValueError):
                q.patch(self.layer, "weight", self.bank)
        other = Finder(self.layer.weight, self.output * 2.0, self.source, self.slack)
        with self.assertRaises(ValueError):
            r.patch(self.layer, "weight", other)
