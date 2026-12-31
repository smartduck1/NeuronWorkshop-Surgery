import unittest
import torch
from torch import nn
from neuronkit.cellscan import CellScan


class JointCells(unittest.TestCase):
    def setUp(self):
        gen = torch.Generator().manual_seed(2157)
        draw = lambda *n: torch.randn(*n, dtype=torch.double, generator=gen)
        self.w = dict(gate=draw(11, 12), up=draw(11, 12), down=draw(8, 11))
        self.x = draw(13, 12)
        self.p = draw(13, 8)
        self.bg = draw(13)
        self.offset = draw(13)
        self.power = draw(13).abs()
        self.sg = draw(11)
        self.su = draw(11)
        self.parts = {
            "gate": (
                torch.tensor([2, 0, 2, 0]),
                torch.tensor([1, 2, 1, 3]),
                torch.tensor([0, 4, 2, 1]),
                draw(4),
            ),
            "up": (
                torch.tensor([0, 1, 0]),
                torch.tensor([2, 0, 6]),
                torch.tensor([4, 2, 1]),
                draw(3),
            ),
            "down": (
                torch.tensor([2, 0, 2, 0, 3]),
                torch.tensor([1, 2, 3, 0, 7]),
                torch.tensor([1, 2, 4, 2, 1]),
                draw(5),
            ),
        }

    def panel(self, normalized=True):
        return CellScan(
            self.x,
            **self.w,
            probes=self.p,
            scale_gate=self.sg,
            scale_up=self.su,
            eps=0.15 if normalized else None,
            extra_power=self.power if normalized else None,
            extra_drive=self.bg,
            offset=self.offset,
        )

    def dense(self, normalized, i):
        w = {k: t.clone() for k, t in self.w.items()}
        for k, (a, r, c, v) in self.parts.items():
            mask = a == i
            w[k][r[mask], c[mask]] = v[mask]
        z = torch.nn.functional.silu(self.x @ w["gate"].T * self.sg) * (
            self.x @ w["up"].T * self.su
        )
        y = (z @ w["down"].T * self.p).sum(1) + self.bg
        if normalized:
            y = y / torch.sqrt(0.15 + self.power + z.square().sum(1))
        return y + self.offset

    def test_dense(self):
        for norm in (False, True):
            cache = self.panel(norm)
            trial = cache.joint(self.parts)
            results = trial.score()
            self.assertEqual(trial.count, 4)
            truth = torch.stack([self.dense(norm, i) for i in range(4)])
            torch.testing.assert_close(results.drive, truth, rtol=1.0e-11, atol=1.0e-11)
            reverse = {k: tuple(t.flip(0) for t in data) for k, data in self.parts.items()}
            self.assertTrue(torch.equal(cache.joint(reverse).score().drive, results.drive))

    def test_exact_interaction(self):
        x = torch.ones(1, 1)
        z = torch.zeros_like(x)
        c = CellScan(x, z, z, z, x)

        def p(v):
            return (torch.tensor([0]),) * 3 + (torch.tensor([v]),)

        packed = {k: p(1.0) for k in self.w}
        for k, v in packed.items():
            self.assertEqual(float(c.joint({k: v}).score().drive), 0.0)
        self.assertAlmostEqual(float(c.joint(packed).score().drive), 0.73105858)

    def test_select(self):
        model = nn.Module()
        for k, t in self.w.items():
            model.register_parameter(k, nn.Parameter(t.clone()))
        plan = self.panel().joint(self.parts)
        chosen = plan.change(model, {k: k for k in self.w}, 0)
        self.assertEqual(chosen["gate"][0], [28, 37])
        self.assertEqual(chosen["down"][0], [2, 24])
        model.up.detach().add_(1)
        with self.assertRaises(ValueError):
            plan.change(model, {k: k for k in self.w}, 0)
        plan._row.add_(1)
        with self.assertRaises(ValueError):
            plan.score()

    def test_validate(self):
        c = self.panel()
        a, r, j, y = self.parts["gate"]
        with self.assertRaises(ValueError):
            c.joint({"gate": (a, r, j, y)})
        with self.assertRaises(ValueError):
            c.joint(self.parts | dict(gate=(a, r, j, y.half())))
        with self.assertRaises(ValueError):
            c.joint(self.parts | dict(gate=(a, r, torch.zeros_like(j), y)))
        with self.assertRaises(ValueError):
            c.joint({})
