import unittest, torch
from neuronkit.cellscan import CellScan
from torch.nn import functional as F


class Scan(unittest.TestCase):
    def setUp(self):
        gen = torch.Generator().manual_seed(512)
        z = lambda *dims: torch.randn(*dims, generator=gen, dtype=torch.double)
        self.x = z(13, 16)
        self.g = z(11, 16)
        self.u = z(11, 16)
        self.w = z(9, 11)
        self.p = z(13, 9)
        self.sg = z(11)
        self.su = z(11)
        self.k = z(13)
        self.bg = z(13)
        self.power = z(13).abs()

    def make(self, **options):
        return CellScan(self.x, self.g, self.u, self.w, self.p, **options)

    def test_formula(self):
        for normalized in (False, True):
            f = self.make(
                offset=self.k,
                extra_drive=self.bg,
                extra_power=self.power if normalized else None,
                eps=0.015 if normalized else None,
                scale_up=self.su,
                scale_gate=self.sg,
            )

            def direct(g, u, w):
                z = F.silu((self.x @ g.T) * self.sg) * ((self.x @ u.T) * self.su)
                v = (self.p * (z @ w.T)).sum(1) + self.bg
                if normalized:
                    v /= (z.square().sum(1) + self.power + 0.015).sqrt()
                return v + self.k

            torch.testing.assert_close(f.base, direct(self.g, self.u, self.w))
            for part, weight in zip(("gate", "up", "down"), (self.g, self.u, self.w)):
                a = torch.arange(25) % len(weight)
                b = torch.arange(25) % weight.size(1)
                values = -weight[a, b]
                got = torch.cat([r.drive for _, r in f.batches(part, a, b, values, size=4)])
                for i, (row, col, v) in enumerate(zip(a, b, values)):
                    w = dict(gate=self.g.clone(), up=self.u.clone(), down=self.w.clone())
                    w[part][row, col] = v
                    torch.testing.assert_close(got[i], direct(*w.values()), rtol=1e-9, atol=1e-9)
                self.assertTrue(
                    torch.equal(f.score(part, a, b, weight[a, b]).drive, f.base.expand(len(a), -1))
                )

    def test_mutation(self):
        f = self.make()
        before = f.base.clone()
        self.x.fill_(3.0)
        self.g.zero_()
        torch.testing.assert_close(before, f.base)
        f._u.add_(0.25)
        with self.assertRaises(ValueError):
            f.base

    def test_refusal_and_shape(self):
        with self.assertRaises(ValueError):
            self.make(eps=-1.0)
        with self.assertRaises(ValueError):
            self.make(max_bytes=1)
        with self.assertRaises(ValueError):
            self.make(extra_power=self.power)
        with self.assertRaises(ValueError):
            self.make(extra_power=-self.power, eps=0.01)
        f = self.make()
        a = torch.tensor([0, 1, 2])
        for part, idx, v in (
            ("unknown", a, self.g[0, :3]),
            ("gate", a - 1, self.g[0, :3]),
            ("down", a, self.g[0, :3].float()),
        ):
            with self.assertRaises(ValueError):
                f.score(part, idx, a, v)

    def test_calibration_and_eligibility(self):
        a = torch.ones(2, 1)
        f = CellScan(a, a, a, torch.tensor([[1.0, -2.0]]), a)
        i = torch.zeros(3, dtype=torch.long)
        values = torch.tensor([3.0, 2.0, 1.0])
        z = f.score("down", i, i, values)
        self.assertEqual(z.assess(f.base)["shortlist"].tolist(), [True, False, False])
        p = torch.nn.Linear(2, 1, bias=False)
        with torch.no_grad():
            p.weight.copy_(torch.tensor([[1.0, -2.0]]))
        self.assertEqual(f.change(p, "weight", "down", 0, 0, values[0])["weight"][0], [0])
        with torch.no_grad():
            p.weight[0, 1] = 2.0
        with self.assertRaises(ValueError):
            f.change(p, "weight", "down", 0, 0, values[0])
