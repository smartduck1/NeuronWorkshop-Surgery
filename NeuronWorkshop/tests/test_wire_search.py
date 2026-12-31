import unittest
import torch
from torch import nn
from neuronkit.wire_search import scan_row


class Wiring(unittest.TestCase):
    def test_guard_one_success_and_credit_stability(self):
        # Repeated layout 1 places a tighter upper limit on feature 0.
        # Preserving a previously inconsistent answer is also required.
        x = torch.tensor(
            [[[1.0, 1.0], [1.0, 1.0], [1.0, 0.0]], [[3.0, 1.0], [1.0, 1.0], [1.0, 0.0]]]
        )
        lo = torch.tensor([[-1.0, 1.0, -1.0], [-1.0, 1.0, 3.0]])
        hi = torch.tensor([[2.0, 2.0, 0.25], [2.0, 2.0, 4.0]])
        result = scan_row(torch.zeros(2), x, lo, hi)
        self.assertEqual(result.count.tolist(), [1, 2])
        self.assertEqual(result.before.tolist(), [True, False, False])
        self.assertEqual(result.protected.tolist(), [[True, False, True], [True, False, False]])
        self.assertEqual(result.ranking().tolist(), [1])
        self.assertEqual(result.values.tolist(), [0.0, 1.5])
        with self.assertRaises(ValueError):
            scan_row(torch.zeros(2), x, lo[0], hi)

    def test_all_half_choices(self):
        g = torch.Generator().manual_seed(2727)
        y = torch.arange(-32768, 32768, dtype=torch.int16).view(torch.half).double()
        domain = y[torch.isfinite(y) & (y.abs() <= 2.0)]
        for _ in range(5):
            lo = torch.randint(-6, 5, (3, 7), generator=g).double() * 0.25
            hi = lo + torch.randint(2, 12, (3, 7), generator=g).double() * 0.25
            x = torch.randint(-5, 5, (3, 5, 7), generator=g).double().transpose(1, 2)
            z = torch.randint(-7, 7, (3, 7), generator=g).double() * 0.25
            guard = (z >= lo) & (z <= hi)
            r = scan_row(
                torch.zeros(5, dtype=torch.half),
                x,
                lo,
                hi,
                origin=z,
                required=guard,
                radius=2.0,
                max_bytes=8500,
            )
            for j in range(5):
                a = z + domain[:, None, None] * x[:, :, j]
                ok = (a >= lo) & (a <= hi)
                gold = ok.all(1).sum(1).masked_fill(~(ok | ~guard).flatten(1).all(1), -1)
                self.assertEqual(int(r.count[j]), int(gold.max()))
                self.assertEqual(int(r.peak[j]), int(gold.max()))
                self.assertTrue(bool(((domain == float(r.values[j])) & (gold == gold.max())).any()))

    def test_point_overlap(self):
        w = torch.tensor([0.0, 0.0, 0.0])
        x = torch.tensor([[1.0, 0.0, -2.0], [1.0, 0.0, -2.0], [1.0, 0.0, -2.0], [0.0, 0.0, 0.0]])
        r = scan_row(w, x, torch.tensor([1.0, 2.0, 3.0, 0.0]), torch.tensor([2.0, 3.0, 4.0, 0.0]))
        self.assertEqual(r.count.tolist(), [3, 1, 3])
        self.assertEqual(r.values.tolist(), [2.0, 0.0, -1.0])
        self.assertEqual(r.ranking().tolist(), [2, 0])
        self.assertTrue(torch.equal(r.peak, r.count))

    def test_must_recover_and_limit(self):
        x = torch.tensor([[1.0, 0.0], [1.0, -1.0], [0.0, 0.0]])
        w = torch.zeros(2)
        low = torch.tensor([1.0, 0.0, -torch.inf])
        high = torch.tensor([4.0, 2.0, 0.0])
        a = scan_row(w, x, low, high, required=torch.ones(3, dtype=torch.bool))
        self.assertEqual(a.valid.tolist(), [True, False])
        self.assertEqual(a.ranking().tolist(), [0])
        self.assertEqual(a.count.tolist(), [3, -1])
        self.assertEqual(float(a.values[0]), 1.5)
        b = scan_row(w, x, low, high, radius=0.99)
        self.assertEqual(b.ranking().tolist(), [])
        self.assertEqual(b.count.tolist(), [2, 2])
        c = scan_row(w, x, low, high, radius=torch.tensor([1.0, 0.5]))
        self.assertEqual(c.values.tolist(), [1.0, 0.0])

    def test_rounding(self):
        for dtype in (torch.float16, torch.bfloat16, torch.float32, torch.float64):
            w = torch.tensor([1.0], dtype=dtype)
            eps = torch.finfo(dtype).eps
            x = torch.ones(3, 1)
            h = torch.tensor(
                [1.0 + 2.0 * eps, 1.0 + 4.0 * eps, 1.0 + 8.0 * eps], dtype=torch.double
            )
            v = scan_row(w, x, h, h, radius=2 * eps)
            self.assertEqual(v.values.item(), h[0].item())
            self.assertEqual(v.count.tolist(), [1])
        w = torch.zeros(1, dtype=torch.half)
        v = scan_row(
            w, torch.ones(2, 1), torch.tensor([1.0001, 1.0002]), torch.tensor([1.0004, 1.0005])
        )
        self.assertFalse(v.ranking().numel())

    def test_exhaustive(self):
        # Every representable half in a finite interval, including one-point plateaus.
        gen = torch.Generator().manual_seed(8190)
        grid = torch.arange(15250, 15441, dtype=torch.int16).view(torch.half).double()
        for _ in range(15):
            n, d = 37, 9
            w = torch.ones(d, dtype=torch.half)
            x = torch.randint(-6, 7, (n, d), generator=gen).float()
            v = torch.randint(-24, 23, (n,), generator=gen).double() / 256
            lo = torch.randint(-40, 35, (n,), generator=gen).double() / 256
            hi = lo + torch.randint(0, 35, (n,), generator=gen).double() / 256
            limit = 0.03
            for protection in (
                None,
                torch.zeros(n, dtype=torch.bool),
                torch.rand(n, generator=gen) < 0.04,
            ):
                res = scan_row(
                    w, x, lo, hi, origin=v, radius=limit, required=protection, max_bytes=18000
                )
                choices = grid[(grid - 1).abs() <= limit]
                z = v[None, None, :] + (choices[:, None, None] - 1) * x.T
                ok = (z >= lo) & (z <= hi)
                allowed = (ok | ~res.protected).all(-1)
                best = torch.where(allowed, ok.sum(2), -1).max(0).values
                self.assertTrue(torch.equal(best, res.count))
                self.assertTrue(torch.equal(best >= 0, res.valid))
                self.assertTrue(torch.equal(res.peak, best.clamp_min(0)))

    def test_alignment(self):
        model = nn.Linear(6, 1, bias=False)
        x = torch.eye(6)
        with torch.no_grad():
            model.weight.zero_()
        r = scan_row(model.weight[0], x, 1.0, torch.inf)
        patch = r.change(model, "weight", 0, 2)
        self.assertEqual(patch["weight"][0], [2])
        self.assertEqual(patch["weight"][1].item(), 1.0)
        with torch.no_grad():
            model.weight[0, 3] = 1.0
        with self.assertRaises(ValueError):
            r.change(model, "weight", 0, 2)

    def test_validation(self):
        w = torch.zeros(8)
        x = torch.eye(8)
        for kw in (
            dict(max_bytes=100),
            dict(radius=-1),
            dict(origin=w * torch.inf),
            dict(required=w),
        ):
            with self.assertRaises(ValueError):
                scan_row(w, x, 1.0, 3.0, **kw)
        with self.assertRaises(ValueError):
            scan_row(w, x, 3.0, 1.0)
        with self.assertRaises(ValueError):
            scan_row(w, x, torch.inf, torch.inf)
        with self.assertRaises(ValueError):
            scan_row(w, x.long(), 1.0, 3.0)
