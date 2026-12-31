import unittest
import math
import torch
from neuronkit import orthants, conjunction


def brute(x, y, s, fraction):
    pos = x[y].double()
    neg = x[~y].double()
    gap = float(((pos[:, None, :] - neg[None, :, :]) / s).amax(2).amin())
    if gap <= 0:
        return gap, 0
    safe = gap * fraction
    cost = [0] + [math.inf] * ((1 << len(pos)) - 1)
    for mask in range(1, len(cost)):
        p = pos[[i for i in range(len(pos)) if mask >> i & 1]]
        if (((p.amin(0) - neg) / s).amax(1) >= safe).all():
            cost[mask] = 1
        else:
            j = mask
            while j:
                cost[mask] = min(cost[mask], cost[j] + cost[mask ^ j])
                j = (j - 1) & mask
    return gap, cost[-1]


class TestUnion(unittest.TestCase):
    def test_not_one_conjunction(self):
        x = torch.tensor([[1.0, 9.0], [9.0, 1.0], [4.0, 5.0], [5.0, 4.0]])
        y = torch.tensor([True, True, False, False])
        s = torch.ones(2)
        one = conjunction.calibrate(x, y, s)
        self.assertIsNone(one.bands)
        r = orthants.fit(x, y, s)
        self.assertEqual(r.report["required_rules"], 2)
        self.assertEqual(r.report["maximum"], 4.0)
        self.assertTrue(torch.equal(r.module()(x).flatten(), y.float()))
        self.assertIsNone(orthants.fit(x, y, s, limit=1).bands)
        self.assertEqual(r.witnesses[0, 2], 2)

    def test_all_partitions(self):
        g = torch.Generator().manual_seed(645)
        seen = 0
        for trial in range(120):
            x = torch.randint(-10, 11, (12, 2), generator=g).float()
            if trial % 2:
                x[:6, :] += 10.0
            if trial % 3 == 0:
                x[1] = x[0]
            y = torch.arange(len(x)) < 6
            s = torch.tensor([0.25, 1.5])
            for fraction in (0.35, 1.0):
                gap, n = brute(x, y, s, fraction)
                r = orthants.fit(x, y, s, fraction=fraction)
                self.assertEqual(gap, r.report["maximum"])
                i, j = r.limiting
                self.assertTrue(y[i] and not y[j])
                self.assertEqual(float(((x[i].double() - x[j]) / s).max()), gap)
                if gap <= 0:
                    self.assertEqual(r.report["status"], "infeasible")
                    self.assertTrue(len(r.blocked) > 0)
                    self.assertIsNone(r.bands)
                    continue
                seen += 1
                self.assertEqual(len(r.bands), n)
                self.assertEqual(len(r.witnesses), n)
                for (a, _, b), (c, _, _) in zip(r.witnesses[:-1], r.witnesses[1:]):
                    z = (torch.minimum(x[a], x[c]).double() - x[b]) / s
                    self.assertTrue((z < r.report["gap"]).all())
                self.assertTrue(torch.equal(y.float(), r.module(block=1)(x).flatten()))
                q = x + torch.where(y[:, None], -s, s) * (0.99 * r.report["clearance"])
                self.assertTrue(torch.equal(y.float(), r.module()(q).flatten()))
        self.assertGreater(seen, 6)

    def test_many_steps(self):
        z = torch.arange(4000).float()
        p = torch.stack([z, -z], dim=1)
        x = torch.cat([p + 1.0, p - 0.25])
        y = torch.arange(len(x)) < len(z)
        # For span j-i the best clearance is 1.25-floor((j-i)/2).
        # Thus gap 1 fits two adjacent points and .25 fits four.
        for frac, width in [(0.2, 4), (0.8, 2), (1.0, 2)]:
            r = orthants.fit(x, y, torch.ones(2), fraction=frac, limit=5000)
            self.assertEqual(r.report["required_rules"], len(z) // width)
            self.assertTrue(torch.equal(r.module()(x[::125]).flatten(), y[::125].float()))

    def test_insufficient_precision(self):
        x = torch.tensor([[1.0 + 2.0**-23, 2.0], [1.0, 2.0]])
        y = torch.tensor([True, False])
        s = torch.tensor([1.0, 1.0])
        self.assertEqual(orthants.fit(x, y, s).report["status"], "needs_precision")
        for args in (
            dict(fraction=0.0),
            dict(limit=0),
            dict(minimum=-1.0),
            dict(reserve=0.5),
            dict(max_bytes=8),
        ):
            with self.assertRaises(ValueError):
                orthants.fit(x, y, s, **args)
        with self.assertRaises(ValueError):
            orthants.fit(x * float("nan"), y, s)
        with self.assertRaises(ValueError):
            orthants.fit(x, y, s * 0.0)

    def test_projection(self):
        x = torch.tensor([[1.0, 0.0], [0.0, 1.0], [-1.0, 0.0], [0.0, -1.0]])
        y = torch.tensor([True, True, False, False])
        r = orthants.fit(x, y, torch.ones(2))
        model = r.module()
        a = x.clone().requires_grad_()
        model(a).sum().backward()
        self.assertTrue(torch.isfinite(a.grad).all())
        self.assertEqual(model(a).shape, (4, 1))
        self.assertTrue(torch.equal(model(a.half()).flatten(), y.float()))
