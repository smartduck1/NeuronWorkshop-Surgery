import unittest
import torch
from torch import nn
from neuronkit import visits, crosscut


class SupportTests(unittest.TestCase):
    def setUp(self):
        self.port = nn.Identity().eval()
        self.sites = {"tap": (self.port, "both")}
        self.ids = torch.tensor([[3, 7, 2, 4, 1], [5, 6, 7, 8, 9]])
        self.left = torch.zeros(2, 5, 3, 5)
        self.right = self.left.clone()
        self.right[1, 0, 0, 1] = -0.0
        self.right[1, 2, 0, 1] = 1.0
        self.right[1, 2, 0, 2] = 2.0
        self.right[1, 2, 2, 4] = 6.0
        self.right[1, 4, 2, 4] = 4.0
        self.target = "tap@1.in"

        def send(z):
            def apply(ids):
                x = self.port(z)
                return self.port(x.sum(-1) + ids[..., None])

            return apply

        self.f, self.g = send(self.left), send(self.right)
        self.before, self.a = visits.trace(self.sites, self.f, self.ids, 1, 5)
        self.after, self.b = visits.trace(self.sites, self.g, self.ids, 1, 5)
        self.cut = crosscut.partition(self.a, self.b, self.target, stride=4, steps=2)

    def trial(self, run, mask, reverse=False):
        return crosscut.patch(
            self.sites, run, self.ids, 1, self.cut, self.a, self.b, mask, reverse=reverse
        )

    def test_geometry(self):
        self.assertEqual(self.cut.sites, 12)
        self.assertEqual(self.cut.differing, 5)
        self.assertEqual(len(self.cut.bands), 4)
        self.assertEqual(self.cut.brief()["identical"], 8)
        self.assertEqual(len(self.cut.subsets(exhaustive=True).masks), 16)
        self.assertTrue(torch.equal(self.trial(self.f, None), self.after))
        self.assertTrue(torch.equal(self.trial(self.g, None, True), self.before))
        self.assertTrue(torch.equal(self.trial(self.f, 0), self.before))
        self.assertTrue(torch.equal(self.trial(self.f, 1), self.before))
        self.assertTrue(torch.signbit(crosscut.compose(self.cut, self.a, self.b, 1)[0, 0, 1]))
        p = crosscut.partition(self.a, self.b, self.target, steps=1, stride=1)
        self.assertEqual((p.sites, len(p.bands)), (75, 5))
        x = crosscut.partition(self.a, self.a, self.target)
        self.assertEqual(len(x.bands), 0)

    def test_subset_exhaustive(self):
        a = self.left[1].view(5, 15)
        b = self.right[1].view(5, 15)
        for k in self.cut.subsets(exhaustive=True).masks:
            v = a.clone()
            for i, d in enumerate(self.cut.bands):
                if k >> i & 1:
                    v[d.start : d.stop, d.first : d.last] = b[d.start : d.stop, d.first : d.last]
            candidate = crosscut.compose(self.cut, self.a, self.b, k)
            self.assertTrue(
                torch.equal(candidate.reshape_as(a).view(torch.uint8), v.view(torch.uint8))
            )
            self.assertTrue(torch.equal(self.trial(self.f, k), self.trial(self.g, 15 - k, True)))

    def test_fail_closed(self):
        for opt in [dict(max_bytes=2), dict(max_groups=1), dict(stride=0), dict(steps=False)]:
            with self.assertRaises(ValueError):
                crosscut.partition(self.a, self.b, self.target, **opt)
        for index in [16, -1, [1, 2, 1], [4], True]:
            with self.assertRaises(ValueError):
                crosscut.compose(self.cut, self.a, self.b, index)
        with self.assertRaises(ValueError):
            crosscut.compose(self.cut, self.b, self.a)
        with self.assertRaises(ValueError):
            self.trial(self.g, 1)
        self.assertFalse(self.port._forward_hooks)
        self.assertFalse(self.port._forward_pre_hooks)
        self.a.events[self.target].zero_()
        with self.assertRaises(ValueError):
            self.trial(self.f, 2)

    def test_trace_rows(self):
        for dt in [torch.bfloat16, torch.float16, torch.float32, torch.float64]:
            left = self.left.to(dt).transpose(-1, -2)
            right = self.right.to(dt).transpose(-1, -2)
            _, a = visits.trace(self.sites, lambda _: self.port(left), self.ids, 1, 3, offset=1)
            _, b = visits.trace(self.sites, lambda _: self.port(right), self.ids, 1, 3, offset=1)
            p = crosscut.partition(a, b, self.target, steps=6, stride=1)
            self.assertEqual(len(p.bands), 3)
            out = crosscut.patch(
                self.sites, lambda _: self.port(left), self.ids, 1, p, a, b, [0, 1, 2], offset=1
            )
            self.assertTrue(torch.equal(out[:, 1:4], right[:, 1:4]))
            self.assertTrue(torch.equal(out[:, 4], left[:, 4]))
