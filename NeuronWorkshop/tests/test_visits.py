import unittest
import torch
from torch import nn
from neuronkit.visits import trace, swap, differences


class Add(nn.Module):
    def forward(self, x):
        return x + len(x), len(x)


class TestVisits(unittest.TestCase):
    def setUp(self):
        self.a = Add().eval()
        self.b = nn.Identity().eval()
        self.steps = {"a": (self.a, "both"), "b": (self.b, "in")}
        self.ids = torch.tensor([[4, 5, 6], [1, 2, 3]])
        self.one = torch.tensor([[1, 2, 4, 0]])

    def infer(self, ids):
        a, _ = self.a(ids.float()[..., None])
        b = self.b(a)
        return self.a(b)[0]

    def test_paired_embeddings(self):
        sites = {"a": (self.a, "both")}

        def run(x):
            return self.a(x)[0]

        v = self.ids.float()[..., None].expand(-1, -1, 5)
        u = self.one.float()[..., None].expand(-1, -1, 5)
        a, r = trace(sites, run, v, 1, 2)
        b, s = trace(sites, run, u, 0, 2)
        self.assertEqual(differences(r, s)["first"], "a@1.out")
        self.assertTrue(torch.equal(swap(sites, run, u, 0, r, "a@1.out")[0, :2], a[1, :2]))
        for w in (u.half(), u + 1, u * torch.nan):
            with self.assertRaises(ValueError):
                swap(sites, run, w, 0, r, "a@1.out")
        with self.assertRaises(ValueError):
            trace(sites, run, u, 0, 2, max_bytes=39)

    @torch.inference_mode()
    def test_recurrent(self):
        a, r = trace(self.steps, self.infer, self.ids, 1, 2)
        b, s = trace(self.steps, self.infer, self.one, 0, 2)
        d = differences(r, s)
        self.assertEqual(d["first"], "a@1.out")
        self.assertEqual(d["events"]["a@2.out"]["maximum"], 2)
        self.assertTrue(torch.equal(a, swap(self.steps, self.infer, self.ids, 1, r, "a@1.out")))
        back = swap(self.steps, self.infer, self.one, 0, r, "a@2.out", positions=[1])
        self.assertEqual(back.flatten().tolist(), [3, 6, 6, 2])
        other = swap(self.steps, self.infer, self.ids, 1, s, "a@2.in")
        self.assertTrue(torch.equal(other[0], a[0]))
        self.assertEqual(other[1].flatten().tolist(), [4, 5, 7])
        self.assertEqual(differences(r, s, atol=2)["first"], None)
        self.assertEqual(differences(r, r)["first"], None)
        self.assertEqual(b.flatten().tolist(), [3, 4, 6, 2])

    def test_guard(self):
        _, r = trace(self.steps, self.infer, self.ids, 1, 2)
        p = (self.steps, self.infer, self.ids, 1, r, "b@1.in")
        for pos in [[], [0, 0], [2], [-1], [False]]:
            with self.assertRaises(ValueError):
                swap(*p, positions=pos)
        with self.assertRaises(ValueError):
            swap(self.steps, self.infer, self.ids, 0, r, "a@1.in")
        with self.assertRaises(ValueError):
            swap(self.steps, lambda t: self.a(t.float()[..., None]), self.ids, 1, r, "a@1.in")
        with self.assertRaises(ValueError):
            trace(self.steps, self.infer, self.ids, 1, 3, max_bytes=4)
        self.assertFalse(self.a._forward_hooks or self.b._forward_pre_hooks)
        r.events["a@1.in"][0] += 1
        with self.assertRaises(ValueError):
            swap(*p)
        self.assertFalse(self.a._forward_hooks or self.b._forward_pre_hooks)

    def test_shape_and_drift(self):
        with self.assertRaises(ValueError):
            trace(self.steps, self.infer, self.ids, 1, 9)
        with self.assertRaises(ValueError):
            trace({**self.steps, "dup": (self.b, "out")}, self.infer, self.ids, 1, 3)
        with self.assertRaises(ValueError):
            trace(self.steps, lambda t: self.a(t.float()), self.ids, 1, 2)
        _, r = trace(self.steps, self.infer, self.ids, 1, 3)
        _, s = trace(self.steps, self.infer, self.one, 0, 3)
        with self.assertRaises(ValueError):
            differences(r, s)
        with self.assertRaises(ValueError):
            swap(self.steps, self.infer, self.one, 0, r, "missing")


class LeftPadding(unittest.TestCase):
    def test_align_prefix(self):
        f = Add().eval()

        def run(x):
            return f(x.float().unsqueeze(-1))[0]

        a = torch.tensor([[0, 4, 5], [1, 2, 3]])
        b = torch.tensor([[11, 11, 4, 5]])
        sites = {"f": (f, "out")}
        orig, p = trace(sites, run, a, 0, 2, offset=1)
        base, q = trace(sites, run, b, 0, 2, offset=2)
        self.assertEqual(differences(p, q)["first"], "f@1.out")
        whole = swap(sites, run, b, 0, p, "f@1.out", offset=2)
        self.assertTrue(torch.equal(whole[0, :2], base[0, :2]))
        self.assertTrue(torch.equal(whole[0, 2:], orig[0, 1:]))
        one = swap(sites, run, b, 0, p, "f@1.out", positions=[1], offset=2)
        self.assertTrue(torch.equal(one[0, :3], base[0, :3]))
        self.assertEqual(one[0, 3, 0], orig[0, 2, 0])
        for i in (0, -1, 3, True):
            with self.assertRaises(ValueError):
                swap(sites, run, b, 0, p, "f@1.out", offset=i)
