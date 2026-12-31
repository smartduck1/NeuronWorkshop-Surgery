import unittest
import torch
from neuronkit.vocabulary import shortlist, trajectory
from neuronkit.curves import Line
from neuronkit.norm_path import NormPath


def make(seed, n=8, v=81, d=21, h=4):
    gen = torch.Generator().manual_seed(seed)

    def normal(*size):
        return torch.randn(*size, dtype=torch.double, generator=gen)

    x, z, a, r = normal(n, d), normal(n, d), normal(n, h), normal(d)
    p = a.square().sum(1) + normal(n).square()
    head = normal(v, d)
    gain = normal(v)
    send = normal(d, h)
    w = (gain[:, None] * head).T
    endpoint = a + 0.53 * normal(n, h)
    opts = dict(inner=0.11, post=0.34, final=0.07)
    full = NormPath(x, z, p, a, r, w, send, **opts)
    arc = trajectory(x, z, p, a, endpoint, r, send, **opts)
    return full.line(endpoint), arc, head, gain


class Vocabulary(unittest.TestCase):
    def test_exact_reduction(self):
        full, arc, head, gain = make(2826)
        goal = torch.tensor(
            [[2, 6], [0, -1], [1, 2], [45, 56], [14, -1], [1, 80], [70, 58], [49, 79]]
        )
        ok = (torch.arange(len(head))[None, None, :] == goal[:, :, None]).any(1)
        limited = shortlist(head, {"local": arc}, goal, gain=gain, block=9, limit=40)
        out = limited.lines["local"]
        self.assertLess(out.base.size(1), 40)
        for t in range(121):
            alpha = t / 120
            q = out.relative(alpha)
            y = full.relative(alpha)
            torch.testing.assert_close(y, arc.relative(alpha) @ (gain[:, None] * head).T)
            torch.testing.assert_close(q, y.gather(1, limited.ids))
            self.assertTrue(torch.equal(limited.winners(q.argmax(1)), y.argmax(1)))
            torch.testing.assert_close(
                y.masked_fill(ok, -torch.inf).amax(1),
                q.masked_fill(limited.accepted, -torch.inf).amax(1),
            )
        for margin in (0.0, 0.03, 2.0):
            a = full.scan(ok, steps=822, margin=margin)
            b = out.scan(limited.accepted, steps=822, margin=margin)
            self.assertEqual(a.runs, b.runs)

    def test_layouts_adjustment_and_chunking(self):
        ref, one, w, g = make(2826)
        _, other, _, _ = make(1670)
        paths = {"A": one, "B": other}
        y = torch.arange(8)
        offsets = (
            torch.randn(8, len(w), generator=torch.Generator().manual_seed(115), dtype=torch.double)
            * 0.01
        )
        observed = {k: offsets + t.relative(0.0) @ (g[:, None] * w).T for k, t in paths.items()}
        for chunk in (1, 41, 100):
            kept = shortlist(w, paths, y, observed=observed, gain=g, block=chunk)
            self.assertEqual(sum(kept.report["baseline_mismatches"].values()), 0)
            for k, t in paths.items():
                for alpha in (0.0, 0.04, 0.5, 0.88, 0.994, 1.0):
                    orig = offsets + (t.relative(alpha) @ w.T) * g
                    slim = kept.lines[k].relative(alpha)
                    self.assertTrue(torch.equal(kept.winners(slim.argmax(1)), orig.argmax(1)))
                    torch.testing.assert_close(slim, orig.gather(1, kept.ids))

    def test_tie_order_and_fallback(self):
        t = torch.ones(3, 2, dtype=torch.double)
        q = t.new_tensor([[1.0, 0.0, 0.0]] * 3)
        line = Line(t, t * 0, t * 0, q, t[:, 0])
        W = t.new_ones((200, 2))
        labels = torch.arange(3)
        with self.assertRaisesRegex(ValueError, "increase limit"):
            shortlist(W, {"a": line}, labels, limit=10)
        a = shortlist(W, {"a": line}, labels, limit=199)
        self.assertEqual(a.lines["a"].scan(a.accepted).at(123), (True, False, False))
        self.assertEqual(a.counts.tolist(), [200] * 3)
        self.assertTrue(torch.equal(a.ids[0], torch.arange(200)))

    def test_catches_interior_rival(self):
        # Invalid column 1 wins only near the middle.
        q = torch.tensor([[0.26, -0.50, 1.0]], dtype=torch.double)
        a = torch.tensor([[1.0, 0.0]], dtype=torch.double)
        u = torch.tensor([[0.0, 0.25]], dtype=torch.double)
        t = Line(a, u, a * 0, q, a[:, 0])
        w = torch.cat([torch.eye(2, dtype=torch.double), -torch.ones(17, 2, dtype=torch.double)])
        k = shortlist(w, {"one": t}, torch.tensor([0]), limit=1, block=2)
        s = k.lines["one"].scan(k.accepted, steps=40)
        self.assertEqual([s.at(i) for i in (0, 20, 40)], [(True,), (False,), (True,)])

    def test_reject(self):
        _, t, w, g = make(1421)
        for answers in (
            torch.full((8,), -1),
            torch.full((8,), len(w)),
            torch.ones(8, 2, dtype=torch.long),
        ):
            with self.assertRaises(ValueError):
                shortlist(w, {"a": t}, answers)
        for opts in (
            dict(block=0),
            dict(max_bytes=250),
            dict(reserve=-1.0),
            dict(observed={}),
            dict(gain=g[1:]),
        ):
            with self.assertRaises(ValueError):
                shortlist(w, {"a": t}, torch.arange(8), **opts)

    def test_randomized_envelope(self):
        for seed in range(22):
            full, arc, w, g = make(seed, v=43, d=5)
            label = torch.arange(8)
            p = shortlist(w, {"a": arc}, label, block=7, gain=g)
            self.assertEqual(
                p.lines["a"].scan(p.accepted, steps=9973).runs, full.scan(label, steps=9973).runs
            )
