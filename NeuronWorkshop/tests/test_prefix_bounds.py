import unittest
import torch
from neuronkit.branches import capture
from neuronkit.prefix_bounds import limits, constrain


def example(w, x, rows, stop):
    layer = torch.nn.Linear(w.size(1), w.size(0), bias=False, dtype=w.dtype).eval()
    layer.weight.requires_grad_(False).copy_(w)
    with capture(layer, rows, stops=stop) as log:
        result = torch.stack([layer(i).argmax(-1) for i in x], dim=-1)
    return log.close(result)


class TestBounds(unittest.TestCase):
    def test_natural_end(self):
        w = torch.eye(3, dtype=torch.double)
        x = torch.tensor(
            [
                [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]],
                [[0.0, 0.0, 1.0], [0.9, 1.0, 0.0]],
                [[0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
            ],
            dtype=w.dtype,
        )
        f = example(w, x, [1], [2])
        q = torch.tensor([[[2.0, -1.0, 0.0]], [[1.0, 1.0, 0.0]]], dtype=w.dtype)
        # New word 1 first competes with frozen winner 0 on stream 0.
        p = limits(f, q, torch.tensor([True, False]), keep=0.2)
        self.assertEqual(p.positions, 2)
        self.assertEqual(p.stream.tolist(), [0, 0])
        self.assertEqual(p.token.tolist(), [0, 0])
        self.assertEqual(p.rival.tolist(), [1, 1])
        self.assertEqual(p.upper.tolist(), [0.4, 0.8])
        other = limits(f, q, torch.tensor([False, True]), keep=0.2)
        self.assertAlmostEqual(other.upper[0].item(), 0.4)
        self.assertAlmostEqual(other.upper[1].item(), 1.0)
        self.assertEqual(other.rows()[1]["blocker"], None)
        self.assertEqual(other.rows()[0]["blocker"]["winner"], 1)
        self.assertEqual(other.rows()[0]["blocker"]["competitor"], 0)

    def test_against_full_vocabulary(self):
        for seed in range(14):
            g = torch.Generator().manual_seed(381 + seed)
            w = torch.randn(17, 5, dtype=torch.double, generator=g)
            x = torch.randn(8, 9, 5, dtype=w.dtype, generator=g)
            editable = [0, 2, 6, 9]
            f = example(w, x, editable, [6, 12])
            protect = torch.rand(9, generator=g) > 0.35
            keep = 0.27
            q = torch.randn(15, len(editable), w.size(1), dtype=w.dtype, generator=g)
            q[0] = w[editable]
            r = limits(f, q, protect, keep=keep)
            y = f.data["actual"]
            mask = protect[None] & f.data["valid"]

            def gaps(wt):
                logits = x @ wt.T
                return (logits.gather(-1, y[..., None]) - logits)[mask]

            before = gaps(w)
            for j, a in enumerate(r.upper.tolist()):
                new = w.clone()
                new[editable] = torch.lerp(w[editable], q[j], a)
                self.assertTrue((gaps(new) >= keep * before - 1.0e-12).all())
                if a < 1.0:
                    new[editable] = torch.lerp(w[editable], q[j], min(1.0, a + 1e-5))
                    self.assertTrue((gaps(new) < keep * before).any())
            stored, alpha, diagnosis = constrain(f, q, protect, keep=keep)
            self.assertTrue((alpha <= r.upper).all())
            self.assertTrue(diagnosis["verified_prefix"])
            self.assertEqual(alpha[0].item(), 0.0)
            self.assertTrue((f.scan(stored).step[:, protect] == -1).all())

    def test_ties_and_rounding(self):
        w = torch.tensor([[1.0], [1.0], [0.0]])
        x = torch.ones(1, 3, 1)
        f = example(w, x, [1], [2])
        q = torch.tensor([[[2.0]], [[0.5]]])
        protect = torch.ones(3, dtype=torch.bool)
        r = limits(f, q, protect)
        self.assertEqual(r.upper.tolist(), [0.0, 1.0])
        v, alpha, d = constrain(f, q, protect)
        self.assertTrue(torch.equal(w[[1]], v[0]))
        self.assertEqual(alpha.tolist(), [0.0, 1.0])
        self.assertEqual(d["rounded_to_base"], [True, False])

    def test_malformed(self):
        f = example(torch.eye(4), torch.ones(2, 3, 4), [1], [2])
        q = f.weight[None]
        mask = torch.ones(3, dtype=torch.bool)
        for params in ({"keep": 1.0}, {"keep": 0.0}, {"max_bytes": 10}, {"attempts": 0}):
            with self.assertRaises(ValueError):
                constrain(f, q, mask, **params)
        with self.assertRaises(ValueError):
            constrain(f, q, ~mask)
        with self.assertRaises(ValueError):
            constrain(f, q, mask[:2])
        with self.assertRaises(ValueError):
            constrain(f, q + float("inf"), mask)
