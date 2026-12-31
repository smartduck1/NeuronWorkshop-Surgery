import unittest
import torch
from neuronkit.regions import alternatives, Regions


class RegionsTest(unittest.TestCase):
    def test_disjoint_and_reentry(self):
        a = torch.tensor([[1.0, 0.0, 0.6], [0.2, 0.9, 0.7]], dtype=torch.double)
        b = torch.tensor([[0.0, 1.0, 0.6], [1.0, 0.4, 0.7]], dtype=torch.double)
        valid = torch.tensor([[1, 1, 0], [1, 0, 0]], dtype=torch.bool)
        fr = alternatives(a, b, valid, margin=0.1)
        self.assertEqual(fr.at(0.5), (False, False))
        self.assertEqual(fr.at(0), (True, False))
        self.assertEqual(fr.at(0.9), (True, True))
        choice = fr.best()
        self.assertGreater(choice["strength"], 0.75)
        self.assertEqual(choice["gained"], [1])
        self.assertFalse(choice["lost"])
        self.assertEqual(len(fr.protected()["ranges"]), 2)

    def test_exhaustive(self):
        for seed in range(10):
            gen = torch.Generator().manual_seed(seed)
            a = torch.randn(53, 8, generator=gen, dtype=torch.float64)
            b = torch.randn(53, 8, generator=gen, dtype=torch.float64)
            allowed = torch.rand(53, 8, generator=gen) > 0.35
            allowed[:, 0] = True
            allowed[:, 1] = False
            ids = torch.randint(-8, 18, (len(a),), generator=gen)
            req = torch.rand(len(a), generator=gen) > 0.8
            margin = torch.rand(len(a), dtype=torch.double, generator=gen) * 0.05 + 0.01
            f = alternatives(a, b, allowed, margin=margin, group=ids, required=req)
            p = torch.linspace(0, 1, 257, dtype=torch.double)
            z = torch.lerp(a, b, p[:, None, None])
            wins = (
                z.masked_fill(~allowed, -torch.inf).amax(2)
                - z.masked_fill(allowed, -torch.inf).amax(2)
                >= margin
            )
            good = torch.stack([wins[:, ids == k].all(1) for k in f.ids], dim=1)
            need = torch.tensor([req[ids == k].any() for k in f.ids])
            found = list(f.counts(p.tolist()))
            self.assertEqual(good.sum(1).tolist(), [v for v, _ in found])
            self.assertEqual((~good[:, need]).sum(1).tolist(), [v for _, v in found])
            prior = allowed.gather(1, a.argmax(1, keepdim=True))[:, 0]
            self.assertEqual(f.before, tuple(bool(prior[ids == k].all()) for k in f.ids))

    def test_conflict(self):
        item = Regions(
            (1, 3), (((0.0, 0.25), (0.75, 1.0)), ((0.4, 0.6),)), (True, True), (True, False)
        )
        self.assertEqual(item.best()["status"], "conflict")
        self.assertEqual(item.best()["safe"]["first_blocking"], 3)
        with self.assertRaises(ValueError):
            item.at(2.0)
        with self.assertRaises(ValueError):
            Regions((4,), (((0.1, 0.7), (0.3, 0.9)),), (True,), (True,))

    def test_fallback(self):
        item = alternatives(
            torch.eye(3), torch.eye(3), torch.arange(3), group=torch.tensor([2, 1, 1])
        )
        self.assertEqual(item.before, (True, True))
        self.assertEqual(item.at(0.2), (True, True))
        self.assertEqual(item.best()["strength"], 0.5)
        with self.assertRaises(ValueError):
            alternatives(torch.eye(3), torch.eye(3), torch.ones(3, 3, dtype=torch.bool))

    def test_merge(self):
        a = torch.tensor([[0.9, 0.1, 0.4], [0.1, 0.3, 0.2], [0.3, 0.4, 0.9], [0.1, 0.7, 0.5]])
        b = a.flip(0)
        g = torch.tensor([9, 3, 9, 3])
        req = torch.tensor([True, False, False, False])
        y = torch.tensor([[1, 0, 0], [1, 1, 0], [0, 1, 0], [0, 1, 0]], dtype=torch.bool)
        rows = alternatives(a, b, y)
        self.assertEqual(rows.grouped(g.tolist()), alternatives(a, b, y, group=g))
        self.assertEqual(
            rows.grouped(g.tolist(), required=req.tolist()),
            alternatives(a, b, y, group=g, required=req),
        )
        with self.assertRaises(ValueError):
            rows.grouped([1])
        with self.assertRaises(ValueError):
            rows.grouped(g.tolist(), required=[1, 2, 3, 4])
