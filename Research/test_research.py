"""Tests for growth, interventions, collision handling and deployed forward passes."""

import tempfile
import unittest
from pathlib import Path

import torch
from cycles import recovery, shock, split
from repairs import extend, train_head
from research import summarize
from study import ROOT, Net, chain_module, freeze, read, restore
from threshold import Rectified, constrained
from trace_chain import explain, reserve


class ResearchChecks(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(321)
        torch.set_num_threads(1)
        self.m = Net()
        self.x = torch.randint(0, 128, (300, 16))

    @torch.no_grad()
    def test_split_and_context(self):
        m = self.m
        for j in range(5):
            m, _ = split(m, j)
            self.assertTrue(
                torch.allclose(m(self.x), self.m(self.x), atol=1e-5, rtol=0)
            )
        extended = extend(m, 32)
        hx = torch.cat([self.x.flip(0), self.x], dim=1)
        self.assertTrue(torch.allclose(extended(hx), m(self.x), atol=1e-5, rtol=0))

    def test_challenge(self):
        grown, ids = split(self.m, 5)
        broken, cols, damage = shock(grown, ids, 5, self.x)
        self.assertAlmostEqual(damage, 0.06, places=4)
        probe = torch.randint(128, (100, 18))
        certified, info = recovery(self.m, broken, cols, self.x, probe, "fit")
        self.assertTrue(info["curve"][-1]["ok"])
        self.assertTrue(torch.equal(certified.a.weight, broken.a.weight))

    def test_chain_boundaries(self):
        module, _ = chain_module()
        self.assertEqual(
            module.retain(
                [{1: True, 2: False}, {1: False, 2: True}], {1: False, 2: True}
            )["missing"],
            [1],
        )
        a = torch.tensor([[1, 1], [1, 1], [4, 1]])
        y = torch.tensor([1, 0, 0])
        before = torch.tensor([[0.0, 1.0], [0.0, 1.0], [1.0, 0.0]])
        flags = reserve(a, y, before, before.flip(1))
        self.assertEqual(flags["conflicts"].tolist(), [True, False, False])
        self.assertEqual(flags["required"].tolist(), [False, True, True])

    @torch.no_grad()
    def test_cause(self):
        from bench import clone

        damaged = clone(self.m)
        y = self.m(self.x).argmax(1)
        damaged.b.bias[4] += 10
        ids = y != 4
        rows = explain(self.m, damaged, self.x[ids], y[ids])
        self.assertTrue(
            all(r["dominant"] == 2 and r["reverting_one_fixes"] == [2] for r in rows)
        )

    @torch.no_grad()
    def test_head(self):
        y = self.m(self.x[:30]).argmax(1)
        y[0] = (y[0] + 1) % 128
        train_head(self.m, self.x[:30], y, torch.ones(30, dtype=torch.bool), self.x)
        self.assertTrue(torch.equal(self.m(self.x[:30]).argmax(1), y))

    def test_rectification(self):
        import numpy as np

        h = np.eye(4)
        z = np.zeros((4, 4))
        z[:, 0] = 0.25
        w, b, _ = constrained(h, z, np.arange(4), np.zeros(4))
        self.assertTrue(
            np.array_equal((z + np.maximum(0, h @ w.T + b)).argmax(1), np.arange(4))
        )
        self.assertTrue((b < 0).all())

    def test_round_trip_and_rejection(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp)
            model = Rectified()
            entry = freeze(p, model, "nested/saved")
            entry.update(kind="rectified", context=32)
            restored = restore(p, entry)
            x = torch.cat((self.x, self.x), dim=1)
            self.assertTrue(torch.equal(model(x), restored(x)))
            with (p / entry["file"]).open("ab") as f:
                f.write(b"defect")
            with self.assertRaises(ValueError):
                restore(p, entry)

    @torch.no_grad()
    @unittest.skipUnless((ROOT / "sample/models.json").is_file() and (ROOT / "evidence/traces/157.json").is_file(), "Requires optional experiment files under evidence, sample")
    def test_exported_replay(self):
        folder = ROOT / "sample"
        records = read(folder / "models.json")
        for e in records.values():
            net = restore(folder, e)
            width = e.get("context", 16)
            self.assertTrue(
                torch.isfinite(net(torch.zeros((3, width), dtype=torch.long))).all()
            )
        result = summarize(ROOT / "evidence")
        self.assertEqual(result["totals"]["lost"], 1122)


if __name__ == "__main__":
    unittest.main()
