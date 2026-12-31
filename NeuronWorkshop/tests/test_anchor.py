import unittest, tempfile
from pathlib import Path
from torch import nn
import torch
from neuronkit.anchor import (
    anchor_direction,
    rewire_row,
    replace_connection,
    compare_successes,
)
from neuronkit.individual import individual, preservation, demo
from neuronkit.graft import Surgery


class AnchorTests(unittest.TestCase):
    def setUp(self):
        self.v = torch.tensor([1.0, 1.0, 0.0])
        self.x = torch.tensor([[0.0, 4.0, 0.0], [0.0, 2.0, 1.0], [0.0, -8.0, 2.0]])
        self.m = nn.Sequential(nn.Linear(3, 1, bias=False)).eval()
        self.m[0].weight.data.copy_(torch.tensor([[-0.5, -1.0, 1.0]]))
        self.p = Surgery(self.m).stage("0.weight", 0, [0], torch.ones(1, 3))

    def test_projection(self):
        d, r = anchor_direction(self.v, self.x)
        self.assertAlmostEqual(float(d @ self.v), 1.0, places=5)
        self.assertLess(r["anchor_rms"], 0.1)

    def test_feature_limit(self):
        u, r = anchor_direction(self.v, self.x, feature_limit=1)
        self.assertEqual(u.tolist(), [1.0, 0.0, 0.0])
        self.assertEqual(r["anchor_rms"], 0.0)

    def test_precision(self):
        d, _ = anchor_direction(self.v, self.x, feature_limit=1)
        for dt in [torch.float32, torch.float16, torch.bfloat16]:
            edit = torch.ones(3, dtype=dt)
            y, r = rewire_row(torch.zeros_like(edit), edit, self.v, d, 0.5)
            self.assertEqual(y.dtype, dt)
            self.assertEqual(y.tolist(), [0.0, 1.0, 1.0])
            self.assertEqual(r["coefficients"], 1)
            self.assertEqual(edit.tolist(), [1.0, 1.0, 1.0])

    def test_invalid(self):
        for v, x in [
            (self.v, self.x[:0]),
            (self.v * 0, self.x),
            (self.v, self.x * torch.nan),
            (self.v, self.x.long()),
            (self.v[1:], self.x),
        ]:
            with self.assertRaises(ValueError):
                anchor_direction(v, x)
        for k in [-1, 0, 4, 1.5]:
            with self.assertRaises(ValueError):
                anchor_direction(self.v, self.x, feature_limit=k)

    def test_dose(self):
        for f in [-0.1, 1.2, float("nan")]:
            with self.assertRaises(ValueError):
                rewire_row(self.v, self.v, self.v, torch.tensor([1.0, 0.0, 0.0]), f)

    def test_union(self):
        r = compare_successes([0, 1, 2], [1, 0, 3], [0, 1, 0], [0, 0, 0])
        self.assertEqual((r["lost"], r["fresh"], r["restored"]), ([1], [2], [0]))
        self.assertFalse(r["complete"])
        self.assertEqual(r["hits"], r["protected"])
        with self.assertRaises(ValueError):
            compare_successes([0], [], [1], [2])
        with self.assertRaises(ValueError):
            compare_successes(self.x, [1], [1], [1])

    def test_missing(self):
        with self.assertRaises(ValueError):
            preservation({"a": True}, {"b": False}, {"a": True})

    def test_isolated(self):
        q = replace_connection(self.p, "0.weight", 0, torch.tensor([0.0, 1.0, 1.0]))
        with q.trial() as model:
            self.assertEqual(model(torch.ones(3)).item(), 2.0)
        with self.p.trial() as model:
            self.assertEqual(model(torch.ones(3)).item(), 3.0)
        self.assertEqual(self.m(torch.ones(3)).item(), -0.5)
        with self.assertRaises(ValueError):
            replace_connection(self.p, "0.weight", 1, self.v)

    def test_demo(self):
        with tempfile.TemporaryDirectory() as d:
            target = Path(d) / "proof"
            r = demo(target)
            self.assertTrue(r["selected"]["complete"])
            self.assertEqual(r["selected"]["restored"], ["restore"])
            self.assertTrue((target / "selected.safetensors").exists())
            self.assertTrue(r["rollback"])

    def test_disagree(self):
        def impossible(m):
            x = m[0].weight[0, 0].item()
            return {"A": x <= 0, "B": x > 0}

        p, details = individual(
            self.p,
            impossible,
            tensor="0.weight",
            rows=[0],
            query=torch.tensor([1.0, 0.0, 0.0]),
            protected=self.x,
        )
        self.assertIsNone(p)
        self.assertTrue(details["history"][-1]["step_lost"])

    def test_exception(self):
        def probe(m):
            if m[0].weight[0, 0].item() > 0:
                raise RuntimeError("failed")
            return {"ok": True}

        with self.assertRaises(RuntimeError):
            individual(
                self.p,
                probe,
                tensor="0.weight",
                rows=[0],
                query=self.v,
                protected=self.x,
            )
        self.assertEqual(self.m[0].weight[0, 0].item(), -0.5)

    def test_budget(self):
        def probe(m):
            return {"a": bool(m[0].weight[0, 0] <= 0)}

        p, r = individual(
            self.p,
            probe,
            tensor="0.weight",
            rows=[0],
            query=self.v,
            protected=self.x,
            budget=1,
        )
        self.assertIsNone(p)
        self.assertTrue(r["exhausted"])
        self.assertEqual(len(r["history"]), 1)

    def test_no_loss(self):
        with self.assertRaises(ValueError):
            individual(
                self.p,
                lambda m: {"a": True},
                tensor="0.weight",
                rows=[0],
                query=self.v,
                protected=self.x,
            )
