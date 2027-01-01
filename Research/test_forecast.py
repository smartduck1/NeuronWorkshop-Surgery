"""Exercise forecast purity, nonlinear crossings, interventions, eligibility controls and audit logic."""

import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch
from cascade_preview import Cascade, Change
from foresight import summarize
from preview import Slice, affine_preview, packed, score, sparse_repair, sparse_sweep
from preview_cli import audit, example
from risk import review
from safetensors.torch import load_file, save_file
from study import ROOT, read, restore
from torch import nn


class ForecastChecks(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        torch.manual_seed(111)
        self.x = torch.randn(80, 7, dtype=torch.float64)
        self.a = nn.Linear(7, 13).double()
        self.b = nn.Linear(13, 4).double()

    @torch.no_grad()
    def test_combined(self):
        changes = [
            Change("in", 0, 2, 2.2),
            Change("in", 0, -1, -1.0),
            Change("out", 3, 0, -1.1),
            Change("out", 0, -1, 1.35),
        ]
        for k, act in [
            ("relu", torch.relu),
            ("gelu", torch.nn.functional.gelu),
            ("silu", torch.nn.functional.silu),
        ]:
            previewer = Cascade(self.x, self.a, self.b, k)
            original = self.b(act(self.a(self.x)))
            v = previewer.preview(changes)
            h = self.a(self.x)
            h[:, 0] += self.x[:, 2] * 2.2 - 1.0
            y = self.b(act(h))
            y[:, 3] -= 1.1 * act(h)[:, 0]
            y[:, 0] += 1.35
            self.assertTrue(torch.allclose(v, y, atol=1e-12, rtol=0))
            self.assertTrue(torch.equal(original, self.b(act(self.a(self.x)))))
            self.assertTrue(torch.equal(previewer.preview([]), original))

    def test_relu_crossing(self):
        a = nn.Linear(1, 1, bias=False)
        b = nn.Linear(1, 2)
        with torch.no_grad():
            a.weight.fill_(-1)
            b.weight.zero_()
            b.bias.copy_(torch.tensor([0.2, 0.0]))
        p = Cascade(torch.ones(2, 1), a, b)
        change = [Change("in", 0, 0, 2.0), Change("out", 1, 0, 1.0)]
        self.assertTrue((p.preview(change).argmax(1) == 1).all())
        self.assertTrue(
            (p.preview(change, linear_approximation=True).argmax(1) == 0).all()
        )

    def test_affine(self):
        z = self.a(self.x)
        w = torch.randn(5, 13, 7, dtype=z.dtype)
        b = torch.randn(5, 13, dtype=z.dtype)
        ref = torch.stack(
            [
                torch.nn.functional.linear(self.x, self.a.weight + v, self.a.bias + t)
                for v, t in zip(w, b, strict=True)
            ]
        )
        self.assertTrue(torch.allclose(affine_preview(self.x, z, w, b), ref))
        with self.assertRaises(ValueError):
            affine_preview(self.x, z, w[:, :, :6])

    def test_reject_invalid(self):
        p = Cascade(self.x, self.a, self.b)
        for change in [
            Change("in", -1, 0, 1),
            Change("out", 0, 13, 1),
            Change("in", 0, 0, float("nan")),
            Change("in", 0, 0, float("inf")),
        ]:
            with self.assertRaises(ValueError):
                p.preview([change])
        with self.assertRaises(ValueError):
            p.inspect([], torch.zeros(80))
        with self.assertRaises(ValueError):
            p.inspect([], torch.full((80,), 6, dtype=torch.long))

    def test_cli(self):
        with tempfile.TemporaryDirectory() as d:
            q = Path(d) / "pilot"
            path, plans = example(q)
            result = audit(path, plans)
            self.assertEqual(result["forecasts"]["costly"]["wins"], [2])
            self.assertEqual(result["forecasts"]["costly"]["losses"], [0])
            self.assertFalse(result["forecasts"]["cancel"]["changed"])
            arrays = load_file(str(path))
            arrays.pop("y")
            save_file(arrays, str(q / "missing.safetensors"))
            bare = audit(q / "missing.safetensors", plans)
            self.assertFalse(bare["labelled"])
            self.assertNotIn("losses", bare["forecasts"]["costly"])
            with self.assertRaises(FileExistsError):
                example(q)

    @torch.no_grad()
    def test_constrained(self):
        head = nn.Linear(2, 2)
        head.weight.zero_()
        head.bias.zero_()
        base = torch.tensor([[1.0, 0.0], [1.0, 0.0]])
        proposal = torch.tensor([[0.0, 3.0], [0.0, 3.0]])
        y = torch.tensor([0, 1])
        p = Slice.capture(head, torch.tensor([[1.2, 1.0], [1.2, 0.0]]), base, proposal)
        delta, naive, _ = sparse_repair(p, y)
        check = sparse_sweep(p, [packed(naive), packed(delta)])
        self.assertEqual(score(p, y, check[0])["dropped"], 1)
        self.assertEqual(score(p, y, check[1])["missed"], 0)
        self.assertTrue(torch.equal(y, check[1]))
        with self.assertRaises(ValueError):
            sparse_repair(Slice.capture(head, torch.ones(2, 2), base, proposal), y)

    def test_alerts_cannot_use_labels(self):
        y = np.array([1, 0, 2, 2])
        alarm = {
            "joint": np.array([0.9, 0.6, 0.2, 0.1]),
            "gain": np.array([0.1, 0.1, 0.3, 0.5]),
        }
        self.assertEqual(review(alarm, y, {"cost": 1})["scores"]["joint"]["found"], 1)
        self.assertEqual(
            review(alarm, y[::-1], {"cost": 1})["scores"]["joint"]["found"], 0
        )

    @torch.no_grad()
    @unittest.skipUnless((ROOT / "sample/models.json").is_file(), "Requires optional experiment files under sample")
    def test_agreement_containment(self):
        samples = ROOT / "sample"
        index = read(samples / "models.json")
        m = restore(samples, index["agreement"])
        single = restore(samples, index["selective"])
        parent = restore(samples, index["revised"])
        for key in ("a", "b", "embed", "reader", "veto", "c", "confirm"):
            for name, v in getattr(parent, key).state_dict().items():
                self.assertTrue(torch.equal(v, getattr(m, key).state_dict()[name]))
        banks = torch.stack([m.brake.weight, *[layer.weight for layer in m.extra]])
        self.assertTrue(((banks > 0).sum(0) <= 1).all())
        x = torch.randint(32, 123, (160, 32))
        self.assertTrue((m(x) + 1e-6 >= single(x)).all())
        self.assertTrue((m(x) <= parent(x) + 1e-6).all())

    @unittest.skipUnless((ROOT / "evidence/forecast/confirmed.json").is_file(), "Requires optional experiment files under evidence")
    def test_ledger(self):
        d = summarize(ROOT / "evidence")
        self.assertEqual(d["late"]["recovered"], 27)
        self.assertEqual(d["late"]["wins_retained"], 1756)
        self.assertEqual(d["prior"]["missed"], 0)
        self.assertEqual(d["cascade"]["disagree"], 0)


if __name__ == "__main__":
    unittest.main()
