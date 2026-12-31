from pathlib import Path
import unittest, torch, tempfile
from neuronkit.gate_repair import refit_gate, quiet_projection, compare_edits
from neuronkit.repair import repair_bank, repair_plan, run
from torch import nn


class RepairTests(unittest.TestCase):
    def setUp(self):
        self.w = torch.tensor([[1.0, 1.0], [2.0, 1.0], [2.0, 1.0]])
        self.x = torch.tensor([[1.0, 0.0], [-1.0, 0.0]])
        self.g = torch.tensor([[0.0, 1.0]])

    def test_keep_and_suppress(self):
        w0 = self.w.clone()
        w, r = repair_bank(self.w, self.x, self.g, self.x * 2, self.g * 1.2)
        self.assertTrue(r["accepted_locally"])
        self.assertEqual(len(r["fits"]), 2)
        self.assertTrue(torch.equal(self.x @ w.T, self.x @ self.w.T))
        self.assertEqual(r["fits"][0]["support_rows"], [0])
        self.assertTrue((self.g @ w.T < -4).all())
        self.assertTrue(torch.equal(self.w, w0))

    def test_dtype(self):
        for dt in (torch.float16, torch.bfloat16, torch.float32):
            v, _ = quiet_projection(self.w.to(dt), self.x, self.g)
            self.assertEqual(v.dtype, dt)

    def test_overlap_refused(self):
        v, r = repair_bank(self.w, self.x, self.x[:1], self.x * 0.5, self.x[:1])
        self.assertIsNone(v)
        self.assertTrue(r["reasons"])

    def test_nonfinite_and_shape(self):
        for bad in [
            torch.zeros((0, 2)),
            torch.ones(2, 3),
            self.x * torch.nan,
            self.x.long(),
            self.g * 0,
        ]:
            with self.assertRaises(ValueError):
                quiet_projection(self.w, self.x, bad)

    def test_contradiction(self):
        with self.assertRaises(ValueError):
            quiet_projection(self.w, self.x, self.x, max_steps=5)

    def test_eval_only_rejection(self):
        value, info = repair_bank(self.w, self.x, self.g, self.x, -self.g)
        self.assertIsNone(value)
        self.assertIn("evaluation margin_failures", info["reasons"])

    def test_three_way(self):
        report = compare_edits(
            [5, 1, 1, 2, 1],
            [5, 3, 3, 2, 3],
            [5, 1, 3, 5, 4],
            [5, 3],
            expected=[5, 1, 1, 4, 4],
        )
        self.assertEqual(
            [r["status"] for r in report["rows"]],
            ["restored", "inherited", "new", "changed_again"],
        )
        self.assertEqual(report["reviews"], 2)
        self.assertEqual(report["changed_to_visual"], 1)

    def test_plan(self):
        m = nn.Sequential(nn.Linear(2, 3, bias=False)).eval()
        m[0].weight.data.copy_(self.w)
        p, r = repair_plan(m, "0", [2, 0], self.x, self.g, self.x * 2, self.g * 2)
        with p.trial():
            self.assertLess(m(self.g)[0, 0], 0)
            self.assertGreater(m(self.g)[0, 1], 0)
        self.assertTrue(torch.equal(m[0].weight, self.w))

    def test_alternative(self):
        v, r = refit_gate(self.w, self.x, self.g)
        self.assertEqual(r["positive_guards"], 0)
        self.assertTrue(v.isfinite().all())

    def test_example(self):
        with tempfile.TemporaryDirectory() as d:
            r = run(Path(__file__).parents[1] / "examples/repair.npz", Path(d) / "new")
            self.assertGreater(r["evaluation"]["guard_open_before"], 0)
            self.assertEqual(r["evaluation"]["guard_open_after"], 0)
