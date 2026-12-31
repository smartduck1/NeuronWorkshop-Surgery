import unittest
import tempfile
from pathlib import Path
import json
import numpy as np
import torch
from neuronkit.envelope import gate_envelope, panel_report
from neuronkit.tangent import margin_step
from neuronkit.thought import problems, paired_effect
from neuronkit.binding import scenes
from neuronkit.isolate import isolate
from neuronkit.stability import align, demo, run


class Tests(unittest.TestCase):
    def test_alignment(self):
        from neuronkit.binding import paired_alignment

        x = torch.eye(2)
        labels = torch.tensor([0, 1])
        self.assertEqual(paired_alignment(x + 5, x, labels)["aligned"], 1)
        self.assertEqual(paired_alignment(x.flip(0), x, labels)["opposed"], 1)
        self.assertEqual(paired_alignment(x * 0, x, labels)["tied"], 1)
        with self.assertRaises(ValueError):
            paired_alignment(x, x, labels * 0)

    def test_equal_totals_can_hide_a_failure(self):
        y = torch.tensor([5, 6, 7])
        a = panel_report(
            torch.tensor([5, 6, 0]), y, torch.tensor([[5, 6, 0], [0, 6, 7]])
        )
        self.assertEqual(a["always_correct"], 1)
        self.assertEqual(a["protected_lost"], [0])
        self.assertEqual(a["new_consistent"], [])
        self.assertEqual(a["unstable"], [0, 2])

    def test_changed_wrong_answer_is_not_a_win(self):
        y = torch.tensor([2])
        a = panel_report(torch.tensor([1]), y, torch.tensor([[3], [4]]))
        self.assertEqual(a["any_correct"], 0)
        self.assertEqual(a["unstable"], [])
        self.assertEqual(a["rows"][0]["changed"], 1)

    def test_fail_if_lost_case(self):
        j = torch.tensor([2, 3])
        for bad in [[[2, 2]], [[3, 0]], [[2]]]:
            b = torch.tensor(bad)
            with self.assertRaises(ValueError):
                align(j, b, b)

    def test_integer_order(self):
        a = demo()
        self.assertEqual(a["protected_lost_ids"], [42])
        self.assertEqual(a["new_consistent_ids"], [97])
        self.assertFalse(a["preserved_everywhere"])

    def test_npz(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "a.npz"
            np.savez(
                p,
                keys=[3, 2],
                truth=[1, 2],
                previous=[1, 0],
                order=[[2, 3]],
                answers=[[2, 1]],
            )
            q = p.parent / "case"
            run(q, p)
            self.assertEqual(
                json.loads((q / "comparison.json").read_text())["new_consistent_ids"],
                [2],
            )
            with self.assertRaises(FileExistsError):
                run(q, p)

    def test_gate_dormant(self):
        g = torch.ones(1, 3)
        h = torch.eye(3)
        a, _ = gate_envelope(h, g, torch.tensor([0, -2, -1]))
        self.assertGreater(float(a[0, 0]), 17)
        self.assertLess(float(a[0, 1]), -11)
        self.assertTrue(torch.equal(g, torch.ones_like(g)))
        self.assertAlmostEqual(float(a[0, 2]), 1)

    def test_bad_gate(self):
        for n in [-3, 2]:
            with self.assertRaises(ValueError):
                gate_envelope(torch.eye(2), torch.eye(2), torch.tensor([n, -1]))

    def test_isolation(self):
        g = torch.ones(1, 3)
        h = torch.eye(3)
        a, s = isolate(g, h[:2], torch.tensor([[9.0], [-45.0]]), h[2:])
        self.assertGreater(float(a[0, 0]), 8)
        self.assertLess(float(a[0, 1]), -15.0)
        self.assertLess(float(a[0, 2]), -139.0)
        self.assertTrue(torch.equal(g, torch.ones_like(g)))
        self.assertEqual(s["quiet_active"], 0)

    def test_incompatible_controls_are_reported(self):
        h = torch.ones(1, 2)
        a, v = isolate(h, h, torch.tensor([[9.0]]), h)
        self.assertTrue(v["max_error"] > 1.0 or v["quiet_peak"] > -130.0)

    def test_bad_isolation(self):
        h = torch.eye(2)
        with self.assertRaises(ValueError):
            isolate(h, h, h, h, clearance=1)
        with self.assertRaises(ValueError):
            isolate(h, h, h, h * float("nan"))

    def test_gradient_budget(self):
        a, v = margin_step(torch.eye(3), torch.tensor([0.0, 1.0, -1.0]), budget=0.011)
        self.assertLessEqual(v["rms"], 0.011001)
        self.assertGreater(v["unresolved"], 0)
        self.assertGreater(float(a[2]), float(a[1]))

    def test_margin_already_solved(self):
        a, v = margin_step(torch.eye(2), torch.ones(2))
        self.assertEqual(float(a.norm()), 0.0)

    def test_no_derivative(self):
        a, v = margin_step(torch.zeros(2, 5), torch.tensor([-1.0, 2.0]))
        self.assertEqual(v["flat"], 2)
        self.assertEqual(v["unresolved"], 1)

    def test_bootstrap(self):
        q = paired_effect([0] * 6, [1] * 6, [1] * 6, [2, 2, 2, 4, 5, 6])
        self.assertEqual(q["interval"], [100.0, 100.0])
        self.assertEqual(q["groups"], 4)

    def test_one_cluster(self):
        with self.assertRaises(ValueError):
            paired_effect([0, 0], [1, 0], [1, 1], [2, 2])

    def test_pairs(self):
        for f in (scenes, problems):
            r = f(17, 7)
            self.assertEqual(len(r), 42)
            self.assertEqual(r, f(17, 7))
            for a, b in zip(r[::2], r[1::2]):
                self.assertNotEqual(a["truth"], b["truth"])
                self.assertEqual(a["pair"], b["pair"])
                self.assertEqual(a["options"], b["options"])
                self.assertIn(a["truth"], a["options"])

    def test_invalid_design(self):
        with self.assertRaises(ValueError):
            problems(7, 61)
        with self.assertRaises(ValueError):
            scenes(7, 95)
