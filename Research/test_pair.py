"""Independent checks for interaction arithmetic, local attribution and honest risk scoring."""

import unittest
from inspect import signature

import torch
from joint_fit import IN, OUT
from pair_audit import compare, predict, rho
from pair_rollback import apply_groups
from pair_scan import forecast, proposals
from pair_trace import components, direct, explain


class PairTest(unittest.TestCase):
    def setUp(self):
        g = torch.Generator().manual_seed(9276)

        def rnd(*s):
            return torch.randn(*s, generator=g, dtype=torch.double)

        self.w = {"wi": rnd(12, 5), "wo": rnd(5, 12), "head": rnd(4, 5)}
        self.d = {"h": rnd(31, 5), "x": rnd(31, 5)}
        self.a, self.b = rnd(12, 5), rnd(5, 12)
        self.d["votes"] = direct(self.d, self.w, self.w["wi"], self.w["wo"]).argmax(1)

    def test_mixed_effect_identity(self):
        w, d = self.w, self.d
        a, b = w["wi"] + self.a, w["wo"] + self.b
        z, l, r, u, *_ = components(d, w, a, b)
        goal = (d["h"] + torch.relu(d["x"] @ a.T) @ b.T) @ w["head"].T
        torch.testing.assert_close(z + l + r + u, goal)
        self.assertGreater(float(u.norm()), 0)

    def test_cross_term_indispensable(self):
        # Both single moves and their sum keep 0. A newly open gate carries a sign-reversed output weight.
        w = {
            "wi": torch.tensor([[-1.0]]),
            "wo": torch.tensor([[0.1], [0.0]]),
            "head": torch.eye(2),
        }
        d = {
            "x": torch.ones(1, 1),
            "h": torch.tensor([[0.8, 0.1]]),
            "votes": torch.tensor([0]),
        }
        s = forecast(
            d, w, {"aa": (torch.tensor([[2.0]]), torch.tensor([[-2.0], [0.0]]))}
        )["aa+aa"]
        self.assertEqual(
            (s["left"], s["right"], s["linear"], s["both"]), ([0], [0], [0], [1])
        )

    def test_group_counterfactual(self):
        w, d = self.w, self.d
        a, b = w["wi"] + self.a, w["wo"] + self.b
        ids = [1, 3, 4, 8]
        pred = apply_groups(d, w, a, b, [{"ids": ids}])
        a[ids] = w["wi"][ids]
        b[:, ids] = w["wo"][:, ids]
        self.assertEqual(pred[0].tolist(), direct(d, w, a, b).argmax(1).tolist())

    def test_group_partitions(self):
        edits = proposals({IN: self.a, OUT: self.b}, list(range(12)))
        g = [v for k, v in edits.items() if k.startswith("g")]
        torch.testing.assert_close(sum(a for a, _ in g), self.a)
        torch.testing.assert_close(sum(b for _, b in g), self.b)
        self.assertEqual(len(forecast(self.d, self.w, edits)), 32)

    def test_missing_correct_answer_in_forecast(self):
        self.assertEqual(
            list(signature(predict).parameters),
            ["before", "scan", "belief", "threshold"],
        )
        self.assertEqual(list(signature(forecast).parameters), ["d", "w", "edits"])

    def test_invalid_numeric(self):
        self.a[0, 0] = torch.nan
        with self.assertRaises(ValueError):
            forecast(self.d, self.w, {"g": (self.a, self.b)})

    def test_credit_sums_and_interventions(self):
        w, d = self.w, self.d
        rows, v = explain(d, w, w["wi"] + self.a, w["wo"] + self.b)
        self.assertTrue(rows)
        for r in rows:
            self.assertAlmostEqual(sum(r["margin"]), r["final"], places=8)
        self.assertEqual(v[0], d["votes"].tolist())

    def test_wrong_to_wrong_is_not_a_loss(self):
        row = {
            "left": [0, 0, 1],
            "right": [0, 0, 0],
            "both": [1, 1, 1],
            "linear": [0, 0, 1],
        }
        result = compare(
            [0, 0, 0], row, row, [[0.7, 0.2, 0.1, 0]] * 3, [0, 2, 1], 0.5, 0.2
        )
        self.assertEqual(
            [
                result[k]
                for k in ("pair", "lost", "other", "gained", "false", "good_flagged")
            ],
            [1, 1, 1, 1, 2, 1],
        )
        self.assertAlmostEqual(rho([2, 2, 1], [3, 3, 5]), -1)
        self.assertIsNone(rho([1, 1], [1, 2]))

    def test_wrong_shape_cannot_broadcast(self):
        with self.assertRaises(ValueError):
            forecast(self.d, self.w, {"m": (self.a[:1], self.b)})
        with self.assertRaises(ValueError):
            forecast(self.d, self.w, {"x+y": (self.a, self.b)})

    def test_invalid_teacher(self):
        with self.assertRaises(ValueError):
            predict([0], {"left": [0], "right": [0], "both": [1]}, [[0.8, 0.9]], 0.5)
