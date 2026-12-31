import unittest
from dataclasses import replace
import torch
from neuronkit.margin_trace import Observation, trace


class MarginReplay(unittest.TestCase):
    def setUp(self):
        self.ids = torch.tensor([60, 28, 77, 52])
        self.valid = torch.tensor([[0, 3], [1, -1], [2, -1], [0, -1]])
        self.logits = torch.tensor(
            [[8.0, 7.0, 1.0, 6.0], [1.0, 4.0, 3.0, 0.0], [1.0, 4.0, 3.0, 0.0], [3.0, 2.0, 1.0, 0.0]]
        )
        self.now = torch.tensor(
            [
                [6.0, 7.0, 8.0, 10.0],
                [1.0, 6.0, 2.0, 0.0],
                [1.0, 4.0, 5.0, 0.0],
                [3.0, 2.0, 4.0, 0.0],
            ]
        )
        self.baseline = Observation.from_logits(self.ids, self.logits, self.valid)
        perm = torch.tensor([2, 0, 3, 1])
        order = self.ids[perm]
        self.after = Observation.from_logits(
            order, self.now[perm], self.valid[perm], reference=self.baseline.fixed_for(order)
        )

    def test_names_and_rivals(self):
        q = trace(dict(short=self.baseline), dict(short=self.after))
        r = q.report([60, 28])
        self.assertEqual((r["new"], r["all_new"], r["lost"], r["violations"]), (1, 1, 1, 1))
        self.assertEqual(r["valid_changes"], 1)
        self.assertEqual(r["target_improved_all"], 2)
        self.assertEqual(r["changed_rivals"], 2)
        self.assertEqual(q.cases()[0]["case"], 52)
        self.assertEqual(q.cases()[0]["rival_cost"], 2.0)
        self.assertIsNone(q.residual)
        j = q.ids.tolist().index(60)
        self.assertEqual(q.fixed[0, j], -2.0)
        self.assertEqual(q.credit[0, j], 4.0)
        self.assertEqual(q.cost[0, j], 1.0)
        self.assertTrue(torch.equal(q.delta, q.fixed + q.credit - q.cost))

    def test_aligned(self):
        q = trace(
            dict(a=self.baseline, b=self.baseline),
            dict(b=self.baseline, a=self.after),
            forecast={"b": torch.zeros(4), "a": torch.tensor([-2.0, 3.0, 2.0, 0.0])},
            forecast_ids=self.ids,
        )
        self.assertTrue(torch.equal(q.residual, torch.zeros_like(q.residual)))
        self.assertEqual(q.report()["sensitive_ids"], 1)
        self.assertEqual(q.report()["predicted_safe_failures"], 1)
        self.assertEqual(q.report()["all_new"], 0)
        self.assertFalse(q.report()["safe_on_replays"])
        self.assertEqual(q.cases()[0]["layout"], "a")
        self.assertEqual(len(q.cases(violations=False)), 8)

    def test_no_change_ties(self):
        ids = torch.tensor([0, 1])
        scores = torch.tensor([[0.0, 0.0, 0.0], [0.0, 0.0, 0.0]])
        q = Observation.from_logits(ids, scores, torch.tensor([[0, 2], [1, 2]]))
        self.assertTrue(q.correct.tolist() == [True, False])
        other = Observation.from_logits(
            ids,
            torch.tensor([[0.0, 1.0, 2.0], [0.0, 1.0, 1.0]]),
            torch.tensor([[0, 2], [1, 2]]),
            reference=q.reference,
        )
        t = trace({"a": q}, {"a": other}, max_loss=0.0)
        self.assertEqual(t.report()["all_new"], 1)
        self.assertEqual(t.report()["valid_changes"], 1)

    def test_stored(self):
        x = self.logits
        ids = self.ids
        labels = self.valid[:, 0]
        test = Observation.from_logits(ids, x, labels)
        y = Observation.from_logits(ids, self.now, labels, reference=test.fixed_for(ids))
        aligned = labels[ids.argsort()]
        again = Observation.single(
            y.ids, aligned, y.choice, y.rival, y.margin, y.reference[:, 1], y.frozen
        )
        self.assertTrue(torch.equal(y.cost, again.cost))
        shift = trace(dict(a=y), dict(a=again))
        self.assertEqual(shift.report()["stronger"], 0)
        with self.assertRaises(ValueError):
            replace(again, margin=again.margin + 2.0).ordered()

    def test_corruption(self):
        b = self.baseline
        with self.assertRaises(ValueError):
            b.fixed_for(torch.tensor([122]))
        for x in (
            replace(b, ids=torch.tensor([77, 77, 27, 88])),
            replace(b, allowed=b.allowed.flip(1)),
            replace(b, reference=b.reference.flip(1)),
            replace(b, choice=b.rival),
            replace(b, margin=b.margin * float("inf")),
            replace(b, frozen=b.frozen - 0.4),
            replace(b, credit=b.credit + 1.0),
        ):
            with self.assertRaises(ValueError):
                x.ordered()
        for opts in [
            dict(max_loss=2.0),
            dict(max_bytes=100),
            dict(forecast=torch.ones(4)),
            dict(forecast_ids=self.ids),
            dict(forecast_ids=self.ids, forecast={}),
        ]:
            with self.assertRaises(ValueError):
                trace(dict(a=b), dict(a=b), **opts)
        with self.assertRaises(ValueError):
            trace(dict(a=b), dict(b=b))
        with self.assertRaises(ValueError):
            trace(dict(a=b), dict(a=replace(b, ids=b.ids + 1)))
        with self.assertRaises(ValueError):
            trace(dict(a=b), dict(a=b)).report([1])
        with self.assertRaises(ValueError):
            Observation.from_logits(self.ids, self.logits, self.valid, max_bytes=100)
        with self.assertRaises(ValueError):
            Observation.from_logits(self.ids, self.logits, torch.zeros_like(self.valid))

    def test_ordered_examples(self):
        g = torch.Generator().manual_seed(4578)
        for dtype in [torch.float16, torch.float32, torch.float64]:
            r = lambda: torch.randn(400, 12, generator=g, dtype=dtype)
            a, b = r(), r()
            y = torch.tensor([[1, 4, 9]]).repeat(400, 1)
            ids = torch.randperm(400, generator=g)
            x = Observation.from_logits(ids, a, y)
            z = Observation.from_logits(ids, b, y, reference=x.fixed_for(ids))
            t = trace(dict(a=x), dict(a=z))
            self.assertTrue(
                torch.allclose(t.delta, t.fixed + t.credit - t.cost, rtol=1.0e-13, atol=1.0e-14)
            )
            self.assertEqual(t.report()["before"], int((a.argmax(1)[:, None] == y).any(1).sum()))
