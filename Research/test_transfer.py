"""Check grading, incompatibility witnesses, and mixed forecasts without loading a foundation model."""

import functools
import itertools
import operator
import random
import unittest

from cross_audit import divergence, evaluate
from cross_conflicts import certificate, ledger
from cross_predict import index, projected
from cross_suite import build


def sample(text, stop="eos"):
    return {"answer": text, "stop": stop}


def score(n=3, b=4, gap=1):
    return [n, n, b, -0.4, -0.4 - gap]


class CrossTests(unittest.TestCase):
    def test_no_target_leakage(self):
        prompts, y = build()
        self.assertEqual(len({q["prompt"] for q in prompts}), 36)
        for q in prompts:
            self.assertEqual(set(q), {"id", "prompt"})
            self.assertIn(q["id"], y)

    def test_oracles(self):
        solutions = [
            "min(x+x+x,4+y)",
            "max(x,2*y)-min(x,2*y)",
            "abs(x)*abs(y)%10",
            "int(x<0)+int(y<0)",
            "x-y-(x-y)%6",
            "max(x,0)**2+max(y,0)**2",
        ]
        for j, solution in enumerate(solutions):
            self.assertTrue(evaluate(sample(solution), {"expression": j})[0])

    def test_integer_behavior(self):
        for s in ["**34**", "34.0", "Answer: 34", "34 = 17*2", r"\boxed{34}"]:
            self.assertTrue(evaluate(sample(s), 34)[0])
        for s in ["34 or 18", "34 plus", "34 = 33", "134"]:
            self.assertFalse(evaluate(sample(s), 34)[0])
        self.assertFalse(evaluate(sample("34", "limit"), 34)[0])

    def test_reject_unsafe_expressions(self):
        for s in [
            'open("file")',
            '__import__("sys")',
            "min.__globals__",
            "x**1000000",
            "max(x,y)",
            "x+y",
        ]:
            self.assertFalse(evaluate(sample(s), {"expression": 0})[0])

    def test_incompatible(self):
        rows = {"p": 3, "q": 5, "r": 6, "any": 7}
        r = certificate(rows, 3)
        self.assertEqual(set(r["witness"]), {"p", "q", "r"})
        self.assertEqual(r["possible"], [])
        self.assertEqual(certificate({"p": 3, "q": 6}, 3)["possible"], [1])

    def test_compare_exhaustive(self):
        rng = random.Random(41109)
        for _ in range(60):
            rows = {i: rng.randint(1, 15) for i in range(6)}
            rec = certificate(rows, 4)
            if rec["witness"]:

                def intersect(ix, rows=rows):
                    return functools.reduce(operator.and_, (rows[i] for i in ix), 15)

                self.assertEqual(intersect(rec["witness"]), 0)
                self.assertTrue(
                    all(
                        intersect(c) > 0
                        for c in itertools.combinations(rows, len(rec["witness"]) - 1)
                    )
                )
            else:
                self.assertEqual(
                    rec["possible"],
                    [j for j in range(4) if all((1 << j) & v for v in rows.values())],
                )

    def test_interaction_only(self):
        out = projected([score(gap=2)], [score(gap=0.7)], [score(gap=0.6)])
        self.assertEqual((out["step"], out["rival"], out["kind"]), (0, 4, "mixed"))
        self.assertAlmostEqual(out["gap"], -0.7)

    def test_unsupported_rivals(self):
        self.assertEqual(
            projected([score()], [score(b=2)], [score()])["kind"], "partial"
        )
        self.assertEqual(
            projected([score()], [score(n=2)], [score()])["kind"], "unresolved"
        )

    def test_dependent_prefix(self):
        p = projected(
            [score(), score(gap=3)], [score(4, 3, 0.7), score()], [score(), score()]
        )
        self.assertEqual(p["step"], 0)
        self.assertEqual(p["aligned"], 1)

    def test_duplicate_and_forced_fail(self):
        first = {"id": "z", "rep": 0, "scores": [score()]}
        with self.assertRaises(ValueError):
            index([first, first])
        with self.assertRaises(ValueError):
            index([{**first, "scores": [[5, 3, 4, -0.4, -1.4]]}])

    def test_end_of_response(self):
        x = {"scores": [score()]}
        y = {"scores": [score(), score()]}
        self.assertIsNone(divergence(x, x))
        self.assertEqual(divergence(x, y)["token"], 2)
        self.assertIsNone(divergence(x, y)["prior"])

    def test_guard_across_repeats(self):
        rows = {
            "first": {"runs": [{"votes": [1, 1, 0, 0]}, {"votes": [1, 0, 0, 0]}]},
            "last": {"runs": [{"votes": [0, 1, 0, 1]}, {"votes": [0, 1, 0, 1]}]},
        }
        out = ledger(rows)
        self.assertFalse(out["feasible"])
        self.assertEqual(out["keep"], 2)

    def test_behavior_has_no_key(self):
        from cross_value import behavior

        self.assertEqual(
            behavior(sample("abs(x-y)"), True),
            behavior(sample("max(x,y)-min(x,y)"), True),
        )
        self.assertIsNone(behavior(sample("import os"), True))

    def test_margin_loss(self):
        from cross_value import estimate

        a = {**sample("1"), "scores": [score(gap=2)]}
        b = {**sample("2"), "scores": [score(4, 3, 0.1)]}
        self.assertEqual(estimate([a, b, a], False)["decision"], "loss")

    def test_margin_gain(self):
        from cross_value import estimate

        a = {**sample("1"), "scores": [score(gap=0.1)]}
        b = {**sample("2"), "scores": [score(4, 3, 2)]}
        self.assertEqual(estimate([a, b, b], False)["decision"], "gain")

    def test_forecast_abstention(self):
        from cross_value import estimate

        a = {**sample("1"), "scores": [score(gap=1)]}
        b = {**sample("2"), "scores": [score(4, 3, 0.99)]}
        self.assertEqual(estimate([a, b, a], False)["decision"], "abstain")

    def test_explicit_answer_line(self):
        self.assertTrue(evaluate(sample("Working\n**Answer: 42**"), 42)[0])
        self.assertFalse(evaluate(sample("Working\n**Answer: 42**"), 42, True)[0])
        self.assertFalse(evaluate(sample("Working\nPerhaps 42"), 42)[0])

    def test_verified_multiline_equations(self):
        self.assertTrue(evaluate(sample("5*5\n= **25**"), 25)[0])
        self.assertFalse(evaluate(sample("5*7\n= **25**"), 25)[0])

    def test_must_finish(self):
        self.assertFalse(evaluate(sample("Answer: 42", "limit"), 42)[0])

    def test_followup_integer(self):
        from cross_control import evaluate_first

        self.assertTrue(
            evaluate_first(
                sample("**−23**.\n\nDetails\n✅ Final answer: **−23**"), -23
            )[0]
        )
        self.assertFalse(evaluate_first(sample("Guess 20\nmaybe 23"), 23)[0])
        self.assertFalse(evaluate_first(sample("23 or 24"), 23)[0])
        self.assertTrue(evaluate_first(sample("25\n= **25**"), 25)[0])

    def test_conflicting_final(self):
        from cross_control import evaluate_first

        for message in ("✅ Final Answer: **8**", "So the answer is 0.", "Result = -4"):
            self.assertEqual(
                evaluate_first(sample("12.\n" + message), 12),
                (False, "conflicting final integer"),
            )

    def test_cutoff_first_answer(self):
        from cross_control import evaluate_first

        self.assertEqual(
            evaluate_first(sample("12.\nExplanation", "limit"), 12),
            (False, "incomplete"),
        )

    def test_censored_odds(self):
        from cross_interaction import gap

        for a, b, want in [
            (3, 4, [1.0, 1.0]),
            (4, 3, [-1.0, -1.0]),
            (3, 5, [1.0, None]),
            (5, 3, [None, -1.0]),
            (7, 5, [None, None]),
        ]:
            for got, ref in zip(gap(score(3, 4, 1), a, b), want, strict=True):
                if ref is None:
                    self.assertIsNone(got)
                else:
                    self.assertAlmostEqual(got, ref)

    def test_held_singles(self):
        from cross_interaction import compare

        run = [{"scores": [s]} for s in (score(), score(3, 7, 2), score(), score(4, 3))]
        record = compare([run, run])
        self.assertTrue(record["repeat_joint_only"])
        self.assertTrue(record["repeat_opposite"])
        self.assertEqual(record["passes"][0]["additive"], [2.0, None])
        self.assertEqual(record["passes"][0]["residual"], [None, -3.0])

    def test_earlier_fork(self):
        from cross_interaction import analyze

        previous = {"scores": [score(), score()]}
        changed = {"scores": [score(4, 3), score()]}
        actual = {"scores": [score(), score(4, 3)]}
        self.assertEqual(
            analyze([previous, previous, changed, actual])["kind"], "unmatched"
        )
        self.assertEqual(
            analyze([previous, previous, previous, {"scores": [score()]}])["kind"],
            "end",
        )

    def test_uncertain_odds(self):
        from cross_interaction import analyze

        run = [{"scores": [s]} for s in (score(3, 6), score(), score(), score(4, 3))]
        r = analyze(run)
        self.assertEqual(r["constraint"], "uncertain")
        self.assertIsNone(r["additive"][0])

    def test_no_matching_repeat(self):
        from cross_interaction import compare

        def run(s):
            return [
                {"scores": [score(s, 9), t]}
                for t in (score(), score(), score(), score(4, 3))
            ]

        self.assertFalse(compare([run(3), run(7)])["matched"])

    def test_rank_prior(self):
        from trace_review import fit, queue

        prior = [0, 0, 0, 0]
        scan = {"left": prior, "right": prior, "linear": prior, "both": [1, 1, 1, 0]}
        prob = [[0.2, 0.8], [0.8, 0.2], [0.3, 0.7], [0.999, 0.001]]
        w = fit([(prior, scan, prob, [1, 0, 1, 0])])
        before = queue(prior, scan, prob, w)
        self.assertEqual(before["original"], [1, 2, 0])
        self.assertEqual(before["learned"][0], 1)
        self.assertNotIn(3, before["learned"])
        with self.assertRaises(ValueError):
            fit([(prior, scan, prob, prior)])
        with self.assertRaises(ValueError):
            queue(prior, {**scan, "linear": prior[:-1]}, prob, w)

    def test_rank_accounting(self):
        from trace_review import score

        before, after, key, ranks = [0, 0, 0], [1, 2, 1], [2, 2, 0], [1, 2, 0]
        first = score(before, after, key, ranks, 1)
        self.assertEqual(
            (first["false"], first["wins_flagged"], first["missed"]), (1, 1, 1)
        )
        end = score(before, after, key, ranks, 3)
        self.assertEqual(
            (end["caught"], end["other_flagged"], end["at_all_depths"]), (1, 1, 2)
        )
        self.assertEqual(score(before, after, key, ranks, 0)["missed"], 1)

    def test_missing_reviews(self):
        from trace_review import score

        for order in ([0, 0], [0], [0, 2]):
            with self.assertRaises(ValueError):
                score([0, 0], [1, 1], [1, 0], order, 1)
