"""Small offline checks of goal coverage, margin repair, tracing and executable grading."""

import unittest

import torch
from margin_repair import coverage, protect
from reason_grade import check_expr, grade, summarize
from reason_suite import make
from repair_path import trace
from retention_audit import paired


class RepairTests(unittest.TestCase):
    def test_decompose(self):
        v = {"a": [1, 2, 0, 1], "b": [0, 3, 2, 1]}
        self.assertEqual(coverage(v, [0, 2, 3, 1]).tolist(), [True, True, False, True])
        self.assertEqual(
            paired(v["a"], v["b"], [0, 2, 3, 1]),
            {"n": 4, "before": 2, "right": 2, "gained": 1, "lost": 1, "other": 1},
        )

    def test_solver(self):
        h = {
            "x": torch.eye(4),
            "y": torch.eye(4),
            "scale": torch.ones(4),
            "head": torch.eye(4),
        }
        y = [0, 2, 2, 0]
        patch, log = protect(h, y)
        self.assertEqual(log["initial_failures"], 2)
        self.assertEqual((h["y"] + h["x"] @ patch.T).argmax(1).tolist(), y)
        seq = trace(h, torch.zeros_like(patch), patch, range(4), y)
        self.assertEqual([r["row"] for r in seq], [1, 3])
        self.assertTrue(all(v["fixed"] and 0 < v["fraction"] < 1 for v in seq))

    def test_breaks(self):
        h = {
            "x": torch.ones(1, 1),
            "y": torch.tensor([[1.0, 0, 0]]),
            "head": torch.eye(3),
        }
        change = torch.tensor([[0.0], [2.0], [4.0]])
        item = trace(h, torch.zeros_like(change), change, [0], [0])[0]
        self.assertEqual(item["competitor"], 2)
        self.assertAlmostEqual(item["fraction"], 0.25)

    def test_reject(self):
        h = {
            "x": torch.eye(2),
            "y": torch.eye(2),
            "scale": torch.ones(2),
            "head": torch.ones(2, 2),
        }
        with self.assertRaises(ValueError):
            protect(h, [1, 0])


class GradeTests(unittest.TestCase):
    def test_alternatives(self):
        for q in ["(x - y) if x >= y else (y-x)", "max(x,y)-min(x,y)", "abs(y-x)"]:
            self.assertTrue(check_expr(q, 1)[0])
        self.assertFalse(check_expr("max(x-y,0)", 1)[0])
        self.assertFalse(check_expr("int((x+y+4)/5)", 5)[0])
        self.assertTrue(check_expr("-((-x-y)//5)", 5)[0])

    def test_never_execute(self):
        for q in [
            "open('a')",
            "(1).__class__",
            "x**999999999999999",
            "[1]*9999999",
            "10//0",
        ]:
            self.assertFalse(check_expr(q, 0)[0])

    def test_semantic(self):
        self.assertTrue(grade({"answer": "-20 * 31 = -620", "stop": "stop"}, -620)[0])
        self.assertFalse(grade({"answer": "1+2 = 6", "stop": "stop"}, 6)[0])
        self.assertFalse(grade({"answer": "6", "stop": "length"}, 6)[0])
        self.assertTrue(grade({"answer": "**5**", "stop": "stop"}, 5)[0])

    def test_pair_repeats(self):
        q, y = make()
        self.assertEqual(len({k["id"] for k in q}), 36)
        rows = [
            {"id": k, "setting": s, "rep": i, "stop": "stop", "answer": ""}
            for k in y
            for s in ("a", "b")
            for i in range(2)
        ]
        next(r for r in rows if r["id"] == "math-13" and r["setting"] == "b")[
            "answer"
        ] = str(y["math-13"])
        result = summarize(rows, ["a", "b"])["stats"]["all"]
        self.assertEqual((result["unstable"], result["wins"]), (1, 0))
        with self.assertRaises(ValueError):
            summarize(rows + [rows[0]], ["a", "b"])
