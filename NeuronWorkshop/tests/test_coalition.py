import unittest
from neuronkit.coalition import design, forks, explain


class Mixtures(unittest.TestCase):
    def test_truncate(self):
        a = forks([[1, 2, 3, 1], [1, 2], [2, 6]], [[1, 2, 3, 2], [1, 4], [2, 6, 1]], (3,))
        self.assertEqual([r["prefix"] for r in a], [3, 1, 2])
        self.assertEqual([r["same"] for r in a], [True, False, False])
        self.assertIsNone(a[2]["reference"])
        self.assertEqual(a[1]["candidate"], 4)
        with self.assertRaises(ValueError):
            forks([[]], [])

    def test_interaction(self):
        plan = design(["a", "b", "c", "d"], exhaustive=True)
        responses = {k: (8, 1.0) if k & 3 == 3 or k & 4 else (4, -2.0) for k in plan.masks}
        r = explain(plan, responses, focus=8)
        self.assertEqual(r["triggers"], [["a", "b"], ["c"]])
        self.assertEqual(r["rescues"], [["a", "c"], ["b", "c"]])
        self.assertTrue(r["single"][2]["sufficient"])
        self.assertFalse(r["single"][2]["necessary"])
        self.assertAlmostEqual(r["sum_error"], 0)
        self.assertEqual(r["shapley_margin"]["d"], 0.0)

    def test_nonmonotone(self):
        a = design(["A", "B", "C", "D"], exhaustive=True)
        r = explain(a, {k: (1, 1) if k in (1, 15) else (0, -1) for k in a.masks}, focus=1)
        self.assertEqual(r["triggers"], [["A"]])
        self.assertTrue(r["single"][0]["necessary"])
        b = design(["A", "B", "C", "D"])
        r = explain(b, {k: (1, 1) if k in (1, 15) else (0, -1) for k in b.masks}, focus=1)
        self.assertNotIn("triggers", r)
        self.assertFalse(r["exhaustive"])

    def test_sanity(self):
        p = design(["q"])
        for values in (
            {0: (1, 1)},
            {0: (1, 1.0), 1: (0, 2.0)},
            {0: (0, -1.0), 1: (1, float("nan"))},
        ):
            with self.assertRaises(ValueError):
                explain(p, values, focus=1)
        with self.assertRaises(ValueError):
            design(["a", "a"])
        with self.assertRaises(ValueError):
            design(range(24), exhaustive=True)
        with self.assertRaises(ValueError):
            design(list("abcde"), budget=16, exhaustive=True)
