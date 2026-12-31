import unittest
from neuronkit.breakpoints import trace, compare


class Paths(unittest.TestCase):
    def test_temporary_and_final(self):
        ids = ["A", "B", "C", "D", "E"]
        t = trace(
            ids,
            {
                "a": [False, False, True, True, None],
                "b": [True, False, True, None, None],
                "c": [False, True, True, False, None],
            },
            previous=[True, False, True, False, True],
        )
        self.assertEqual(t["first"], dict(a=2, b=0, c=1))
        self.assertEqual(t["sustained"], dict(a=0, b=0, c=2))
        self.assertEqual(t["losses"], dict(a=0, b=0, c=1))
        self.assertEqual(t["totals"]["recovered"], 1)
        self.assertEqual(t["totals"]["lost"], 1)
        self.assertEqual(t["totals"]["gained"], 1)
        self.assertEqual(t["totals"]["uncertain_start"], 1)
        self.assertEqual(t["totals"]["ungraded"], 1)
        self.assertEqual(t["cases"][0]["states"], "-+-")
        self.assertFalse(t["cases"][3]["bounded"])
        self.assertTrue(t["cases"][0]["bounded"])

    def test_match(self):
        r = compare(
            ["A", "Z"],
            dict(a={"A": True, "Z": False}, b={"Z": False, "A": False}),
            previous={"Z": False, "A": True},
        )
        self.assertEqual(r["losses"], {"a": 0, "b": 1})
        self.assertEqual(r["sustained"], {"a": 1, "b": 1})
        self.assertEqual(r["stages"]["b"]["dropped"], 1)
        self.assertEqual(r["totals"]["still_wrong"], 1)
        with self.assertRaises(ValueError):
            compare(["A"], dict(a={"A": True}, b={"Z": False}))

    def test_missing_is_not_wrong(self):
        t = trace(["A"], dict(one=[None], two=[None]))
        self.assertEqual(t["totals"]["unknown"], 1)
        self.assertIsNone(t["cases"][0]["sustained"])
        for a, b in [(["x", "x"], [None, None]), ([""], [True]), (["X"], [1]), (["X"], [])]:
            with self.assertRaises(ValueError):
                trace(a, dict(one=b, two=b))
