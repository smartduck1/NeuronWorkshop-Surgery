import unittest
from neuronkit.numbers import integer_grade, finish_tokens, summarize


class IntegerTest(unittest.TestCase):
    def test_whole(self):
        items = [
            integer_grade(s, 42, "stop")
            for s in ("0042", "42", " The answer is 42.", "4.2E1", "420")
        ]
        self.assertEqual(
            summarize(items), dict(total=5, same=4, exact=1, compliant=2, unresolved=0, incorrect=1)
        )
        self.assertIs(integer_grade("−6.0", -6, "stop")["ok"], True)
        self.assertIs(integer_grade("0." + ("9" * 200), 1, "stop")["ok"], False)
        for s in (
            "42 or 43",
            "42\nActually, 3",
            "42...",
            "NaN",
            "4 2",
            "42,000",
            "x=42",
            "42</think>42",
            "42 robots",
            "42e12345",
            "+",
            "",
        ):
            self.assertIsNone(integer_grade(s, 42, "stop")["ok"])
        self.assertIsNone(integer_grade("42", 42, "length")["ok"])
        with self.assertRaises(ValueError):
            integer_grade("42", True, "stop")
        with self.assertRaises(ValueError):
            integer_grade("42", "42.", "stop")

    def test_stop(self):
        self.assertEqual(finish_tokens([5, 6, 7, 2, 11], [2, 11]), ([5, 6, 7], "stop"))
        self.assertEqual(finish_tokens([5, 6, 7, 2, 11], [2, 11], limit=3), ([5, 6, 7], "length"))
        self.assertEqual(finish_tokens([2, 8], [2]), ([], "stop"))
        with self.assertRaises(ValueError):
            finish_tokens([12], [False])
        with self.assertRaises(ValueError):
            finish_tokens([12], [])
