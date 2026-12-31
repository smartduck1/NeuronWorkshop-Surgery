import unittest
from neuronkit.request_grade import compare, score


class Responses(unittest.TestCase):
    def test_equal_values(self):
        cases = [
            ("121 / 11", "fraction", 11),
            ("-$1.05", "dollars", -105),
            ("VIII", "roman", 8),
            ("82 × 9", "copy", "82 * 9"),
            ("-1, 2, 3", "commas", -123),
            ("Yes!", "yes_no", True),
            ("ok", "acknowledge", "OK"),
            ('{"total":"-17"}', "object", -17),
            ("−007", "integer", -7),
        ]
        for t, c, y in cases:
            self.assertIs(score(t, c, y, "stop"), True, (t, c, y))
            self.assertIsNone(score(t, c, y, "length"))

    def test_rejections(self):
        for t, k, y in [
            ("1/0", "fraction", 0),
            ("5", "fraction", 5),
            ("3.10", "dollars", 31),
            ("82", "roman", 82),
            ("8 2 * 9", "copy", "82 * 9"),
            ("123", "commas", 123),
            ("no", "yes_no", True),
            ('{"x":false}', "object", 0),
            ('{"x":2,"x":3}', "object", 3),
            ("4.0", "integer", 3),
        ]:
            self.assertIs(score(t, k, y, "stop"), False)
        self.assertIsNone(score("4000", "roman", 4000, "stop"))
        self.assertIsNone(score("1,234", "commas", 1234, "stop"))
        self.assertIsNone(score("7.0", "integer", 7, "stop"))

    def test_transitions(self):
        m = compare(
            [("integer", 10)] * 3,
            [("010", "stop"), ("11", "stop"), ("10", "length")],
            [("10", "stop")] * 3,
        )
        self.assertEqual(m["all"], m["integer"])
        self.assertEqual(m["all"]["changed_both_correct"], 1)
        self.assertEqual(m["all"]["transitions"], [[0, 0, 1]] * 3)
        with self.assertRaises(ValueError):
            compare([("integer", 1)], [], [])
        with self.assertRaises(ValueError):
            score("no", "yes_no", 0, "stop")
