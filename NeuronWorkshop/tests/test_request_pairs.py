import re
import unittest
from neuronkit import request_pairs, request_grade


class TestPairs(unittest.TestCase):
    def test_independent(self):
        seq = request_pairs.make(178)
        self.assertEqual(len(seq), 240)
        self.assertEqual(request_pairs.seal(seq), request_pairs.seal(request_pairs.make(178)))
        excluded = []
        for first, second in zip(seq[::2], seq[1::2]):
            value = first["expression"]
            self.assertIn(value, first["question"])
            self.assertIn(value, second["question"])
            a, b, *extra = map(int, re.findall("[0-9]+", value))
            out = a + b if "+" in value else a - b if "-" in value else a * b
            if extra:
                out *= extra[0]
            self.assertEqual(first["expected"], out)
            reply = [
                '{"x":' + str(out) + "}",
                str(a),
                "yes" if out > 0 else "no",
                value,
                str(out - 2),
                f"{out * 7}/7",
                str(-out),
                "Ok",
                str(sum(c.isdigit() for c in value)),
                str(abs(out)),
            ][first["family"]]
            self.assertIs(
                request_grade.score(reply, second["contract"], second["expected"], "stop"), True
            )
            pair = sorted([a, b])
            self.assertNotIn(pair, excluded)
            excluded.append(pair)
        seq2 = request_pairs.make(178, exclude=excluded)
        for row in seq2:
            a, b, *_ = map(int, re.findall("[0-9]+", row["expression"]))
            self.assertNotIn(sorted([a, b]), excluded)
        self.assertNotEqual(request_pairs.seal(seq), request_pairs.seal(seq2))

    def test_seal(self):
        seq = request_pairs.make(7, count=4)
        for bad in (seq[1:], seq[::-1], seq + seq):
            with self.assertRaises(ValueError):
                request_pairs.seal(bad)
        with self.assertRaises(ValueError):
            request_pairs.make(7, count=3)
        with self.assertRaises(ValueError):
            request_pairs.make(7, exclude=[(1, True)])
