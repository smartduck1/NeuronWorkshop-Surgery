import unittest
from collections import Counter
import re
from neuronkit.intent_grid import grid, design
from neuronkit.intent_cases import cases


def ab(x):
    a, b = map(int, re.findall(r"\d+", x)[:2])
    return tuple(sorted((a, b)))


class TestIntentGrid(unittest.TestCase):
    def test_balance_and_reference(self):
        config = design()
        used = {ab(r["expression"]) for s in ("fit", "tune", "challenge") for r in cases(s)}
        for split, v in config.items():
            a = grid(split)
            self.assertEqual(v["queries"], len(a))
            self.assertEqual(
                set(
                    Counter(
                        (r["family"], r["frame"], r["operation"], r["numeric_only"]) for r in a
                    ).values()
                ),
                {1},
            )
            for x, y in zip(a[::2], a[1::2], strict=True):
                z = x["expression"]
                self.assertEqual(z, y["expression"])
                self.assertIn(z, y["query"])
                self.assertNotIn(ab(z), used)
                used.add(ab(z))
                self.assertTrue(x["numeric_only"] and not y["numeric_only"])
                self.assertIsNone(y["answer"])
                p, q, *s = map(int, re.findall(r"\d+", z))
                if "+" in z:
                    v = p + q
                elif "-" in z:
                    v = p - q
                else:
                    v = p * q
                if s:
                    v *= s[0]
                self.assertEqual(str(v), x["answer"])

    def test_bad(self):
        with self.assertRaises(ValueError):
            grid("ignored")
        with self.assertRaises(ValueError):
            grid(repeats=3)
