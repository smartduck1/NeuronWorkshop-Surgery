import re
import unittest
from neuronkit.extended_arithmetic import panels, describe


class Extended(unittest.TestCase):
    def test_lock(self):
        z = panels(exclude=[(333, 413), (531, 998)])
        self.assertEqual(describe(z)["test"]["count"], 768)
        self.assertEqual(sum(v["unfamiliar"] for v in z["test"]), 384)
        for k in range(6):
            self.assertEqual(sum(q["unfamiliar"] for q in z["test"] if q["case"] == k), 64)
        for k, group in z.items():
            for r in group:
                digits = list(map(int, re.findall("[0-9]+", r["q"])))
                a, b = digits[:2]
                n = [a + b, a - b, a - b, a * b, a + b, a - b][r["case"]]
                if len(digits) > 2:
                    n *= digits[2]
                self.assertEqual(str(n), r["answer"])
        keys = [tuple(q["group"]) for v in z.values() for q in v]
        self.assertEqual(len(set(keys)), len(keys))
        self.assertNotIn((333, 413), keys)
        with self.assertRaises(ValueError):
            panels(sizes=(8, 12, 12))
