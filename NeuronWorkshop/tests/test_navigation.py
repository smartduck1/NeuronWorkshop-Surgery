import unittest
from neuronkit import navigation as n


class Navigation(unittest.TestCase):
    def test_seal_and_pairs(self):
        p = n.protocol()
        self.assertEqual(sum(p["sets"][k]["count"] for k in p["reserved"]), 2944)
        self.assertEqual(n.oracle(0, 0, [1]), (1, 0))
        self.assertEqual(n.oracle(1, 0, [0, 1, 1]), (1, 1))
        for k in p["training"] + p["tuning"] + p["reserved"]:
            x = n.cases(k)
            for a, b in zip(x[::2], x[1::2]):
                self.assertEqual(a["prefix"], b["prefix"])
                self.assertNotEqual(a["suffix"], b["suffix"])
                self.assertEqual(a["pair"], b["pair"])
                self.assertEqual(a["truth"], n.COLS[a["final_x"]])
                self.assertEqual(b["truth"], n.ROWS[b["final_y"]])
            for axis in (0, 1):
                truth = [a["truth"] for a in x if a["axis"] == axis]
                self.assertEqual(len(set(truth)), 2)
                self.assertEqual(truth.count(truth[0]), len(x) // 4)

    def test_distractor(self):
        x = n.cases("interference")
        for i in range(0, len(x), 4):
            for j in (i, i + 1):
                a, b = x[j], x[j + 2]
                self.assertEqual(a["truth"], b["truth"])
                self.assertEqual(a["suffix"], b["suffix"])
                self.assertNotEqual(a["distractor"], b["distractor"])
                expected = [
                    a["prefix"][:k] + b["distractor"] + a["prefix"][k + len(a["distractor"]) :]
                    for k in range(len(a["prefix"]))
                    if a["prefix"].startswith(a["distractor"], k)
                ]
                self.assertIn(b["prefix"], expected)
        with self.assertRaises(ValueError):
            n.cases("double")
