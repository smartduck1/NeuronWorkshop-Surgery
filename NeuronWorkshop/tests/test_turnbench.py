import unittest
from unittest.mock import patch
from collections import Counter
from neuronkit.turnbench import cases, protocol, NOUNS, OTHER_HISTORY
from neuronkit.rotation import COLS, ROWS
from neuronkit.crosscheck import partners


class Task(unittest.TestCase):
    def test_oracle(self):
        plan = protocol()
        self.assertEqual(sum(plan["panels"][p]["questions"] for p in plan["reserved"]), 3328)
        for key, info in plan["panels"].items():
            data = cases(key)
            self.assertEqual(info["nouns"], len({r["noun"] for r in data}))
            for a, b in zip(data[::2], data[1::2]):
                self.assertEqual(a["prefix"], b["prefix"])
                self.assertEqual([a["axis"], b["axis"]], [0, 1])
                x, y = a["x"] * 2 - 1, a["y"] * 2 - 1
                z = complex(x, y) * (1j if a["cw"] else -1j)
                if "cw2" in a:
                    z *= 1j if a["cw2"] else -1j
                self.assertEqual(
                    (a["truth"], b["truth"]), (COLS[int(z.real > 0)], ROWS[int(z.imag > 0)])
                )
            self.assertEqual(len(set(Counter(r["truth"] for r in data).values())), 1)
            ids = partners(
                [(r["group"], r["cw"], r.get("cw2")) for r in data],
                [[r["final_x"], r["final_y"]] for r in data],
                [r["axis"] for r in data],
            )
            self.assertEqual(len(ids["self"]), len(data))

    def test_overlap(self):
        with patch.dict(NOUNS, {"plain": OTHER_HISTORY[:2]}):
            with self.assertRaises(ValueError):
                protocol()
        with self.assertRaises(ValueError):
            cases("missing")
