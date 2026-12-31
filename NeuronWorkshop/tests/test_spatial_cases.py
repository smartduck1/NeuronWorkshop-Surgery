from collections import Counter
import unittest
from neuronkit.spatial_cases import cases, protocol


class PanelTest(unittest.TestCase):
    def test_protocol(self):
        z = protocol()
        self.assertEqual(z["locked"]["questions"], 512)
        self.assertEqual(z["fit"]["boards"], 1152)
        self.assertEqual(z["double"]["questions"], 768)
        self.assertEqual(len(set(v["sha256"] for v in z.values())), len(z))
        with self.assertRaises(ValueError):
            cases("nothing")

    def test_rotations(self):
        # Independent permutation in row-major order, clockwise and counterclockwise.
        permutation = ((2, 0, 3, 1), (1, 3, 0, 2))
        for split in ("fit", "dev", "locked", "structure", "query", "double"):
            rows = cases(split)
            for first, second in zip(rows[::2], rows[1::2]):
                self.assertEqual(first["prefix"], second["prefix"])
                self.assertEqual((first["axis"], second["axis"]), (0, 1))
                self.assertEqual(first["pair"], second["pair"])
                idx = permutation[first["cw"]][first["x"] + 2 * first["y"]]
                if "cw2" in first:
                    idx = permutation[first["cw2"]][idx]
                self.assertEqual(
                    (first["truth"], second["truth"]),
                    (("left", "right")[idx % 2], ("top", "bottom")[idx // 2]),
                )
            sizes = Counter(
                (r["group"], r["x"], r["y"], r["cw"], r.get("cw2"), r["axis"]) for r in rows
            )
            self.assertEqual(set(sizes.values()), {1})
