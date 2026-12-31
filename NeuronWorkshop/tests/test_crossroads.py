import unittest
from dataclasses import replace
import torch
from neuronkit.crossroads import square, ceilings, ambiguity
from neuronkit.junction import ceiling, measure


class Crossed(unittest.TestCase):
    def sample(self):
        photos = torch.rand((3, 3, 32, 32), generator=torch.Generator().manual_seed(134))
        return square(photos, seed=82911, distance=7, edge=40, sizes=(7, 9, 10, 13))

    def test_odd(self):
        t = self.sample()
        self.assertEqual(len(t.origin), 48)
        self.assertTrue(torch.equal(t.past, t.past[t.alternative]))
        self.assertTrue(torch.equal(t.present, t.present[t.opposite]))
        self.assertTrue(torch.equal(t.future, t.past[t.opposite]))
        self.assertTrue(torch.equal(t.center - 2 * t.offset, t.center[t.opposite]))
        self.assertTrue(torch.equal(t.offset, -t.offset[t.opposite]))
        self.assertTrue(torch.equal(t.center, t.center[t.alternative ^ 3]))
        self.assertTrue(torch.equal(t.location(40) @ torch.tensor([2, 1]), t.destination))
        values = ceilings(t.past, t.present, t.destination)
        self.assertEqual([x["maximum"] for x in values.values()], [12, 27, 48])

    def test_bound(self):
        t = self.sample()
        p = torch.zeros(48, 2, 9, dtype=torch.long)
        p[:, 0, 0] = 2
        r = ceiling(t, p)
        self.assertEqual([r[k]["joint"]["maximum"] for k in r], [12, 12, 27, 48])
        for word in ["column", "row"]:
            self.assertEqual([r[k][word]["maximum"] for k in r], [24, 24, 36, 48])
        p[5, 0, 3] = 42
        with self.assertRaises(ValueError):
            ceiling(t, p)
        r = ambiguity([1, 1, 2, 3, 4, 4], torch.tensor([3, 8, 5, 3, 2, 2]))
        self.assertEqual(r["maximum"], 5)
        self.assertEqual(r["ambiguous"], 2)

    def test_switch(self):
        t = self.sample()
        y = t.location(40).flip(1)
        self.assertEqual(measure(t, y)["complete"], 3)
        for op in ["opposite", "alternative", "copy"]:
            trial = y if op == "copy" else y[getattr(t, op)]
            r = measure(t, y, trial=trial, operation=op)
            self.assertEqual(r["switch"]["cases"], dict(opposite=48, alternative=96, copy=0)[op])
            self.assertEqual(r["complete"], 3)
            self.assertEqual(r["stay"]["lost"], 0)
            self.assertEqual(r["switch"]["correct"] + r["stay"]["natural"], 96)
        failed = measure(t, y, trial=y, operation="opposite")
        self.assertEqual(failed["switch"]["lost"], 48)
        self.assertEqual(failed["joint"], 12)
        self.assertEqual(failed["stay"]["lost"], 0)
        z = y.clone()
        z[5, 1] = -1
        self.assertEqual(measure(t, z)["complete"], 2)
        self.assertEqual(measure(t, z)["invalid"], 1)
        self.assertEqual(measure(t, z, trial=z, operation="copy")["stay"]["natural"], 96)

    def test_defects(self):
        t = self.sample()
        p = torch.zeros(48, 2, 1, dtype=torch.long)
        old = t.present.clone()
        old[12] = 0.75
        with self.assertRaises(ValueError):
            ceiling(replace(t, present=old), p)
        with self.assertRaises(ValueError):
            ceiling(replace(t, origin=t.origin.roll(1)), p)
        with self.assertRaises(ValueError):
            measure(t, t.destination)
        with self.assertRaises(ValueError):
            measure(t, t.location(40), operation="opposite")
        with self.assertRaises(ValueError):
            square(t.past[:1], seed=2, edge=99)
        with self.assertRaises(ValueError):
            square(t.past[:1], seed=2, distance=8, sizes=(18, 20))
        with self.assertRaises(ValueError):
            square(t.past[:1], seed=2, max_bytes=2)
        with self.assertRaises(ValueError):
            ceilings(t.past, t.present, t.destination, max_bytes=1)


if __name__ == "__main__":
    unittest.main()
