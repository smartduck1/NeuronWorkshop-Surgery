import random
import unittest
from dataclasses import replace
from neuronkit.corridor import select
from neuronkit.curves import Scan, _combine


def scan(runs, previous, steps=20, must=None):
    return Scan(
        steps,
        tuple(range(len(runs))),
        tuple(runs),
        tuple(previous if must is None else must),
        tuple(previous),
        {},
    )


class Corridor(unittest.TestCase):
    def test_recovery(self):
        s = scan([((0, 4), (9, 20)), ((9, 20),), ((12, 17),)], [True, False, False])
        t = scan([((1, 5), (9, 18)), ((0, 2), (8, 20)), ((10, 19),)], [False, True, False])
        r = select({"s": s, "t": t}, radius=2)
        self.assertEqual(r["before_any"], 2)
        self.assertEqual(r["before_all"], 0)
        self.assertEqual(r["eligible"], 6)
        choice = r["selection"]
        self.assertEqual(choice["span"], [14, 15])
        self.assertEqual(choice["protected_window"], [12, 16])
        self.assertEqual(choice["stabilized"], [0, 1])
        self.assertEqual(choice["new"], [2])

    def test_group_and_partial(self):
        s = scan([((0, 5),), (), ((8, 20),)], [True, False, False])
        r = select({"s": s}, groups=[7, 7, 9])
        self.assertEqual(r["selection"]["new"], [9])
        r = select({"s": s}, groups=[7, 7, 9], protect_rows=True)
        self.assertEqual(r["selection"]["new"], [])
        self.assertEqual(r["unrestricted"]["missing_rows"], [0])
        r = select({"s": s}, groups=[7, 7, 9], protect_rows=True, required=[9])
        self.assertEqual(r["status"], "blocked")
        self.assertEqual(len(r["cover"]), 2)
        self.assertIsNone(r["selection"])

    def test_equal_total_swap_does_not_fabricate_width(self):
        s = scan([((0, 8),), ((9, 20),)], [False, False])
        self.assertEqual(select({"s": s})["selection"]["span"], [9, 20])

    def test_versus_exhaustive(self):
        rng = random.Random(42831)
        for _ in range(220):
            size = rng.randrange(1, 15)
            radius = rng.randrange(1 + size // 2)
            n = rng.randrange(1, 12)

            def trial():
                runs = [
                    _combine((k, k) for k in range(size + 1) if rng.random() < 0.85)
                    for i in range(n)
                ]
                return scan(runs, [rng.random() < 0.2 for i in range(n)], size)

            trials = {"s": trial(), "t": trial()}
            out = select(trials, radius=radius)
            obligations = {i for t in trials.values() for i, p in enumerate(t.before) if p}
            domain = set(range(radius, size + 1 - radius))
            truth = {
                p: {
                    i
                    for i in range(n)
                    if all(
                        s.at(j)[i]
                        for s in trials.values()
                        for j in range(p - radius, p + radius + 1)
                    )
                }
                for p in domain
            }
            possible = [i for i in truth if obligations <= truth[i]]
            self.assertEqual(len(possible), out["eligible"])
            if possible:
                k = out["selection"]["index"]
                self.assertIn(k, possible)
                self.assertEqual(len(truth[k]), max(len(truth[i]) for i in possible))
            else:
                self.assertIsNone(out["selection"])
                taken = set()
                for p in out["cover"]:
                    self.assertIn(p["id"], obligations)
                    veto = set(range(p["first"], p["last"] + 1))
                    self.assertTrue(all(p["id"] not in truth[i] for i in veto))
                    taken |= veto
                self.assertEqual(taken, domain)

    def test_inputs(self):
        s = scan([((1, 20),)], [True])
        for t in (
            replace(s, steps=21),
            replace(s, groups=(5,)),
            replace(s, runs=(((0, 7), (8, 20)),)),
            replace(s, runs=(((0.5, 6),),)),
        ):
            with self.assertRaises(ValueError):
                select({"s": s, "bad": t})
        for kwargs in (dict(groups=[1, 2]), dict(radius=True), dict(radius=11), dict(required=[1])):
            with self.assertRaises(ValueError):
                select({"s": s}, **kwargs)
