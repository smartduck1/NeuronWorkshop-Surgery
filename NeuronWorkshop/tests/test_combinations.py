from itertools import product
import random
import unittest
from wsp_tools.wsp_panels import Panel, Frame
from wsp_tools.wsp_live_surgery import LiveChain
from wsp_tools.wsp_combinations import Combinations
from neuronkit.coalition import explain


def masks(n, data):
    p = Panel([str(i) for i in range(n)], ["r"], "correct-v1")
    return {i: Frame(p, (bits,), (0,)) for i, bits in enumerate(data)}


class Combined(unittest.TestCase):
    def test_need_joint(self):
        frames = masks(3, [1, 2, 4, 7])
        c = LiveChain.combinations(["left", "right"], frames)
        self.assertEqual(c.sequence()["status"], "blocked")
        q = c.sequence(together=2)
        self.assertEqual(q["steps"][0]["add"], ["left", "right"])
        self.assertEqual(q["summary"]["missing"], [])
        self.assertEqual(c.minimal().for_case("0")["confirmed"], [[]])
        self.assertEqual(c.minimal(target="fail").cases(1)["confirmed"], ["0"])
        self.assertEqual(
            c.minimal(removed=True, target="fail").for_case("0")["confirmed"], [["left"], ["right"]]
        )

    def test_path_retains_added_wins(self):
        # a works alone but loses a newly acquired case in the pair.
        c = Combinations(["a", "b"], masks(4, [1, 3, 5, 13]))
        r = c.sequence(goal=3)
        self.assertEqual([t["mask"] for t in r["steps"]], [2, 3])
        self.assertEqual(r["summary"]["gains"], ["2", "3"])
        q = c.effects()
        self.assertEqual(q["delta"], 2)
        self.assertAlmostEqual(q["error"], 0.0)

    def test_repeated_ambiguous(self):
        p = Panel(["x", "y"], ["early", "late"], "two")
        q = Combinations(
            ["g", "h"],
            {
                0: Frame(p, (0, 0), (0, 0)),
                1: Frame(p, (3, 1), (0, 0)),
                2: Frame(p, (3, 1), (0, 2)),
                3: Frame(p, (3, 3), (0, 0)),
            },
        )
        self.assertEqual(q.minimal().for_case("y")["pending"], [["h"], ["g", "h"]])
        self.assertEqual(q.minimal().for_case("y")["confirmed"], [])
        self.assertEqual(q.effects()["complete"], 1)
        self.assertEqual(q.sequence(goal=2)["status"], "blocked")
        self.assertEqual(q.sequence(goal=3)["steps"][0]["mask"], 1)
        extra = Frame(p, (2, 0), (0, 2))
        self.assertEqual(
            Combinations(["g", "h"], dict(enumerate(q.frames)), extra).sequence(together=2)[
                "status"
            ],
            "blocked",
        )

    def test_versus_scalar(self):
        rng = random.Random(45)
        for n in (1, 2, 3, 5, 7):
            frames = masks(35, [rng.getrandbits(35) for _ in range(1 << n)])
            c = Combinations([chr(65 + i) for i in range(n)], frames)
            a = c.minimal()
            b = c.minimal(target="fail", removed=True)
            total = [0.0] * n
            for i in range(35):
                study = {
                    j: (1, 1.0) if f.hits[0] >> i & 1 else (0, -1.0) for j, f in frames.items()
                }
                r = explain(c.plan, study, focus=1)
                self.assertEqual(r["triggers"], a.for_case(str(i))["confirmed"])
                self.assertEqual(r["rescues"], b.for_case(str(i))["confirmed"])
                for k, v in enumerate(r["shapley_margin"].values()):
                    total[k] += v * 0.5
            values = c.effects()
            self.assertAlmostEqual(values["error"], 0)
            for k, t in enumerate(values["effects"]):
                self.assertAlmostEqual(t["value"], total[k])

    def test_unknown_matches_completions(self):
        rng = random.Random(822)
        for _ in range(50):
            p = Panel(["y"], ["A", "B"], "three")
            trials = [(rng.choice([0, 1, -1]), rng.choice([0, 1, -1])) for i in range(4)]

            def analyze(t):
                rows = {
                    j: Frame(p, tuple(int(a == 1) for a in r), tuple(int(a < 0) for a in r))
                    for j, r in enumerate(t)
                }
                return Combinations(["p", "q"], rows)

            holes = [(j, k) for j, r in enumerate(trials) for k, x in enumerate(r) if x < 0]
            known = []
            for bits in product([0, 1], repeat=len(holes)):
                q = list(map(list, trials))
                for (j, k), x in zip(holes, bits):
                    q[j][k] = x
                known.append(analyze(q))
            for tag in ("pass", "fail"):
                u = analyze(trials).minimal(target=tag)
                certain = [t.minimal(target=tag).confirmed for t in known]
                self.assertEqual(tuple(map(min, zip(*certain))), u.confirmed)
                self.assertEqual(tuple(map(max, zip(*certain))), u.possible)

    def test_exhaustive_reachability(self):
        rng = random.Random(269)
        for _ in range(40):
            raw = [0] + [rng.getrandbits(4) for i in range(31)]
            c = Combinations(list("abcde"), masks(4, raw))
            for steps in [1, 2, 3]:
                reached = {0}
                for goal in range(1, 32):
                    for j in range(goal):
                        if (
                            j in reached
                            and (goal | j) == goal
                            and (goal ^ j).bit_count() <= steps
                            and raw[j] & ~raw[goal] == 0
                        ):
                            reached.add(goal)
                self.assertEqual(c.sequence(together=steps)["reachable"], len(reached) - 1)

    def test_incompatible(self):
        values = masks(2, [1, 2, 3, 3])
        with self.assertRaises(ValueError):
            Combinations(["p", "r"], values, max_bytes=1)
        with self.assertRaises(ValueError):
            Combinations(["p", "r"], {0: values[0]})
        with self.assertRaises(ValueError):
            Combinations(["p", "r"], values).sequence(limit=2)
