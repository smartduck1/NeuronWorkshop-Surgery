import unittest, random
import numpy as np
from wsp_tools.wsp_panels import Panel, Frame, Guard
from wsp_tools.wsp_schedules import survival


class Panels(unittest.TestCase):
    def test_random_crosscheck(self):
        rng = random.Random(57743)
        for n, r in ((1, 1), (7, 2), (135, 7), (999, 3)):
            p = Panel(
                tuple("c" + str(i) for i in range(n)),
                tuple("m" + str(r - i) for i in range(r)),
                "holdout",
            )

            def grade():
                return {
                    t: {k: rng.choice([True, False, True, None, True]) for k in p.cases}
                    for t in p.runs
                }

            for count in range(3):
                a, b = grade(), grade()
                refs = [grade() for _ in range(count)]
                fast = Guard(p.pack(a), *map(p.pack, refs))
                candidate = p.pack(b)
                self.assertEqual(candidate.mapping(), b)
                encoded = candidate.encode()
                self.assertEqual(len(encoded), 68 + 2 * r * ((n + 7) // 8))
                self.assertEqual(p.unpack(encoded), candidate)
                expected = survival(a, b, *refs)
                expected.pop("identity")
                self.assertEqual(expected, fast.explain(candidate))
                c = fast.screen(candidate).counts()
                self.assertEqual(c["after_all"], expected["after_all"])
                for k in c.keys() - {"clear", "after_all"}:
                    self.assertEqual(c[k], len(expected[k]))
                q, base = Panel.from_mapping(a, rubric="holdout")
                self.assertEqual(Guard(base, *map(q.pack, refs)).explain(q.pack(b)), expected)
                array = np.array(
                    [[-1 if v is None else int(v) for v in row.values()] for row in b.values()],
                    dtype=np.int8,
                )
                self.assertEqual(p.from_array(array, cases=p.cases, runs=p.runs), candidate)

    def test_tampering(self):
        p = Panel(("x", "y"), ("z",), "a")
        f = p.pack({"z": {"x": True, "y": None}})
        b = f.encode()
        for bad in (b + b, b[:-1], b[:-1] + bytes([b[-1] ^ 1])):
            with self.assertRaises(ValueError):
                p.unpack(bad)
        for q in (Panel(("y", "x"), p.runs, "a"), Panel(p.cases, p.runs, "b")):
            with self.assertRaises(ValueError):
                q.unpack(b)
            with self.assertRaises(ValueError):
                Guard(f).screen(Frame(q, f.hits, f.unknown))
        for a, u in ((1, 1), (4, 0), (-1, 0), (0, True)):
            with self.assertRaises(ValueError):
                Frame(p, (a,), (u,))
        for bad in ({"x": True}, {"x": False, "y": 0}, {"y": False, "a": None}):
            with self.assertRaises(ValueError):
                p.pack({"z": bad})
        for a in (
            np.zeros((1, 2)),
            np.array([[1, 2]]),
            np.array([[1, -2]]),
            np.ones((2, 1), dtype=bool),
        ):
            with self.assertRaises(ValueError):
                p.from_array(a, cases=p.cases, runs=p.runs)
        flags = np.array([[True, False]])
        with self.assertRaises(ValueError):
            p.from_array(flags, cases=p.cases[::-1], runs=p.runs)
        self.assertEqual(p.from_array(flags, cases=p.cases, runs=p.runs).hits, (1,))
