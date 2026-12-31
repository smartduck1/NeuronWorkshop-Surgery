import unittest
from neuronkit.cross_arithmetic import generate, study


class CrossArithmetic(unittest.TestCase):
    def test_groups(self):
        rows = generate()
        self.assertEqual(rows, generate())
        self.assertEqual(len(set(tuple(sorted((q.left, q.right))) for q in rows)), len(rows))
        for i in range(0, len(rows), 2):
            x, y = rows[i : i + 2]
            v = [x.answer(), x.answer(y), y.answer(), y.answer(x)]
            self.assertEqual(len(set(v)), 4)
            self.assertEqual(len(set(len(str(n)) for n in v)), 1)
        self.assertTrue(any(q.intermediate() < 0 for q in rows))

    def test_controls(self):
        rows = generate(pairs=8, same_length=False)

        def rec(n):
            return dict(answer=str(n), ids=[ord(k) for k in str(n)], stop="stop")

        live = [rec(r.answer()) for r in rows]
        swap = [rec(r.answer(rows[i ^ 1])) for i, r in enumerate(rows)]
        muted = [rec(0) for r in rows]
        m = study(rows, live, live, swap, muted, muted)
        self.assertEqual(m["summary"]["causal"], len(rows))
        self.assertEqual(m["summary"]["needed"], len(rows))
        self.assertEqual(m["opposite_transfers"], 4)
        self.assertLess(m["summary"]["synchronized"], len(rows))
        self.assertEqual(m["summary"]["donor_copy"], 0)
        donor = [live[i ^ 1] for i in range(len(rows))]
        failed = study(rows, live, live, donor, muted, muted)
        self.assertEqual(failed["summary"]["donor_copy"], len(rows))
        self.assertEqual(failed["summary"]["transfer"], 0)
        changed = live[:]
        changed[0] = dict(live[0], ids=[9999])
        self.assertEqual(study(rows, live, changed, swap, muted, muted)["eligible_pairs"], 7)
        with self.assertRaises(ValueError):
            study(rows, live, live, swap[:-1], muted, muted)
        with self.assertRaises(ValueError):
            generate(pairs=0)
