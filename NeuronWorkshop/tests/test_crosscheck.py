import itertools, unittest
from neuronkit.crosscheck import partners, crossed


class CrossCheck(unittest.TestCase):
    def test_separated(self):
        states = list(itertools.product((0, 1), repeat=3)) * 2
        keys = ["one"] * 16
        probes = [0] * 8 + [2] * 8
        truth = [a[p] for a, p in zip(states, probes)]
        m = partners(keys, states, probes)
        for k, idx in m.items():
            treatment = k if k in ("self", "relevant") else "irrelevant"
            r = crossed(truth, [truth[j] for j in idx], truth, idx, expect=treatment)
            self.assertEqual(r["expected"], 16)
            self.assertEqual(r["clean_expected"], 16)
            self.assertEqual(r["both_directions"], 16 if k == "self" else 8)
            self.assertEqual(r["changed"], 16 if k == "relevant" else 0)

    def test_unrelated_answers(self):
        truth = [1, 0, 0, 1]
        r = crossed([1, 0, 1, 1], [3, 1, 1, 0], truth, [1, 0, 3, 2], expect="relevant")
        self.assertEqual(r["expected"], 3)
        self.assertEqual(r["clean"], 2)
        self.assertEqual(r["clean_expected"], 1)
        self.assertEqual(r["both_directions"], 0)

    def test_reject(self):
        with self.assertRaises(ValueError):
            partners([1, 1], [[0, 0], [1, 0]], [0, 0])
        with self.assertRaises(ValueError):
            partners([1, 1], [[0, 0], [0, 0]], [1, 1])
        for p in ([1, 1], [0, 1], [1, 2], [-1, 0]):
            with self.assertRaises(ValueError):
                crossed([1, 2], [2, 1], [1, 2], p, expect="relevant")

    def test_exact_record_swap_remove(self):
        import torch
        from neuronkit.interchange import exchange

        m = torch.nn.Linear(7, 13, dtype=torch.float64, bias=False).eval()
        x = torch.randn(2, 6, 7, dtype=torch.double)
        p = torch.tensor([4, 3])
        with torch.no_grad():
            v = m(x)
            with exchange(m, 0, p, exact=True) as seen:
                out = m(x)
            self.assertTrue(torch.equal(seen["write"], v[[0, 1], p]))
            with exchange(m, 0, p, exact=True, replacement=seen["write"]):
                self.assertTrue(torch.equal(out, m(x)))
            with exchange(m, 0, p, exact=True, remove=True):
                z = out.clone()
                z[[0, 1], p] = 0
                self.assertTrue(torch.equal(m(x), z))
            with self.assertRaises(ValueError):
                with exchange(m, 1, p, exact=True):
                    pass
            with self.assertRaises(ValueError):
                with exchange(torch.nn.Linear(7, 3).eval(), 0, p, exact=True):
                    pass
