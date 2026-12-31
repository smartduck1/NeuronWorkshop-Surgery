import unittest, torch, itertools
from neuronkit.scope_grid import plan
from neuronkit.floor_search import maximize


class FloorSelection(unittest.TestCase):
    def test_fail_closed(self):
        g = plan(torch.ones(2, 1, dtype=torch.bool), 3)
        scores = torch.tensor([[1.0, 2.0], [2.0, 4.0], [3.0, 6.0]])
        ok = torch.tensor([[True, False], [False, True], [False, False]])
        a = maximize(g, scores, ok)
        self.assertIsNone(a.choice)
        self.assertEqual(a.report["necessary_breaches"], 1)
        ok[0, 1] = True
        b = maximize(g, scores, ok)
        self.assertEqual(b.minimum, 1.0)
        self.assertEqual(b.choice.choice.tolist(), [0])

    def test_discrete_and_ties(self):
        g = plan(torch.tensor([[1, 0], [0, 1]], dtype=torch.bool), 3)
        z = torch.tensor([[1.0, 2.0], [3.0, 1.0], [2.0, 3.0]])
        v = maximize(g, z, torch.ones_like(z, dtype=torch.bool))
        self.assertEqual(v.minimum, 3.0)
        self.assertEqual(v.choice.choice.tolist(), [1, 2])
        z[2, 1] = 2.0
        f = maximize(
            g, z, torch.ones_like(z, dtype=torch.bool), cost=torch.tensor([[0, 2, 1], [0, 1, 1]])
        )
        self.assertEqual(f.choice.choice.tolist(), [2, 0])
        self.assertEqual(f.minimum, 2.0)
        with self.assertRaises(ValueError):
            maximize(g, z, torch.ones_like(z))
        with self.assertRaises(ValueError):
            maximize(g, z, torch.ones_like(z, dtype=torch.bool), max_bytes=32)

    def test_sparse_joint_vs_all(self):
        o = torch.tensor(list(itertools.product(range(3), repeat=5)))
        rng = torch.Generator().manual_seed(820081)
        for i in range(10):
            scope = torch.rand(9, 5, generator=rng) < 0.46
            g = plan(scope, 3)

            def data(options):
                k = options[:, None, :] * scope
                code = (k.sum(-1) * 13 + (k + 1).prod(-1) * 7) % 17
                return torch.stack([code - 4, 10 - code], -1).double(), code != 2, code**2

            raw, pass_, credit = data(g.settings)
            sol = maximize(g, raw, pass_, reward=credit)
            all_, valid, money = data(o)
            risk = all_.amin((1, 2))
            works = valid.all(1)
            best = risk[works].amax()
            self.assertEqual(float(best), sol.minimum)
            self.assertEqual(
                int(money.sum(1)[works & (best == risk)].max()), sol.choice.report["net"]
            )
            self.assertTrue(torch.equal(data(sol.choice.choice[None])[0][0], sol.realized))
