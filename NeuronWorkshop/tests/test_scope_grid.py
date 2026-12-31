import torch
import itertools
from unittest import TestCase
from neuronkit.scope_grid import plan, support
from neuronkit.choice_graph import solve


def independent(conditions, m, triples=False):
    all_ = torch.zeros(len(conditions), m, dtype=torch.bool)
    for i, axes in enumerate(conditions):
        all_[i, list(axes)] = True
    return all_


def data(scope, settings):
    values = (settings[:, None, :] + 1) * scope.long()[None, :, :]
    return ((values + 1).prod(-1) + values.sum(-1) * 3) % 11 - 5


class TestSchedule(TestCase):
    def test_polynomial(self):
        for m, l, d in [(4, 3, 2), (5, 3, 3), (5, 2, 2), (6, 5, 3)]:
            scopes = [(), *itertools.combinations(range(m), d)]
            axes = independent(scopes, m)
            grid = plan(axes, l, method="field")
            self.assertEqual(len(grid.settings), grid.report["prime"] ** d)
            options = torch.randint(l, (19, m))
            measured = data(axes, grid.settings)
            self.assertTrue(grid.verify(measured))
            future = data(axes, options)
            self.assertTrue(torch.equal(grid.predict(measured, options), future))
            self.assertFalse(grid.check_mixed(measured, options, future).any())
            future[0, 0] += 1
            self.assertEqual(int(grid.check_mixed(measured, options, future).sum()), 1)
            measured[-1, 0] += 1
            with self.assertRaises(ValueError):
                grid.verify(measured)

    def test_silent_and_repeated(self):
        zeros = torch.zeros(3, 12, dtype=torch.bool)
        grid = plan(zeros, 13)
        self.assertEqual(len(grid.settings), 1)
        self.assertEqual(grid.report["full"], str(13**12))
        profile = solve(grid, torch.tensor([[3, 1, -2]]))
        self.assertEqual(profile.report["net"], 2)
        self.assertFalse(profile.choice.any())
        scopes = zeros.clone()
        scopes[0, 5] = True
        grid = plan(scopes, 13)
        signs = torch.zeros(13, 3)
        signs[2, 2] = -0.0
        with self.assertRaises(ValueError):
            grid.verify(signs)
        grid.settings.add_(1)
        with self.assertRaises(ValueError):
            grid.owners(torch.zeros(1, 12, dtype=torch.long))

    def test_union_and_drift(self):
        a = torch.zeros(6, 10, 7)
        b = torch.zeros(6, 1, 7)
        a[3, 2, 2] = 1.0e-25
        b[2, 0, 3] = 2.0
        scope = support(a, b)
        self.assertEqual(int(scope.sum()), 2)
        plan_ = plan(scope, 5)
        self.assertEqual(len(plan_.settings), 5)
        dishonest = data(scope, plan_.settings)
        extra = scope.clone()
        extra[3, 3] = True
        changed = data(extra, plan_.settings)
        self.assertTrue(plan_.verify(changed))
        # If variables always co-vary, repeats alone cannot catch an
        # omitted dependency. An independent mixed setting can expose it.
        random = torch.tensor(list(itertools.product(range(2), repeat=7)))
        mismatch = plan_.check_mixed(changed, random, data(extra, random))
        self.assertTrue(mismatch.any())
        self.assertFalse(plan_.check_mixed(dishonest, random, data(scope, random)).any())

    def test_limits(self):
        with self.assertRaises(ValueError):
            plan(torch.ones(4, 13, dtype=torch.bool), 9)
        with self.assertRaises(ValueError):
            plan(torch.zeros(0, 5, dtype=torch.bool), 3)
        with self.assertRaises(ValueError):
            support(torch.tensor([[float("nan")]]))
        with self.assertRaises(ValueError):
            plan(torch.ones(2, 2, dtype=torch.bool), 3, max_bytes=128)
        g = plan(torch.eye(4, dtype=torch.bool), 3)
        with self.assertRaises(ValueError):
            solve(g, torch.full((3, 4), 2**60, dtype=torch.long))
        with self.assertRaises(ValueError):
            solve(
                g, torch.ones((3, 4), dtype=torch.long), allowed=torch.zeros(4, 3, dtype=torch.bool)
            )


class TestEliminate(TestCase):
    def test_exhaustive(self):
        rng = torch.Generator().manual_seed(80181)
        for it in range(13):
            n = 6
            l = 3
            scope = torch.rand(14, n, generator=rng) < 0.26
            tape = plan(scope, l)
            allowed = torch.rand(n, l, generator=rng) < 0.8
            allowed[:, 0] = True
            cost = torch.randint(-2, 4, (n, l), generator=rng)
            v = data(scope, tape.settings)
            sol = solve(tape, v, breach=v < -3, cost=cost, allowed=allowed)
            options = torch.tensor(list(itertools.product(range(l), repeat=n)))
            options = options[allowed[torch.arange(n)[None, :], options].all(1)]
            truth = data(scope, options)
            hit = (truth < -3).sum(1)
            s = truth.sum(1) - cost[torch.arange(n)[None, :], options].sum(1)
            self.assertEqual(int(hit.min()), sol.report["breaches"])
            self.assertEqual(int(s[hit == hit.min()].max()), sol.report["net"])
            self.assertTrue(torch.equal(sol.credit, data(scope, sol.choice[None])[0]))

    def test_reject_wide_graph(self):
        p = independent(list(itertools.combinations(range(16), 2)), 16)
        g = plan(p, 5)
        self.assertLessEqual(len(g.settings), 17**2)
        with self.assertRaises(ValueError):
            solve(g, data(p, g.settings))
