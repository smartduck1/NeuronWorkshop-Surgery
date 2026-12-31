import unittest, torch
from neuronkit.refits import Omit, RegularizationPath


class Refits(unittest.TestCase):
    def reference(self, x, y, r=0.01):
        return torch.linalg.solve(x.T @ x + torch.eye(x.size(1), dtype=x.dtype) * r, x.T @ y)

    def test_dense(self):
        rng = torch.Generator().manual_seed(1211)
        for n, d in ((13, 4), (8, 19), (9, 9)):
            x = torch.randn(n, d, dtype=torch.double, generator=rng)
            y = torch.randn(n, 4, dtype=torch.double, generator=rng)
            p = torch.randn(17, d, dtype=torch.double, generator=rng)
            x[0] = x[1]
            fit = Omit(x, y)
            refs = fit.project(p)
            torch.testing.assert_close(fit.weight, self.reference(x, y))
            each = torch.cat([v for i, v in refs.singletons(batch=3)])
            predictions = fit.self_predictions()
            for ids in [[i] for i in range(n)] + [[2, 1], [n - 1, 0, 2, 4], list(range(1, n))]:
                mask = torch.ones(n, dtype=torch.bool)
                mask[ids] = False
                want = self.reference(x[mask], y[mask])
                w, out = fit.remove(ids)
                torch.testing.assert_close(want, w)
                torch.testing.assert_close(x[ids] @ want, out)
                torch.testing.assert_close(refs.remove(ids), p @ want)
                if len(ids) == 1:
                    torch.testing.assert_close(each[ids[0]], p @ want)
                    torch.testing.assert_close(predictions[ids], out)
                z = y.clone()
                z[ids] += 1.25
                torch.testing.assert_close(refs.relabel(ids, z[ids]), p @ self.reference(x, z))
            levels = [1e-5, 0.005, 0.5, 1.0, 8.0]
            path = RegularizationPath(x, y)
            v = torch.cat([block for _, block in path.solve(levels, batch=2)])
            for r, a in zip(levels, v):
                torch.testing.assert_close(a, self.reference(x, y, r), atol=1e-8, rtol=1e-7)

    def test_budget_failure_and_mutations(self):
        x = torch.randn(8, 7)
        y = torch.ones(8, 3)
        for tool in (Omit, RegularizationPath):
            with self.assertRaises(ValueError):
                tool(x, y, max_bytes=8)
            with self.assertRaises(ValueError):
                tool(x, y[:2])
        fit = Omit(x, y)
        probe = fit.project(x[:3])
        for idx in (range(8), [2, 2], [9]):
            with self.assertRaises(ValueError):
                fit.remove(idx)
        before = fit.remove([1])[0]
        x.zero_()
        y.zero_()
        torch.testing.assert_close(fit.remove([1])[0], before)
        probe.base.zero_()
        with self.assertRaises(ValueError):
            probe.remove([1])
        fit.alpha[2] = 0.0
        with self.assertRaises(ValueError):
            fit.remove([1])

    def test_changed_targets_held_out(self):
        x = torch.randn(12, 20)
        y = torch.randn(12, 2)
        v = Omit(x, y)
        h = torch.randn(7, 20)
        goal = v.project(h).remove([1, 5, 3])
        y[[1, 3, 5]] *= 500.0
        w = Omit(x, y)
        torch.testing.assert_close(w.project(h).remove([3, 1, 5]), goal, rtol=1e-8, atol=1e-8)
