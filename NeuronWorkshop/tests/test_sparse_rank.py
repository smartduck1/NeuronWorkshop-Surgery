import unittest
from importlib.util import find_spec
import torch
from neuronkit.sparse_rank import repair
from neuronkit.ranking import gaps


class Refusal(unittest.TestCase):
    def test_nonresponse_and_budget(self):
        x = torch.eye(3)
        w = torch.zeros(3, 3)
        y = torch.arange(3)
        with self.assertRaises(ValueError):
            repair(x, w, y, 0.1, cap=1.0, max_bytes=7)
        with self.assertRaises(ValueError):
            repair(x, w, y, 0.1, cap=1.0, pricing=1)
        with self.assertRaises(ValueError):
            repair(x, w, y, 0.1, cap=1.0, cost=w)
        with self.assertRaises(ValueError):
            repair(x, w, y, 0.1, cap=1.0, verify=lambda q: x + 1)
        with self.assertRaises(ValueError):
            repair(x, w, y, 0.1, cap=1.0, verify=lambda q: q.fill_(1))
        self.assertTrue(w.eq(0).all())
        no = repair(x, w, y, 0.1, cap=1.0, allowed=torch.zeros_like(w, dtype=torch.bool))
        self.assertIsNone(no.weight)
        no = repair(x * 0, w, y, 0.1, cap=1.0)
        self.assertIsNone(no.weight)
        self.assertIn("sensitivity", no.report["status"])

    def test_unneeded(self):
        x = w = torch.eye(3)
        result = repair(x, w, torch.arange(3), 0.8, cap=1.0)
        self.assertTrue(torch.equal(result.weight, w))
        self.assertEqual(result.report["stored_changes"], 0)


@unittest.skipUnless(find_spec("scipy"), "optional SciPy")
class Sparse(unittest.TestCase):
    def test_rectangular(self):
        x = torch.tensor([[1.0, 0.0, 8.0], [1.0, 1.0, 8.0]])
        initial = torch.tensor([[0.0, 1.0, -3.0], [-0.2, 1.0, -0.4]])
        w = torch.zeros(1, 3, dtype=torch.float16)
        t = torch.tensor([[1.0], [0.0], [0.0]]).expand(2, 3, 1)
        y = torch.tensor([0, 0])
        trial = repair(x, w, y, 0.5, cap=0.5, clearance=0.001, transport=t, initial=initial, grow=1)
        self.assertEqual(trial.report["stored_changes"], 1)
        self.assertGreater(float(trial.weight[0, 2]), 0)
        layer = torch.nn.Linear(3, 1, dtype=w.dtype, bias=False)
        layer.weight.data.zero_()
        change = trial.change(layer, "weight")
        self.assertEqual(change["weight"][0], [2])
        layer.weight.data[0, 2] = 0.5
        with self.assertRaises(ValueError):
            trial.change(layer, "weight")

    def test_single_valid_choice(self):
        rng = torch.Generator().manual_seed(89)
        x = torch.randn(60, 8, dtype=torch.double, generator=rng)
        w = torch.randn(3, 8, dtype=torch.double, generator=rng)
        after = w.clone()
        after[0, 4] += 1.25
        y = (x @ after.T).argmax(1)
        target = gaps(x @ after.T, y) * 0.5
        res = repair(x, w, y, target, cap=2.0, clearance=1e-6, add=3, grow=2, pricing=20, passes=30)
        self.assertIsNotNone(res.weight)
        self.assertTrue((gaps(x @ res.weight.T, y) >= target).all())
        self.assertGreater(len(res.report["trace"]), 1)
        self.assertLess(res.report["stored_changes"], w.numel())

    def test_constraints_and_cost(self):
        x = torch.tensor([[1.0, 1.0]])
        w = torch.zeros(1, 2)
        b = torch.zeros(1, 2)
        t = torch.eye(2)[:, :1]
        y = torch.tensor([0])
        q = repair(x, w, y, 0.6, cap=1.0, initial=b, transport=t, cost=torch.tensor([[1.0, 2.0]]))
        self.assertTrue(q.weight[0, 0] > 0.5 and q.weight[0, 1] == 0.0)
        q = repair(
            x, w, y, 0.6, cap=1.0, initial=b, transport=t, allowed=torch.tensor([[False, True]])
        )
        self.assertTrue(q.weight[0, 1] > 0.5 and q.weight[0, 0] == 0.0)
        for opt in (
            dict(max_changes=1),
            dict(columns=1),
            dict(allowed=torch.tensor([[False, True]])),
        ):
            self.assertIsNone(repair(x, w, y, 1.4, cap=1.0, initial=b, transport=t, **opt).weight)

    def test_iterated_storage_correction(self):
        x = torch.tensor([[1.0, 0.1]], dtype=torch.double)
        w = torch.zeros(1, 2, dtype=torch.float16)
        t = torch.tensor([[1.0], [0.0]])

        def verify(t):
            v = (x @ t.double().T).tanh()
            return torch.cat([v, v * 0], 1)

        q = repair(
            x,
            w,
            torch.tensor([0]),
            0.73,
            initial=verify(w),
            transport=t,
            cap=1.4,
            clearance=0.02,
            verify=verify,
            grow=1,
        )
        self.assertIsNotNone(q.weight)
        self.assertGreaterEqual(len(q.report["trace"]), 3)
        self.assertGreaterEqual(float(verify(q.weight)[0, 0]), 0.73)

    def test_compare_full_linear_program(self):
        import numpy as np
        from scipy.optimize import linprog

        rng = torch.Generator().manual_seed(7198)
        for _ in range(6):
            x = torch.rand(9, 12, dtype=torch.double, generator=rng)
            y = torch.zeros(9, dtype=torch.long)
            w = torch.zeros(1, 12, dtype=torch.double)
            ini = torch.zeros(9, 2, dtype=torch.double)
            t = torch.tensor([[1.0], [0.0]])
            q = repair(
                x,
                w,
                y,
                0.19,
                cap=0.18,
                initial=ini,
                transport=t,
                grow=1,
                pricing=18,
                clearance=1.0e-7,
            )
            full = linprog(
                np.ones(12),
                A_ub=-x.numpy(),
                b_ub=-np.ones(9) * (0.19 + 1.0e-7),
                bounds=(0, 0.18),
                method="highs",
            )
            self.assertIsNotNone(q.weight)
            self.assertAlmostEqual(float(q.weight.abs().sum()), full.fun, places=5)

    def test_reweighted_budget(self):
        from neuronkit.sparse_rank import reweight

        w = torch.zeros(1, 4)
        x = torch.tensor([[1.0, 0.0, 1.0, 1.0], [0.0, 1.0, 1.0, 1.0]])
        y = torch.zeros(2, dtype=torch.long)
        kw = dict(initial=torch.zeros(2, 2), transport=torch.tensor([[1.0], [0.0]]), cap=1.0)
        p = reweight(x, w, y, 0.5, **kw)
        self.assertIsNotNone(p.weight)
        self.assertEqual(p.report["stored_changes"], 1)
        self.assertEqual(p.report["chosen"], 0)
        self.assertEqual(len(p.report["cycles"]), 2)
        self.assertIsNone(reweight(x, w, y, 0.5, max_changes=0, **kw).weight)
        self.assertIsNone(reweight(x, w, y, 0.5, radius=0.1, **kw).weight)
        with self.assertRaises(ValueError):
            reweight(x, w, y, 0.5, epsilon=0.0, **kw)

    def test_live_entry(self):
        from wsp_tools.wsp_live_surgery import LiveChain

        w = torch.zeros(2, 4, dtype=torch.float16)
        x = torch.tensor([[0.1, 0.1, 1.0, 0.1]])
        t = LiveChain.sparse(x, w, torch.tensor([1]), 0.15, cap=0.2, max_changes=1)
        self.assertEqual(t.report["stored_changes"], 1)
        self.assertTrue(torch.equal(w, torch.zeros_like(w)))
        self.assertTrue((t.weight[:, 2] != 0).any())
