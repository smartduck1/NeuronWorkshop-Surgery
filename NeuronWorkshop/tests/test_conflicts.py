import itertools
import unittest
import torch
import json
from neuronkit.scope_grid import plan
from neuronkit.conflicts import explain


class Conflicts(unittest.TestCase):
    def test_shared_columns_and_counterexamples(self):
        s = plan(torch.tensor([[1, 0], [1, 1], [0, 1], [1, 1], [0, 0]], dtype=torch.bool), 3)
        a, b = s.settings.T
        flag = torch.stack([a == 0, a == b, b > 0, a + b < 7, a >= 0], 1)
        result = explain(s, flag)
        self.assertEqual(result.report["minimum_failures"], 1)
        self.assertEqual(result.cases.tolist(), [0, 1, 2])
        self.assertEqual(result.report["shared"], [0, 1])
        self.assertEqual(result.report["scopes"], [[0], [0, 1], [1]])
        self.assertEqual(result.witnesses.shape, (3, 2))
        result.replay(s, flag)
        json.dumps(result.report)
        with self.assertRaises(ValueError):
            result.replay(s, torch.ones_like(flag))
        with self.assertRaisesRegex(ValueError, "call budget"):
            explain(s, flag, max_calls=1)
        with self.assertRaises(ValueError):
            explain(s, flag, max_bytes=1024)
        # The new third path lets either signal pass at level two.
        flag[:, 1] |= b == 2
        free = explain(s, flag)
        self.assertFalse(len(free.cases))
        self.assertEqual(free.candidate.tolist(), [0, 2])

    def test_specific_miss(self):
        s = plan(torch.eye(2, dtype=torch.bool).repeat(2, 1), 2)
        a, b = s.settings.T
        flag = torch.stack([a == 0, b == 1, a > 0, b == 1], 1)
        origin = torch.tensor([0, 0])
        result = explain(s, flag, reference=origin, focus=1)
        self.assertEqual(result.required.tolist(), [True, True, False, False])
        self.assertEqual(result.candidate.tolist(), [0, 1])
        self.assertEqual(result.report["status"], "feasible")
        lock = explain(s, flag, reference=origin, focus=2)
        self.assertEqual(lock.cases.tolist(), [0, 2])
        with self.assertRaises(ValueError):
            explain(s, flag, reference=origin, focus=0)
        with self.assertRaises(ValueError):
            explain(s, flag, focus=1)
        with self.assertRaises(ValueError):
            explain(s, flag, reference=origin, focus=8)
        allow = torch.tensor([[True, False], [True, True]])
        self.assertEqual(explain(s, flag, allowed=allow).cases.tolist(), [2])

    def test_contradiction_with_no_edit(self):
        s = plan(torch.zeros(11, 3, dtype=torch.bool), 2)
        a = explain(s, torch.zeros(1, 11, dtype=torch.bool))
        self.assertEqual(a.report["minimum_failures"], 11)
        self.assertEqual(a.cases.tolist(), [0])
        self.assertEqual(a.report["columns"], [])
        self.assertEqual(a.witnesses.shape, (1, 3))

    def test_compare_brute_force(self):
        rng = torch.Generator().manual_seed(218197)
        plans = torch.tensor(list(itertools.product(range(2), repeat=5)))
        for j in range(19):
            scope = torch.rand(13, 5, generator=rng) < 0.42
            g = plan(scope, 2)
            w = torch.randint(1, 9, (13, 5), generator=rng)

            def check(option):
                return ((option[:, None, :] * scope * w).sum(-1) + torch.arange(13)) % 11 < 9

            z = explain(g, check(g.settings))
            full = check(plans)
            self.assertEqual(len(z.failures), int((~full).sum(1).min()))
            keys = z.cases.tolist()
            if not keys:
                self.assertTrue(full.all(1).any())
                continue
            self.assertFalse(full[:, keys].all(1).any())
            for k in keys:
                self.assertTrue(full[:, [i for i in keys if i != k]].all(1).any())
            states = check(z.witnesses)
            self.assertTrue(torch.equal(states[:, keys], ~torch.eye(len(keys), dtype=torch.bool)))
