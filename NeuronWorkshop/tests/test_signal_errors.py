import unittest
from neuronkit.signal_errors import compare
import torch


class TestNuisance(unittest.TestCase):
    def test_crossed(self):
        x = torch.tensor([1, 2, 3, 4, 5, 6])
        old = x.repeat(2, 2, 1)
        old[:, :, 1] = 5
        new = x.repeat(2, 2, 1)
        new[:, :, 0] = 2
        new[1, :, 2] = 4
        new[0, 0, 3] = 7
        new[:, :, 4] = 7
        new[:, :, 5] = -1
        result = compare(
            old,
            new,
            x,
            opposite=x + 1,
            constant=torch.tensor([False, False, True, False, True, True]),
        )
        r = result.report
        self.assertEqual(r["identical_substitute"], 2)
        self.assertEqual(r["common_opposite"], 1)
        self.assertEqual(r["stable_losses"], [2, 3])
        self.assertEqual(r["common_wins"], 1)
        self.assertEqual(r["any_threat"], 5)
        self.assertEqual(r["unstable"], [1, 0])
        self.assertEqual(r["proposed_control_changes"], 1)
        self.assertEqual(r["previous_control_changes"], 0)
        self.assertEqual(result.replacement.tolist(), [2, -1, -1, -1, 7, -1])
        self.assertFalse(r["fully_retained"])

    def test_ungraded_and_wins(self):
        target = torch.arange(3)
        ok = target.repeat(1, 2, 1)
        wrong = ok + 10
        self.assertTrue(compare(wrong, ok, target).report["fully_retained"])
        wrong[0, 1, 0] = -1
        r = compare(wrong, ok, target)
        self.assertEqual(r.report["stable_wins"], [2])
        self.assertFalse(r.report["fully_retained"])

    def test_strict(self):
        x = torch.arange(4)
        v = x[None, None]
        for p in (dict(opposite=x), dict(max_bytes=32), dict(constant=x)):
            with self.assertRaises(ValueError):
                compare(v, v, x, **p)
        with self.assertRaises(ValueError):
            compare(v[0], v[0], x)
        with self.assertRaises(ValueError):
            compare(v, v[:, :, :3], x)
