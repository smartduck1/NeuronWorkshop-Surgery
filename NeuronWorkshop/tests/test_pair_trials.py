import unittest
import torch
from neuronkit.pair_trials import compare, swap_inputs, cross_recordings


class PairedScenes(unittest.TestCase):
    def test_strict(self):
        y = torch.arange(16).view(2, 4, 2)
        p = y.clone()
        p[0, 0] = p[0, 0].flip(0)
        new = y.clone()
        wrong = y.flip(-1)
        wrong[1, 1, 0] = 999
        r = compare(y, p, new, p.flip(-1), wrong, modes=["one", "two"])
        self.assertEqual(r["joint"]["boards"]["gained"], [0])
        self.assertEqual(r["joint"]["strict"]["lost"], [1])
        self.assertEqual(r["two"]["broken_by_exchange"]["after"], 1)
        self.assertEqual(r["joint"]["strict"]["n"], 4)
        b = compare(y, y, y, y, y, modes=["one", "two"])
        self.assertEqual(b["joint"]["strict"]["after"], 0)
        with self.assertRaises(ValueError):
            compare(y * 0, y, y, y, y, modes=["one", "two"])
        with self.assertRaises(ValueError):
            compare(y, y, y, y, y, modes=["one", "one"])

    def test_integrity(self):
        a = torch.arange(22).view(2, 11)
        b = swap_inputs(a, (1, 3), (5, 7))
        self.assertTrue(torch.equal(a, swap_inputs(b, (1, 3), (5, 7))))
        self.assertTrue(torch.equal(b[:, 5:7], a[:, 1:3]))
        self.assertTrue(torch.equal(b[:, 7:], a[:, 7:]))
        with self.assertRaises(ValueError):
            swap_inputs(a, (2, 5), (3, 6))
        v = torch.arange(12).view(2, 3, 2)
        r = cross_recordings(v, v, modes=["listen", "find"], voice_free=["find"])
        self.assertTrue(r["find"]["controls"])
        self.assertEqual(r["find"]["different"], 0)
