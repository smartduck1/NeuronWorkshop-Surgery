import unittest
import torch
from neuronkit.phase_fit import Timed, learn, content


def examples():
    g = torch.Generator().manual_seed(8103)
    row = torch.arange(6).repeat_interleave(3)
    label = torch.arange(3).repeat(6)
    x = 0.012 * torch.randn((18, 11), generator=g)
    x[torch.arange(len(row)), label] += 1.0
    x[:, 3] = 0.9
    x[torch.arange(len(row)), row + 4] = 0.45
    idle = 0.04 * torch.randn(40, 11, generator=g)
    idle[:, 3] = -0.8
    return (
        torch.cat((x, idle)),
        torch.cat((label, torch.full((40,), -1))),
        torch.cat((row, torch.full((40,), -1))),
    )


class PhaseTests(unittest.TestCase):
    def test_balanced_read(self):
        x, y, g = examples()
        for normalize in (True, False):
            r = learn(x, y, groups=g, context_weight=0.1, normalize=normalize)
            member = r.reader()
            read = member(x)
            k = y >= 0
            self.assertTrue(torch.equal(read[k].argmax(1), y[k]))
            self.assertEqual(int((read[k] == 1.0).sum()), 18)
            self.assertFalse(read[~k].any())
            self.assertTrue(torch.equal(read[None], member(x[None])))
            self.assertEqual(r.report["phase_errors"], 0)
            self.assertLess(r.report["off"], r.report["on"])
            self.assertFalse(member(torch.full_like(x, float("nan"))).any())

    def test_shared_mean_disappears(self):
        x, y, g = examples()
        i = y >= 0
        a, b = content(x[i], y[i], groups=g[i], context_weight=0.0)
        v = torch.arange(66, dtype=torch.float).reshape(6, 11) * 0.1
        w, d = content(x[i] + v[g[i]], y[i], groups=g[i], context_weight=0.0)
        torch.testing.assert_close(w, a, rtol=2.0e-4, atol=2.0e-5)
        torch.testing.assert_close(d + w @ v.mean(0), b, rtol=3.0e-4, atol=1.0e-4)

    def test_conflict(self):
        x, y, g = examples()
        x[-1] = x[2]
        with self.assertRaisesRegex(ValueError, "failed to separate time events"):
            learn(x, y)
        x, y, g = examples()
        g[0] = 6
        with self.assertRaisesRegex(ValueError, "equal counts"):
            learn(x, y, groups=g)
        for bad in ({"gap": (-1.0, 2.0)}, {"share": 0.5}, {"max_bytes": 400}, {"normalize": 1}):
            with self.assertRaises(ValueError):
                learn(x, y, **bad)
        y[y == 1] = 3
        with self.assertRaises(ValueError):
            learn(x, y)

    def test_abstain(self):
        unit = Timed(
            torch.tensor([[1.0, 0.0], [1.0, 0.0], [0.0, 1.0]]),
            torch.zeros(3),
            torch.tensor([[0.0, 0.1], [0.0, 0.02]]),
        )
        self.assertFalse(unit(torch.ones(3, 2)).any())
        self.assertFalse(unit(torch.zeros(3, 2)).any())
        self.assertFalse(unit(torch.full((4, 2), float("inf"))).any())
        with self.assertRaises(ValueError):
            unit(torch.ones(2, 4))
        with self.assertRaises(ValueError):
            unit.half()(torch.ones(2, 2))
