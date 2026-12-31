import unittest
import torch
from neuronkit.refine import Measurements
from neuronkit.response import Response


class Refine(unittest.TestCase):
    def test_duplicates(self):
        x = torch.tensor([[0.0, 2.0, 0.0], [1.0, 1.0, 0.0], [3.0, 3.0, 1.0], [1.0, 0.0, 1.0]])
        y = x * 0.7 - 1
        a = Measurements(x, y)
        self.assertEqual(a.knots, 9)
        v = torch.randn(17, 3)
        got = a.predict(v)
        r = a.intervals(torch.zeros(3))
        for j in range(3):
            k = x[:, j].unique(sorted=True)
            f = Response(k, (k * 0.7 - 1)[:, None])
            b = f.predict(v[:, j : j + 1])
            self.assertTrue(torch.equal(got.drive[:, j], b.drive.flatten()))
            self.assertTrue(torch.equal(got.uncertain[:, j], b.uncertain.flatten()))
            q = f.intervals(0.0)
            self.assertEqual(float(q.lower[0]), float(r.lower[j]))
            self.assertEqual(int(q.components[0]), int(r.components[j]))
        y[3, 0] += 1
        with self.assertRaisesRegex(ValueError, "conflicting"):
            Measurements(x, y)
        a._groups[0][0][0] = 0
        with self.assertRaises(ValueError):
            a.predict(v)

    def test_request(self):
        grid = torch.tensor([-4.0, 0.0, 4.0, 6.0])
        y = torch.tensor([[0.0, -1.0, 0.0], [-2.0, -1.0, 2.0], [1.0, -1.0, 1.0], [2.0, -1.0, -1.0]])
        bank = Measurements(grid, y)
        v = bank.request(torch.tensor([1.0, 1.0, 4.9]), dtype=torch.half)
        self.assertEqual(v.values.tolist(), [2.0, -2.0, 5.0])
        self.assertEqual(v.crossing.tolist(), [True, False, True])
        self.assertTrue(bool(v.available.all()))
        w = bank.request(0.0, only_crossings=True, resolution=2.0)
        self.assertEqual(w.available.tolist(), [True, False, False])
        self.assertEqual(w.values.tolist(), [-2.0, 0.0, 0.0])
        for dtype in (torch.float16, torch.bfloat16):
            m = Measurements(
                torch.tensor([1.0, 1.0 + torch.finfo(dtype).eps]), torch.tensor([[1.0], [-1.0]])
            )
            self.assertFalse(m.request(1.0, dtype=dtype).available[0])
        with self.assertRaises(ValueError):
            bank.request(0.0, dtype=torch.int32)

    def test_real_bisection(self):
        x = torch.tensor([[-1.0, 1.0], [1.0, -1.0]], dtype=torch.double)
        goal = torch.tensor([0.6365, -0.7623], dtype=torch.double)

        def test(t):
            return t.pow(3) - goal

        y = test(x)
        for j in range(12):
            bank = Measurements(x, y)
            z = bank.request(torch.zeros(2), only_crossings=True)
            self.assertTrue(z.crossing.all())
            self.assertEqual(z.width.tolist(), [2.0 ** (1 - j)] * 2)
            x = torch.cat((x, z.values[None].double()))
            y = test(x)
        trial = Measurements(x, y).intervals(0.0)
        self.assertLess(float((trial.lower.pow(3) - goal).abs().max()), 1.0e-6)
        with self.assertRaises(ValueError):
            Measurements(x * 0, y * 0)
