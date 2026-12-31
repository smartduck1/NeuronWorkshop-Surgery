from unittest import TestCase
import torch
from neuronkit.fixed_arc import frame


class TestArc(TestCase):
    def setUp(self):
        g = torch.Generator().manual_seed(97218)
        self.w = torch.randn(64, 12, generator=g, dtype=torch.float64)
        self.w[:, 1] = self.w[:, 0]
        self.w[:, 2] = self.w[:, 8] + self.w[:, 1]
        self.v = torch.randn(64, 2, generator=g, dtype=torch.float64)
        self.ix = torch.tensor([5, 6])

    def test_turn(self):
        f = frame(self.w, self.ix)
        self.assertEqual(f.rank, 8)
        expected = f.normal(self.v)
        arc = f.route(self.v)
        out = arc.turn(0.3)
        locked = torch.ones(12, dtype=torch.bool)
        locked[self.ix] = False
        self.assertTrue(torch.equal(out.matrix[:, locked], self.w[:, locked]))
        torch.testing.assert_close(
            out.matrix.T @ out.matrix, self.w.T @ self.w, rtol=1.0e-11, atol=1.0e-11
        )
        speed = (arc.turn(1.0e-5).delta - arc.turn(-1.0e-5).delta) / 2.0e-5
        torch.testing.assert_close(speed, expected, atol=1.0e-9, rtol=1.0e-9)
        self.assertGreater(out.report["touched"], 0)

    def test_storage(self):
        for dtype in (torch.float16, torch.float32, torch.bfloat16):
            h = self.w.to(dtype)
            with torch.inference_mode():
                a = frame(h, self.ix).route(self.v)
            out = a.turn(0.5)
            self.assertEqual(out.matrix.dtype, dtype)
            self.assertTrue((out.matrix[:, :5] == h[:, :5]).all())
            self.assertLess(out.report["ideal_gram"], 1.0e-9)
            self.assertGreater(out.report["stored_gram"], 0.0)
            self.assertLess(out.report["relative"], 0.01)

    def test_errors(self):
        for ix in [[0], [2], [0, 0], [330], [6, -1]]:
            with self.assertRaises(ValueError):
                frame(self.w, torch.tensor(ix))
        f = frame(self.w, self.ix)
        with self.assertRaises(ValueError):
            f.route(self.w[:, [4, 6]])
        a = f.route(self.v)
        with self.assertRaises(ValueError):
            a.turn(max_bytes=1)
        f.movable.add_(0.002)
        with self.assertRaises(ValueError):
            a.turn()
        with self.assertRaises(ValueError):
            f.route(self.v)
