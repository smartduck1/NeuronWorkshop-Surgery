import unittest
import torch
from torch import nn
from neuronkit.relay_swap import split_input


class Swaps(unittest.TestCase):
    def setUp(self):
        self.m = nn.Identity().eval()
        self.x = torch.arange(24, dtype=torch.float32).reshape(2, 3, 4)
        self.cols = torch.tensor([3, 0])
        self.pos = torch.tensor([0, 2])
        self.base = torch.tensor([[3.0, 0.0], [23.0, 20.0]])

    def trial(self, **kw):
        return split_input(self.m, self.cols, self.pos, **kw)

    @torch.no_grad()
    def test_factorial(self):
        original = self.x.clone()
        for early in (None, self.base + 10):
            for late in (None, self.base + 15):
                rows = []

                def reader(m, a):
                    rows.append(a[0])

                with (
                    self.m.register_forward_pre_hook(reader),
                    self.trial(expected=self.base, readers=early, native=late) as r,
                ):
                    z = self.m(self.x)
                    self.assertFalse(r["verified"])
                self.assertTrue(r["verified"])
                self.assertTrue(torch.equal(self.x, original))
                self.assertTrue(torch.equal(r["signal"], self.base))
                for t, v in ((rows[0], early), (z, late)):
                    target = original.clone()
                    if v is not None:
                        target[0, 0, self.cols] = v[0]
                        target[1, 2, self.cols] = v[1]
                    self.assertTrue(torch.equal(target, t))
                self.assertFalse(self.m._forward_pre_hooks)

    @torch.no_grad()
    def test_aborted_and_wrong_inputs(self):
        for kw in [
            dict(expected=self.base + 1),
            dict(native=self.base),
            dict(expected=self.base.double()),
            dict(expected=self.base, native=self.base * float("nan")),
            dict(max_bytes=100),
            dict(visit=1),
            dict(visits=2),
        ]:
            with self.assertRaises(ValueError), self.trial(**kw):
                self.m(self.x)
            self.assertFalse(self.m._forward_pre_hooks)
        for col, pos in [
            (self.pos - 1, self.pos),
            (self.cols + 1, self.pos),
            (self.cols, self.pos + 2),
            (torch.tensor([2, 2]), self.pos),
        ]:
            with self.assertRaises(ValueError), split_input(self.m, col, pos):
                self.m(self.x)
        with self.assertRaises(RuntimeError), self.trial():
            raise RuntimeError("cancelled")
        self.assertFalse(self.m._forward_pre_hooks)

    @torch.inference_mode()
    def test_in_place_reader_is_rejected_even_in_inference_mode(self):
        x = self.x.clone()

        def leak(m, args):
            args[0][0, 1, 2] += 1

        with self.m.register_forward_pre_hook(leak), self.assertRaises(ValueError), self.trial():
            self.m(x)
        self.assertTrue(torch.equal(x, self.x))
        self.assertFalse(self.m._forward_pre_hooks)

    @torch.no_grad()
    def test_repeated_calls_and_signed_zero(self):
        p = self.base.clone()
        p[0, 1] = -0.0
        with self.assertRaises(ValueError), self.trial(expected=p):
            self.m(self.x)
        x = torch.tensor([[2.0, 4.0, 1.0], [7.0, 3.0, 1.0]])
        with split_input(
            self.m,
            torch.tensor([2]),
            torch.zeros(2, dtype=torch.long),
            expected=x[:, 2:],
            native=x[:, 2:] * -1,
            visit=1,
            visits=2,
        ) as r:
            a = self.m(x)
            b = self.m(x)
        self.assertTrue(torch.equal(a, x))
        self.assertTrue(torch.equal(b[:, -1], -a[:, -1]))
        self.assertTrue(r["verified"])

    def test_reject_grad_and_training(self):
        with self.assertRaises(ValueError), self.trial():
            self.m(self.x)
        self.m.train()
        with self.assertRaises(ValueError), self.trial():
            pass
