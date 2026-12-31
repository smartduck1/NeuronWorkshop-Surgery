import unittest
import torch
from torch import nn
from neuronkit import graph_watch
from neuronkit.synapse import Gain, Target
from wsp_tools.wsp_live_surgery import LiveChain


class Loop(nn.Module):
    def __init__(self):
        super().__init__()
        self.tap = nn.Identity()
        self.one = nn.Identity()
        self.two = nn.Identity()

    def forward(self, x, fault=None):
        x = self.tap(x)
        if fault == "nested":
            self(x)
        if fault == "early":
            return x
        if fault == "extra":
            self.tap(x)
        if fault == "bad":
            self.two(x)
        if fault == "error":
            raise RuntimeError("injected")
        return self.one(self.two(self.one(x)))


class TestRecurrentGain(unittest.TestCase):
    def setUp(self):
        self.m = Loop().eval()
        self.g = Gain(torch.ones(1, 1), 0.1, 0.9)
        self.steps = [Target(self.m.one, 1, 1), Target(self.m.two, 2, 1), Target(self.m.one, 1, 1)]
        self.ids = torch.tensor([0])
        self.x = torch.tensor([[[0.0, 3.0, 4.0], [1.0, 5.0, 6.0]]])

    def hook(self, **kw):
        return LiveChain.connect_recurrent(self.m, self.m.tap, self.ids, self.steps, self.g, **kw)

    def test_exact_recurrent(self):
        baseline = self.m(self.x).clone()
        graph = graph_watch.capture(self.m)
        with self.hook(floor=0.5, before=True):
            self.ids.add_(1)
            actual = self.m(self.x)
            self.assertTrue(
                torch.equal(actual, torch.tensor([[[0.0, 0.75, 2.0], [1.0, 5.0, 6.0]]]))
            )
            self.assertTrue(torch.equal(self.m(self.x.half()), actual.half()))
            with self.assertRaises(ValueError):
                self.m.one(self.x)
        graph.require_same(self.m)
        self.assertTrue(torch.equal(baseline, self.m(self.x)))

    def test_recovery(self):
        with self.hook(floor=1.0):
            for fault in ["nested", "early", "extra", "bad", "error"]:
                with self.assertRaises((ValueError, RuntimeError)):
                    self.m(self.x, fault)
                self.assertTrue(torch.equal(self.m(self.x), self.x))
        with self.hook(floor=0.0):
            self.assertTrue(torch.equal(self.m(self.x)[:, 0], torch.zeros(1, 3)))
        self.assertTrue(torch.equal(self.m(self.x), self.x))

    def test_no_repeated_reduction_or_leak(self):
        with self.hook(floor=0.25):
            t = self.m(self.x)
            self.assertTrue(torch.equal(self.m(self.x), t))
            self.assertTrue(torch.equal(self.m(self.x.flip(1)), t.flip(1)))
        for floor in (float("inf"), -0.1, True, 1.2):
            with self.assertRaises(ValueError):
                with self.hook(floor=floor):
                    pass
        self.steps[0] = Target(nn.Identity(), 0, 1)
        with self.assertRaises(ValueError):
            with self.hook():
                pass
