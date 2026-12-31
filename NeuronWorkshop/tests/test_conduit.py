import unittest
from types import SimpleNamespace
import torch
from torch import nn
from neuronkit.expression import Computation
from neuronkit.prototypes import compile_bank
from neuronkit.conduit import Route, Permission, connect


CHARS = "0123456789+-*() |]!?"


def examples(s):
    return torch.eye(len(CHARS))[torch.tensor([[CHARS.index(i) for i in seq] for seq in s])]


def make_route(permit):
    bank, _ = compile_bank(torch.eye(len(CHARS)), [[j] for j in range(18)])
    return Route(
        Computation(bank),
        binding="tiny",
        controller=Permission(torch.tensor([1.0]), 0.0, 1.0) if permit else None,
    )


class KV:
    def __init__(self):
        self.steps = 0

    def get_seq_length(self):
        return self.steps


class Model(nn.Module):
    def __init__(self):
        super().__init__()
        self.source = nn.Identity()
        self.control = nn.Identity()
        self.receptor = nn.Identity()
        self.eval()

    def forward(self, x, *, cache=None, condition=None, fault=None):
        if fault == "early":
            self.receptor(x)
        v = self.source(x)
        if fault == "duplicate":
            self.source(v)
        if fault == "skip":
            return v
        if condition is not None:
            self.control(condition)
        out = self.receptor(torch.ones(*x.shape[:2], 14))
        if fault == "abort":
            raise RuntimeError("interrupted step")
        if cache is not None:
            cache.steps += x.size(1)
        return SimpleNamespace(output=out, cache=cache)


class TestConduit(unittest.TestCase):
    def test_stream_and_control(self):
        x = examples(["?12+4|163", "??3-6|-38"])
        b = make_route(True)
        m = Model()
        gate = torch.ones_like(x[..., :1])
        gate[1, 5] = 0
        original = m(x).output
        explicit, end = b(x, original, control=gate)
        self.assertEqual(end.trace.length, 9)
        self.assertFalse(explicit[1, :, 2:].any())
        self.assertEqual(float(explicit[0, :, 2:].sum()), 3.0)
        self.assertTrue((explicit[:, :, :2] == 1).all())
        with connect(m, m.source, m.receptor, b, control=m.control) as sessions:
            self.assertIn("receptor.transmission.source.logic.unit", m.state_dict())
            torch.testing.assert_close(m(x, condition=gate).output, explicit)
            cache = KV()
            results = []
            for part in [slice(0, 4), slice(4, 7), slice(7, 9)]:
                results.append(m(x[:, part], condition=gate[:, part], cache=cache).output)
            torch.testing.assert_close(torch.cat(results, 1), explicit)
            snap = sessions.current(cache)
            self.assertEqual(snap.trace.length, cache.steps)
            self.assertEqual(snap.level.tolist(), [[[1.0]], [[0.0]]])
            sessions.select(cache, torch.tensor([0, 1, 0]))
            self.assertEqual(len(sessions.current(cache).level), 3)
            with self.assertRaises(ValueError):
                m(x, condition=gate, cache=cache)
        torch.testing.assert_close(m(x).output, original)
        self.assertEqual(len(m.state_dict()), 0)
        with self.assertRaises(ValueError):
            sessions.current(cache)

    def test_cache_protocol_and_failure(self):
        m = Model()
        x = examples(["9*7|63"])
        q = make_route(False)
        old = m(x).output
        a, b = KV(), KV()
        with connect(m, m.source, m.receptor, q) as sessions:
            wanted = m(x).output
            for fault in ("early", "duplicate", "skip"):
                with self.assertRaises(ValueError):
                    m(x, fault=fault)
                torch.testing.assert_close(m(x).output, wanted)
            p = m(x[:, :2], cache=a).output
            first = sessions.current(a)
            with self.assertRaises(RuntimeError):
                m(x[:, 2:], cache=a, fault="abort")
            self.assertIs(sessions.current(a), first)
            m(x[:, :1], cache=b)
            r = m(x[:, 2:], cache=a).output
            torch.testing.assert_close(torch.cat([p, r], 1), wanted)
            self.assertEqual(sessions.current(b).trace.length, 1)
            b.steps += 1
            with self.assertRaises(ValueError):
                m(x, cache=b)
            torch.testing.assert_close(m(x).output, wanted)
            with self.assertRaises(ValueError):
                m.receptor(old)
        torch.testing.assert_close(m(x).output, old)

    def test_fail_closed(self):
        m = Model()
        x = examples(["9*7|63"])
        q = make_route(True)
        with self.assertRaises(ValueError):
            with connect(m, m.source, m.receptor, q):
                pass
        with self.assertRaises(ValueError):
            with connect(m, m.source, m.source, q, control=m.control):
                pass
        with self.assertRaises(ValueError):
            with connect(m, m.source, m.receptor, q, control=m.control):
                m(x)
        self.assertFalse(hasattr(m.receptor, "transmission"))
