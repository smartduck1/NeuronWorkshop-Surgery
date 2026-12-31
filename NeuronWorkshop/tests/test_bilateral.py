import unittest

import torch
from neuronkit.bilateral import Transition, learn


def pairs():
    g = torch.Generator().manual_seed(147)
    a = torch.randn(2, 5, 5, dtype=torch.float64, generator=g)
    b = torch.randn(2, 3, 3, dtype=torch.float64, generator=g)
    l, r = torch.linalg.qr(a).Q, torch.linalg.qr(b).Q
    events = torch.arange(512) % 2
    x = torch.randn(512, 5, 3, dtype=torch.float64, generator=g)
    y = l[events] @ x @ r[events]
    return l, r, x, y, events


class TestBilateral(unittest.TestCase):
    def test_transfer(self):
        l, r, x, y, event = pairs()
        train = slice(448)
        result = learn(x[train], event[train], y[train], storage=torch.float64, tolerance=1.0e-14)
        cell = result.cell()
        codes = torch.eye(2, dtype=torch.double)[event]
        predicted = cell.advance(x, codes)
        torch.testing.assert_close(predicted[448:], y[448:], rtol=1.0e-6, atol=1.0e-6)
        dense = cell.dense()
        manual = (dense[event] @ x.flatten(1)[:, :, None])[..., 0].view_as(x)
        torch.testing.assert_close(predicted, manual)
        self.assertEqual(result.report["dense_elements"], dense.numel())
        self.assertEqual(result.report["stored_elements"], l.numel() + r.numel())
        with self.assertRaises(ValueError):
            cell.dense(max_bytes=200)
        with self.assertRaises(ValueError):
            learn(x, event, x * 0.0)
        with self.assertRaises(ValueError):
            learn(x, event * 2, y)
        with self.assertRaises(ValueError):
            learn(x, event, y, max_bytes=128)

    def test_causal(self):
        l, r, x, y, e = pairs()
        cell = Transition(l, r)
        v = x[:20].reshape(2, 10, 5, 3)
        v.requires_grad_(True)
        enter = torch.zeros(2, 10, 1, dtype=v.dtype)
        enter[:, 0] = 1.0
        events = torch.eye(2, dtype=v.dtype)[e[:20]].view(2, 10, 2)
        h = cell(v, enter, events)
        h1 = cell(v[:, :4], enter[:, :4], events[:, :4])
        h2 = cell(v[:, 4:], enter[:, 4:], events[:, 4:], initial=h1[:, -1])
        self.assertTrue(torch.equal(h, torch.cat([h1, h2], 1)))
        torch.testing.assert_close(h[:, 0], v[:, 0])
        torch.testing.assert_close(h[:, 1], l[1] @ v[:, 0] @ r[1])
        torch.testing.assert_close(h[:, 2], l[0] @ h[:, 1] @ r[0])
        self.assertGreater(
            float((h[:, 2] - l[1] @ l[0] @ v[:, 0] @ r[0] @ r[1]).detach().norm()), 0.1
        )
        h[:, -1].sum().backward()
        self.assertGreater(float(v.grad[:, 0].norm()), 0.01)
        self.assertFalse(v.grad[:, 1:].any())
        with self.assertRaises(ValueError):
            cell(v, enter, events, max_bytes=1)
        with self.assertRaises(ValueError):
            Transition(l * 0.5, r)
        zero = cell(v.detach(), enter, events * 0.0)
        self.assertTrue(torch.equal(zero, v.detach()[:, :1].expand_as(v)))

    def test_norm(self):
        l, r, x, y, e = pairs()
        cell = Transition(l, r)
        rate = torch.ones(len(x), 2, dtype=x.dtype)
        angles = cell.advance(x, rate)
        self.assertTrue((angles.flatten(1).norm(dim=1) <= x.flatten(1).norm(dim=1) + 1.0e-10).all())
        self.assertLess(float(angles.norm()), float(x.norm()))
