import unittest
import torch
from neuronkit.hotspots import Tracker


class TestHot(unittest.TestCase):
    def test_alignment(self):
        g = torch.Generator().manual_seed(5)
        x = torch.randn((5, 11, 8), generator=g).transpose(0, 1)
        y = torch.randint(-2, 4, (5, 11, 6), generator=g).half().transpose(0, 1)
        for chunk in (1, 4, 19, 120):
            for keep in (1, 4, 60):
                t = Tracker(keep, chunk=chunk)
                for i, j in zip(x.split(3), y.split(3)):
                    t.push(i, j)
                got = t.finish()
                m = y.reshape(-1, 6)
                o = m.T.argsort(dim=-1, stable=True, descending=True)[:, :keep]
                self.assertTrue(torch.equal(got.locations, o))
                self.assertTrue(torch.equal(got.score, m.T.gather(1, o)))
                self.assertEqual(got.tokens, 55)
                self.assertTrue(torch.equal(got.positive, (m > 0).sum(0)))
                self.assertEqual(int(got.hot), int((m > 0).any(1).sum()))
                for ch in (None, [0], [2, 4, 3]):
                    idx, states = got.lookup(ch)
                    self.assertTrue(torch.equal(idx, (o if ch is None else o[ch]).unique()))
                    self.assertTrue(torch.equal(states, x.reshape(-1, 8)[idx]))
                with self.assertRaises(ValueError):
                    t.finish()
                with self.assertRaises(ValueError):
                    t.push(x, y)

    def test_identity(self):
        x = torch.ones(6, 13, requires_grad=True)
        t = Tracker()
        t.push(x, x.detach())
        x.detach().zero_()
        p = t.finish()
        self.assertEqual(int(p.hot), 6)
        self.assertFalse(p.state.requires_grad)
        self.assertTrue((p.state == 1).all())

    def test_errors(self):
        t = Tracker()
        x = torch.ones(3, 9)
        with self.assertRaises(ValueError):
            Tracker(max_bytes=1).push(x, x)
        with self.assertRaises(ValueError):
            t.push(x, x[:2])
        t.push(x, x)
        with self.assertRaises(ValueError):
            t.push(x.double(), x)
        x[0] = torch.nan
        t.push(x, x)
        with self.assertRaises(ValueError):
            t.finish()
