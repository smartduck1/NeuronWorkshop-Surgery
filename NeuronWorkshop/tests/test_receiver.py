import torch
import unittest
from neuronkit.receiver import CrossedReceiver
from neuronkit.refits import reweight_groups
from neuronkit.interchange import fit_interchange
from neuronkit.dynamics import compile_pairs


class Receiver(unittest.TestCase):
    def test_crossed(self):
        rng = torch.Generator().manual_seed(8123)
        y = torch.tensor([[-1.0, -1.0], [-1.0, 1.0], [1.0, -1.0], [1.0, 1.0], [0.0, 0.0]])
        x = torch.randn(5, 13, 21, generator=rng)
        r = CrossedReceiver(x, y, centering=2.0)
        target = fit_interchange(x, y, centering=2.0)
        torch.testing.assert_close(target, r.fit())
        for a, z in r.path([0.01, 0.5, 1.0]):
            torch.testing.assert_close(z, r.fit(ridge=a))
        scaled = torch.linspace(0.25, 1.0, 13)
        left = CrossedReceiver(x, y, strength=scaled)
        right = CrossedReceiver(x, y[:, None, :] * scaled[None, :, None])
        torch.testing.assert_close(left.fit(), right.fit())
        for options in (dict(strength=scaled * 0.0), dict(weight=scaled[1:]), dict(centering=-1.0)):
            with self.assertRaises(ValueError):
                CrossedReceiver(x, y, **options)
        with self.assertRaises(ValueError):
            CrossedReceiver(x, y + 1.0)

    def test_group_contrasts(self):
        x = torch.arange(12.0).view(4, 3)
        g = torch.tensor([4, 4, 1, 1])
        y = x[:, 1:2]
        h, k = reweight_groups(x, y, g, mean_weight=0.0)
        self.assertEqual(float(h.view(2, 2, 3).sum(1).abs().max()), 0.0)
        torch.testing.assert_close(h[:, 1:2], k)
        left, right = reweight_groups(x, y, g, mean_weight=9.0)
        torch.testing.assert_close(left[:2].mean(0), x[:2].double().mean(0) * 3)
        torch.testing.assert_close(left[1] - left[0], h[1] - h[0])
        with self.assertRaises(ValueError):
            reweight_groups(x, y, g[:2])

    def test_custom_readout(self):
        g = torch.Generator().manual_seed(175)
        h = torch.randn(32, 12, generator=g)
        f = torch.randn(32, 4, generator=g)
        t = torch.randn(32, 2, generator=g)
        e = torch.randn(12, 1, generator=g)
        v = compile_pairs(h, f, t, e)
        q = compile_pairs(h, f, t, e, readout=v.read)
        torch.testing.assert_close(v.project(h), q.project(h))
        with self.assertRaises(ValueError):
            compile_pairs(h, f, t, e, readout=v.read[:2])
