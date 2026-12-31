from unittest import TestCase
import torch
from neuronkit.coexist import Merge, Concordance
from neuronkit.paired_gain import Shared
from neuronkit.channel_report import Activity


class TestAllocation(TestCase):
    def setUp(self):
        self.r = torch.tensor([[1.0, 0.0], [0.0, 0.0], [0.0, 1.0], [3.0, 4.0]])
        self.l = torch.tensor(
            [[1.0, 10.0, 0.0], [1.0, 0.0, 20.0], [1.0, 0.0, 0.0], [1.0, 3.0, 4.0]]
        )
        self.u = torch.eye(5)

    def test_bounds_and_angle(self):
        node = Shared(2, share=1.0, floor=0.2, ceiling=5.0, maximum=50.0, tangent=0.5)
        watch = Activity()
        ratios = []
        with (
            watch.watch(node.preserved),
            node.relative.register_forward_hook(lambda m, a, z: ratios.append(z)),
        ):
            left, right = node(self.l, self.r, self.u)
        self.assertTrue(torch.equal(left[:, 0], self.l[:, 0]))
        torch.testing.assert_close(
            left[:, 1:], torch.tensor([[2.0, 0.0], [0.0, 20.0], [0.0, 0.0], [1.5, 2.0]])
        )
        torch.testing.assert_close(right, self.r * torch.tensor([4.0, 1.0, 1.0, 1.0])[:, None])
        self.assertEqual(watch.report()["positive"], [2, 2])
        torch.testing.assert_close(ratios[0].ravel(), torch.tensor([20.0, 1.0, 1.0, 2.0]))
        self.assertTrue(torch.equal(self.l[1], left[1]))

    def test_endpoint_and_ceiling(self):
        for seed in range(8):
            g = torch.Generator().manual_seed(seed)
            x, y, w = [torch.randn(*s, generator=g) for s in [(4, 7, 8), (4, 7, 5), (6, 13)]]
            opts = dict(tangent=0.009, maximum=256.0)
            left, right = Merge(6, Concordance(**opts))(x, y, w)
            a, b = Shared(6, share=0.0, ceiling=256.0, **opts)(x, y, w)
            self.assertTrue(torch.equal(left, a) and torch.equal(right, b))
            keep, limited = Shared(6, share=0.5, floor=0.33, ceiling=2.0, **opts)(x, y, w)
            self.assertTrue((limited.abs() <= y.abs() * 2.0).all())
            self.assertTrue((keep.abs() >= x.abs() * 0.32999).all())

    def test_grad_and_silence(self):
        for t in (0.0, 0.5, 1.0):
            x, y = (a.clone().requires_grad_() for a in [self.l, self.r])
            l, r = Shared(2, share=t)(x, y, self.u)
            (l.sum() + r.sum()).backward()
            self.assertTrue(all(torch.isfinite(v.grad).all() for v in (x, y)))
            self.assertTrue(torch.equal(l[1], x[1]) and torch.equal(r[1], y[1]))

    def test_bad(self):
        for args in [
            dict(share=-0.1),
            dict(floor=0.0),
            dict(floor=1.1),
            dict(share=True),
            dict(ceiling=0.99),
            dict(ceiling=float("nan")),
            dict(minimum=2.0),
        ]:
            with self.assertRaises(ValueError):
                Shared(2, **args)
        with self.assertRaises(ValueError):
            Shared(2)(self.l, self.r, self.u[:, :4])
