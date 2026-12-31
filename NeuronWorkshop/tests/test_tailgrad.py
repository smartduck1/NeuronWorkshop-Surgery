import unittest
import torch
from torch import nn
from neuronkit.tailgrad import measure


class Tail(unittest.TestCase):
    def create(self):
        model = (
            nn.Sequential(
                nn.Linear(5, 4), nn.SiLU(), nn.Linear(4, 3), nn.Softplus(), nn.Linear(3, 2)
            )
            .double()
            .eval()
        )
        x = torch.randn(17, 4, 5, dtype=torch.double)
        return model, x, model[2]

    def test_chain(self):
        model, x, site = self.create()
        y = lambda v: v.mean(1)
        with torch.no_grad():
            bank = measure(site, lambda: model(x), y)
            self.assertFalse(torch.is_grad_enabled())
        self.assertTrue(torch.is_grad_enabled())
        self.assertTrue(all(p.grad is None for p in model.parameters()))
        dense = bank.dense()
        self.assertEqual(dense.shape, (17, 2, 3, 4))
        out = y(model(x))
        for i, j in [(2, 1), (16, 0), (4, 1)]:
            baseline = torch.autograd.grad(out[i, j], site.weight, retain_graph=True)[0]
            torch.testing.assert_close(baseline, dense[i, j], rtol=1.0e-12, atol=1.0e-12)
        direction = torch.randn_like(site.weight)
        with torch.no_grad():
            original = site.weight.clone()

            def score(t):
                site.weight.copy_(original + t * direction)
                return y(model(x))

            difference = (score(0.00005) - score(-0.00005)) / 0.0001
            site.weight.copy_(original)
        torch.testing.assert_close(bank.predict(direction), difference, rtol=1.0e-5, atol=1.0e-9)
        with self.assertRaises(ValueError):
            bank.columns()
        with self.assertRaises(ValueError):
            bank.dense(max_bytes=1)
        with self.assertRaises(ValueError):
            bank.predict(direction, max_bytes=1)

    def test_sparse(self):
        model, x, site = self.create()
        v = torch.zeros(8, 3, 4, dtype=torch.double)
        v[torch.arange(8), 1, torch.arange(8) % 4] = 1.0
        v[2] = 0.0
        bank = measure(site, lambda: model[2:](v), lambda z: z.sum(1))
        g, col = bank.columns()
        dense = bank.dense().flatten(0, 1)
        torch.testing.assert_close(g, dense[torch.arange(16), :, col])
        self.assertEqual(g[4].count_nonzero(), 0)
        change = torch.randn_like(site.weight) * 0.1
        torch.testing.assert_close((g * change[:, col].T).sum(1), bank.predict(change).flatten())
        with self.assertRaises(ValueError):
            bank.columns(max_bytes=2)

    def test_failed_call(self):
        m, x, q = self.create()
        a = m(x)
        counted = len(q._forward_hooks)
        for invalid in [lambda z: z.detach().mean(1), lambda z: z * 0.0, lambda z: None]:
            with self.assertRaises(ValueError):
                measure(q, lambda: m(x), invalid)
            self.assertTrue(torch.is_grad_enabled())
            self.assertEqual(counted, len(q._forward_hooks))
        with torch.no_grad():
            with self.assertRaises(ValueError):
                measure(q, lambda: m(x) + m(x), lambda y: y.sum(1))
            self.assertFalse(torch.is_grad_enabled())
        with torch.inference_mode():
            with self.assertRaises(ValueError):
                measure(q, lambda: m(x), lambda y: y.sum(1))
        with self.assertRaises(ValueError):
            measure(q, lambda: m(x), lambda y: y.sum(1), max_bytes=8)
        self.assertTrue(torch.equal(a, m(x)))
        self.assertEqual(counted, len(q._forward_hooks))

    def test_independent_calls(self):
        m, x, q = self.create()

        def throw():
            m(x)
            raise RuntimeError("abort after tap")

        with self.assertRaises(RuntimeError):
            measure(q, throw, lambda z: z)
        self.assertTrue(torch.is_grad_enabled())
        a = measure(q, lambda: m(x), lambda z: z.amax(1))
        b = measure(q, lambda: m(x.flip(0)), lambda z: z.amax(1))
        torch.testing.assert_close(a.upstream, b.upstream.flip(0))
        self.assertEqual(len(q._forward_hooks), 0)


if __name__ == "__main__":
    unittest.main()
