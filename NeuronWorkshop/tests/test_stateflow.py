import unittest
import torch

from neuronkit.stateflow import frame, learn, scan, Flow


class TestStateFlow(unittest.TestCase):
    def test_prefix(self):
        g = torch.Generator().manual_seed(247)
        for length in [1, 2, 3, 4, 5, 6, 7, 13, 17, 20, 63, 91, 127, 256]:
            a = torch.randn(3, length, 3, 3, dtype=torch.double, generator=g) * 0.35
            b = torch.randn(3, length, 3, dtype=torch.double, generator=g)
            y = torch.randn(3, 3, dtype=torch.double, generator=g)
            q = scan(a, b, initial=y)
            torch.testing.assert_close(
                q, scan(a, b, initial=y, parallel=False), atol=1.0e-12, rtol=1.0e-12
            )
            p = scan(a, b)
            torch.testing.assert_close(p, scan(a, b, parallel=False), atol=1.0e-12, rtol=1.0e-12)
            if length >= 3:
                a[:, 2:] *= 3.0
                torch.testing.assert_close(q[:, :2], scan(a, b, initial=y)[:, :2])
        with self.assertRaises(ValueError):
            scan(a, b, max_bytes=1)

    def test_hidden_composition(self):
        # Two permutations on four arbitrary latent vectors. Learn from
        # paired examples, then compose in a new order for many steps.
        v = frame(4)
        p = torch.tensor([[1, 2, 3, 0], [1, 0, 3, 2]])
        ids = torch.arange(4).repeat(2)
        actions = torch.arange(2).repeat_interleave(4)
        result = learn(v[ids], actions, v[p[actions, ids]])
        self.assertEqual(result.report["snapped"], [True, True])
        self.assertEqual(result.report["peak_error"], 0.0)
        m = Flow(result.operators)
        g = torch.Generator().manual_seed(1188)
        prompts = torch.randint(2, (3, 257), generator=g)
        q = torch.nn.functional.one_hot(prompts, 2).float()
        seed = torch.tensor([0, 1, 2])
        x = v[seed, None, :].expand(-1, q.size(1), -1)
        write = torch.zeros_like(x[..., :1])
        write[:, 0] = 1.0
        state = m(x, write, q)
        expected = [seed]
        for t in prompts.T[1:]:
            expected.append(p[t, expected[-1]])
        self.assertTrue(torch.equal(state, v[torch.stack(expected, 1)]))
        a = m(x[:, :55], write[:, :55], q[:, :55])
        b = m(x[:, 55:], write[:, 55:], q[:, 55:], initial=a[:, -1])
        self.assertTrue(torch.equal(torch.cat([a, b], 1), state))
        self.assertFalse(m(x, write * 0, q).any())
        write[:, 24] = 1.0
        self.assertTrue(torch.equal(m(x, write, q)[:, 24], v[seed]))
        with self.assertRaises(ValueError):
            Flow(result.operators * 1.4)
        with self.assertRaises(ValueError):
            frame(3)
        with self.assertRaises(ValueError):
            m(x, write, q[:1])
        with self.assertRaises(ValueError):
            m(x, write, q, max_bytes=2)

    def test_gradients(self):
        f = Flow(torch.tensor([[[0.0, 1.0], [1.0, 0.0]]], dtype=torch.double))
        g = torch.Generator().manual_seed(55)
        x = torch.randn(2, 23, 2, dtype=torch.double, generator=g, requires_grad=True)
        w = torch.rand(2, 23, 1, dtype=torch.double, generator=g, requires_grad=True)
        e = torch.rand(2, 23, 1, dtype=torch.double, generator=g, requires_grad=True)

        def gradient(mode):
            return torch.autograd.grad(f(x, w, e, parallel=mode).square().sum(), [x, w, e])

        for a, b in zip(gradient(True), gradient(False)):
            torch.testing.assert_close(a, b, rtol=1.0e-11, atol=1.0e-11)
