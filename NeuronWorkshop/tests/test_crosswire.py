import unittest
import torch
from neuronkit.crosswire import compile_paths, evaluate, Wiring
from test_gqa import Attention


def example(n=11):
    rng = torch.Generator().manual_seed(990837)

    def f(*shape):
        return torch.randn(*shape, generator=rng) * 0.35

    return f(3, 6), f(n, 6), f(6, n), torch.arange(n) % 3, f(n)


def compile_all(v, **kw):
    return compile_paths(*v, queries=2, head_dim=8, s_gate_scale=1.0, **kw)


class Crosswire(unittest.TestCase):
    def test_identity_and_multi(self):
        for n in (1, 5, 19, 96):
            with self.subTest(n=n):
                torch.manual_seed(157)
                m = Attention()
                with torch.no_grad():
                    for z in m.parameters():
                        z.zero_()
                p = example(n)
                x = torch.randn(25, 6)
                y, v = evaluate(x, *p)
                expected = y / ((v * 0.25).square().sum(dim=1, keepdim=True) + 1.0e-6).sqrt()
                w = compile_all(p, amplitude=0.25)
                restored = Wiring.from_payload(w.payload(), head_dim=8, queries=2)
                self.assertEqual(w.groups, restored.groups)
                self.assertEqual(w.copies, restored.copies)
                self.assertEqual(w.copies, sum((int((p[3] == i).sum()) + 1) // 2 for i in range(3)))
                for tiled in (True, False):
                    with restored.trial(m, tiled=tiled):
                        self.assertIsNotNone(m.gate_proj.bias)
                        torch.testing.assert_close(
                            m(x[:, None])[:, 0].double(), expected, atol=4.0e-6, rtol=3.0e-5
                        )
                    self.assertIsNone(m.gate_proj.bias)
                self.assertFalse(m(x[:, None]).any())

    def test_cold(self):
        torch.manual_seed(11)
        m = Attention()
        p = list(example())
        p[-1].fill_(-300.0)
        w = compile_all(p)
        x = torch.randn(11, 5, 6)
        before = m(x)
        with w.trial(m):
            self.assertTrue(torch.equal(m(x), before))

    def test_errors(self):
        p = example()
        with self.assertRaises(ValueError):
            compile_all(p, max_bytes=64)
        o = list(p)
        o[3] = -o[3]
        with self.assertRaises(ValueError):
            compile_all(o)
        bank = compile_all(p)
        d = bank.payload()
        d["slots"][0] = d["slots"][1]
        with self.assertRaises(ValueError):
            Wiring.from_payload(d, head_dim=8, queries=2)
        with self.assertRaises(ValueError):
            Wiring.from_payload(bank.payload(), head_dim=9, queries=2)
