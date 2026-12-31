import unittest
import torch
from torch import nn
from neuronkit.coexist import append, Merge, Concordance
from neuronkit.channel_report import Activity, arrays
from neuronkit.tiles import TiledMLP


class Host(nn.Module):
    def __init__(self):
        super().__init__()
        self.gate_proj = nn.Linear(5, 9, bias=False)
        self.up_proj = nn.Linear(5, 9, bias=False)
        self.down_proj = nn.Linear(9, 5, bias=False)
        self.suv_gate = nn.Parameter(torch.ones(9))
        self.suv_up = nn.Parameter(torch.ones(9))
        self.suv_scale = 0.75
        self.ffn_sub_norm = nn.Identity()
        self.ffn_sub_norm.eps = 1.0e-5
        self.act_fn = nn.SiLU()
        self.eval()


def bank(n):
    return tuple(torch.randn(*dims) for dims in ((n, 5), (n, 5), (5, n), (n,), (n,)))


class KeepTests(unittest.TestCase):
    def setUp(self):
        state = torch.random.fork_rng(devices=[])
        state.__enter__()
        self.addCleanup(state.__exit__, None, None, None)
        torch.manual_seed(4562)
        self.block = TiledMLP(Host(), *bank(3))
        self.xx = torch.randn(11, 4, 5)
        self.m = Merge(5)
        self.new = bank(6)

    def test_new_and_old(self):
        t = self.block
        x = self.xx
        original = [id(p) for p in t.parameters()]
        y = t(x)
        log = Activity()
        with append(t, self.new, self.m, owner=t) as proof:
            self.assertEqual(len(proof.retained), 9)
            self.assertTrue(proof.retained.all())
            with log.watch(self.m.earlier):
                out = t(x)
            self.assertEqual(log.report()["active"], 5)
            self.assertFalse(torch.equal(y, out))
            v = []
            for layer in (t.original, t):
                w, u, o, g, h = arrays(layer)
                a = nn.functional.silu(x @ w.T * (g * 0.75)) * (x @ u.T * (h * 0.75))
                v.append((a, o))
            hidden = torch.cat([a for a, _ in v], -1)
            normed = hidden * torch.rsqrt((hidden**2).sum(-1, keepdim=True) + 1.0e-5)
            torch.testing.assert_close(out, normed @ torch.cat([o for _, o in v], 1).T)
            with self.assertRaises(ValueError):
                with append(t, self.new, self.m):
                    pass
            with self.m.incoming.register_forward_hook(lambda m, a, z: z * 0.0):
                self.assertTrue(torch.equal(y, t(x)))
        self.assertEqual(original, [id(p) for p in t.parameters()])
        self.assertTrue(torch.equal(t(x), y))

    def test_clipping(self):
        a = torch.tensor([[-2.0, 0.5], [1.0, 0.0], [0.0, 0.0], [1.0, 1.0], [-50.0, 3.0]])
        b = torch.tensor([[1.0], [1.0], [1.0], [0.0], [1.0]])
        u = torch.tensor([[1.0, 0.0, 1.0], [0.0, 1.0, 0.0]])
        # p=-2, r=.5. s must be >= max(.5/.5,.75)+2.
        response = Concordance()(a, b, u)
        torch.testing.assert_close(response[:, 0], torch.tensor([3.0, 1.0, 1.0, 0.0, 8.0]))
        output = a @ u[:, :2].T + response @ u[:, 2:].T
        self.assertTrue(bool((output[:3, 0] >= 0.75).all()))
        self.assertTrue(bool((output[:3, 1].abs() <= 0.5 * output[:3, 0]).all()))
        with self.assertRaises(ValueError):
            Concordance(minimum=0.0)
        with self.assertRaises(ValueError):
            Concordance(max_bytes=8)(a, b, u)

    def test_earlier_activity_unchanged(self):
        x = self.xx.requires_grad_()
        t = self.block
        h = t.original
        ref = (
            nn.functional.silu(h.gate_proj(x) * (h.suv_gate * 0.75))
            * h.up_proj(x)
            * (h.suv_up * 0.75)
        )
        old = []
        merge = Merge(5, Concordance())
        with (
            append(t, self.new, merge),
            merge.earlier.register_forward_hook(lambda m, a, v: old.append(v)),
        ):
            y = t(x)
            torch.testing.assert_close(old[0], ref[..., -5:])
            y.square().sum().backward()
        self.assertTrue(torch.isfinite(x.grad).all())

    def test_drift(self):
        t = self.block
        prior = arrays(t.original)
        v = t(self.xx)
        with self.assertRaisesRegex(ValueError, "changed or no addition"):
            with append(t, self.new, self.m):
                with torch.no_grad():
                    t.original.down_proj.weight[0, 0] += 1.0
        self.assertTrue(all(a is b for a, b in zip(prior, arrays(t.original))))
        self.assertTrue(torch.equal(t(self.xx), v))
        with self.assertRaisesRegex(ValueError, "missing edge"):
            self.new[0][2].zero_()
            with append(t, self.new, self.m):
                pass
        self.assertTrue(all(a is b for a, b in zip(prior, arrays(t.original))))
        with self.assertRaises(ZeroDivisionError):
            with append(t, bank(4), self.m):
                raise ZeroDivisionError()
        self.assertTrue(torch.equal(t(self.xx), v))

    def test_silent_and_gradients(self):
        unit = Concordance()
        a = torch.tensor([[0.0, 0.0], [1.0, 0.0], [0.0, 0.0]], requires_grad=True)
        b = torch.tensor([[0.0], [1.0], [1.0]], requires_grad=True)
        w = torch.tensor([[1.0, 0.0, 1.0], [0.0, 1.0, 0.0]], requires_grad=True)
        unit(a, b, w).sum().backward()
        self.assertTrue(all(torch.isfinite(t.grad).all() for t in (a, b, w)))
