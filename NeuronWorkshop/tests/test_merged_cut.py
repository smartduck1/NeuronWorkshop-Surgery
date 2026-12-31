import unittest
import torch
from torch import nn
from neuronkit.coexist import append, Merge, Concordance
from neuronkit.tiles import TiledMLP
from neuronkit.merged_cut import capture


class Core(nn.Module):
    def __init__(self):
        super().__init__()
        self.gate_proj = nn.Linear(5, 7, bias=False)
        self.up_proj = nn.Linear(5, 7, bias=False)
        self.down_proj = nn.Linear(7, 5, bias=False)
        self.suv_gate = nn.Parameter(torch.ones(7))
        self.suv_up = nn.Parameter(torch.ones(7))
        self.suv_scale = 1.0
        self.ffn_sub_norm = nn.Identity()
        self.ffn_sub_norm.eps = 1.0e-6
        self.act_fn = nn.SiLU()
        self.eval()


def bank(m):
    return tuple(torch.randn(*dims) for dims in ((m, 5), (m, 5), (5, m), (m,), (m,)))


class MergedCutTests(unittest.TestCase):
    def setUp(self):
        state = torch.random.fork_rng(devices=[])
        state.__enter__()
        self.addCleanup(state.__exit__, None, None, None)
        torch.manual_seed(1715)
        self.t = TiledMLP(Core(), *bank(3))
        self.m = Merge(3)
        self.p = bank(7)
        self.x = torch.randn(8, 4, 5)

    def test_direct(self):
        with append(self.t, self.p, self.m):
            with capture(self.t, "trial") as rows:
                ref = self.t(self.x)
                tail = self.t(self.x[:1])
            self.assertEqual(len(rows), 2)
            self.assertTrue(torch.equal(rows[0].play(self.t, "trial"), ref))
            self.assertTrue(torch.equal(rows[1].play(self.t, "trial"), tail))
            base_policy = Merge(3, Concordance())
            any_policy = rows[0].play(self.t, "trial", merge=base_policy)
            # The adaptive policy may validly prefer a multiplier of one.
            # Also exercise a policy whose minimum forces a real edit.
            mod = Merge(3, Concordance(minimum=1.5))
            alt = rows[0].play(self.t, "trial", merge=mod)
            self.assertFalse(torch.equal(alt, ref))
        with append(self.t, self.p, base_policy):
            self.assertTrue(torch.equal(any_policy, self.t(self.x)))
        with append(self.t, self.p, mod):
            self.assertTrue(torch.equal(alt, self.t(self.x)))

    def test_nonmutating(self):
        with append(self.t, self.p, self.m):
            with torch.inference_mode(), capture(self.t, "key") as rows:
                self.t(self.x)
            with self.assertRaises(ValueError):
                rows[0].play(self.t, "another")
            with self.assertRaises(ValueError):
                rows[0].play(self.t, "key", max_bytes=1)
            rows[0].earlier.add_(1.0)
            with self.assertRaises(ValueError):
                rows[0].play(self.t, "key")
        self.assertFalse(self.t._forward_hooks)
        self.assertFalse(self.t._forward_pre_hooks)

    def test_no_space(self):
        with append(self.t, self.p, self.m):
            with self.assertRaises(ValueError):
                with capture(self.t, "key", max_bytes=5):
                    self.t(self.x)
        self.assertFalse(self.t._forward_hooks)
        self.assertFalse(self.t._forward_pre_hooks)
