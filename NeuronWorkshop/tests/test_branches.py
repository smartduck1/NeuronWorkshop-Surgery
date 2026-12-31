import unittest
import torch
from torch import nn
from neuronkit.branches import capture


class TestBranches(unittest.TestCase):
    def make(self, mode=0):
        rng = torch.Generator().manual_seed(131)
        x = torch.randn(7, 5, 9, dtype=torch.double, generator=rng)
        a = nn.Linear(9, 13, dtype=torch.double).eval()
        with torch.no_grad():
            a.weight.copy_(torch.randn(13, 9, generator=rng))
            a.bias.copy_(torch.randn(13, generator=rng))
        rows = [1, 3, 5]
        stops = [0, 6]
        with torch.inference_mode(), capture(a, rows, stops=stops, group=mode) as log:
            y = torch.stack([a(z[:, None, :])[:, -1].argmax(-1) for z in x], dim=1)
            ended = torch.isin(y, torch.tensor(stops))
            y.masked_fill_(ended.cumsum(1) > ended.long(), 12)
        tape = log.close(y)
        return tape, a, x, y, rows, stops

    def test_truth(self):
        for g in (0, 4):
            f, a, x, y, rows, stops = self.make(g)
            self.assertTrue(f.verify(a))
            self.assertEqual(f.calibration()["changed"], 0)
            self.assertLess(f.calibration()["maximum"], 1.0e-13)
            self.assertEqual(f.calibration()["scored"], int(f.data["valid"].sum()))
            q = f.weight.unsqueeze(0).repeat(31, 1, 1)
            q[1:] += torch.randn(q[1:].shape, generator=torch.Generator().manual_seed(111)).double()
            z = f.scan(q)
            self.assertEqual(z.counts()["candidates"], 31)
            self.assertEqual(z.batch_step[0], -1)
            for j, w in enumerate(q):
                full = a.weight.detach().clone()
                full[rows] = w
                check = nn.functional.linear(x, full, a.bias).argmax(-1).T
                forks = []
                for i in range(len(y)):
                    at = -1
                    for t, r in enumerate(y[i].tolist()):
                        if int(check[i, t]) != r:
                            at = t
                            forks.append(at)
                            self.assertEqual(int(z.before[j, i]), r)
                            self.assertEqual(int(z.after[j, i]), int(check[i, t]))
                            break
                        if r in stops:
                            break
                    self.assertEqual(int(z.step[j, i]), at)
                self.assertEqual(int(z.batch_step[j]), min(forks, default=-1))
            with torch.no_grad():
                a.weight[-1].neg_()
            with self.assertRaises(ValueError):
                f.verify(a)
            f.data["observed"].add_(1.0)
            with self.assertRaises(ValueError):
                f.scan(q)

    def test_two_dimensional_and_tie(self):
        a = nn.Linear(2, 4, bias=False).eval()
        with torch.no_grad():
            a.weight.zero_()
        with capture(a, [0, 1], stops=[2, 3]) as log:
            y = a(torch.ones(1, 2)).argmax(-1)[:, None]
        s = log.close(y)
        z = s.scan(torch.stack([s.weight, s.weight - 1.0]))
        self.assertEqual(z.step.tolist(), [[-1], [0]])
        self.assertEqual(z.after.tolist(), [[-1], [2]])
        self.assertEqual(z.uncertain[0, 0], 0)
        with self.assertRaises(ValueError):
            s.scan(s.weight[None], max_bytes=1)
        with self.assertRaises(ValueError):
            log.close(y)

    def test_bad(self):
        a = nn.Linear(3, 5).eval()
        with capture(a, [1], stops=[2]) as log:
            actual = a(torch.ones(2, 3)).argmax(-1)
        with self.assertRaises(ValueError):
            log.close(((actual + 1) % 5)[:, None])
        for rows in ([1, 1], [2, 1], [0, 1, 2, 3, 4]):
            with self.assertRaises(ValueError):
                with capture(a, rows, stops=[2]):
                    pass
        with self.assertRaises(ValueError):
            with capture(a, [1], stops=[2], max_bytes=100):
                a(torch.ones(1, 3))
        self.assertFalse(a._forward_hooks)

    def test_token_scale(self):
        class Scaled(nn.Linear):
            logit_scale_factor = 2.0

            def forward(self, x):
                return super().forward(x).float() * (self.logit_scale * self.logit_scale_factor)

        a = Scaled(3, 4, bias=False).eval()
        a.register_buffer("logit_scale", torch.tensor([1.0, -1.0, 2.0, 4.0]))
        with capture(a, [0, 1], stops=[2], token_scale=True) as log:
            y = a(torch.ones(4, 3)).argmax(-1)[:, None]
        t = log.close(y)
        self.assertTrue(t.verify(a, token_scale=True))
        self.assertEqual(t.calibration()["changed"], 0)
