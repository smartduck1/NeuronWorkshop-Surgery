import unittest
import torch
from neuronkit.contraction import Bounded
from neuronkit.forks import Fork, Revising
from neuronkit.recall_panel import prompts, protocol
from neuronkit.chord import Chord
from neuronkit.optic import Lens
from neuronkit.photorelay import Contrast


def sample():
    eye = torch.eye(4)
    left = torch.stack(
        [eye.roll(1, 0), eye.roll(-1, 0), eye.new_zeros(4, 4), eye * torch.tensor([1, 0, 0, 1])]
    )
    return Bounded(left, torch.ones(4, 1, 1))


class ForkTests(unittest.TestCase):
    def test_undo_survives_shared_updates(self):
        op = Fork(sample(), (2, 3))
        x = torch.arange(36.0).reshape(1, 9, 4, 1)
        e = torch.zeros(1, 9, 1)
        e[:, 0] = 1
        act = torch.zeros(1, 9, 4)
        act[:, 1, 0] = 1
        act[:, 2, 2] = 1
        act[:, 3, 0] = 1
        act[:, 6, 1] = 1
        req = torch.zeros_like(e)
        req[:, [1, 5, 7]] = 1
        frames, used, prior = op(x, e, act, req)
        self.assertEqual(used.nonzero().tolist(), [[0, 5, 0]])
        self.assertFalse(frames[:, 2:5].any())
        for i, steps in [(0, 0), (1, 1), (5, 2), (6, 1), (7, 1), (8, 1)]:
            self.assertTrue(torch.equal(frames[:, i], x[:, 0].roll(steps, 1)))
        self.assertEqual(prior[0, 0, -1], 0.0)

    def test_latest_only_and_fresh_inputs(self):
        m = Fork(sample(), [2, 3])
        x = torch.arange(48.0).reshape(2, 6, 4, 1) + 1.0
        e = torch.zeros(2, 6, 1)
        e[:, 0] = 1
        e[0, 3] = 1
        a = torch.zeros(2, 6, 4)
        a[:, 1, 3] = 1
        a[:, 2, 2] = 1
        q = torch.zeros_like(e)
        q[:, [2, 4]] = 1
        z, u, _ = m(x, e, a, q)
        self.assertEqual(u.nonzero().tolist(), [[1, 4, 0]])
        self.assertTrue(torch.equal(z[0, -1], x[0, 3]))
        self.assertTrue(torch.equal(z[1, -1], z[1, 1]))
        self.assertFalse(torch.equal(z[1, -1], x[1, 0]))

    def test_interchange(self):
        m = Fork(sample(), [2, 3])
        x = torch.arange(32.0).reshape(2, 4, 4, 1)
        e = torch.zeros(2, 4, 1)
        e[:, 0] = 1
        a = torch.zeros(2, 4, 4)
        a[:, 1, 2] = 1
        a[:, 2, 0] = 1
        v = torch.zeros_like(e)
        v[:, 3] = 1
        _, _, c = m(x[:, :3], e[:, :3], a[:, :3], v[:, :3])

        def final():
            return m(x[:, 3:], e[:, 3:], a[:, 3:], v[:, 3:], prior=c)[0]

        original = final()
        with m.alternative.register_forward_hook(lambda mod, args, value: value.flip(0)):
            swapped = final()
        self.assertTrue(torch.equal(original.flip(0), swapped))
        self.assertTrue(torch.equal(original, final()))
        self.assertFalse(torch.equal(original, swapped))

    def test_streaming(self):
        g = torch.Generator().manual_seed(83566)
        r = lambda *s: torch.rand(*s, generator=g)
        op = Fork(sample(), [2, 3])
        args = r(7, 29, 4, 1), r(7, 29, 1), r(7, 29, 4), r(7, 29, 1)
        z, u, p = op(*args)
        self.assertTrue(torch.isfinite(z).all())
        y = []
        f = []
        memo = None
        for i, j in [(0, 2), (2, 11), (11, 23), (23, 29)]:
            seq, use, memo = op(*(a[:, i:j] for a in args), prior=memo)
            y.append(seq)
            f.append(use)
        for a, b in [(torch.cat(y, 1), z), (torch.cat(f, 1), u), (memo, p)]:
            torch.testing.assert_close(a, b)
        for bad in [[], [True], [0, 0], [-1], [4]]:
            with self.assertRaises(ValueError):
                Fork(sample(), bad)
        with self.assertRaises(ValueError):
            op(*args, prior=memo[:, :, 1:])
        with self.assertRaises(ValueError):
            op(*args, max_bytes=1)

    def test_projection_and_silence(self):
        g = torch.Generator().manual_seed(7836)
        sensor = Lens(torch.ones(1, 1, 1, 1), torch.zeros(1), torch.ones(1, 1))
        motor = Chord(
            torch.eye(6), torch.tensor([[0.0, 1.0]]).repeat(6, 1), [[(k, 0)] for k in range(4)]
        )
        judge = Chord(torch.eye(6), torch.tensor([[0.0, 1.0]]).repeat(6, 1), [[(4, 1), (5, 0)]])
        op = Revising(
            sensor,
            sample(),
            Contrast(torch.eye(4)),
            motor,
            torch.ones(2),
            torch.tensor([0.5, 0.9, 1.0]),
            judge,
            (2, 3),
            skip_idle=True,
        )
        n, t = 4, 9
        x = torch.zeros(n, t, 6)
        signals = torch.zeros_like(x)
        y = torch.rand(n, t, 4, generator=g)
        signals[:, 2, 2] = 1
        signals[:, 3, 1] = 1
        signals[:, 5, 4] = 1
        signals[:, 6, 5] = 1
        dormant, rest = op(x, signals, y)
        self.assertTrue(torch.equal(dormant, y))
        self.assertFalse(rest.any())
        x[:, 1] = op.encode(torch.eye(4).reshape(4, 1, 2, 2))
        out, end = op(x, signals, y)
        self.assertTrue(torch.equal(out[:, 6], out[:, 1].roll(-1, 1)))
        self.assertFalse(torch.equal(out[:, 6], y[:, 6]))
        self.assertEqual(end.size(-1), 16)
        saved = None
        h = []
        for j in range(t):
            a, saved = op(x[:, j : j + 1], signals[:, j : j + 1], y[:, j : j + 1], prior=saved)
            h.append(a)
        torch.testing.assert_close(torch.cat(h, 1), out)
        torch.testing.assert_close(saved, end)
        self.assertEqual(sum(k.endswith("left") for k in op.state_dict()), 1)
        with self.assertRaises(ValueError):
            op(x, signals, y, prior=end.expand(n, 2, -1))

    def test_pairs(self):
        self.assertEqual(len(protocol()), 12)
        for x, y in zip(*[iter(prompts("fit", sequence="turn"))] * 2, strict=True):
            self.assertTrue(x["text"].startswith(x["prefix"]))
            self.assertTrue(y["text"].startswith(x["prefix"]))
            self.assertEqual(x["turns"], y["turns"])
            self.assertNotEqual(x["cancel"], y["cancel"])
