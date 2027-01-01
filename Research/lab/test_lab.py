"""CPU sanity checks, independent of the text archive."""

import unittest

import torch
from bench import Net, init_cpu
from growth import restrict, widen
from precision import MIX, pack, quantize, unpack
from votes import reaction_loss
from zone import ActiveZone


class LabTests(unittest.TestCase):
    def setUp(self):
        init_cpu()
        torch.manual_seed(3)
        self.model = Net()
        self.x = torch.randint(128, (64, 16))
        self.prev = torch.zeros(4, 16)
        self.curr = torch.randn(4, 16)
        self.ids = torch.arange(4)
        self.votes = torch.tensor([-1, 1, 0, 1])

    def test_widen_preserves(self):
        a = widen(self.model, 17, "split")
        self.assertEqual(a.b.in_features, 320)
        self.assertTrue(
            torch.allclose(a(self.x), self.model(self.x), atol=2e-6, rtol=2e-6)
        )
        self.assertTrue((a.b.weight[:, 256:].abs().sum(0) > 0).all())
        b = widen(self.model, 17, "disrupt")
        self.assertGreater(
            float((b(self.x) - self.model(self.x)).detach().abs().max()), 0.01
        )

    def test_frozen_coordinates(self):
        m = widen(self.model, 3, "split")
        state = {k: v.clone() for k, v in m.state_dict().items()}
        opt = torch.optim.Adam(m.parameters(), lr=0.001)
        m(self.x).square().mean().backward()
        restrict(m)
        opt.step()
        for key, old in state.items():
            new = m.state_dict()[key]
            if key.startswith("a."):
                self.assertTrue(torch.equal(new[:256], old[:256]))
            elif key == "b.weight":
                self.assertTrue(torch.equal(new[:, :256], old[:, :256]))
                self.assertFalse(torch.equal(new[:, 256:], old[:, 256:]))
            else:
                self.assertTrue(torch.equal(new, old))

    def test_packing_and_damage(self):
        for bits, size in ((MIX, 28293), (4, 61989)):
            raw = pack(self.model, bits)
            self.assertEqual(len(raw), size)
            actual = unpack(raw)
            for a, b in [(actual.a, self.model.a), (actual.b, self.model.b)]:
                self.assertTrue(torch.equal(a.weight, quantize(b.weight, bits)[0]))
                self.assertTrue(torch.equal(a.bias, b.bias))
            with self.assertRaises(ValueError):
                unpack(raw[:42] + bytes([raw[42] ^ 1]) + raw[43:])
            with self.assertRaises(ValueError):
                unpack(raw[:-1])

    def test_feedback_credit_and_undo(self):
        original = torch.randn(16, 4).T
        z = ActiveZone(original, k=6, seed=101, rescue=3)
        for _ in range(3):
            old = z.update(self.prev, self.curr, self.ids, self.votes)
        before = z._snapshot()
        record = z.update(self.prev, self.curr, self.ids, self.votes)
        after = z._snapshot()
        self.assertEqual(record["rescued"], 3)
        self.assertFalse(z.undo_if_current(old["revision"]))
        self.assertTrue(z.undo_if_current(record["revision"]))
        self.assertFalse(z.undo_if_current(record["revision"]))
        self.assertTrue(
            all(
                torch.equal(a, b)
                for a, b in zip(z._snapshot()[:4], before[:4], strict=True)
            )
        )
        self.assertEqual(z.rounds, 3)
        z.update(self.prev, self.curr, self.ids, self.votes)
        self.assertTrue(
            all(
                torch.equal(a, b)
                for a, b in zip(z._snapshot()[:4], after[:4], strict=True)
            )
        )
        self.assertLessEqual((z.weight - original).abs().max().item(), 0.040001)

    def test_silent_and_heat(self):
        w = -torch.ones(4, 16)
        z = ActiveZone(w, k=12)
        for _ in range(40):
            z.update(self.prev, self.curr, self.ids, torch.zeros_like(self.votes))
        self.assertTrue(torch.equal(z.weight, w))
        self.assertGreaterEqual(float(z.heat.min()), 1.0)
        self.assertLess(float(z.heat.max()), 41.0)
        with self.assertRaises(ValueError):
            z.update(self.prev, self.curr, self.ids, self.votes * 2)
        self.assertEqual(z.rounds, 40)
        with self.assertRaises(ValueError):
            z.update(self.prev, self.curr * float("nan"), self.ids, self.votes)

    def test_vote_gradient(self):
        a = torch.zeros(4, 4, requires_grad=True)
        reaction_loss(a, self.ids, self.votes).backward()
        self.assertGreater(a.grad[0, 0], 0)
        self.assertLess(a.grad[1, 1], 0)
        self.assertEqual(int(a.grad[2].count_nonzero()), 0)
        self.assertTrue(torch.isfinite(a.grad).all())


if __name__ == "__main__":
    unittest.main()
