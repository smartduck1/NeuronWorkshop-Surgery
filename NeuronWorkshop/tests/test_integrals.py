import unittest
import torch
from neuronkit.bilateral import Transition
from neuronkit.continuity import calibrate, learn, Fidelity, Tracked, Portrayal
from neuronkit.motion_check import Consistent
from neuronkit.integrals import compile_fixed
from neuronkit.continuity_law import Laws


def maps(p=5, q=3):
    l = torch.stack([torch.eye(p).roll(j, 0) for j in (1, -1)])
    r = torch.eye(q).repeat(2, 1, 1)
    return Transition(l, r)


class Cycles(unittest.TestCase):
    def test_sign(self):
        b = maps()
        link = compile_fixed(Transition(-b.left, -b.right))
        self.assertTrue(
            all(
                r["period"] == 5 and r["terms"] == 1 and r["estimated_rank"] == 3
                for r in link.diagnostics
            )
        )
        raw = torch.randn(18, 5, 3)
        slots = torch.arange(18) % 2
        a, d = link.projection.split(raw, slots)
        torch.testing.assert_close(a, raw.mean(1, keepdim=True).expand_as(raw))
        torch.testing.assert_close(a + d, raw)
        torch.testing.assert_close(link.projection(a, slots), a)
        self.assertLess(abs(float((a * d).sum())), 0.0001)
        moved = b.left[slots] @ raw @ b.right[slots]
        torch.testing.assert_close(link.projection(moved - raw, slots), torch.zeros_like(raw))

    def test_mixed(self):
        a = torch.eye(4).roll(1, 0)
        b = torch.eye(6).roll(-1, 0)
        ordered = Transition(a[None], b[None])
        result = compile_fixed(ordered, storage=torch.float64)
        self.assertEqual(result.diagnostics[0]["period"], 12)
        self.assertEqual(result.diagnostics[0]["estimated_rank"], 2)
        self.assertEqual(result.diagnostics[0]["terms"], 2)
        batch = torch.randn(25, 4, 6, dtype=torch.double)
        matrix = ordered.dense().double()[0]
        oracle = sum(torch.linalg.matrix_power(matrix, k) for k in range(12)) / 12.0
        z = result.projection(batch, torch.zeros(len(batch), dtype=torch.long)).flatten(1)
        torch.testing.assert_close(z, batch.flatten(1) @ oracle.T)
        zero = compile_fixed(
            Transition(a[None] * 0.0 + torch.eye(4)[None], -torch.eye(6)[None]),
            storage=torch.float64,
        )
        z = zero.projection(batch, torch.zeros(len(batch), dtype=torch.long))
        self.assertLess(float(z.abs().max()), 1.0e-12)

    def test_dense_basis(self):
        g = torch.Generator().manual_seed(28471)
        b = maps(7, 4)
        u = torch.linalg.qr(torch.randn((7, 7), generator=g)).Q
        v = torch.linalg.qr(torch.randn((4, 4), generator=g)).Q
        left = u @ b.left @ u.T
        right = v @ b.right @ v.T
        module = compile_fixed(Transition(left, right)).projection
        r = torch.randn(17, 7, 4, generator=g)
        j = torch.arange(len(r)) % 2
        z = module(r, j)
        torch.testing.assert_close(left[j] @ z @ right[j], z, rtol=2.0e-5, atol=1.0e-5)

    def test_errors(self):
        for options in [
            dict(max_bytes=500),
            dict(period=2),
            dict(tolerance=0.9),
            dict(relative=float("nan")),
        ]:
            with self.assertRaises(ValueError):
                compile_fixed(maps(), **options)
        q = compile_fixed(maps()).projection
        with self.assertRaises(ValueError):
            q(torch.randn(1, 5, 3), torch.tensor([-1]))
        with self.assertRaises(ValueError):
            q(torch.randn(1, 5, 3), torch.tensor([0]), max_bytes=5)


class Continuity(unittest.TestCase):
    def setup_case(self):
        g = torch.Generator().manual_seed(619)
        x = torch.randn((180, 5, 3), generator=g)
        other = torch.randn(x.shape, generator=g)
        jitter = torch.randn(x.shape, generator=g) * 0.025
        case = torch.arange(len(x))
        slot = case % 2
        bank = maps()
        correct = case % 4 < 2
        y = bank.left[slot] @ torch.where(correct[:, None, None], x, other) + jitter
        unit = Consistent(bank)
        rep = calibrate(x[:128], jitter[:128])
        return bank, x, y, slot, unit, correct, rep

    def test_learn_and_reject(self):
        bank, x, y, j, m, labels, rep = self.setup_case()
        for f in [rep, Laws(rep.metrics, compile_fixed(bank).projection)]:
            fixtures = f(x, y, j, motion=m)
            self.assertEqual(fixtures.shape, (len(x), f.width))
            before = torch.get_rng_state()
            r = learn(f, fixtures[:128], labels[:128], batch=64, steps=101, seed=9121).reader
            self.assertTrue(torch.equal(before, torch.get_rng_state()))
            vals = r(x, y, j, motion=m)[:, 0]
            self.assertGreaterEqual(int(((vals[128:] > 0.5) == labels[128:]).sum()), 50)
            self.assertTrue(all(not p.requires_grad for p in r.buffers()))
            guard = Tracked(bank, r)
            out = guard(x, y)
            self.assertEqual(out.shape, x.shape)
            with r.evidence.register_forward_hook(lambda mod, args, z: z * 0.0 - 100.0):
                self.assertTrue(torch.equal(guard(x, y), y))
            with guard.identified.register_forward_hook(lambda mod, args, z: z * 0.0):
                self.assertTrue(torch.equal(guard(x, y), y))

    def test_aliasing_and_stability(self):
        bank, x, y, j, m, labels, rep = self.setup_case()
        z = torch.zeros_like(x)
        f = Laws(rep.metrics, compile_fixed(bank).projection)
        self.assertTrue(torch.isfinite(f(z, z, j, motion=m)).all())
        features = f(x, y, j, motion=m)
        r = learn(f, features, labels, steps=11, seed=1531).reader
        copy = learn(f, features, labels, steps=11, seed=1531).reader
        out = copy.score(features)
        self.assertTrue(torch.equal(r.score(features), out))
        for key in ("center", "scale", "hidden", "bias", "read", "offset", "band"):
            self.assertTrue(torch.equal(getattr(r, key), getattr(copy, key)))
        with self.assertRaises(ValueError):
            Fidelity(f, r.center, r.scale * 0, r.hidden, r.bias, r.read, r.offset, r.band)
        with self.assertRaises(ValueError):
            learn(f, features, labels & False)
        with self.assertRaises(ValueError):
            learn(f, features, labels, steps=0)
        with self.assertRaises(ValueError):
            learn(f, features, labels, max_bytes=100)
        with self.assertRaises(ValueError):
            calibrate(z, y)
        with self.assertRaises(ValueError):
            Portrayal(torch.randn(1, 5, 2))


if __name__ == "__main__":
    unittest.main()
