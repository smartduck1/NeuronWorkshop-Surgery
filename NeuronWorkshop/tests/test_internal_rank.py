import unittest
import torch
from neuronkit.active_rank import repair
from neuronkit.relay import transport
from neuronkit.ranking import gaps


class InternalRank(unittest.TestCase):
    def test_chain_autograd(self):
        g = torch.Generator().manual_seed(139)

        def rand(*s):
            return torch.randn(*s, generator=g, dtype=torch.double)

        x, z, rate, a, b, drive, current = (
            rand(7, 17),
            rand(7, 17),
            rand(17),
            rand(17, 5),
            rand(17, 3),
            rand(7, 3),
            rand(7, 3),
        )

        def unit(x):
            return x / torch.sqrt(x.square().sum() + 0.53)

        for wide in (False, True):
            power = current.square().sum(1) + 1.0
            act = current if wide else None
            signal = (z + current @ b.T) / (power[:, None] + 0.32).sqrt() if wide else z
            J = transport(
                x,
                signal,
                rate,
                a,
                b,
                activation=act,
                power=power if wide else None,
                gate=drive,
                eps=0.53,
                mid_eps=0.32,
                chunk=3,
            )
            for i in range(7):

                def f(w):
                    e = w * drive[i]
                    if wide:
                        q = current[i] + e
                        h = (z[i] + b @ q) / torch.sqrt(q.square().sum() + 1.32)
                    else:
                        h = z[i] + b @ e
                    return unit(x[i] + rate * (unit(h) - x[i])) @ a

                ref = torch.autograd.functional.jacobian(f, torch.zeros(3, dtype=torch.double))
                torch.testing.assert_close(J[i], ref, rtol=1.0e-11, atol=1.0e-12)

    def test_rank_one_either_mapping(self):
        x = torch.tensor([[2.0, 1.0]])
        w = torch.zeros(1, 2, dtype=torch.double)
        y = torch.tensor([1])
        p = torch.tensor([[-2.0], [3.0]])
        for t in (p, p[None]):
            res = repair(x, w, y, 3.0, scale=torch.tensor([1.0, 2.0]), transport=t, clearance=0.01)
            torch.testing.assert_close(res.weight, 3.01 / 8 * x.double() / 5)
            self.assertTrue(res.report["internal"])
            self.assertEqual(res.report["channels"], 1)
            away = repair(
                x,
                w,
                y,
                1.0,
                scale=torch.tensor([1.0, 2.0]),
                transport=t,
                minimum=2.0,
                clearance=0.01,
            )
            torch.testing.assert_close(away.weight, 2.01 / 6 * x.double() / 5)

    def test_batched_rank(self):
        g = torch.Generator().manual_seed(138)

        def r(*s):
            return torch.randn(*s, dtype=torch.double, generator=g)

        x, w, b, init, scale = r(12, 25), r(4, 25), r(12, 3, 4), r(12, 3), r(3)
        y = torch.arange(12) % 3
        base = w.clone()
        answer = repair(x, w, y, 0.2, transport=b, initial=init, scale=scale, clearance=0.01)
        self.assertIsNotNone(answer.weight)
        z = init + torch.einsum("ncj,nj->nc", b, x @ (answer.weight - w).T) * scale
        self.assertGreaterEqual(float(gaps(z, y).min()), 0.2)
        self.assertTrue(torch.equal(w, base))

    def test_limits(self):
        x = torch.eye(3)
        y = torch.arange(3)
        for u in (x[:1], x[:, 1:], x.long(), x[None], x * float("nan")):
            with self.assertRaises(ValueError):
                repair(x, x, y, 1.0, transport=u)
        for extras in (
            dict(power=x),
            dict(mid_eps=-1),
            dict(gate=x[:1]),
            dict(max_bytes=23),
            dict(activation=x),
            dict(activation=x, power=torch.zeros(3)),
        ):
            with self.assertRaises(ValueError):
                transport(x, x, x[0], x, x, **extras)
