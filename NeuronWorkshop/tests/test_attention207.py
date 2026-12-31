import unittest
import torch
from neuronkit.attention import KeySweep, weighted_states


class Edits(unittest.TestCase):
    def test_large_removed_value(self):
        a = torch.zeros(1, 2)
        vals = torch.tensor([[1.0, -6.0], [1.0e20, -1.0e23]])
        for v in (vals, vals[None]):
            q = KeySweep(a, v)
            t = q.evaluate(torch.tensor([0]), torch.tensor([1]), score=torch.tensor([-torch.inf]))
            self.assertTrue(torch.equal(t.values, vals[:1].double()))
            t = q.evaluate(torch.tensor([0]), torch.tensor([1]), value=-vals[:1])
            self.assertEqual(float(t.values.abs().max()), 0.0)

    def test_direct(self):
        g = torch.Generator().manual_seed(48525)
        for share in (True, False):
            logits = torch.randn((15, 79), generator=g, dtype=torch.double)
            values = torch.randn((15, 79, 11), generator=g, dtype=torch.double)
            if share:
                values = values[0].expand_as(values)
            rows = torch.randint(15, (311,), generator=g)
            keys = torch.randint(78, (311,), generator=g)
            logits[:, -1] = -torch.inf
            logits[3, 3] = 1000.0
            scores = torch.randn(311, generator=g, dtype=torch.double) * 8.0
            q = torch.randn((311, 11), generator=g, dtype=torch.double) * 50.0
            p = KeySweep(logits, values[0] if share else values)
            torch.testing.assert_close(p.baseline, (values * logits.softmax(1)[:, :, None]).sum(1))
            for s, v in [
                (scores, q),
                (None, q),
                (scores, None),
                (torch.full_like(scores, -torch.inf), None),
            ]:
                result = p.evaluate(rows, keys, score=s, value=v)
                a = logits[rows].clone()
                b = values[rows].clone()
                ix = torch.arange(len(rows)), keys
                if s is not None:
                    a[ix] = s
                if v is not None:
                    b[ix] = v
                expected = a.softmax(1)
                torch.testing.assert_close(
                    result.values, (expected[:, :, None] * b).sum(1), atol=1.0e-11, rtol=1.0e-11
                )
                torch.testing.assert_close(
                    result.probability, expected[ix], atol=1.0e-13, rtol=1.0e-13
                )

    def test_dominant(self):
        logits = torch.tensor(
            [
                [30000.0, -20.0, -20.0, -torch.inf],
                [6.0, -torch.inf, -torch.inf, -torch.inf],
                [1.0e21, 1.0e21, 1.0e21, 1.0e21],
            ],
            dtype=torch.double,
        )
        value = torch.tensor([[30.0], [-10.0], [20.0], [0.0]])
        p = KeySweep(logits, value)
        one = torch.tensor([1])
        zero = torch.tensor([0])
        masked = torch.tensor([-torch.inf])
        k = p.evaluate(zero, zero, score=masked)
        self.assertAlmostEqual(float(k.values.item()), 5.0)
        self.assertEqual(
            float(p.evaluate(one, zero, score=torch.tensor([-1.0e34])).values.item()), 30.0
        )
        with self.assertRaises(ValueError):
            p.evaluate(one, zero, score=masked)
        with self.assertRaises(ValueError):
            p.evaluate(one, one, score=torch.tensor([100.0]))
        k = p.evaluate(torch.tensor([2]), zero, score=logits[2, :1])
        self.assertAlmostEqual(float(k.probability), 0.25)
        self.assertAlmostEqual(float(k.values), 10.0)

    def test_masks_and_versions(self):
        g = torch.Generator().manual_seed(328)
        a = torch.randn((5, 12), generator=g)
        x = torch.randn(5, 12, 8, generator=g)
        att = a.softmax(1)[:, :, None]
        with self.assertRaises(ValueError):
            weighted_states(x, att, last=torch.full((5,), 6))
        att[:, 7:] = 0
        att /= att.sum(1, keepdim=True)
        focus = weighted_states(x, att, last=torch.full((5,), 6))
        torch.testing.assert_close(
            focus[:, 0], (x.double() * att).sum(1), atol=1.0e-10, rtol=1.0e-10
        )
        with self.assertRaises(ValueError):
            KeySweep(a, x, max_bytes=4)
        bad = a.clone()
        bad[0] = -torch.inf
        with self.assertRaises(ValueError):
            KeySweep(bad, x)
        p = KeySweep(a, x)
        q = p.baseline
        x.zero_()
        a.zero_()
        self.assertTrue(torch.equal(q, p.baseline))
        p._values.zero_()
        with self.assertRaises(ValueError):
            p.evaluate(torch.tensor([1]), torch.tensor([2]), score=a[:1, 0])
