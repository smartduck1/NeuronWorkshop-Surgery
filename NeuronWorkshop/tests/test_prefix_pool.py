import unittest
import torch
from neuronkit.prefix_pool import History, pool, response


class TestPrefixPooling(unittest.TestCase):
    def test_dense_causal_reference(self):
        g = torch.Generator().manual_seed(371)
        t = 41
        score = torch.rand(7, t, 4, dtype=torch.double, generator=g) * 500 - 250
        score[0].fill_(-250)
        v = torch.randn(7, t, 4, 2, dtype=torch.double, generator=g)
        result = pool(score, v)
        logits = score[:, None].expand(-1, t, -1, -1)
        a = logits
        mask = torch.ones(t, t, dtype=torch.bool).triu(1)[None, :, :, None]
        p = a.masked_fill(mask, -torch.inf).softmax(2)
        torch.testing.assert_close(result.peak, p.amax(2), rtol=2e-14, atol=2e-14)
        torch.testing.assert_close(
            result.value, (p[..., None] * v[:, None]).sum(2), rtol=2e-14, atol=2e-14
        )
        history = None
        values = []
        for a, b in [(0, 1), (1, 9), (9, 26), (26, 41)]:
            parts = pool(score[:, a:b], v[:, a:b], history=history)
            history = parts.end
            values.append(parts.value)
        torch.testing.assert_close(torch.cat(values, 1), result.value, rtol=2e-14, atol=2e-14)
        self.assertEqual(tuple(history.sums.shape), (7, 4, 2))

    def test_projection_no_lookahead(self):
        g = torch.Generator().manual_seed(384)
        r = torch.randn(2, 71, 7, generator=g)
        p = response(r, 34.0)
        front = response(r[:, :54], 34.0)
        torch.testing.assert_close(p.value[:, :54], front.value)
        z = r.clone()
        z[:, 54:] *= -5
        torch.testing.assert_close(p.value[:, :54], response(z, 34.0).value[:, :54])
        last = response(r[:, 54:], 34.0, history=front.end)
        torch.testing.assert_close(p.value[:, 54:], last.value)
        torch.testing.assert_close(p.peak[:, 54:], last.peak)

    def test_input_checks(self):
        s = torch.ones(4, 8, 3)
        v = torch.ones(4, 8, 3, 5)
        r = pool(s, v)
        with self.assertRaises(ValueError):
            pool(s * 251, v)
        with self.assertRaises(ValueError):
            pool(s, v, max_bytes=100)
        with self.assertRaises(ValueError):
            pool(s[1:], v[1:], history=r.end)
        bad = History(r.end.maximum, r.end.mass * 0, r.end.sums)
        with self.assertRaises(ValueError):
            pool(s, v, history=bad)
        with self.assertRaises(ValueError):
            pool(s[:, :0], v[:, :0])
        with self.assertRaises(ValueError):
            response(torch.zeros_like(s), 3.0)
        with self.assertRaises(ValueError):
            response(v, 0.0)
        with self.assertRaises(ValueError):
            response(s[..., :2], 20)
