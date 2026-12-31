import unittest
import torch

from neuronkit.expression import Computation
from neuronkit.prototypes import compile_bank, Bank


GLYPHS = "0123456789+-*() |]!?"


def hidden(lines):
    n = max(map(len, lines))
    return torch.eye(len(GLYPHS))[
        torch.tensor([[GLYPHS.index(c) for c in s.ljust(n, "!")] for s in lines])
    ]


def mock(**kw):
    return Computation(compile_bank(torch.eye(len(GLYPHS)), [[i] for i in range(18)])[0], **kw)


class PrototypeTests(unittest.TestCase):
    def test_round_trip(self):
        x = torch.eye(7)
        m, report = compile_bank(x, [[0, 1], [3, 5, 6]], chunk=2)
        q = Bank.restore(m.payload())
        self.assertEqual(report["dark"], 2)
        want = torch.tensor([[1, 0], [1, 0], [0, 0], [0, 1], [0, 0], [0, 1], [0, 1]]).float()
        torch.testing.assert_close(m(x), want)
        torch.testing.assert_close(q(x * 3), want)
        torch.testing.assert_close(q(torch.zeros_like(x)), torch.zeros_like(want))

    def test_rejects_collision(self):
        x = torch.eye(7)
        x[5] = x[0]
        with self.assertRaises(ValueError):
            compile_bank(x, [[0], [3, 6]])
        with self.assertRaises(ValueError):
            compile_bank(x, [[0], [5]])
        m, _ = compile_bank(x, [[0, 5], [3, 6]])
        self.assertEqual(m(x)[5, 0], 1.0)
        with self.assertRaises(ValueError):
            compile_bank(x, [[0], [0]])
        with self.assertRaises(ValueError):
            compile_bank(x, [[1], [3, 6]], max_bytes=30)
        with self.assertRaises(ValueError):
            compile_bank(x, [[1], [7]])
        with self.assertRaises(ValueError):
            m(x[..., :4])


class ExpressionTests(unittest.TestCase):
    def test_bind(self):
        eqs = [
            ("!?99+1?", 100),
            ("?! 56 - 76 !", -20),
            ("23 * 12", 276),
            ("(999+999)*999", 1996002),
            (" ( 16-23 ) * 0", 0),
            ("(11-302]19", -5529),
        ]
        samples = [q + "|" + "7" * 9 for q, _ in eqs]
        x = hidden(samples)
        activity, tail = mock()(x)
        h = activity.features
        want = torch.zeros_like(h)
        for i, (q, v) in enumerate(eqs):
            for j, c in enumerate(str(v) + "!"):
                want[i, len(q) + j, "0123456789-!".index(c)] = 1.0
        torch.testing.assert_close(h, want)
        self.assertEqual(tail.shape, (len(eqs), x.size(1), 18))

    def test_abstains(self):
        lines = [
            "14",
            "!",
            "2-",
            "4 / 2",
            "-12+2",
            "4*3!2",
            "9999+1",
            "23 + 45 - 7",
            "1+2*3",
            "(5*1)*2",
            "(1+2*3",
            "(1+2*3)",
            "15 - 3 4",
            "1 + 2 + 3",
            "4*5*3",
            "1 * (4+2)",
            "1.2+3",
            "(12 3)*7",
            "2++3",
            "(7-5)*12+4",
            "(4+2)",
        ]
        lines = [v.replace("/", "?").replace(".", "!") + "|777" for v in lines]
        x = hidden(lines)
        self.assertFalse(mock()(x)[0].features.any())
        with self.assertRaises(ValueError):
            mock(max_steps=3)(x)
        with self.assertRaises(ValueError):
            mock(max_elements=20)(x)

    def test_stream_chunks(self):
        x = hidden(["(312-5)*4|3378", "? 7+5 |128?!"])
        m = mock()
        expected = m(x)[0].features
        past = None
        outputs = []
        for v in x.split(3, dim=1):
            out, past = m(v, past)
            self.assertFalse(past.requires_grad)
            outputs.append(out.features)
        torch.testing.assert_close(torch.cat(outputs, 1), expected)
        with self.assertRaises(ValueError):
            m(x, past[:1])
        alt = x.clone()
        alt[:, 11:] = 0.0
        torch.testing.assert_close(m(alt)[0].features[:, :11], expected[:, :11])
        # At most one answer episode. No silent reset at a second cue.
        extended = m(hidden(["2+2|4|4"]))[0]
        self.assertFalse(extended.features[:, 5:].any())

    def test_stream_compact(self):
        torch.manual_seed(3)
        m = mock()
        x = hidden(["(980-7)*9 |77777777", "41*23 |96209", "999-999 | 0"])
        full = m(x)[0]
        for size in (1, 2, 5, 11, 30):
            y = []
            tail = None
            total = []
            for chunk in x.split(size, 1):
                q, tail = m.chunk(chunk, binding="test", previous=tail)
                y.append(q.features)
                total.append(tail.size)
            self.assertEqual(min(total), max(total))
            self.assertEqual(tail.length, x.size(1))
            tail.validate(binding="test", batch=len(x))
            torch.testing.assert_close(torch.cat(y, 1), full.features, rtol=0, atol=0)
        _, cache = m.chunk(x[:, :5], binding="task")
        order = torch.tensor([1, 0, 2, 2])
        a, end = m.chunk(x[order, 5:], binding="task", previous=cache.select(order))
        torch.testing.assert_close(a.features, full.features[order, 5:])
        with self.assertRaises(ValueError):
            m.chunk(x, binding="bad", previous=cache)
        with self.assertRaises(ValueError):
            m.chunk(x[:1], binding="task", previous=cache)
        with self.assertRaises(ValueError):
            m.chunk(x, binding="task", max_bytes=1)
