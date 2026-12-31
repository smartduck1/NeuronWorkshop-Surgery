import unittest
import torch
from neuronkit.radix import Radix, Places, Cell, check


def columns(x, d, b):
    return torch.stack([(x // (b**i)) % b for i in range(d)], -1).float()


def decode(cell, b):
    d = cell.columns
    p = d.long() @ torch.tensor([b**i for i in range(d.size(-1))])
    return p * (1 - 2 * cell.negative.squeeze(-1).long())


def controls(o):
    modes = torch.eye(4)[torch.tensor([0, 1, 2, 0, 1])]
    modes[3:, 3] = 1.0
    return modes[o]


def truth(x, o):
    a, b, c = x.unbind(-1)
    return torch.stack((a + b, a - b, a * b, (a + b) * c, (a - b) * c), -1).gather(
        -1, o[..., None]
    )[..., 0]


class RadixTests(unittest.TestCase):
    def validate(self, net, data, o):
        x = columns(data, net.width, net.base)
        op = controls(o)
        check(x, op, base=net.base)
        early, m = net.stage(x, op)
        y = net.finish(early, m)
        for q in (early, y):
            self.assertTrue((q.carries[..., -1] == 0).all())
            self.assertTrue(q.columns.min() >= 0)
            self.assertTrue(q.columns.max() < net.base)
        torch.testing.assert_close(decode(y, net.base), truth(data, o))
        return y

    def test_exhaustive_small(self):
        a = torch.cartesian_prod(*(torch.arange(10) for _ in range(3)), torch.arange(5))
        self.validate(Radix(1), a[:, :3], a[:, 3])
        b = torch.cartesian_prod(*(torch.arange(8) for _ in range(3)), torch.arange(5))
        self.validate(Radix(3, 2), b[:, :3], b[:, 3])

    def test_long_carries(self):
        generator = torch.Generator().manual_seed(798)
        for d, b in [(6, 10), (5, 16), (12, 2), (4, 7), (3, 10)]:
            n = b**d - 1
            x = torch.randint(n + 1, (256, 3), generator=generator)
            x = torch.cat(
                [
                    x,
                    torch.tensor(
                        [[n, n, n], [1, n, n], [n, 1, n], [0, n, 0], [0, 1, 1], [n, 0, n]]
                    ),
                ]
            )
            x = x[:, None, :].expand(-1, 5, -1)
            o = torch.arange(5)[None, :].expand(len(x), -1)
            self.validate(Radix(d, b), x, o)

    def test_places(self):
        data = torch.tensor([[101, 100, 4], [1, 901, 11], [999, 999, 999], [10, 10, 8], [0, 2, 0]])
        op = torch.tensor([1, 4, 3, 4, 4])
        z = self.validate(Radix(3), data, op)
        p = Places(7)
        for j in range(10):
            code = p(z, torch.full_like(z.negative, j))
            for i, number in enumerate(truth(data, op).tolist()):
                text = str(number)
                want = torch.zeros(12)
                if j <= len(text):
                    want[11 if j == len(text) else 10 if text[j] == "-" else int(text[j])] = 1.0
                torch.testing.assert_close(code[i], want)

    def test_transplant(self):
        net = Radix()
        data = torch.tensor([[22, 100, 11], [10, 3, 6]])
        x = columns(data, 3, 10)
        state, m = net.stage(x, controls(torch.tensor([4, 3])))
        q = Cell(state.columns.flip(0), state.negative.flip(0), state.carries.flip(0))
        torch.testing.assert_close(decode(net.finish(q, m), 10), torch.tensor([143, -468]))

    def test_rejections(self):
        x = torch.zeros(3, 3)
        op = torch.tensor([1.0, 0.0, 0.0, 0.0])
        with self.assertRaises(ValueError):
            check(x + 0.1, op)
        with self.assertRaises(ValueError):
            check(x - 1, op)
        with self.assertRaises(ValueError):
            check(x, op + 1)
        with self.assertRaises(ValueError):
            Radix(width=8)
        with self.assertRaises(ValueError):
            Radix().half()(x, op)
        with self.assertRaises(ValueError):
            Radix()(x.half(), op)
