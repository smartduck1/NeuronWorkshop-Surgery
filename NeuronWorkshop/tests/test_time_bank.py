import unittest
import torch
from torch import nn
from types import SimpleNamespace
from neuronkit.anticipate import Anticipate
from neuronkit.bilateral import Transition
from neuronkit.inner_vision import Forecast
from neuronkit.optic import Lens
from neuronkit.future_wire import Ahead, connect as anticipate
from neuronkit.time_bank import Register
from neuronkit.time_recall import Select, Recall, connect


def shift():
    return Transition(torch.stack([torch.eye(6).roll(j, 0) for j in (1, -1)]), torch.ones(2, 1, 1))


class Cache:
    length = 0

    def get_seq_length(self):
        return self.length


class Host(nn.Module):
    def __init__(self):
        super().__init__()
        self.sender = nn.Linear(6, 6, bias=False)
        self.sender.weight = nn.Parameter(torch.eye(6))
        self.sender.return_signal = nn.Identity()
        self.sensor = Forecast(
            Lens(torch.ones(1, 1, 1, 1), torch.zeros(1), torch.ones(1, 1)),
            shift(),
            nn.Flatten(-2),
            torch.eye(2),
            torch.ones(2),
            torch.tensor([0.5, 0.9, 0.1, 0.2, 1.0]),
            scale=0.5,
        )
        self.control = nn.Identity()
        self.eval()

    def forward(self, x, h, cache=None, *, miss=False):
        n, t = x.shape[:2]
        values, _ = self.sensor(x, torch.zeros(n, t, 2), torch.zeros(n, t, 6))
        if not miss:
            self.control(h)
        y = self.sender.return_signal(self.sender(values))
        if cache is not None:
            cache.length += t
        return SimpleNamespace(output=y, cache=cache)


class TimeBank(unittest.TestCase):
    def test_oracle_and_chunks(self):
        g = torch.Generator().manual_seed(340)
        x = torch.randn(8, 37, 11, generator=g)
        v = torch.randn(8, 37, 11, generator=g)
        p = torch.randint(5, (8, 37, 1), generator=g).float()
        p = torch.where(p < 2.0, 0.0, torch.where(p == 2, 0.6, 1.0))
        bank = Register()
        y = bank(x, v, p)
        row = torch.arange(8).repeat_interleave(37)
        col = torch.arange(37).repeat(8)
        z = y.read(row, col).reshape(8, 37, 3, 11)
        for i in range(len(x)):
            old = torch.zeros(3, 11)
            for j in range(x.size(1)):
                if p[i, j] != 0:
                    old = torch.zeros(3, 11)
                    if p[i, j] == 1.0 and j > 0 and p[i, j - 1] == 1.0:
                        old = torch.stack((x[i, j - 1], x[i, j], v[i, j]))
                self.assertTrue(torch.equal(z[i, j], old))
        for chunk in [1, 2, 3, 9, 12, 37]:
            prior = None
            outputs = []
            for a, b, c in zip(
                x.split(chunk, 1), v.split(chunk, 1), p.split(chunk, 1), strict=True
            ):
                u = bank(a, b, c, prior=prior)
                prior = u.end
                r = torch.arange(8).repeat_interleave(a.size(1))
                s = torch.arange(a.size(1)).repeat(8)
                outputs.append(u.read(r, s).reshape(8, -1, 3, 11))
            self.assertTrue(torch.equal(prior, y.end))
            self.assertTrue(torch.equal(z, torch.cat(outputs, 1)))
        self.assertEqual(y.end.shape, (8, 1, 35))
        with self.assertRaises(ValueError):
            y.read(row, col - 1)
        with self.assertRaises(ValueError):
            bank(x, v, p, prior=torch.ones(8, 1, 36))
        with self.assertRaises(ValueError):
            bank(x, v, p, max_bytes=16)

    def test_selection(self):
        s = Select(torch.eye(3), torch.zeros(3), torch.tensor([[0.1, 0.5], [0.1, 0.5]]))
        z = s(
            torch.tensor(
                [[[1.0, 1.0, 1.0], [1.0, 0.1, 0.0], [0.0, 0.0, 0.05], [float("nan"), 1.0, 0.0]]]
            )
        )
        self.assertEqual(
            z.tolist(), [[[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0]]]
        )
        with self.assertRaises(ValueError):
            s(torch.ones(2, 3))

    @torch.no_grad()
    def test_integration(self):
        h = Host()
        reader = Recall(
            Select(torch.eye(3), torch.zeros(3), torch.tensor([[0.2, 0.8], [0.2, 0.8]])), radius=1.0
        )
        future = Ahead(Anticipate(shift()))
        text = torch.zeros(2, 3, 8)
        control = torch.zeros(2, 5, 3)
        control[:, 2:] = torch.eye(3)
        sensors = h.sensor.encode(torch.eye(6).view(6, 1, 1, 6))
        x = torch.cat([sensors[torch.tensor([[1, 2], [3, 4]])], text], 1)
        c = Cache()
        keys = [k for k in h.state_dict()]
        with anticipate(h, h.sensor, future, binding="forecast") as forecasts:
            plain = h(x, h=control).output
            with connect(h, h.sensor, h.control, h.sender, reader, binding="frozen") as records:
                full = h(x, h=control).output
                self.assertTrue(torch.equal(full[:, :2], plain[:, :2]))
                self.assertTrue(
                    torch.equal(full[:, 2:], torch.eye(6)[torch.tensor([[1, 2, 3], [3, 4, 5]])])
                )
                self.assertTrue(torch.equal(h(x, h=control * 0).output, plain))
                h(x[:, :1], h=control[:, :1], cache=c)
                h(x[:, 1:2], h=control[:, 1:2], cache=c)
                order = torch.tensor([1, 1, 0])
                for v in [forecasts, records]:
                    v.select(c, order)
                out = h(x[order, 2:], h=control[order, 2:], cache=c).output
                self.assertTrue(torch.equal(out, full[order, 2:]))
                with reader.views.register_forward_hook(lambda m, a, v: v.flip(1)):
                    swapped = h(x, h=control).output
                self.assertTrue(torch.equal(swapped[:, 2:], full[:, 2:].flip(1)))
                with self.assertRaises(ValueError):
                    h(x, h=control, miss=True)
                self.assertTrue(torch.equal(h(x, h=control).output, full))
            self.assertFalse(hasattr(h.sender, "time_recall"))
        self.assertEqual(keys, list(h.state_dict()))
