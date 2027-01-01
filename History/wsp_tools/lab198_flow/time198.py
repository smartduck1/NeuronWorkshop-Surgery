from base198 import *
from load197 import *
from torch.nn import functional as F
from safetensors.torch import load_file, save_file
import torch
from torch import nn


def pooled(states):
    return torch.cat(
        [F.normalize(states[:, -1].float()), F.normalize(states.float().mean(1))], 1
    )


class Chronology(nn.Module):
    def __init__(self):
        super().__init__()
        self.register_buffer("center", torch.zeros(5120))
        self.order = nn.Linear(5120, 3, bias=False)
        self.select = nn.Linear(5120, 1, bias=False)
        self.register_buffer("change", torch.zeros(48, 2560))

    def timeline(self, x):
        return self.order(x - self.center)

    def score(self, x):
        # Sparse activation with a dead zone. Uncertain or unrelated state leaves the question projection untouched.
        return (self.select(x - self.center) * 4 - 2.5).clamp(0, 1)

    def guidance(self, exchange, hidden):
        query = F.normalize(hidden[:, -1].float()) * 32
        score = self.score(pooled(hidden))
        # Use the edited projection exactly at full scale, with no string lookup.
        w = exchange.question[0]
        partial = F.linear(query, w.weight + self.change, w.bias)
        return exchange.question[1](torch.lerp(w(query), partial, score))

    def forward(self, exchange, hidden, signal):
        q = self.guidance(exchange, hidden)
        residual = exchange.join(torch.cat([signal, q], 1))
        return torch.cat(
            [hidden[:, :-1], hidden[:, -1:] + 0.18 * residual.half()[:, None]], 1
        )


class Routed:
    def __init__(self, m, router):
        self.exchange = m.model.layers[34].exchange
        self.router = router

    def __call__(self, hidden, signal):
        return self.router(self.exchange, hidden, signal)


def load_clock():
    path = FLOW / "clock"
    need(
        sha(path / "weights.safetensors") == read(path / "lock.json")["weights"],
        "time integrity",
    )
    z = Chronology()
    z.load_state_dict(load_file(path / "weights.safetensors"))
    return z.cuda().eval().requires_grad_(False)
