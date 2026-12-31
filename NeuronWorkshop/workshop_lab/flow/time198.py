"""Pool continuous hidden states and route an event into a learned chronology."""
from __future__ import annotations
from torch.nn import functional as F
import torch
from torch import nn

def pooled(states):
    return torch.cat([F.normalize(states[:, -1].float()), F.normalize(states.float().mean(1))], 1)

class Chronology(nn.Module):

    def __init__(self, *, width=2560, channels=48):
        super().__init__()
        self.register_buffer('center', torch.zeros(2*width))
        self.order = nn.Linear(2*width, 3, bias=False)
        self.select = nn.Linear(2*width, 1, bias=False)
        self.register_buffer('change', torch.zeros(channels,width))

    def timeline(self, x):
        return self.order(x - self.center)

    def score(self, x):
        return (self.select(x - self.center) * 4 - 2.5).clamp(0, 1)

    def guidance(self, exchange, hidden):
        query = F.normalize(hidden[:, -1].float()) * 32
        score = self.score(pooled(hidden))
        w = exchange.question[0]
        partial = F.linear(query, w.weight + self.change, w.bias)
        return exchange.question[1](torch.lerp(w(query), partial, score))

    def forward(self, exchange, hidden, signal):
        q = self.guidance(exchange, hidden)
        residual = exchange.join(torch.cat([signal, q], 1))
        return torch.cat([hidden[:, :-1], hidden[:, -1:] + 0.18 * residual.to(hidden)[:, None]], 1)

class Routed:

    def __init__(self,m,router,*,path=None):
        self.exchange=m.get_submodule(path)if path else m
        if not hasattr(self.exchange,'question')or not hasattr(self.exchange,'join'):
            raise ValueError("Supply an Exchange or the path to it")
        self.router = router

    def __call__(self, hidden, signal):
        return self.router(self.exchange, hidden, signal)

__all__ = ['pooled', 'Chronology', 'Routed']
