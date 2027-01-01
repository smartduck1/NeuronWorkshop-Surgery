"""Write the internal visual state into a language residual. Only Dory's own final blocks and head produce words."""

from base195 import *
import torch
from torch import nn
import torch.nn.functional as F


class Thought(nn.Module):
    def __init__(self):
        super().__init__()
        self.question = nn.Sequential(nn.Linear(2560, 32), nn.LayerNorm(32))
        self.write = nn.Sequential(
            nn.Linear(112, 128),
            nn.SiLU(),
            nn.Linear(128, 128),
            nn.SiLU(),
            nn.Linear(128, 2560),
        )

    def forward(self, hidden, visual):
        source = F.normalize(hidden[:, -1].float()) * 32
        change = self.write(torch.cat([self.question(source), visual], -1))
        update = hidden[:, -1] + change.half() * 0.2
        return torch.cat((hidden[:, :-1], update[:, None]), 1)


@torch.no_grad()
def question(m, text):
    need(isinstance(text, str) and 0 < len(text.strip()) <= 300, "question length")
    ids = m.tokenizer.encode(text, add_special_tokens=False).ids
    x = torch.tensor([ids], device="cuda")
    parts = []

    def tap(mod, args, kwargs):
        parts.append((args[0], dict(kwargs)))

    handles = [
        layer.register_forward_pre_hook(tap, with_kwargs=True)
        for layer in m.model.layers[34:36]
    ]
    try:
        base = m.model(input_ids=x, use_cache=False).last_hidden_state
    finally:
        for h in handles:
            h.remove()
    need(len(parts) == 2, "wrong Dory depth")
    return (parts[0][0], [u[1] for u in parts], base[:, -1])


def rejoin(m, write, hidden, visual):
    state, kwargs, _ = hidden
    state = write(state.expand(len(visual), -1, -1), visual)
    for layer, kw in zip(m.model.layers[34:36], kwargs):
        state = layer(state, **kw)
    return m.model.norm(state)[:, -1]


def answer(m, hidden, field, write=None):
    layer = m.model.layers[19]
    visual = layer.imagination.glance(field - layer.imagination.background)
    h = rejoin(
        m, write if write is not None else m.model.layers[34].thought, hidden, visual
    )
    return m.lm_head(h)


@torch.no_grad()
def read_words(m, hidden, fields):
    ids = torch.cat(
        [answer(m, hidden, f).argmax(-1) for f in fields.split(16)]
    ).tolist()
    return [m.tokenizer.decode([k]) for k in ids]
