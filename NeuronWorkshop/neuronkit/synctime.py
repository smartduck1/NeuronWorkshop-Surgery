"""Condition a neural gate on local timing, latent energy and native evidence.

Infer timing from the current hidden context only. The module accepts
three aligned neural tensors. cue() temporarily supplies the third one
when cells are joined through history_wire.connect. It keeps no history
of its own. The original gate controls the response whenever the state
is quiet or unrecognized. A false activation can still be damaging.
"""

from __future__ import annotations
from contextlib import contextmanager, ExitStack
from contextvars import ContextVar
import torch
from torch import nn
from torch.nn import functional as F

from .history_wire import _register, _step
from .object_store import require


class Timing(nn.Module):
    """A per-output linear timing direction, learned from active events.

    bands stores a negative and a positive calibration point per row.
    limits gives low/high norm, low/high normalized cue, low/high
    receiver drive, quiet/active reference levels and blend. All levels
    are in the units of the intercepted receiver (often gate_proj).
    """

    def __init__(self, key, bands, limits):
        super().__init__()
        _register(self, key=key, bands=bands, limits=limits)
        p = self.limits.tolist()
        require(
            self.bands.shape == (len(self.key), 2)
            and (self.bands[:, 0] < self.bands[:, 1]).all()
            and len(p) == 9
            and 0 <= p[0] < p[1]
            and p[2] < p[3]
            and p[4] < p[5]
            and p[6] < 0 < p[7]
            and 0 <= p[8] <= 1,
            "bad evidence or timing bands",
        )
        self.evidence = nn.Identity()
        self.eval()

    def encode(self, observations):
        require(
            isinstance(observations, torch.Tensor)
            and observations.is_floating_point()
            and observations.ndim == 3
            and observations.size(2) == self.key.size(1)
            and observations.device == self.key.device
            and self.key.dtype == torch.float32,
            "bad timing input",
        )
        with torch.autocast(self.key.device.type, enabled=False):
            a, b = self.bands.unbind(1)
            return self.evidence((F.linear(observations.float(), self.key) - a) / (b - a))

    def receive(self, neurons, states, phase):
        require(
            all(
                isinstance(v, torch.Tensor)
                and v.is_floating_point()
                and v.ndim == 3
                and v.device == self.key.device
                for v in (neurons, states, phase)
            )
            and states.shape[:2] == neurons.shape[:2]
            and neurons.shape == phase.shape
            and neurons.size(-1) == len(self.key)
            and states.dtype == phase.dtype == self.key.dtype == torch.float32,
            "misaligned gated response",
        )
        with torch.autocast(self.key.device.type, enabled=False):
            limits = self.limits
            gate = neurons.float()
            attended = _step(states.norm(dim=-1, keepdim=True), limits[:2]) * limits[8]
            signal = _step(phase, limits[2:4]) * _step(gate, limits[4:6])
            # Never decrease a selected strong gate or lift a closed
            # irrelevant one. Uncertain timing can still attenuate it.
            low = torch.minimum(gate, limits[6])
            high = torch.maximum(gate, limits[7])
            target = torch.lerp(low, high, signal)
            value = torch.lerp(gate, target, attended)
            return torch.where(attended == 0.0, neurons, value.to(neurons.dtype))

    def forward(self, neurons, states, observations):
        return self.receive(neurons, states, self.encode(observations))


@contextmanager
def cue(root, source, timer):
    """Yield a two-argument receiver that adds the timing input.

    Use within one isolated eval model. Register before history_wire.
    All modules must run once per root forward in causal order. A raised
    forward discards the pending signal, including on a missing receiver.
    """
    require(
        isinstance(root, nn.Module)
        and isinstance(source, nn.Module)
        and isinstance(timer, Timing)
        and source is not root
        and source in set(root.modules())
        and not set(timer.modules()).intersection(root.modules())
        and all(not u.training for u in (*root.modules(), *timer.modules())),
        "need distinct eval modules",
    )
    context = ContextVar("phase", default=None)

    class Coupled(nn.Module):
        def __init__(self):
            super().__init__()
            self.timer = timer
            self.eval()

        def forward(self, neurons, states):
            r = context.get()
            require(r is not None and "event" in r, "early or repeated timing request")
            result = self.timer.receive(neurons, states, r.pop("event"))
            r["complete"] = True
            return result

    def start(m, args):
        require(context.get() is None, "nested timing trial")
        context.set({})

    def write(m, args, out):
        h = context.get()
        require(h is not None and not h, "repeated timing input")
        h["event"] = timer.encode(out)

    def done(m, args, out):
        h = context.get()
        context.set(None)
        if out is not None:
            require(h == dict(complete=True), "timing endpoint skipped")

    try:
        with ExitStack() as ctx:
            ctx.enter_context(root.register_forward_pre_hook(start))
            ctx.enter_context(root.register_forward_hook(done, always_call=True))
            ctx.enter_context(source.register_forward_hook(write))
            yield Coupled()
    finally:
        context.set(None)
