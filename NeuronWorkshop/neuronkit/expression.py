"""A bounded causal neural binding experiment.

Companion weights for one *explicit*, unsigned infix expression per
independent sequence. Single operation or a parenthesized sum/difference
followed by multiplication. Inference uses only continuous feature
channels. The expression grammar is engineered. This cannot infer the
speaker's intent or handle general mathematics. Couple it to a trained
native gate and test inactive prompts before considering any trial.
"""

from __future__ import annotations

from dataclasses import dataclass
import torch
from torch import nn
from torch.nn import functional as F

from .object_store import require
from .radix import Radix, Places, Cell, sat, tent
from .prototypes import Bank


@dataclass(frozen=True)
class Binding:
    operands: torch.Tensor
    operators: torch.Tensor
    position: torch.Tensor
    aperture: torch.Tensor

    def slice(self, part):
        return Binding(
            *(a[:, part] for a in (self.operands, self.operators, self.position, self.aperture))
        )


def _prev(v):
    return F.pad(v[:, :-1], (0, 0, 1, 0))


def _history(x, n):
    # Values immediately preceding the current position, recent first.
    return F.pad(x.squeeze(-1), (n, 0)).unfold(1, n, 1)[:, :-1].flip(-1)


def _run(x):
    return x.cumsum(1)


class Bind(nn.Module):
    """Learned detectors provide input to a fixed causal network.

    Order of raw feature channels: digits 0..base-1, plus, minus,
    times, open, close, gap, response onset, fused close-times.
    The response onset is a pure timing event. The first read may be
    requested there, further reads are indexed by subsequent positions.
    The clock closes on a second onset or an unrelated response feature.
    No future feature participates in an earlier state.
    """

    def __init__(self, width=3, base=10):
        super().__init__()
        require(
            type(base) is int and 2 <= base <= 16 and type(width) is int and 1 <= width <= 12,
            "invalid expression layout",
        )
        self.width = width
        self.base = base
        self.register_buffer("magnitude", torch.arange(base, dtype=torch.float32))
        self.register_buffer("order", torch.arange(1, 4, dtype=torch.float32))
        self.eval()

    def forward(self, x):
        require(
            isinstance(x, torch.Tensor)
            and x.ndim == 3
            and x.numel()
            and x.size(-1) == self.base + 8
            and x.dtype == self.magnitude.dtype == torch.float32
            and x.device == self.magnitude.device,
            "need float32 feature channels in [batch,time,base+8] order",
        )
        with torch.autocast(x.device.type, enabled=False):
            return self._bind(x)

    def _bind(self, x, trace=None):
        if trace is None:
            run, prev, history = _run, _prev, _history
        else:
            run, prev, history = trace.sum, trace.previous_value, trace.history
        raw = x[..., : self.base]
        digit = raw.sum(-1, keepdim=True)
        plus, minus, times, left, right, gap, onset, pair = x[..., self.base :].split(1, -1)
        cue = run(onset)
        pending = sat(1.0 - cue)
        serial = sat(cue)
        after = prev(serial)
        # One independent episode at a time. Disarm on prose after onset.
        stray = run(after * sat(1.0 - digit - minus))
        position = run(serial) - 1.0
        on = digit * pending
        value = F.linear(raw, self.magnitude[None, :]) * pending
        stop = prev(on) * (1.0 - on)
        count = run(stop)
        mark = tent(count - self.order) * stop
        # The most recent contiguous block of digits, left-padded by zeros.
        # An extra degree gives the too-wide inhibition signal.
        recent = history(on, self.width + 1).cumprod(-1)
        wide = run(recent[..., self.width :] * stop)
        z = history(value, self.width) * recent[..., : self.width]
        slots = run(mark.unsqueeze(-1) * z.unsqueeze(-2))
        # Operators bind to already completed operand groups, even with no gap.
        mul = times + pair
        action = torch.cat([plus, minus, mul], -1) * pending
        total = run(action.sum(-1, keepdim=True))
        first = run(tent(count - 1.0) * action)
        scale = run(tent(count - 2.0) * mul * pending)
        open_count = run(left * pending)
        close_count = run((right + pair) * pending)
        oops = run(
            (left * pending * sat(count + on))
            + ((right + pair) * pending * (1.0 - tent(count - 2.0)))
        )
        # Once an expression has started, do not concatenate later operands
        # over unknown text. Ordinary leading and trailing words are allowed.
        seen = sat(run(on + left * pending))
        silent = 1.0 - sat((x.sum(-1, keepdim=True) - onset))
        interrupted = run(silent * pending * seen)
        broken = run(
            sat(interrupted) * (on + pending * (action.sum(-1, keepdim=True) + right + pair))
        )
        # Require every operator exactly once in its allowed role. The opening
        # and closing gates have equal mass for the two-stage computation.
        magnitude = first.sum(-1, keepdim=True)
        errors = (
            wide
            + oops
            + broken
            + (magnitude - 1.0).abs()
            + (total - 1.0 - scale).abs()
            + (count - 2.0 - scale).abs()
            + (open_count - scale).abs()
            + (close_count - scale).abs()
            + sat(scale + first[..., 2:] - 1.0)
            + sat(scale - 1.0)
        )
        # The second product must be preceded by the closing gate, and
        # no closing gate is admitted before the first operation.
        reversed_group = run(mul * pending * tent(count - 2.0) * sat(1.0 - close_count))
        errors = errors + reversed_group
        enabled = sat(1.0 - errors) * tent(cue - 1.0) * sat(1.0 - stray)
        return Binding(slots, torch.cat([first, scale], -1), position, enabled)


@dataclass(frozen=True)
class Activity:
    binding: Binding
    intermediate: Cell
    factor: torch.Tensor
    final: Cell
    features: torch.Tensor


class Computation(nn.Module):
    """Inspect, exchange or cut a bound intermediate before the final stage.

    One single, bounded history of low-dimensional neural responses. For
    incremental use pass the returned detached history on the next step.
    Do not reuse histories after edits, row reordering or cache rollback.
    """

    def __init__(self, bank, width=3, base=10, *, max_steps=4096, max_elements=32 * 1024**2):
        super().__init__()
        require(
            isinstance(bank, Bank)
            and type(max_steps) is int
            and 1 <= max_steps <= 1000000
            and type(max_elements) is int
            and max_elements >= 1
            and type(base) is int
            and bank.mixing.size(0) == base + 8,
            "bad front end or stream budget",
        )
        self.detector = bank
        self.bind = Bind(width, base)
        self.logic = Radix(width, base)
        self.spell = Places(2 * width + 1, base)
        self.max_steps = max_steps
        self.max_elements = max_elements
        self.to(bank.directions.device)
        self.eval()

    def address(self, x, history=None):
        require(
            isinstance(x, torch.Tensor) and x.ndim == 3 and min(x.shape) > 0,
            "expected a nonempty batch",
        )
        require(
            history is None
            or isinstance(history, torch.Tensor)
            and history.ndim == 3
            and history.size(0) == len(x)
            and history.size(-1) == self.bind.base + 8
            and history.device == x.device
            and history.dtype == torch.float32,
            "bad previous activation prefix",
        )
        length = x.size(1) + (0 if history is None else history.size(1))
        require(
            length <= self.max_steps
            and len(x) * length * (self.bind.base + 8) <= self.max_elements,
            "expression trace too long, abstain or use a larger explicit budget",
        )
        v = self.detector(x)
        if history is not None:
            v = torch.cat([history, v], 1)
        state = self.bind(v).slice(slice(-x.size(1), None))
        return state, v.detach().clone()

    def synthesize(self, state):
        amp = state.aperture
        # Zero unsupported states before they reach a carry network.
        mid, factor = self.logic.stage(state.operands * amp.unsqueeze(-1), state.operators * amp)
        last = self.logic.finish(mid, factor)
        features = self.spell(last, state.position) * amp
        return Activity(state, mid, factor, last, features)

    def chunk(self, x, *, binding, previous=None, max_bytes=64 * 1024**2):
        """Bounded alternative to forward. No earlier positions are recomputed.

        Use a unique binding per compatible model and cache. Input and
        all previous rows must keep order. Reorder with State.select.
        """
        from .scan import Trace

        require(
            isinstance(x, torch.Tensor)
            and x.ndim == 3
            and min(x.shape) > 0
            and len(x) * x.size(1) * (self.bind.base + 8) <= self.max_elements,
            "bad stream or chunk budget",
        )
        trace = Trace(binding, previous, max_bytes=max_bytes)
        v = self.detector(x)
        n = 0 if previous is None else previous.length
        require(n + x.size(1) <= self.max_steps, "stream limit reached")
        with torch.autocast(x.device.type, enabled=False):
            contact = self.bind._bind(v, trace)
            result = self.synthesize(contact)
        return result, trace.finish()

    def forward(self, x, history=None):
        state, tail = self.address(x, history)
        return self.synthesize(state), tail
