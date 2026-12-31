"""Trial wiring into a gated expansion with a bounded causal state.

This adapter is for a single isolated decoder with one forward step per
root call and an existing identity tap on its MLP activations. All neural
parameters live inside the root during the trial. Two paths meet before
shared normalization. Neither scores nor answer IDs enter the circuit.
"""

from __future__ import annotations

from dataclasses import dataclass
from contextlib import contextmanager, ExitStack
from contextvars import ContextVar
import weakref

import torch
from torch import nn
from torch.nn import functional as F

from .object_store import require
from .systems import finite
from .scan import State
from .radix import sat, tent
from .expression import Computation


class Permission(nn.Module):
    """A projection of the host's own activity. 0 and 1 are calibrated on held-out controls."""

    def __init__(self, weight, low, high):
        super().__init__()
        require(
            isinstance(weight, torch.Tensor)
            and weight.ndim == 1
            and weight.is_floating_point()
            and type(low) in (int, float)
            and type(high) in (int, float),
            "invalid permission geometry",
        )
        w = weight.detach().float().clone()
        v = w.new_tensor([low, high])
        require(
            finite(w) and w.abs().max() > 0 and finite(v) and v[0] < v[1],
            "bad permission parameters",
        )
        self.register_buffer("weight", w)
        self.register_buffer("bounds", v)
        self.eval()

    def forward(self, x):
        require(
            isinstance(x, torch.Tensor)
            and x.ndim == 3
            and x.is_floating_point()
            and x.numel()
            and x.size(-1) == self.weight.numel()
            and x.device == self.weight.device
            and self.weight.dtype == torch.float32,
            "bad control input",
        )
        with torch.autocast(x.device.type, enabled=False):
            drive = F.linear(x.float(), self.weight[None, :])
            a, b = self.bounds.unbind()
            return sat((drive - a) / (b - a))


@dataclass(frozen=True)
class Memory:
    trace: State
    level: torch.Tensor

    def select(self, indices):
        return Memory(
            self.trace.select(indices), self.level.index_select(0, indices.to(self.level.device))
        )


class Route(nn.Module):
    """Explicit module for a hidden source, later controller and receptor.

    The optional controller is sampled at the learned response onset and
    held through one response. Signal endpoints are ordinary tensors, so
    an experiment can also wire this directly into its own forward method.
    """

    def __init__(self, source, *, binding, controller=None):
        super().__init__()
        require(
            isinstance(source, Computation)
            and type(binding) is str
            and binding
            and (controller is None or isinstance(controller, nn.Module)),
            "bad projection system or model binding",
        )
        self.source = source
        self.controller = controller
        self.binding = binding
        self.channels = source.bind.base + 2
        self.excitation = nn.Identity()
        self.transmitted = nn.Identity()
        self.eval()

    def sense(self, hidden, prior=None):
        require(prior is None or isinstance(prior, Memory), "bad memory")
        activity, trace = self.source.chunk(
            hidden, binding=self.binding, previous=None if prior is None else prior.trace
        )
        cue = activity.binding.aperture * tent(activity.binding.position)
        return self.excitation(activity.features), cue, trace

    def couple(self, signals, control, prior=None):
        code, cue, trace = signals
        require(
            isinstance(code, torch.Tensor)
            and isinstance(cue, torch.Tensor)
            and isinstance(trace, State)
            and code.ndim == 3
            and code.size(-1) == self.channels
            and cue.shape == code[..., :1].shape
            and trace.binding == self.binding
            and trace.length == code.size(1) + (0 if prior is None else prior.trace.length),
            "wrong activity or continuation",
        )
        if self.controller is None:
            require(control is None, "unexpected control")
            licensed = cue
        else:
            v = self.controller(control)
            require(
                isinstance(v, torch.Tensor)
                and v.shape == cue.shape
                and v.device == cue.device
                and v.is_floating_point(),
                "wrong permission geometry",
            )
            licensed = sat(v.float()) * cue
        level = licensed.cumsum(1)
        if prior is not None:
            require(
                prior.level.shape == level[:, :1].shape
                and prior.level.device == level.device
                and prior.level.dtype == level.dtype
                and prior.trace.binding == self.binding,
                "wrong latch state",
            )
            level = level + prior.level
        level = sat(level)
        scale = self.transmitted(code * level)
        require(
            isinstance(scale, torch.Tensor)
            and scale.shape == code.shape
            and scale.device == code.device
            and scale.is_floating_point(),
            "wrong transmission geometry",
        )
        return scale, Memory(trace, level[:, -1:].detach().clone())

    def receive(self, neurons, signal):
        require(
            isinstance(neurons, torch.Tensor)
            and neurons.ndim == 3
            and neurons.is_floating_point()
            and neurons.size(-1) >= self.channels
            and isinstance(signal, torch.Tensor)
            and signal.is_floating_point()
            and neurons.device == signal.device
            and signal.shape == neurons[..., -self.channels :].shape,
            "receptor channels missing or misaligned",
        )
        x = neurons[..., -self.channels :] * signal.to(neurons.dtype)
        return torch.cat([neurons[..., : -self.channels], x], -1)

    def forward(self, hidden, neurons, *, control=None, prior=None):
        signals = self.sense(hidden, prior)
        signal, end = self.couple(signals, control, prior)
        return self.receive(neurons, signal), end


def _length(cache):
    fn = getattr(cache, "get_seq_length", None)
    require(callable(fn), "decoder cache needs a position counter")
    n = fn()
    if isinstance(n, torch.Tensor):
        require(
            n.numel() == 1 and n.dtype in (torch.int32, torch.int64), "invalid sequence counter"
        )
        n = int(n)
    require(type(n) is int and n >= 0, "invalid cache position")
    return n


class Sessions:
    """One memory per live cache object, with explicit branching support.

    Position checks reject unknown, rewound or skipped continuations. Keep
    root calls sequential. Use select immediately after reordering decoder
    rows, even if the number of rows stayed the same. Discard KV state on
    rollback, on any failed model call, or if external code changes a cache.
    """

    def __init__(self):
        self._items = {}

    def clear(self):
        self._items.clear()

    def current(self, cache):
        if cache is None:
            return None
        n = _length(cache)
        if not n:
            return None
        pair = self._items.get(id(cache))
        require(
            pair is not None and pair[0]() is cache and pair[1].trace.length == n,
            "missing or stale decoder history",
        )
        return pair[1]

    def select(self, cache, order, *, copy_to=None):
        old = self.current(cache)
        require(old is not None, "no state to reindex")
        self.commit(cache if copy_to is None else copy_to, old.select(order))

    def commit(self, cache, data):
        if cache is None:
            return
        require(
            isinstance(data, Memory) and data.trace.length == _length(cache),
            "cache update and neural history differ",
        )
        idx = id(cache)

        def expired(ref):
            v = self._items.get(idx)
            if v is not None and v[0] is ref:
                self._items.pop(idx, None)

        self._items[idx] = (weakref.ref(cache, expired), data)


def cache_before(args, kwargs):
    """Only named cache arguments are supported by this default adapter."""
    require(len(args) <= 1, "pass decoder cache as a named argument")
    a = [kwargs[k] for k in ("cache", "past_key_values") if kwargs.get(k) is not None]
    require(len(a) <= 1, "multiple cache objects")
    return a[0] if a else None


def cache_after(result):
    for name in ("cache", "past_key_values"):
        v = getattr(result, name, None)
        if v is not None:
            return v
    return None


@contextmanager
def connect(root, source, receptor, route, *, control=None, before=cache_before, after=cache_after):
    """Install a neural edge on the *output* of each named submodule.

    The source and optional control must occur once before the receptor.
    A failed call never commits a partial history. Supports cache objects
    with get_seq_length and identity stability. Supply matching adapters
    for other keyword conventions. Inspect channel order before use.
    """
    require(
        isinstance(root, nn.Module)
        and isinstance(route, Route)
        and (control is None) == (route.controller is None)
        and callable(before)
        and callable(after)
        and all(not m.training for m in (*root.modules(), *route.modules())),
        "isolated eval modules required",
    )
    endpoints = [source, receptor] + ([] if control is None else [control])
    require(
        all(isinstance(v, nn.Module) for v in endpoints)
        and root not in endpoints
        and len(endpoints) == len(set(endpoints))
        and set(endpoints) <= set(root.modules())
        and not set(root.modules()).intersection(route.modules())
        and not hasattr(receptor, "transmission"),
        "expected distinct unoccupied nodes",
    )
    sessions = Sessions()
    current = ContextVar("transmission", default=None)

    def begin(m, args, kw):
        require(current.get() is None, "nested decoder call")
        cache = before(args, kw)
        current.set(dict(prior=sessions.current(cache), cache=cache))

    def earlier(m, args, out):
        s = current.get()
        require(s is not None and "signals" not in s, "repeated or missing source")
        s["signals"] = route.sense(out, s["prior"])
        if control is None:
            s["delivery"] = route.couple(s["signals"], None, s["prior"])

    def decide(m, args, out):
        s = current.get()
        require(
            s is not None and "signals" in s and "delivery" not in s,
            "control missing or out of order",
        )
        s["delivery"] = route.couple(s["signals"], out, s["prior"])

    def consume(m, args, out):
        s = current.get()
        require(
            s is not None and "delivery" in s and "consumed" not in s, "invalid receptor schedule"
        )
        scale, end = s["delivery"]
        value = route.receive(out, scale)
        s["consumed"] = end
        return value

    def done(m, args, out):
        s = current.get()
        current.set(None)
        if out is None:
            return
        require(s is not None and "consumed" in s, "decoder skipped route")
        cache = after(out)
        if cache is not None:
            require(
                s["cache"] is None or s["cache"] is cache, "decoder changed cache within the step"
            )
        else:
            cache = s["cache"]
        sessions.commit(cache, s["consumed"])

    receptor.add_module("transmission", route)
    try:
        with ExitStack() as stack:
            stack.enter_context(root.register_forward_pre_hook(begin, with_kwargs=True))
            stack.enter_context(root.register_forward_hook(done, always_call=True))
            stack.enter_context(source.register_forward_hook(earlier))
            if control is not None:
                stack.enter_context(control.register_forward_hook(decide))
            stack.enter_context(receptor.register_forward_hook(consume))
            yield sessions
    finally:
        current.set(None)
        sessions.clear()
        del receptor.transmission
