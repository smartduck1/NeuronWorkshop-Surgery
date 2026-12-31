"""A causal neural state shared by multiple decoder depths.

Join learned source prototypes and learned action directions from one
early layer. Integrate in hidden coordinates, deliver to later receptors.
Neither question labels nor event positions are runtime arguments. The
hook adapter scopes the state to each decoder cache and fails closed if
an endpoint is missed. Use nn.Module.forward directly for deployment work.
"""

from __future__ import annotations
from contextlib import ExitStack, contextmanager
from contextvars import ContextVar

import torch
from torch import nn
from torch.nn import functional as F

from .conduit import cache_before, cache_after, Sessions, Memory
from .object_store import require
from .scan import State
from .stateflow import Flow, _tensor
from .systems import finite


def _register(module, **fields):
    dev = None
    for key, v in fields.items():
        require(
            _tensor(v, 1 if key == "limits" else 2) and (dev is None or v.device == dev),
            "unaligned or invalid neural fields",
        )
        z = v.detach().float().contiguous().clone()
        require(finite(z), "overflow in storage")
        module.register_buffer(key, z)
        dev = z.device


def _step(v, bounds):
    a, b = bounds.unbind()
    return ((v - a) / (b - a)).clamp(0.0, 1.0)


class History(nn.Module):
    """A writer, a set of action projections, then an affine recurrent layer.

    limits specifies the event projection band, sender norm band,
    prototype similarity band and inverse temperature, in that order.
    Signals may be fractional. Activities outside the calibrated support
    need independent negative controls. We recommend testing the fit on
    withheld, longer sequences and over multiple chunk layouts.
    """

    def __init__(self, read, keys, codes, operators, limits):
        super().__init__()
        _register(self, read=read, keys=keys, codes=codes, limits=limits)
        self.flow = Flow(operators.float())
        v = self.limits.tolist()
        require(
            self.limits.numel() == 7
            and self.read.size(0) == self.codes.size(0)
            and (self.read.norm(dim=-1) - 1.0).abs().max() < 1.0e-4
            and self.keys.size(0) == len(operators)
            and self.codes.size(1) == operators.size(-1)
            and operators.device == self.read.device
            and 0 <= v[0] < v[1]
            and 0 <= v[2] < v[3]
            and -1 <= v[4] < v[5] <= 1
            and 0 < v[6] <= 1000,
            "invalid memory fields or bands",
        )
        self.write = nn.Identity()
        self.eval()

    def forward(self, observations, source, *, prior=None, parallel=True):
        require(
            all(
                isinstance(x, torch.Tensor)
                and x.ndim == 3
                and x.numel()
                and x.is_floating_point()
                and x.device == self.read.device
                for x in (observations, source)
            )
            and observations.shape[:2] == source.shape[:2]
            and observations.size(-1) == self.keys.size(1)
            and source.size(-1) == self.read.size(1)
            and self.read.dtype == torch.float32,
            "bad sensory input or source",
        )
        with torch.autocast(source.device.type, enabled=False):
            x = source.float()
            norm = x.norm(dim=-1, keepdim=True)
            cos = F.linear(x, self.read) / norm.clamp_min(1.0e-12)
            active = _step(norm, self.limits[2:4]) * _step(
                cos.amax(-1, keepdim=True), self.limits[4:6]
            )
            intent = self.write((cos * self.limits[6]).softmax(-1) @ self.codes)
            action = _step(F.linear(observations.float(), self.keys), self.limits[:2])
            return self.flow(intent, active, action, initial=prior, parallel=parallel)


class Receptor(nn.Module):
    """Nudge active neurons in a selected subspace, preserving its nullspace.

    limits gives receiver activity band, latent energy band, and blend.
    The module acts on the existing neurons before their shared norm.
    """

    def __init__(self, projection, write, limits):
        super().__init__()
        _register(self, projection=projection, write=write, limits=limits)
        p = self.projection.double()
        v = self.limits.tolist()
        require(
            p.shape == (write.size(1), write.size(1))
            and len(v) == 5
            and 0 <= v[0] < v[1]
            and 0 <= v[2] < v[3]
            and 0 <= v[4] <= 1
            and (p - p.T).abs().max() < 1.0e-5
            and (p @ p - p).abs().max() < 1.0e-5
            and (self.write.double() @ p - self.write.double()).abs().max() < 1.0e-5,
            "need a consistent orthogonal projection and response",
        )
        self.eval()

    def forward(self, neurons, states):
        require(
            isinstance(neurons, torch.Tensor)
            and isinstance(states, torch.Tensor)
            and neurons.ndim == states.ndim == 3
            and neurons.shape[:2] == states.shape[:2]
            and states.size(2) == len(self.write)
            and neurons.size(2) == len(self.projection)
            and neurons.device == states.device == self.write.device
            and neurons.is_floating_point()
            and states.dtype == self.write.dtype == torch.float32,
            "unaligned hidden state",
        )
        with torch.autocast(neurons.device.type, enabled=False):
            x = neurons.float()
            power = _step(x.norm(dim=-1, keepdim=True), self.limits[:2])
            known = _step(states.norm(dim=-1, keepdim=True), self.limits[2:4])
            blend = power * known * self.limits[4]
            update = states @ self.write - x @ self.projection
            return torch.where(blend == 0.0, neurons, (x + blend * update).to(neurons.dtype))


@contextmanager
def connect(
    root, observations, source, unit, targets, *, binding, before=cache_before, after=cache_after
):
    """Attach after existing hooks, on the outputs of the designated modules.

    targets is an ordered sequence of (receiver,tensor_module) pairs.
    A tensor module accepts (existing_output, history). The adapter expects
    isolated eval, named KV caches and consecutive decoder calls. Reorder
    all connected sessions on beam changes. Discard KV state at exit and
    after errors. Modules are attached to the root only during the trial.
    """
    targets = tuple(targets)
    require(
        targets
        and isinstance(root, nn.Module)
        and isinstance(unit, History)
        and type(binding) is str
        and binding
        and callable(before)
        and callable(after)
        and not hasattr(root, "history_edge"),
        "need an unused eval root and an identity",
    )
    nodes = [observations, source] + [m for m, _ in targets]
    graft = nn.ModuleList([unit] + [fn for _, fn in targets])
    require(
        all(isinstance(v, nn.Module) for v in nodes)
        and root not in nodes
        and len(set(nodes)) == len(nodes)
        and set(nodes) <= set(root.modules())
        and not set(root.modules()).intersection(graft.modules())
        and all(not m.training for m in (*root.modules(), *list(graft.modules())[1:])),
        "expected isolated, distinct eval nodes",
    )
    graft.eval()
    calls = ContextVar("history", default=None)
    sessions = Sessions()

    def begin(m, args, kw):
        require(calls.get() is None, "nested state trial")
        cache = before(args, kw)
        calls.set(dict(cache=cache, previous=sessions.current(cache), used=0))

    def observe(m, args, v):
        h = calls.get()
        require(h is not None and "seen" not in h and "op" not in h, "repeated observation")
        h["seen"] = v

    def update(m, args, v):
        h = calls.get()
        require(
            h is not None and "seen" in h and "op" not in h, "missing input or recurring source"
        )
        prev = h["previous"]
        if prev is not None:
            require(prev.trace.binding == binding, "unmatched history")
        x = unit(h.pop("seen"), v, prior=None if prev is None else prev.level[:, 0])
        require(x.shape[:2] == v.shape[:2] and x.shape[-1] == unit.codes.size(1), "bad trajectory")
        h["op"] = x

    def pulse(i, fn):
        def edit(m, args, v):
            h = calls.get()
            require(
                h is not None and "op" in h and h["used"] == i,
                "out-of-order or repeated hidden receptor",
            )
            out = fn(v, h["op"])
            require(
                isinstance(out, torch.Tensor)
                and out.shape == v.shape
                and out.device == v.device
                and out.dtype == v.dtype,
                "modified receptor geometry",
            )
            h["used"] += 1
            return out

        return edit

    def finish(m, args, out):
        h = calls.get()
        calls.set(None)
        if out is None:
            return
        require(h is not None and h["used"] == len(targets), "unfinished neural history")
        cache = after(out)
        if cache is None:
            cache = h["cache"]
        if cache is None:
            return
        require(h["cache"] is None or cache is h["cache"], "cache identity changed")
        x = h["op"]
        end = x[:, -1:].detach().clone()
        n = x.size(1) + (h["previous"].trace.length if h["previous"] is not None else 0)
        info = State(binding, n, (("lag", 1, (end.size(-1),)),), (end,))
        sessions.commit(cache, Memory(info, end))

    # Attach to the source, not a Sequential root which might execute
    # newly registered children. The source must be an ordinary tap.
    require(
        not isinstance(source, (nn.Sequential, nn.ModuleList, nn.ModuleDict))
        and not hasattr(source, "history_edge"),
        "occupied source or unsupported container",
    )
    source.add_module("history_edge", graft)
    try:
        with ExitStack() as ctx:
            ctx.enter_context(root.register_forward_pre_hook(begin, with_kwargs=True))
            ctx.enter_context(root.register_forward_hook(finish, always_call=True))
            ctx.enter_context(observations.register_forward_hook(observe))
            ctx.enter_context(source.register_forward_hook(update))
            for i, (m, fn) in enumerate(targets):
                ctx.enter_context(m.register_forward_hook(pulse(i, fn)))
            yield sessions
    finally:
        calls.set(None)
        sessions.clear()
        del source.history_edge
