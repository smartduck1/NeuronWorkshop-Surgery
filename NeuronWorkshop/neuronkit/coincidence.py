"""Coordinate attention and later gated neurons by evidence, with no readout.

Make role-and-value attention report its own confidence. Open a common
gate only when every role is strong and a learned phase projection agrees.
Explicit one-shot state is per independent stream. Never share it across
prompts. The hook adapter is for exclusive access to an eval model.
"""

from __future__ import annotations

from contextlib import contextmanager, ExitStack
from dataclasses import dataclass, fields
from contextvars import ContextVar
import math

import torch
from torch import nn
from torch.nn import functional as F
from .object_store import require
from .systems import finite
from .gqa import HeadBank


def _real(x):
    return isinstance(x, torch.Tensor) and x.is_floating_point() and finite(x)


def _number(x):
    return type(x) in (float, int) and math.isfinite(x)


def _interval(pair):
    return (
        isinstance(pair, (list, tuple))
        and len(pair) == 2
        and all(_number(x) for x in pair)
        and pair[0] < pair[1]
    )


def _clipped(v, edges):
    lo, hi = edges.unbind()
    return ((v - lo) / (hi - lo)).clamp(0.0, 1.0)


def _first(p, initial):
    previous = (1.0 - p).cumprod(dim=1)
    q = F.pad(previous[:, :-1], (0, 0, 1, 0), value=1.0)
    if initial is not None:
        q = q * initial
        previous = previous * initial
    return p * q, previous[:, -1:].clone()


def first(p, prior=None):
    """A differentiable first-event filter on [batch,time,1].

    For activations in [0,1] returns activation times residual eligibility
    and the final eligibility. Carry the latter across adjacent chunks.
    """
    require(
        _real(p) and p.ndim == 3 and p.size(-1) == 1 and (p >= 0).all() and (p <= 1).all(),
        "expected finite event probabilities",
    )
    require(
        prior is None
        or (
            _real(prior)
            and prior.shape == p[:, :1].shape
            and prior.device == p.device
            and prior.dtype == p.dtype
            and (prior >= 0).all()
            and (prior <= 1).all()
        ),
        "invalid initial eligibility",
    )
    return _first(p, prior)


@torch.no_grad()
def witness(bank, anchor, roles, *, amplitude, max_bytes=1024**3):
    """Convert one compile_group result into a phase-independent reader.

    Replaces its queries by a learned *positive* anchor on the same
    coordinates, and the sigmoid gate by 1/2. Doubles the values to
    compensate. The next R value coordinates carry unnormalized key
    evidence. Strip those extra coordinates before shared normalization.
    """
    require(
        isinstance(bank, HeadBank)
        and _real(anchor)
        and anchor.ndim == 1
        and type(roles) is int
        and roles > 0
        and _number(amplitude)
        and amplitude > 0
        and all(
            _real(getattr(bank, f.name)) and getattr(bank, f.name).device == anchor.device
            for f in fields(bank)
        ),
        "invalid reader or anchor",
    )
    q = bank.q_proj
    k = bank.k_proj
    require(
        k.ndim == q.ndim == 2
        and k.size(1) == q.size(1) == len(anchor)
        and k.size(0) >= 2 * roles
        and q.size(0) % k.size(0) == 0
        and q.size(0) >= k.size(0) * roles
        and bank.o_proj.shape == q.T.shape
        and bank.gate_proj.shape == q.shape
        and bank.v_proj.shape == k.shape
        and bank.sqk.shape == bank.s_gate.shape == (len(q),)
        and type(max_bytes) is int
        and max_bytes
        >= sum(
            getattr(bank, f.name).numel() * getattr(bank, f.name).element_size()
            for f in fields(bank)
        ),
        "incompatible bank geometry or budget",
    )
    n = len(q) // len(k)
    count = q.abs().amax(-1).view(n, len(k)) > 0
    require(
        (count.sum(1) == 1).all() and bool(anchor.abs().max() > 0),
        "expected one query coordinate per head",
    )
    position = count.long().argmax(1)
    r = position[:roles]
    require(
        r.unique().numel() == roles
        and torch.equal(position, r[torch.arange(n, device=q.device) % roles])
        and (k.index_select(0, r).abs().amax(1) > 0).all()
        and int(bank.v_proj[roles:].count_nonzero()) == 0
        and int(bank.o_proj.reshape(len(anchor), n, len(k))[:, :, roles:].count_nonzero()) == 0,
        "need cyclic query roles and unused evidence slots",
    )
    data = bank.payload()
    data["gate_proj"].zero_()
    data["q_proj"].view(n, len(k), -1)[count] = anchor.to(q.dtype)
    value = data["v_proj"]
    value[roles : 2 * roles].copy_(k.index_select(0, r).float() * amplitude)
    value.mul_(2.0)
    require(
        finite(value)
        and finite(data["q_proj"])
        and data["q_proj"].abs().max() > 0
        and (value[: 2 * roles].abs().amax(1) > 0).all(),
        "reader storage overflow or underflow",
    )
    return HeadBank(**data)


class Coincidence(nn.Module):
    """Learned phase direction with two calibrated activation intervals.

    phase is measured before attention. Raw channels are the new heads
    immediately after their sigmoid gates and before the shared norm.
    Channels are grouped as [queries,head_dim] and then flattened.
    """

    def __init__(self, weight, offset, phase, evidence, *, roles, head_dim, queries, amplitude):
        super().__init__()
        require(
            _real(weight)
            and weight.ndim == 1
            and _number(offset)
            and _interval(phase)
            and _interval(evidence)
            and evidence[0] >= 0
            and _number(amplitude)
            and amplitude > 0
            and all(type(x) is int for x in (roles, head_dim, queries))
            and 1 <= roles <= queries
            and roles * 2 <= head_dim,
            "invalid coincidence configuration",
        )
        v = weight.detach().float().clone()
        values = v.new_tensor([offset, *phase, *evidence, amplitude])
        require(
            finite(v)
            and v.abs().max() > 0
            and finite(values)
            and values[1] < values[2]
            and values[3] < values[4]
            and values[5] > 0,
            "unusable phase or bounds in float32",
        )
        self.weight = nn.Parameter(v, requires_grad=False)
        self.register_buffer("calibration", values)
        self.register_buffer(
            "shape_code", torch.tensor([roles, head_dim, queries], device=v.device)
        )
        self.roles = roles
        self.head_dim = head_dim
        self.queries = queries
        self.width = queries * head_dim
        self.eval()

    def payload(self):
        return {k: v.detach().clone() for k, v in self.state_dict().items()}

    @classmethod
    def restore(cls, items):
        require(
            isinstance(items, dict)
            and set(items) == {"calibration", "weight", "shape_code"}
            and all(isinstance(v, torch.Tensor) for v in items.values())
            and items["calibration"].dtype == items["weight"].dtype == torch.float32
            and items["calibration"].shape == (6,)
            and items["shape_code"].shape == (3,)
            and items["shape_code"].dtype == torch.long,
            "malformed coincidence weights",
        )
        r, d, n = items["shape_code"].tolist()
        v = items["calibration"].tolist()
        return cls(
            items["weight"], v[0], v[1:3], v[3:5], roles=r, head_dim=d, queries=n, amplitude=v[-1]
        )

    def project(self, x):
        require(
            isinstance(x, torch.Tensor)
            and x.ndim == 3
            and min(x.shape) > 0
            and x.is_floating_point()
            and x.device == self.weight.device
            and x.size(2) == self.weight.numel()
            and self.weight.dtype == self.calibration.dtype == torch.float32,
            "expected [batch,time,width] and float32 coincidence weights",
        )
        with torch.autocast(x.device.type, enabled=False):
            return F.linear(x.float(), self.weight[None, :]) + self.calibration[0]

    def evaluate(self, phase, channels, *, once=False, prior=None):
        require(
            isinstance(phase, torch.Tensor)
            and isinstance(channels, torch.Tensor)
            and phase.ndim == channels.ndim == 3
            and min(channels.shape) > 0
            and phase.dtype == torch.float32
            and channels.is_floating_point()
            and channels.device == phase.device == self.calibration.device
            and self.calibration.dtype == torch.float32
            and phase.shape == channels.shape[:2] + (1,)
            and channels.size(2) == self.width
            and type(once) is bool,
            "bad coincidence signals or device",
        )
        require(
            prior is None
            or (
                once
                and isinstance(prior, torch.Tensor)
                and prior.shape == phase[:, :1].shape
                and prior.dtype == phase.dtype
                and prior.device == phase.device
            ),
            "unexpected prior stream state",
        )
        r, d, n = self.roles, self.head_dim, self.queries
        u = channels.unflatten(-1, (n, d))
        # No answer, position, prompt or lane selectors are needed.
        selected = u[:, :, :r, : 2 * r]
        signal = selected[..., :r].diagonal(dim1=-2, dim2=-1).float()
        trust = selected[..., r:].diagonal(dim1=-2, dim2=-1).float()
        level = torch.minimum(signal.abs(), trust).amin(-1, keepdim=True) / self.calibration[5]
        p = _clipped(level, self.calibration[3:5]) * _clipped(phase, self.calibration[1:3])
        fire, end = _first(p, prior) if once else (p, None)
        keep = torch.cat((u[..., :r], torch.zeros_like(u[..., r : 2 * r]), u[..., 2 * r :]), dim=-1)
        return keep.flatten(-2) * fire.to(channels.dtype), fire, end

    def forward(self, x, channels, *, once=False, prior=None):
        return self.evaluate(self.project(x), channels, once=once, prior=prior)


def recenter(out, fire, scale, level):
    """Replace a gate bank's common drive, keep per-unit deviations."""
    require(
        isinstance(out, torch.Tensor)
        and out.ndim == 3
        and out.is_floating_point()
        and isinstance(fire, torch.Tensor)
        and fire.shape == out.shape[:-1] + (1,)
        and isinstance(scale, torch.Tensor)
        and scale.shape == (out.size(-1),)
        and out.device == scale.device == fire.device
        and _number(level),
        "gate geometry changed",
    )
    y = out.float() * scale.float()
    return (fire * ((y - y.mean(-1, keepdim=True)) + level) / scale.float()).to(out.dtype)


@dataclass(frozen=True)
class Drive:
    """Designate a whole gate projection of just the graft, with its scales."""

    module: nn.Module
    scale: torch.Tensor
    level: float


class Stream:
    """Manual continuation only. Each connected root call is one chunk.

    Start each new batch with reset, and use select to track beam order.
    A failed full forward leaves the previous continuation untouched.
    """

    def __init__(self):
        self.reset()

    def reset(self):
        self._prior = None

    def select(self, order):
        require(
            self._prior is not None
            and isinstance(order, torch.Tensor)
            and order.ndim == 1
            and len(order) > 0
            and order.dtype == torch.long
            and order.min() >= 0
            and order.max() < len(self._prior),
            "no valid stream or beam order",
        )
        self._prior = self._prior.index_select(0, order.to(self._prior.device))

    def snapshot(self):
        return None if self._prior is None else self._prior.clone()


@contextmanager
def connect(root, source, norm, drives, unit, *, mode="each", stream=None):
    """Wire input of source to input of norm and to downstream gate outputs.

    Only the trailing query heads at norm and the specified new gate
    projections change. The source must receive x as its first positional
    argument or as hidden_states. Use each for stateless processing,
    prefill for independent complete histories, and stream with an explicit
    Stream for consecutive chunks of a single batch. Never attach to two
    concurrent decoders. Remove hooks and discard KV caches after the trial.
    """
    targets = tuple(drives)
    require(
        isinstance(unit, Coincidence)
        and isinstance(root, nn.Module)
        and all(not m.training for m in root.modules())
        and targets
        and all(
            isinstance(t, Drive)
            and isinstance(t.module, nn.Module)
            and _real(t.scale)
            and t.scale.ndim == 1
            and t.scale.abs().min() > 0
            and _number(t.level)
            and t.scale.device == unit.weight.device
            for t in targets
        ),
        "expected isolated eval model, complete gate tiles and nonzero scale",
    )
    require(
        (mode in ("each", "prefill") and stream is None)
        or (mode == "stream" and isinstance(stream, Stream)),
        "choose an explicit event policy",
    )
    graph = [source, norm] + [t.module for t in targets]
    require(
        all(isinstance(m, nn.Module) for m in graph)
        and len(graph) == len(set(graph))
        and root not in graph
        and set(graph) <= set(root.modules()),
        "missing or repeated endpoints",
    )
    current = ContextVar("coincidence", default=None)

    def begin(module, args):
        require(current.get() is None, "reentrant root call")
        current.set({})

    def take(module, args, kw):
        state = current.get()
        require(state is not None and "phase" not in state, "missing root or repeated input")
        state["phase"] = unit.project(args[0] if args else kw.get("hidden_states"))

    def write(module, args):
        state = current.get()
        require(
            state is not None
            and "phase" in state
            and "fire" not in state
            and args
            and isinstance(args[0], torch.Tensor)
            and args[0].size(-1) >= unit.width,
            "out-of-order attention",
        )
        x = args[0]
        tail, fire, end = unit.evaluate(
            state["phase"],
            x[..., -unit.width :],
            once=mode != "each",
            prior=stream._prior if stream is not None else None,
        )
        state.update(fire=fire, end=end, visits=set())
        return (torch.cat([x[..., : -unit.width], tail], -1), *args[1:])

    def drive(index, t):
        scale = t.scale.detach().clone()

        def override(module, args, result):
            state = current.get()
            require(
                state is not None and "fire" in state and index not in state["visits"],
                "source missing or repeated gate",
            )
            state["visits"].add(index)
            return recenter(result, state["fire"], scale, t.level)

        return override

    def complete(module, args, result):
        state = current.get()
        current.set(None)
        if result is not None:
            require(
                state is not None and len(state.get("visits", ())) == len(targets),
                "gate trial incomplete",
            )
            if stream is not None:
                stream._prior = state["end"].detach()

    with ExitStack() as ctx:
        ctx.enter_context(root.register_forward_pre_hook(begin))
        ctx.enter_context(root.register_forward_hook(complete, always_call=True))
        ctx.enter_context(source.register_forward_pre_hook(take, with_kwargs=True))
        ctx.enter_context(norm.register_forward_pre_hook(write))
        for i, t in enumerate(targets):
            ctx.enter_context(t.module.register_forward_hook(drive(i, t)))
        try:
            yield unit
        finally:
            current.set(None)
