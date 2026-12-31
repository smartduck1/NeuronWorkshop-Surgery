"""Let deeper evidence revise an early sensory write before its readers.

A direct neural link carries the early image, its detected transitions
and the original outgoing activation. Later hidden states drive a second
causal pass through the very same learned transition and projection
weights. Reinstated visual activity enters the same downstream neurons
as the original write. The language model does not run twice.

Freeze both endpoints while attached. Use a fresh cache for each
intervention. The adapter below assumes exclusive evaluation, one early
sensor call, a bias-free linear source and a fixed number of visits to
a deeper control site before the recipients. Keep interventions local
to one adapter when distinguishing early and later causal effects.
"""

from __future__ import annotations
from contextlib import contextmanager, ExitStack
from contextvars import ContextVar
import math

import torch
from torch import nn
from torch.nn import functional as F

from .chord import Chord
from .inner_vision import Forecast
from .bilateral import Transition
from .forks import Fork
from .conduit import Sessions, cache_before, cache_after, Memory
from .scan import State
from .object_store import require


class _Shared(Transition):
    """Alias a frozen cell, separate diagnostic sites, no duplicate persistent parameters."""

    def __init__(self, cell):
        nn.Module.__init__(self)
        require(isinstance(cell, Transition) and not cell.training, "need a frozen movement")
        self.register_buffer("left", cell.left, persistent=False)
        self.register_buffer("right", cell.right, persistent=False)
        self.events = nn.Identity()
        self.states = nn.Identity()
        self.eval()


class Return(nn.Module):
    """Correct a sender with learned information from a subsequent layer.

    supply is the early latent in [batch, time, sites, features], incoming
    is the optical presence, actions are the early detector outputs,
    original is the earlier linear output and late is the reviewer's input.
    Projection and outgoing weights are passed by reference. No labels or
    event times are required. radius bounds the normalized extra channels.
    Use only taps with compatible normalized activity and no unknown bias.
    """

    def __init__(self, sensor, judge, tentative, *, radius=0.01):
        super().__init__()
        require(
            isinstance(sensor, Forecast)
            and isinstance(judge, Chord)
            and not sensor.training
            and not judge.training
            and len(judge.actions) == 1
            and judge.keys.device == sensor.pilot.device
            and type(radius) in (int, float)
            and math.isfinite(radius)
            and 1.0e-12 <= radius <= 0.9999
            and not set(sensor.modules()).intersection(judge.modules()),
            "invalid return pathway",
        )
        self.branch = Fork(_Shared(sensor.motion), tentative)
        self.judge = judge
        self.radius = float(radius)
        self.merge = nn.Identity()
        self.revised = nn.Identity()
        self.eval()

    @property
    def size(self):
        return self.branch.left.size(1) * self.branch.right.size(1)

    @property
    def width(self):
        return 2 * (self.size + 1) + 1 + self.judge.width

    def forward(
        self,
        supply,
        incoming,
        actions,
        original,
        late,
        *,
        sensor,
        weight,
        prior=None,
        max_bytes=256 * 1024**2,
    ):
        require(
            isinstance(sensor, Forecast)
            and sensor.motion.left is self.branch.left
            and sensor.motion.right is self.branch.right
            and sensor.pilot.device == self.branch.left.device,
            "detached movement, recreate the return link after moving a module",
        )
        require(
            isinstance(supply, torch.Tensor)
            and supply.ndim == 4
            and min(supply.shape) > 0
            and supply.shape[2:] == sensor.shape
            and supply.dtype == torch.float32
            and supply.device == sensor.pilot.device,
            "invalid sensory stream",
        )
        n, t = supply.shape[:2]
        require(
            all(
                isinstance(z, torch.Tensor)
                and z.ndim == 3
                and z.numel()
                and z.is_floating_point()
                and z.device == supply.device
                and z.shape[:2] == (n, t)
                for z in [incoming, actions, original, late]
            )
            and incoming.shape == (n, t, 1)
            and actions.size(-1) == len(self.branch.left)
            and actions.dtype == incoming.dtype == supply.dtype
            and isinstance(weight, torch.Tensor)
            and weight.ndim == 2
            and weight.numel()
            and weight.size(0) == original.size(-1)
            and weight.device == original.device
            and weight.dtype == original.dtype
            and type(max_bytes) is int
            and max_bytes > 0,
            "bad return geometry",
        )
        require(
            prior is None
            or (
                isinstance(prior, torch.Tensor)
                and prior.shape == (n, 1, self.width)
                and prior.device == supply.device
                and prior.dtype == torch.float32
            ),
            "invalid review state",
        )
        if prior is None:
            base = lag = None
            carried = incoming.new_zeros(n, 1, 1)
        else:
            base, carried, lag = prior.split((2 * (self.size + 1), 1, self.judge.width), dim=-1)
        with torch.autocast(supply.device.type, enabled=False):
            request, memo = self.judge(late, prior=lag)
            if sensor.skip_idle:
                presence = incoming.new_zeros(()) if prior is None else base[:, :, self.size]
                if not bool((incoming != 0.0).any() | (presence != 0.0).any()):
                    return original, torch.cat(
                        [incoming.new_zeros(n, 1, self.width - self.judge.width), memo], dim=-1
                    )
            states, used, end = self.branch(
                supply, incoming, actions, request, prior=base, max_bytes=max_bytes
            )
            # Carry the correction through subsequent commands. A new
            # observation cancels both the pending and applied revision.
            gates = []
            for u, enter in zip(used.unbind(1), incoming.unbind(1), strict=True):
                carried = torch.lerp(carried, torch.ones_like(carried), u[:, None]) * (
                    1.0 - enter[:, None].clamp(0.0, 1.0)
                )
                gates.append(carried)
            active = torch.cat(gates, 1)
            drive = torch.maximum(used, actions.amax(-1, keepdim=True).clamp(0.0, 1.0))
            exposed = self.merge(active * drive * sensor.limits[4])
            value = sensor.projection(states)
            require(
                isinstance(value, torch.Tensor)
                and value.shape == (n, t, weight.size(1))
                and value.dtype == torch.float32
                and value.device == original.device,
                "invalid sender projection",
            )
            bounded = value * (
                self.radius / value.norm(dim=-1, keepdim=True).clamp_min(self.radius)
            )
            revived = self.revised(F.linear(bounded.to(weight.dtype), weight))
            mixed = torch.lerp(original.float(), revived.float(), exposed)
            out = torch.where(exposed == 0.0, original, mixed.to(original.dtype))
            return out, torch.cat([end, carried, memo], -1)


@contextmanager
def landing(source):
    """Create a silent delivery tap. Wire receivers to this tap inside the context."""
    require(
        isinstance(source, nn.Linear)
        and not source.training
        and source.bias is None
        and not hasattr(source, "return_signal"),
        "occupied or incompatible source",
    )
    tap = nn.Identity().eval()
    source.add_module("return_signal", tap)
    try:
        yield tap
    finally:
        del source.return_signal


@contextmanager
def connect(
    root,
    sensor,
    source,
    control,
    unit,
    *,
    binding,
    visit=1,
    calls=1,
    before=cache_before,
    after=cache_after,
):
    """Deliver one reviewed signal during visit of control on each root call.

    Use landing(source) first. Wire the ordinary recipients to the
    resulting tap. Never reuse decoder state after an error or a change
    to weights, device, cache layout or review conditions.
    """
    require(
        isinstance(root, nn.Module)
        and isinstance(sensor, Forecast)
        and isinstance(unit, Return)
        and isinstance(source, nn.Linear)
        and source.bias is None
        and hasattr(source, "return_signal")
        and isinstance(source.return_signal, nn.Identity)
        and not hasattr(source, "review_path")
        and type(binding) is str
        and binding
        and callable(before)
        and callable(after)
        and type(visit) is int
        and type(calls) is int
        and 1 <= visit <= calls
        and all(m is not root and m in set(root.modules()) for m in (sensor, source, control))
        and len({sensor, source, control}) == 3
        and not set(root.modules()).intersection(unit.modules())
        and all(not m.training for m in (*root.modules(), *unit.modules())),
        "invalid return installation",
    )
    records = Sessions()
    local = ContextVar("return_path", default=None)

    def begin(m, args, kw):
        require(local.get() is None, "concurrent return on a shared decoder")
        cache = before(args, kw)
        old = records.current(cache)
        require(old is None or old.trace.binding == binding, "wrong feedback version")
        local.set(dict(cache=cache, previous=old, count=0))

    def save(name):
        def watch(m, args, out):
            slot = local.get()
            require(
                slot is not None and name not in slot and "result" not in slot,
                "out-of-order early activity",
            )
            slot[name] = out

        return watch

    def first(m, args):
        require(len(args) >= 1, "missing raw sensor")
        save("embedding")(m, args, args[0])

    def review(m, args, late):
        slot = local.get()
        require(slot is not None, "review outside a session")
        slot["count"] += 1
        if slot["count"] != visit:
            return
        require(
            "source" in slot and "embedding" in slot and "enter" in slot and "result" not in slot,
            "late before early",
        )
        old = slot["previous"]
        previous = None if old is None else old.level
        inp = slot.pop("embedding")
        n, t = inp.shape[:2]
        incoming = slot.pop("enter")
        if "actions" in slot:
            events = slot.pop("actions")
        else:
            require(
                sensor.skip_idle
                and not bool(incoming.any())
                and (previous is None or not bool(previous[:, :, unit.size].any())),
                "missing optical activity",
            )
            events = incoming.new_zeros(n, t, len(sensor.motion.left))
            slot["idle"] = True
        # Leave idle text chunks unexpanded. Return() checks shapes before skipping.
        if sensor.skip_idle and "idle" in slot:
            fresh = incoming.new_zeros(n, t, 1, 1).expand(n, t, *sensor.shape)
        else:
            fresh = inp[..., : unit.size].float().reshape(n, t, *sensor.shape) / sensor.scale
        y, end = unit(
            fresh,
            incoming,
            events,
            slot.pop("source"),
            late,
            sensor=sensor,
            weight=source.weight,
            prior=previous,
        )
        slot["result"] = (t, end)
        source.return_signal(y)

    def finish(m, args, out):
        slot = local.get()
        local.set(None)
        if out is None:
            return
        require(
            slot is not None and "result" in slot and slot["count"] == calls,
            "wrong number of control visits",
        )
        cache = after(out)
        if cache is None:
            cache = slot["cache"]
        if cache is None:
            return
        require(slot["cache"] is None or cache is slot["cache"], "cache changed during evaluation")
        n, v = slot["result"]
        if slot["previous"] is not None:
            n += slot["previous"].trace.length
        memo = v.detach().clone()
        state = State(binding, n, (("lag", 1, (memo.size(-1),)),), (memo,))
        records.commit(cache, Memory(state, memo))

    source.add_module("review_path", unit)
    try:
        with ExitStack() as ctx:
            ctx.enter_context(root.register_forward_pre_hook(begin, with_kwargs=True))
            ctx.enter_context(root.register_forward_hook(finish, always_call=True))
            ctx.enter_context(sensor.register_forward_pre_hook(first))
            ctx.enter_context(sensor.enter.register_forward_hook(save("enter")))
            ctx.enter_context(sensor.drives.register_forward_hook(save("actions")))
            ctx.enter_context(source.register_forward_hook(save("source")))
            ctx.enter_context(control.register_forward_hook(review))
            yield records
    finally:
        local.set(None)
        records.clear()
        del source.review_path
