"""Give a host visual recurrence a one-step prediction before any text.

With two adjacent fully recognized sensors, replace the second camera
state inside Forecast with an anticipated state. The base embedding
stream still carries both actual observations. Only the raw last input
crosses chunk boundaries, so a previous prediction never becomes a new
observation. A nonvisual or partially recognized token breaks the pair.
Use with a trusted sensor adapter on an isolated, sequential decoder.
"""

from __future__ import annotations
from contextlib import contextmanager, ExitStack
from contextvars import ContextVar
import math
import torch
from torch import nn
from .inner_vision import Forecast
from .anticipate import Anticipate
from .object_store import require
from .conduit import cache_before, cache_after, Sessions, Memory
from .scan import State


class Ahead(nn.Module):
    """Operate on raw [batch,time,embedding] supplied to Forecast.

    Forecasting changes which scene is read by the existing projection.
    It can harm questions asking about *now*. Keep the current sensor and
    cut this path when measuring temporal ambiguity. This unit does not
    use a question to decide whether to produce a forecast.
    """

    def __init__(self, mechanism, *, batch=48, max_bytes=256 * 1024**2):
        super().__init__()
        require(
            isinstance(mechanism, Anticipate)
            and not mechanism.training
            and type(batch) is int
            and batch >= 1
            and type(max_bytes) is int
            and max_bytes > 0,
            "invalid anticipation unit or budget",
        )
        self.mechanism = mechanism
        self.batch = batch
        self.max_bytes = max_bytes
        self.written = nn.Identity()
        self.eval()

    def forward(self, x, *, sensor, previous=None):
        require(
            isinstance(sensor, Forecast)
            and sensor.shape == self.mechanism.shape
            and isinstance(x, torch.Tensor)
            and x.ndim == 3
            and x.numel()
            and x.device == self.mechanism.levels.device == sensor.pilot.device
            and x.shape[2] == sensor.width
            and x.is_floating_point()
            and sensor.scale.dtype == torch.float32,
            "incompatible visual forecast",
        )
        n, t, d = x.shape
        require(
            previous is None
            or (
                isinstance(previous, torch.Tensor)
                and previous.shape == (n, 1, d)
                and previous.device == x.device
                and previous.dtype == x.dtype
            ),
            "wrong preceding observation",
        )
        size = math.prod(sensor.shape)
        # Keep this reference raw even when x's last scene is revised.
        end = x[:, -1:]
        if t == 1 and previous is None:
            return x, end
        # Bound known dense buffers before extracting consecutive matches.
        base = n * t * (2 * d * x.element_size() + 64) + n * d * x.element_size()
        require(base <= self.max_bytes, "camera stream exceeds working budget")
        active = sensor.evidence(x)[..., 0] >= sensor.limits[1]
        if previous is None:
            eligible = active[:, 1:] & active[:, :-1]
            origin = 1
        else:
            start = sensor.evidence(previous)[..., 0] >= sensor.limits[1]
            eligible = active & torch.cat([start, active[:, :-1]], dim=1)
            origin = 0
        ij = eligible.nonzero()
        if not len(ij):
            return x, end
        copy = x.clone()
        with torch.autocast(x.device.type, enabled=False):
            for sel in ij.split(self.batch):
                i = sel[:, 0]
                j = sel[:, 1] + origin
                old = x[i, (j - 1).clamp_min(0), :size]
                if previous is not None:
                    old = torch.where(j[:, None] == 0, previous[i, 0, :size], old)
                cur = x[i, j, :size]
                left = old.float().reshape(len(i), *sensor.shape) / sensor.scale
                right = cur.float().reshape(len(i), *sensor.shape) / sensor.scale
                forecast = self.mechanism(left, right, max_bytes=self.max_bytes - base)
                forecast = self.written(forecast)
                value = (forecast.flatten(1) * sensor.scale).to(x.dtype)
                # An abstention must not change a single stored element,
                # even when optical gain is not an exact power of two.
                copy[i, j, :size] = torch.where((forecast == right).flatten(1), cur, value)
        return copy, end


@contextmanager
def connect(root, sensor, unit, *, binding, before=cache_before, after=cache_after):
    """Install after the sensory and review circuits, on one host decoder.

    Run the sensor once per root call. The prepended hook lets both visual
    recipients see the same anticipated state. Keep independent Sessions
    objects aligned with every KV reordering. Discard all caches on error,
    surgery, rollback or changes to the input convention.
    """
    require(
        isinstance(root, nn.Module)
        and isinstance(sensor, Forecast)
        and isinstance(unit, Ahead)
        and sensor is not root
        and sensor in set(root.modules())
        and not hasattr(sensor, "future_path")
        and sensor.shape == unit.mechanism.shape
        and type(binding) is str
        and binding
        and not set(root.modules()).intersection(unit.modules())
        and all(not m.training for m in (*root.modules(), *unit.modules()))
        and callable(before)
        and callable(after),
        "incompatible future connection",
    )
    record = Sessions()
    local = ContextVar("forecast_slot", default=None)

    def begin(m, args, kwargs):
        require(local.get() is None, "nested decoder during forecast")
        cache = before(args, kwargs)
        old = record.current(cache)
        require(old is None or old.trace.binding == binding, "stale forecast memory")
        local.set(dict(cache=cache, old=old))

    def inject(m, args):
        slot = local.get()
        require(slot is not None and "end" not in slot and args, "missing sensor or repeated call")
        history = slot["old"]
        z, end = unit(args[0], sensor=sensor, previous=None if history is None else history.level)
        slot.update(length=z.shape[1], end=end)
        return (z, *args[1:])

    def finish(m, args, result):
        slot = local.get()
        local.set(None)
        if result is None:
            return
        require(slot is not None and "end" in slot, "sensor was bypassed")
        target = after(result)
        if target is None:
            target = slot["cache"]
        if target is None:
            return
        require(slot["cache"] is None or slot["cache"] is target, "changed cache identity")
        n = slot["length"]
        if slot["old"] is not None:
            n += slot["old"].trace.length
        raw = slot["end"].detach().clone()
        state = State(binding, n, (("lag", 1, (raw.size(2),)),), (raw,))
        record.commit(target, Memory(state, raw))

    sensor.add_module("future_path", unit)
    try:
        with ExitStack() as ctx:
            ctx.enter_context(root.register_forward_pre_hook(begin, with_kwargs=True))
            ctx.enter_context(root.register_forward_hook(finish, always_call=True))
            ctx.enter_context(sensor.register_forward_pre_hook(inject, prepend=True))
            yield record
    finally:
        local.set(None)
        record.clear()
        del sensor.future_path
