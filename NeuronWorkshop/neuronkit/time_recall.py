"""Reactivate a temporal view through a shared visual sender inside the decoder.

Install after inner_vision, reentry and future_wire. Raw sights arrive
before the predictor. Reviewed sights arrive afterwards. A later hidden
stream can learn to select an earlier, current or anticipated picture.
One fixed visual-to-neuron matrix handles every view. No target codes,
lookahead frames, prompt strings or known trigger positions enter this
path. The neural detector has no access to the correct location.

Use a model only in exclusive evaluation mode. Match every reordered
or forked KV batch in all Sessions and discard state on any failed
call, intervention change or change of weights.
"""

from __future__ import annotations
from contextlib import contextmanager, ExitStack
from contextvars import ContextVar
import math
import torch
from torch import nn
from torch.nn import functional as F
from .object_store import require
from .time_bank import Register
from .conduit import Sessions, Memory, cache_before, cache_after
from .scan import State
from .inner_vision import Forecast
from .future_wire import Ahead
from .systems import finite


class Select(nn.Module):
    """Three affine response directions with activity and separation bands.

    Rows in the weight matrix stand for past, present and anticipated
    time respectively. Use a learned inactivity region. Unsupported or
    tied evidence produces no write. No lexical lookup table is needed.
    """

    def __init__(self, weight, bias, bands, *, normalize=False):
        super().__init__()
        require(
            all(
                isinstance(t, torch.Tensor)
                and t.is_floating_point()
                and t.device == weight.device
                and finite(t)
                for t in [weight, bias, bands]
            )
            and weight.ndim == 2
            and weight.size(0) == 3
            and bias.shape == (3,)
            and bands.shape == (2, 2)
            and type(normalize) is bool,
            "invalid time projections",
        )
        for name, val in (("weight", weight), ("bias", bias), ("bands", bands)):
            self.register_buffer(name, val.float().detach().clone().contiguous())
        require(
            all(finite(t) for t in self.buffers())
            and bool((self.bands[:, 0] < self.bands[:, 1]).all())
            and float(self.bands[1, 0]) >= 0.0,
            "indistinct time bands",
        )
        self.normalize = normalize
        self.evidence = nn.Identity()
        self.eval()

    def forward(self, hidden):
        require(
            isinstance(hidden, torch.Tensor)
            and hidden.ndim == 3
            and hidden.numel()
            and hidden.is_floating_point()
            and hidden.device == self.weight.device
            and self.weight.dtype == torch.float32
            and hidden.size(-1) == self.weight.size(1),
            "unexpected hidden stream",
        )
        with torch.autocast(hidden.device.type, enabled=False):
            x = F.normalize(hidden.float(), dim=-1) if self.normalize else hidden.float()
            v = self.evidence(F.linear(x, self.weight, self.bias))
            values, idx = v.topk(2, dim=2)
            high = values[..., :1]
            gap = high - values[..., 1:]

            def strength(signal, band):
                return ((signal - band[0]) / (band[1] - band[0])).clamp(0.0, 1.0)

            rate = strength(high, self.bands[0]) * strength(gap, self.bands[1])
            rate = torch.where(torch.isfinite(v).all(-1, keepdim=True), rate, 0.0)
            return torch.zeros_like(v).scatter(-1, idx[..., :1], rate)


class Recall(nn.Module):
    """Supply already computed sensory states and a later hidden stream.

    The register is maintained even when no recall is triggered. The
    master output remains bit-identical on unused steps. Interchange or
    ablate .views, .called or .readout to test the information route.
    """

    def __init__(self, selector, *, radius=0.002, batch=48, max_bytes=384 * 1024**2):
        super().__init__()
        require(
            isinstance(selector, nn.Module)
            and not selector.training
            and type(radius) in (int, float)
            and 1.0e-12 <= radius <= 1.0
            and type(batch) is int
            and batch >= 1
            and type(max_bytes) is int
            and max_bytes > 0,
            "invalid temporal reader settings",
        )
        self.selector = selector
        self.radius = radius
        self.batch = batch
        self.max_bytes = max_bytes
        self.registers = Register()
        self.called = nn.Identity()
        self.views = nn.Identity()
        self.readout = nn.Identity()
        self.eval()

    def forward(self, raw, predicted, incoming, hidden, original, *, sensor, weight, prior=None):
        require(
            isinstance(sensor, Forecast)
            and isinstance(raw, torch.Tensor)
            and raw.ndim == 3
            and raw.size(2) == sensor.width
            and raw.numel()
            and all(
                isinstance(v, torch.Tensor)
                and v.ndim == 3
                and v.is_floating_point()
                and v.numel()
                and v.device == raw.device
                and v.shape[:2] == raw.shape[:2]
                for v in (raw, predicted, incoming, hidden, original)
            )
            and predicted.shape == raw.shape
            and raw.dtype == predicted.dtype
            and incoming.size(2) == 1
            and sensor.scale.device == raw.device
            and sensor.scale.dtype == torch.float32
            and isinstance(weight, torch.Tensor)
            and weight.ndim == 2
            and weight.device == raw.device
            and weight.dtype == original.dtype
            and weight.shape[0] == original.shape[2],
            "unmatched sensory inputs",
        )
        n, t = raw.shape[:2]
        width = math.prod(sensor.shape)
        live = min(self.batch, n * t)
        reserve = n * t * (
            256 + 4 * hidden.shape[2] + original.element_size() * original.shape[2]
        ) + (live * 4 * (width * 22 + weight.shape[1] * 8 + weight.shape[0] * 5))
        require(self.max_bytes > reserve, "recall workspace exceeded")
        with torch.autocast(raw.device.type, enabled=False):
            bank = self.registers(
                raw[..., :width],
                predicted[..., :width],
                incoming,
                prior=prior,
                max_bytes=self.max_bytes - reserve,
            )
            cue = self.selector(hidden)
            require(
                isinstance(cue, torch.Tensor)
                and cue.shape == (n, t, 3)
                and cue.device == raw.device
                and cue.dtype == torch.float32,
                "bad time signal",
            )
            # Never read a phase on the same step as an observation.
            usable = bank.valid[..., None] & (incoming == 0.0)
            clean = torch.where(torch.isfinite(cue), cue.clamp(0.0, 1.0), 0.0)
            active = self.called(torch.where(usable, clean, 0.0))
            strength = active.sum(2)
            points = (strength > 0.0).nonzero()
            if not len(points):
                return original, bank.end
            out = original.clone()
            for group in points.split(self.batch):
                i, j = group.unbind(1)
                images = self.views(bank._take(i, j).float() / sensor.scale)
                rates = active[i, j]
                selected = (images * rates[..., None]).sum(1) / strength[i, j, None].clamp_min(
                    1.0e-12
                )
                map_ = selected.reshape(len(i), 1, *sensor.shape)
                value = sensor.projection(map_)
                require(
                    value.shape == (len(i), 1, weight.size(1)) and value.dtype == torch.float32,
                    "projection incompatible with recall",
                )
                x = value[:, 0]
                bounded = x * (self.radius / x.norm(dim=1, keepdim=True).clamp_min(self.radius))
                revived = self.readout(F.linear(bounded.to(weight.dtype), weight))
                gate = strength[i, j, None].clamp(0.0, 1.0) * sensor.limits[4]
                a = original[i, j]
                mixed = torch.lerp(a.float(), revived.float(), gate)
                out[i, j] = torch.where(gate == 1.0, revived, mixed.to(original.dtype))
        return out, bank.end


@contextmanager
def connect(
    root,
    sensor,
    control,
    source,
    unit,
    *,
    binding,
    visit=1,
    calls=1,
    before=cache_before,
    after=cache_after,
):
    """Join an existing sender after the feedback and prediction links.

    Supply the same late control node and visit used for reentry. One
    delivery is expected per root call. The adapter observes both inputs
    to the early visual path, bracketing the already installed predictor.
    """
    tap = getattr(source, "return_signal", None)
    require(
        isinstance(root, nn.Module)
        and isinstance(source, nn.Linear)
        and source.bias is None
        and isinstance(tap, nn.Identity)
        and isinstance(sensor, Forecast)
        and isinstance(getattr(sensor, "future_path", None), Ahead)
        and isinstance(unit, Recall)
        and not hasattr(source, "time_recall")
        and type(binding) is str
        and binding
        and type(visit) is int
        and type(calls) is int
        and 1 <= visit <= calls
        and callable(before)
        and callable(after)
        and len({sensor, control, source, tap, root}) == 5
        and all(m in set(root.modules()) for m in (sensor, control, source, tap))
        and not set(root.modules()).intersection(unit.modules())
        and all(not m.training for m in (*unit.modules(), *root.modules())),
        "invalid temporal installation",
    )
    record = Sessions()
    local = ContextVar("time_recall", default=None)

    def begin(m, args, kw):
        require(local.get() is None, "nested time-aware call")
        cache = before(args, kw)
        old = record.current(cache)
        require(old is None or old.trace.binding == binding, "different recall binding")
        local.set(dict(cache=cache, old=old, visits=0))

    def pin(key, x):
        slot = local.get()
        require(
            slot is not None and key not in slot and "updated" not in slot,
            "repeated or late temporal input",
        )
        slot[key] = x

    def raw(m, args):
        pin("raw", args[0])

    def forecast(m, args):
        pin("predicted", args[0])

    def confidence(m, args, result):
        pin("confidence", result)

    def listen(m, args, result):
        slot = local.get()
        require(slot is not None, "control outside decoder")
        slot["visits"] += 1
        if slot["visits"] == visit:
            pin("control", result)

    def deliver(m, args):
        slot = local.get()
        require(
            slot is not None
            and len(args) == 1
            and slot["visits"] == visit
            and "updated" not in slot
            and all(k in slot for k in ("raw", "predicted", "confidence", "control")),
            "missed early signal, wrong control visit or repeated delivery",
        )
        old = slot["old"]
        y, end = unit(
            slot.pop("raw"),
            slot.pop("predicted"),
            slot.pop("confidence"),
            slot.pop("control"),
            args[0],
            sensor=sensor,
            weight=source.weight,
            prior=None if old is None else old.level,
        )
        slot["updated"] = (y.shape[1], end)
        return (y,)

    def finish(m, args, result):
        slot = local.get()
        local.set(None)
        if result is None:
            return
        require(
            slot is not None and "updated" in slot and slot["visits"] == calls,
            "missing temporal delivery",
        )
        target = after(result)
        if target is None:
            target = slot["cache"]
        if target is None:
            return
        require(slot["cache"] is None or target is slot["cache"], "changed cache identity")
        length, end = slot["updated"]
        if slot["old"] is not None:
            length += slot["old"].trace.length
        memo = end.detach().clone()
        state = State(binding, length, (("lag", 1, (memo.size(2),)),), (memo,))
        record.commit(target, Memory(state, memo))

    source.add_module("time_recall", unit)
    try:
        with ExitStack() as ctx:
            ctx.enter_context(root.register_forward_pre_hook(begin, with_kwargs=True))
            ctx.enter_context(root.register_forward_hook(finish, always_call=True))
            ctx.enter_context(sensor.register_forward_pre_hook(raw, prepend=True))
            ctx.enter_context(sensor.register_forward_pre_hook(forecast))
            ctx.enter_context(sensor.enter.register_forward_hook(confidence))
            ctx.enter_context(control.register_forward_hook(listen, prepend=True))
            ctx.enter_context(tap.register_forward_pre_hook(deliver, prepend=True))
            yield record
    finally:
        local.set(None)
        record.clear()
        del source.time_recall
