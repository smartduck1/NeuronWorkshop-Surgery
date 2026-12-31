"""Let a measured signal protect older paths through recurrent visits.

A trained quadratic Gain at one source modulates selected output slices
in a declared order, including repeat visits to the same projection.
The floor limits how much the route can attenuate. Nothing is written to
the stored neuron weights. Use an up projection to scale a contribution
before shared normalization without changing its gate parameters.
"""

from __future__ import annotations
import math
from contextlib import contextmanager, ExitStack
from contextvars import ContextVar
import torch
from torch import nn
from .object_store import require
from .synapse import Gain, Target, modulate
from .graph_watch import unchanged


@contextmanager
def connect(root, source, slots, schedule, gain, *, before=False, floor=1.0 / 1024.0):
    """Allow repeated visits in schedule, an ordered list of synapse.Target.

    source should be a module visited once per call. Select a vector of
    int64 slot indices from its output, or its first positional argument
    with before=True. All endpoints must share row and token order.
    Never retain a KV cache past a surgery. The default floor preserves
    some activity when the measured drive is absent. Tiny results may
    still round to zero. A floor of 1 is the identity control.
    """
    schedule = tuple(schedule)
    require(
        isinstance(root, nn.Module)
        and isinstance(source, nn.Module)
        and isinstance(gain, Gain)
        and type(before) is bool
        and type(floor) in (int, float)
        and math.isfinite(floor)
        and 0 <= floor <= 1.0
        and all(not m.training for m in (*root.modules(), *gain.modules())),
        "eval graph and finite floor required",
    )
    require(
        schedule
        and all(
            isinstance(s, Target)
            and isinstance(s.module, nn.Module)
            and type(s.start) is int
            and type(s.width) is int
            and s.start >= 0
            and s.width >= 1
            for s in schedule
        ),
        "need a visit schedule of channel slices",
    )
    modules = set(root.modules())
    targets = tuple(dict.fromkeys(t.module for t in schedule))
    require(
        root is not source
        and source in modules
        and root not in targets
        and source not in targets
        and set(targets) <= modules
        and not modules.intersection(gain.modules()),
        "invalid or aliased endpoints",
    )
    require(
        isinstance(slots, torch.Tensor)
        and slots.layout == torch.strided
        and slots.ndim == 1
        and slots.dtype == torch.long
        and not slots.is_meta
        and slots.numel() == gain.projection.size(1)
        and slots.min() >= 0
        and slots.unique().numel() == slots.numel(),
        "invalid source slots",
    )
    idx = slots.to(gain.projection.device, copy=True)
    last = int(idx.max())
    data = ContextVar("recurrent projection", default=None)

    # Keep an explicit stack to avoid clearing a parent's state when a
    # forbidden nested call raises and its always_call hook fires.
    def start(m, args):
        stack = data.get() or ()
        data.set(stack + ((None, 0),))
        require(not stack, "nested root")

    def state():
        stack = data.get()
        require(stack and len(stack) == 1, "need one active root call")
        return stack[0]

    def send(x):
        existing, _ = state()
        require(
            existing is None
            and isinstance(x, torch.Tensor)
            and x.ndim >= 2
            and x.device == idx.device
            and x.size(-1) > last,
            "unexpected source",
        )
        z = gain(x.index_select(-1, idx))
        if floor == 1.0:
            z = torch.ones_like(z)
        elif floor:
            z = 1.0 - (1.0 - z) * (1.0 - floor) if floor >= 0.5 else floor + (1.0 - floor) * z
        data.set(((z, 0),))

    def pre(m, args):
        require(args, "missing source input")
        send(args[0])

    def post(m, args, z):
        send(z)

    def receive(m, args, z):
        g, i = state()
        require(
            g is not None and i < len(schedule) and schedule[i].module is m,
            "unexpected destination order",
        )
        t = schedule[i]
        y = modulate(z, g, t.start, t.width)
        data.set(((g, i + 1),))
        return y

    def finish(m, args, z):
        stack = data.get() or ()
        if not stack:
            require(z is None, "root start skipped")
            return
        signal, n = stack[-1]
        data.set(stack[:-1] or None)
        if z is not None:
            require(signal is not None and n == len(schedule), "incomplete recurrent traversal")

    with unchanged(root), ExitStack() as context:
        context.enter_context(root.register_forward_pre_hook(start, prepend=True))
        context.enter_context(root.register_forward_hook(finish, always_call=True))
        context.enter_context(
            source.register_forward_pre_hook(pre) if before else source.register_forward_hook(post)
        )
        for site in targets:
            context.enter_context(site.register_forward_hook(receive))
        try:
            yield gain
        finally:
            data.set(None)
