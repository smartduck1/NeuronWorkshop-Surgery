"""Learn an additional neural edge from paired internal activations.

Discover a small set of recurring directions in the sender. Learn the
receiver response jointly observed with each, without task labels or
readout scores. At inference a soft assignment and a continuous energy
and similarity gate interpolate the existing receiver activations. A
quiet source leaves them unchanged. Test events outside the fitted task.
"""

from __future__ import annotations

from contextlib import contextmanager, ExitStack
from contextvars import ContextVar
import math

import torch
from torch import nn
from torch.nn import functional as F

from .object_store import require
from .systems import finite


def _array(x):
    return (
        isinstance(x, torch.Tensor)
        and x.ndim == 2
        and min(x.shape) > 0
        and x.is_floating_point()
        and finite(x)
    )


def _num(x):
    return type(x) in (int, float) and math.isfinite(x)


def _normalize(x):
    return F.normalize(x, dim=-1, eps=1.0e-12)


def _band(value, lo, hi):
    return ((value - lo) / (hi - lo)).clamp(0.0, 1.0)


class Echo(nn.Module):
    """Explicit edge. Use send on one layer, receive on a later layer.

    drive = (onset, saturated, minimum similarity, full similarity,
    inverse temperature, mix, magnitude). Responses are fitted in the
    native receiver's units. The nonlinear gates never inspect words,
    labels, positions, other samples or future activity.
    """

    def __init__(self, read, write, drive):
        super().__init__()
        require(
            _array(read)
            and _array(write)
            and read.device == write.device
            and len(read) == len(write) >= 2
            and (read.norm(dim=1) > 0).all()
            and isinstance(drive, (list, tuple))
            and len(drive) == 7
            and all(_num(q) for q in drive),
            "bad paired projections",
        )
        v = read.new_tensor(drive, dtype=torch.float32)
        a, b, c, d, e, f, g = v.tolist()
        require(
            finite(v)
            and 0 <= a < b
            and -1.0 <= c < d <= 1.0
            and 0 < e <= 1000
            and 0.0 <= f <= 1.0
            and 0.0 < g <= 100.0,
            "invalid gating or amplitude",
        )
        # Rows are stored as fitted. Reject non-unit centroids on restore.
        r = read.detach().float().contiguous().clone()
        w = write.detach().float().contiguous().clone()
        require(
            finite(r) and finite(w) and (r.norm(dim=1) - 1.0).abs().max() < 1.0e-4,
            "nonfinite projections or nonunit centroids",
        )
        self.register_buffer("read", r)
        self.register_buffer("write", w)
        self.register_buffer("drive", v)
        self.transmission = nn.Identity()
        self.eval()

    @classmethod
    def restore(cls, data):
        require(
            isinstance(data, dict)
            and set(data) == {"read", "write", "drive"}
            and isinstance(data["drive"], torch.Tensor)
            and data["drive"].shape == (7,),
            "bad echo payload",
        )
        return cls(data["read"], data["write"], data["drive"].tolist())

    def adjust(self, *, mix=None, magnitude=None):
        v = self.drive.tolist()
        if mix is not None:
            v[5] = mix
        if magnitude is not None:
            v[6] = magnitude
        return type(self)(self.read, self.write, v)

    def send(self, x):
        require(
            isinstance(x, torch.Tensor)
            and x.ndim >= 2
            and x.size(-1) == self.read.size(1)
            and x.is_floating_point()
            and x.numel()
            and x.device == self.read.device
            and self.read.dtype == self.write.dtype == self.drive.dtype == torch.float32,
            "bad contemporaneous source",
        )
        with torch.autocast(x.device.type, enabled=False):
            a, b, c, d, s, mix, level = self.drive.unbind()
            y = x.float()
            norm = y.norm(dim=-1, keepdim=True)
            similarity = F.linear(y, self.read) / norm.clamp_min(1.0e-12)
            amp = _band(norm, a, b) * _band(similarity.amax(-1, keepdim=True), c, d) * mix
            value = (similarity * s).softmax(-1) @ self.write
            return self.transmission(torch.cat([value * level, amp], dim=-1))

    def receive(self, y, message):
        require(
            isinstance(y, torch.Tensor)
            and isinstance(message, torch.Tensor)
            and y.is_floating_point()
            and y.ndim >= 2
            and y.device == message.device == self.read.device
            and message.dtype == torch.float32
            and y.shape == message[..., :-1].shape
            and y.size(-1) == self.write.size(1),
            "unaligned receiver",
        )
        with torch.autocast(y.device.type, enabled=False):
            old = y.float()
            v = torch.lerp(old, message[..., :-1], message[..., -1:])
            # Preserve even subnormals when no drive is present.
            return torch.where(message[..., -1:] == 0.0, y, v.to(y.dtype))

    def forward(self, x, y):
        return self.receive(y, self.send(x))


@torch.no_grad()
def fit(
    x,
    y,
    *,
    groups,
    minimum=4,
    rounds=64,
    energy=None,
    similarity=(0.2, 0.55),
    temperature=16.0,
    mix=0.8,
    magnitude=1.0,
    max_bytes=512 * 1024**2,
):
    """Spherical clustering and a robust matched response in activation space.

    Supply positive event states only, [events,width], at the same position
    in each layer. Deterministic farthest initialization followed by Lloyd
    steps. No fallback for empty or undersupported regions. Low-energy
    non-events should separately verify the estimated gate. temperature
    is the INVERSE temperature applied to cosine similarities.
    """
    require(
        _array(x)
        and _array(y)
        and x.device == y.device
        and len(x) == len(y)
        and type(groups) is int
        and type(minimum) is int
        and 2 <= groups <= 4096
        and minimum >= 1
        and groups * minimum <= len(x)
        and type(rounds) is int
        and 1 <= rounds <= 1024
        and type(max_bytes) is int
        and max_bytes >= 8 * (8 * (x.numel() + y.numel()) + 4 * groups * len(x) + 32 * len(x)),
        "invalid or excessive paired fit",
    )
    require(
        (energy is None or isinstance(energy, (tuple, list)) and len(energy) == 2)
        and isinstance(similarity, (tuple, list))
        and len(similarity) == 2,
        "two gate endpoints required",
    )
    power = x.double().norm(dim=1)
    require(
        power.min() > 0 and y.double().norm(dim=1).min() > 0,
        "select strictly active calibration pairs",
    )
    v = x.double() / power[:, None]
    picks = []
    # Start at a high-energy direction. Then cover the remaining sphere.
    idx = int(power.argmax())
    scores = v.new_full((len(v),), -2.0)
    for _ in range(groups):
        picks.append(idx)
        scores = torch.maximum(scores, v @ v[idx])
        idx = int(scores.argmin())
    centers = v[picks]
    previous = None
    for t in range(rounds):
        sim = v @ centers.T
        order = sim.argmax(1)
        counts = order.bincount(minlength=groups)
        require(counts.min() > 0, "collapsed direction, lower group count")
        if previous is not None and torch.equal(order, previous):
            break
        previous = order
        nxt = torch.zeros_like(centers).index_add_(0, order, v)
        require(nxt.norm(dim=1).min() > 1.0e-12, "degenerate direction")
        centers = _normalize(nxt)
    sim = v @ centers.T
    pair = sim.topk(2, dim=1)
    order = pair.indices[:, 0]
    counts = order.bincount(minlength=groups)
    require(counts.min() >= minimum, "undersupported paired region")
    # Average directions independently of magnitude. A few unusually
    # strong firings should not dominate either direction or typical size.
    w = y.double()
    dest = []
    for i in range(groups):
        active = w[order == i]
        direction = _normalize(active).mean(0)
        require(direction.norm() > 1.0e-8, "receiver directions cancel")
        dest.append(_normalize(direction) * active.norm(dim=1).median())
    write = torch.stack(dest)
    if energy is None:
        q = float(power.quantile(0.02))
        energy = (0.10 * q, 0.45 * q)
    unit = Echo(centers, write, [*energy, *similarity, temperature, mix, magnitude])
    signal = unit.send(x)
    before = F.cosine_similarity(w, signal[:, :-1].double(), dim=-1)
    report = dict(
        rows=len(v),
        in_width=x.size(1),
        out_width=y.size(1),
        count=groups,
        sizes=counts.tolist(),
        iterations=t + 1,
        drive=unit.drive.tolist(),
        agreement=float(before.median()),
        opposed=int((before <= 0).sum()),
        affinity_min=float(pair.values[:, 0].min()),
        closest_margin=float((pair.values[:, 0] - pair.values[:, 1]).min()),
        dark=int((signal[:, -1] == 0.0).sum()),
    )
    return unit, report


@contextmanager
def connect(root, source, receiver, unit):
    """Temporary, same-position edge on submodule outputs, before any downstream norms."""
    nodes = (source, receiver)
    require(
        isinstance(root, nn.Module)
        and isinstance(unit, Echo)
        and all(isinstance(q, nn.Module) for q in nodes)
        and source is not receiver
        and root not in nodes
        and set(nodes) <= set(root.modules())
        and not set(unit.modules()) & set(root.modules())
        and not hasattr(receiver, "echo_edge")
        and all(not m.training for m in (*root.modules(), *unit.modules())),
        "need distinct unoccupied sites in an isolated eval model",
    )
    phase = ContextVar("echo", default=None)

    def begin(m, args):
        require(phase.get() is None, "nested model trial")
        phase.set({})

    def push(m, args, out):
        active = phase.get()
        require(active is not None and not active, "missing start or repeated sender")
        active["message"] = unit.send(out)

    def pull(m, args, out):
        active = phase.get()
        require(active is not None and "message" in active, "missing, repeated or late sender")
        value = unit.receive(out, active.pop("message"))
        active["complete"] = True
        return value

    def finish(m, args, out):
        active = phase.get()
        phase.set(None)
        if out is not None:
            require(active == dict(complete=True), "incomplete edge traversal")

    receiver.add_module("echo_edge", unit)
    try:
        with ExitStack() as ctx:
            ctx.enter_context(root.register_forward_pre_hook(begin))
            ctx.enter_context(root.register_forward_hook(finish, always_call=True))
            ctx.enter_context(source.register_forward_hook(push))
            ctx.enter_context(receiver.register_forward_hook(pull))
            yield unit
    finally:
        phase.set(None)
        del receiver.echo_edge
