"""Direct multiplicative connections from earlier neurons to later gate rows.

For a permanent graph call Gain(source) and modulate(later, gain, ...).
The optional temporary context attaches that same computation to live
modules for research. It requires exactly one source and one visit per
destination in each root call, equal leading shapes and matching row order.
There's no replay, classifier, I/O or tokenizer in the forward link.
"""

from __future__ import annotations
from contextlib import contextmanager, ExitStack
from dataclasses import dataclass
from contextvars import ContextVar
import math
import torch
from torch import nn
from torch.nn import functional as F
from .bands import _ok
from .graft import _require
from .systems import finite


class Gain(nn.Module):
    """Low-rank quadratic response followed by a clipped linear unit.

    Inputs are paired per token. The design measures existing neural drive.
    The response is 0 at and below floor, 1 at and above ceiling, and
    continuous in between. A false positive can still transfer. Verify
    sources, gains AND behavior over complete prefill and generation runs.
    """

    def __init__(self, projection, floor, ceiling):
        super().__init__()
        _require(
            _ok(projection)
            and 0 <= float(floor) < float(ceiling)
            and math.isfinite(float(ceiling)),
            "invalid projection or interval",
        )
        v = projection.detach().float().clone()
        t = v.new_tensor([float(floor), float(ceiling)])
        _require(
            finite(v) and finite(t) and t[0] < t[1] and v.abs().max() > 0,
            "unusable gain in float32",
        )
        self.projection = nn.Parameter(v, requires_grad=False)
        self.register_buffer("interval", t)
        self.eval()

    def energy(self, source):
        _require(
            isinstance(source, torch.Tensor)
            and source.ndim >= 2
            and source.is_floating_point()
            and source.shape[-1] == self.projection.size(1)
            and source.device == self.projection.device
            and self.projection.dtype == torch.float32
            and self.interval.dtype == torch.float32,
            "wrong link input or precision",
        )
        with torch.autocast(source.device.type, enabled=False):
            return F.linear(source.float(), self.projection).square().sum(-1, keepdim=True)

    def forward(self, source):
        p = self.energy(source)
        a, b = self.interval.unbind()
        return ((p - a) / (b - a)).clamp(0.0, 1.0)

    def payload(self):
        return {k: v.detach().clone() for k, v in self.state_dict().items()}

    @classmethod
    def restore(cls, data):
        _require(
            isinstance(data, dict)
            and set(data) == {"projection", "interval"}
            and all(isinstance(x, torch.Tensor) and x.dtype == torch.float32 for x in data.values())
            and data["interval"].shape == (2,)
            and data["interval"].device == data["projection"].device,
            "invalid link payload",
        )
        return cls(data["projection"], *data["interval"].tolist())


@torch.no_grad()
def calibrate(on, off, rank, *, ridge=0.001, buffer=0.2, max_bytes=256 * 1024**2):
    """Find directions high in one neural population and low in another.

    Fit the uncentered generalized eigenvectors E[xx'] v = lambda
    (E[yy'] + ridge I) v, then calibrate a transition interval wholly
    inside the measured gap. No final answer labels are needed. This
    checks only the supplied states, outside the destination network.
    """
    _require(
        _ok(on)
        and _ok(off)
        and on.size(1) == off.size(1)
        and on.device == off.device
        and type(rank) is int
        and 1 <= rank <= on.size(1)
        and type(ridge) in (int, float)
        and math.isfinite(ridge)
        and ridge > 0
        and type(buffer) in (int, float)
        and 0 < buffer < 0.5
        and type(max_bytes) is int,
        "invalid signal design",
    )
    d = on.size(1)
    _require(
        8 * (14 * d * d + 4 * (on.numel() + off.numel())) <= max_bytes, "link design exceeds budget"
    )

    def moment(x):
        z = x.double()
        return (z.T @ z) / len(z)

    a, b = moment(on), moment(off)
    b.diagonal().add_(ridge)
    _require(finite(a) and finite(b), "invalid signal powers")
    L, c = torch.linalg.cholesky_ex(b)
    _require(not int(c), "unstable signal metric")

    def white(x):
        return torch.linalg.solve_triangular(L, x, upper=False)

    z = white(white(a).T)
    _require(finite(z), "unstable signal whitening")
    s, e = torch.linalg.eigh((z + z.T) / 2.0)
    raw = torch.linalg.solve_triangular(L.T, e[:, -rank:], upper=True).T
    V = F.normalize(raw, dim=1).float()
    base = Gain(V, 0.0, 1.0)
    positive = base.energy(on)
    negative = base.energy(off)
    _require(finite(positive) and finite(negative), "unstable gain")
    lo, hi = float(negative.max()), float(positive.min())
    _require(lo < hi, "overlapping energies, do not install this connection")
    width = hi - lo
    g = Gain(V, lo + buffer * width, hi - buffer * width)
    _require((g(on) == 1).all() and (g(off) == 0).all(), "calibration failed after storage")
    return g, dict(
        rank=rank,
        ridge=ridge,
        live=len(on),
        quiet=len(off),
        lower_live=hi,
        upper_quiet=lo,
        interval=g.interval.tolist(),
    )


def modulate(later, gain, start, width):
    """Apply only to the named gate rows. No thresholding of tokens or results."""
    _require(
        isinstance(later, torch.Tensor)
        and later.ndim >= 2
        and later.is_floating_point()
        and isinstance(gain, torch.Tensor)
        and gain.is_floating_point()
        and later.device == gain.device
        and gain.shape == later.shape[:-1] + (1,)
        and type(start) is int
        and type(width) is int
        and start >= 0
        and width >= 1
        and start + width <= later.size(-1),
        "incompatible gate and source",
    )
    result = later[..., start : start + width] * gain.to(later.dtype)
    if start == 0 and width == later.size(-1):
        return result
    return torch.cat([later[..., :start], result, later[..., start + width :]], -1)


@dataclass(frozen=True)
class Target:
    module: nn.Module
    start: int
    width: int


@contextmanager
def connect(root, source, slots, targets, gain, *, before=False):
    """Temporary graph wiring for an isolated eval model. No cross-call memory.

    Caller must ensure matching causal positions. Pick a root that encloses
    each whole step. Calling a destination alone fails closed. Re-entrant
    calls and repeated visits require an explicit graph instead. Exit the
    context before exporting a model or opening a suffix replay.
    """
    targets = tuple(targets)
    _require(
        isinstance(root, nn.Module)
        and isinstance(source, nn.Module)
        and all(not m.training for m in root.modules())
        and isinstance(gain, Gain)
        and all(
            isinstance(t, Target)
            and isinstance(t.module, nn.Module)
            and type(t.start) is int
            and t.start >= 0
            and type(t.width) is int
            and t.width > 0
            for t in targets
        )
        and targets
        and type(before) is bool,
        "expected isolated model and targets",
    )
    group = [source] + [t.module for t in targets]
    _require(
        len(set(group)) == len(group) and root not in group and set(group) <= set(root.modules()),
        "unknown or duplicate endpoints",
    )
    _require(
        isinstance(slots, torch.Tensor)
        and slots.ndim == 1
        and slots.dtype == torch.long
        and len(slots) == gain.projection.shape[1]
        and len(slots.unique()) == len(slots)
        and slots.min() >= 0,
        "bad source slots",
    )
    ids = slots.detach().to(gain.projection.device).clone()
    maximum = int(ids.max())
    current = ContextVar("live link", default=None)

    def begin(*_):
        _require(current.get() is None, "nested model call")
        current.set((None, frozenset()))

    def finish(m, args, result):
        state = current.get()
        current.set(None)
        if result is not None:
            _require(
                state is not None and state[0] is not None and len(state[1]) == len(targets),
                "link was not fully consumed",
            )

    def save(x):
        state = current.get()
        _require(
            state is not None
            and state[0] is None
            and isinstance(x, torch.Tensor)
            and x.ndim >= 2
            and x.size(-1) > maximum
            and x.device == ids.device,
            "missing step or unexpected source visit",
        )
        current.set((gain(x.index_select(-1, ids)), state[1]))

    def earlier(m, args, result):
        save(result)

    def initial(m, args):
        save(args[0])

    def receiver(index, t):
        def apply(module, args, out):
            state = current.get()
            _require(
                state is not None and state[0] is not None and index not in state[1],
                "source missing or repeated destination",
            )
            current.set((state[0], state[1] | {index}))
            return modulate(out, state[0], t.start, t.width)

        return apply

    with ExitStack() as stack:
        stack.enter_context(root.register_forward_pre_hook(begin))
        stack.enter_context(root.register_forward_hook(finish, always_call=True))
        stack.enter_context(
            source.register_forward_pre_hook(initial)
            if before
            else source.register_forward_hook(earlier)
        )
        for i, t in enumerate(targets):
            stack.enter_context(t.module.register_forward_hook(receiver(i, t)))
        try:
            yield gain
        finally:
            current.set(None)


@torch.no_grad()
def cover(
    on,
    off,
    rank,
    *,
    steps=40,
    trials=4,
    seed=710514,
    ridge=0.001,
    buffer=0.2,
    max_bytes=256 * 1024**2,
):
    """Favor coverage of rare directions over total projected variance.

    Seed a low-dimensional subspace in whitened coordinates. Raise the
    weakest relative signal power while suppressing the strongest quiet
    response. All choices use calibration states only. Solver diagnostics
    are empirical. Use a separate evaluation set and replay the host.
    """
    _require(
        _ok(on)
        and _ok(off)
        and on.size(1) == off.size(1)
        and on.device == off.device
        and all(type(v) is int and v > 0 for v in (rank, steps, trials, max_bytes))
        and type(seed) is int
        and 0 <= seed < 2**63
        and rank <= on.size(1)
        and type(ridge) in (int, float)
        and math.isfinite(ridge)
        and ridge > 0
        and type(buffer) in (int, float)
        and 0 < buffer < 0.5,
        "invalid coverage settings",
    )
    n, d = on.shape
    _require(
        8 * (16 * d * d + 8 * (on.numel() + off.numel()) + 20 * (n + len(off))) <= max_bytes,
        "link design exceeds budget",
    )
    x = on.double()
    y = off.double()
    B = y.T @ y / len(y)
    B.diagonal().add_(ridge)
    L, code = torch.linalg.cholesky_ex(B)
    _require(finite(B) and not int(code) and finite(L), "bad quiet covariance")
    z = torch.linalg.solve_triangular(L, x.T, upper=False).T
    size = z.norm(dim=1)
    _require(finite(size) and (size > 0).all(), "zero or nonfinite positive rows")
    a = z / size[:, None]
    # Normalize for the weakest *direction* separately from raw drive.
    # Sparse sources have single-coordinate rows that high-variance PCA
    # may drop. Actual separation always wins over relative coverage.
    g = torch.Generator(device="cpu").manual_seed(seed)
    best = None
    count = 0
    for t in range(trials):
        w = torch.randn(d, rank, dtype=torch.float64, generator=g).to(z.device)
        for i in range(steps + 1):
            q = torch.linalg.qr(w, mode="reduced").Q
            raw = torch.linalg.solve_triangular(L.T, q, upper=True)
            raw = F.normalize(raw, dim=0)
            v = a @ q
            rel = v.square().sum(1)
            p, u = x @ raw, y @ raw
            power, quiet = p.square().sum(1), u.square().sum(1)
            _require(finite(power) and finite(quiet) and finite(rel), "unstable coverage search")
            low, high = float(power.min()), float(quiet.max())
            gap = low - high
            score = (
                gap > 0,
                min(
                    float(rel.min()),
                    float(d / rank) * max(-1.0, gap / float(size.square().min() * ridge)),
                ),
                gap,
            )
            if best is None or score > best[0]:
                best = (score, raw.T.float().contiguous(), t, i)
            count += 1
            if i == steps:
                break
            # A balanced subgradient step on the unit-column manifold.
            # Use active rows and QR retraction to avoid exploding weights.
            k = min(max(2, rank), n)
            weak = rel.topk(k, largest=False).indices
            update = a[weak].T @ v[weak]
            projection = p[power.argmin()]
            pos = x[power.argmin()]
            addition = pos[:, None] * projection
            j = quiet.argmax()
            addition -= y[j, :, None] * u[j]
            _require(finite(update) and finite(addition), "nonfinite update")

            def unit(m):
                return m / m.norm().clamp_min(1.0e-30)

            grad = unit(update) + 0.4 * unit(
                torch.linalg.solve_triangular(L, addition, upper=False)
            )
            tangent = grad - q @ (q.T @ grad)
            w = q + (0.4 / math.sqrt(i + 1)) * unit(tangent)
    _, v, t, i = best
    trial = Gain(v, 0.0, 1.0)
    pa = trial.energy(on)
    pb = trial.energy(off)
    _require(finite(pa) and finite(pb), "energy overflow")
    hi, lo = float(pa.min()), float(pb.max())
    _require(lo < hi, "no separating connection found")
    gap = hi - lo
    result = Gain(v, lo + buffer * gap, hi - buffer * gap)
    _require(
        (result(on) == 1).all() and (result(off) == 0).all(), "calibration failed after rounding"
    )
    return result, dict(
        rank=rank,
        seed=seed,
        trial=t,
        step=i,
        count=count,
        ridge=ridge,
        live=n,
        quiet=len(y),
        lower_live=hi,
        upper_quiet=lo,
        interval=result.interval.tolist(),
    )
