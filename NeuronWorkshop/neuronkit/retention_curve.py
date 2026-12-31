"""Balance new contrast trials against older positive activations.

A single fit with two right-hand sides represents the entire linear
family w(t) = w_new + t*w_previous. Thresholds must stay above the
strongest negative, which can change with t. The upper envelope of
negative lines determines *all* admissible strengths for each positive.
Keep mandatory positive intervals intersecting; then maximize the number
of optional intervals on the same overlap. Recheck the chosen setting
after storage. Never fit on deployment evaluation cases.
"""

from dataclasses import dataclass
import math

import torch

from .object_store import require
from .refits import Omit, reweight_groups
from .systems import finite
from .conduit import Permission


def _matrix(t):
    return (
        isinstance(t, torch.Tensor)
        and t.ndim == 2
        and min(t.shape) > 0
        and t.is_floating_point()
        and finite(t)
    )


def _num(x):
    return type(x) in (int, float) and math.isfinite(x)


def _hull(negative):
    """Indices potentially strongest at some finite strength."""
    order = negative[:, 1].argsort(stable=True).tolist()
    raw = negative.tolist()
    stack = []
    starts = []
    for i in order:
        a, b = raw[i]
        while stack:
            c, d = raw[stack[-1]]
            if b == d:
                if a <= c:
                    break
                stack.pop()
                starts.pop()
                continue
            point = (c - a) / (b - d)
            require(math.isfinite(point), "nonfinite envelope intersection")
            if point > starts[-1]:
                starts.append(point)
                stack.append(i)
                break
            stack.pop()
            starts.pop()
        else:
            starts.append(-math.inf)
            stack.append(i)
    return stack


@dataclass(frozen=True)
class Range:
    lower: torch.Tensor
    upper: torch.Tensor
    envelope: tuple
    valid: torch.Tensor

    def grouped(self, group):
        """Intersect all intervals in a group, including impossible rows."""
        require(
            isinstance(group, torch.Tensor)
            and group.dtype == torch.long
            and group.device == self.lower.device
            and group.shape == self.lower.shape,
            "bad groups",
        )
        labels, g = group.unique(return_inverse=True, sorted=True)
        x = self.lower.new_full((len(labels),), -torch.inf)
        y = -x
        valid = torch.ones_like(labels, dtype=torch.bool)
        x.scatter_reduce_(0, g, self.lower, "amax")
        y.scatter_reduce_(0, g, self.upper, "amin")
        valid.scatter_reduce_(0, g, self.valid, "amin")
        return labels, Range(x, y, self.envelope, valid & (x <= y))

    def select(self, mandatory=None):
        """Prefer a wide open interval when counts tie. Include isolated endpoints."""
        n = len(self.lower)
        if mandatory is None:
            mandatory = torch.zeros_like(self.valid)
        require(
            isinstance(mandatory, torch.Tensor)
            and mandatory.dtype == torch.bool
            and mandatory.device == self.lower.device
            and mandatory.shape == (n,),
            "wrong protected rows",
        )
        if not self.valid[mandatory].all() or not self.valid.any():
            return None
        if mandatory.any():
            lo = self.lower[mandatory].max()
            hi = self.upper[mandatory].min()
            if lo > hi:
                return None
            a = self.lower.clamp_min(lo)
            b = self.upper.clamp_max(hi)
        else:
            a, b = self.lower, self.upper
        possible = self.valid & (a <= b)
        x = a[possible].sort().values
        y = b[possible].sort().values
        points = torch.cat([x, y]).unique()
        scale = points[1:] - points[:-1]
        mids = points[:-1] + scale * 0.5
        require(finite(mids) or not mids.numel(), "unstable interval midpoints")
        width = torch.cat([scale, torch.zeros_like(points)])
        tests = torch.cat([mids, points])
        coverage = torch.searchsorted(x, tests, right=True) - torch.searchsorted(y, tests)
        best = coverage.amax()
        ix = int(torch.where(coverage == best, width, -1.0).argmax())
        chosen = tests[ix]
        mask = possible & (a <= chosen) & (b >= chosen)
        require(mask.sum() == best and mask[mandatory].all(), "inconsistent sweep")
        return dict(
            strength=float(chosen),
            covered=int(best),
            required=int(mandatory.sum()),
            count=n,
            room=float(width[ix]),
            low=float(a[mask].max()),
            high=float(b[mask].min()),
        )


@torch.no_grad()
def intervals(positive, negative, *, margin=0.1, bounds=(0.0, 4.0), max_bytes=128 * 1024**2):
    """Rows are [intercept, slope]. The gap is inclusive in ideal arithmetic."""
    require(
        _matrix(positive)
        and _matrix(negative)
        and positive.size(1) == negative.size(1) == 2
        and positive.device == negative.device
        and _num(margin)
        and margin > 0
        and isinstance(bounds, (list, tuple))
        and len(bounds) == 2
        and all(_num(k) for k in bounds)
        and bounds[0] < bounds[1]
        and type(max_bytes) is int
        and max_bytes >= 256 * (len(positive) + len(negative)),
        "invalid or excessive strength panel",
    )
    off = negative.double()
    hull = _hull(off)
    x = positive.double()
    first = x.new_full((len(x),), bounds[0])
    last = x.new_full((len(x),), bounds[1])
    valid = torch.ones_like(first, dtype=torch.bool)
    for ix in hull:
        need = (off[ix, 0] - x[:, 0]) + margin
        slope = x[:, 1] - off[ix, 1]
        valid &= (slope != 0) | (need <= 0.0)
        bound = need / torch.where(slope != 0, slope, 1.0)
        require(finite(bound), "unstable threshold")
        first = torch.where(slope > 0.0, torch.maximum(first, bound), first)
        last = torch.where(slope < 0.0, torch.minimum(last, bound), last)
    return Range(first, last, tuple(hull), valid & (first <= last))


@dataclass(frozen=True)
class Path:
    weight: torch.Tensor
    fitted: torch.Tensor
    withheld: torch.Tensor
    positive: torch.Tensor
    groups: torch.Tensor

    def observe(self, x):
        require(
            _matrix(x) and x.size(1) == len(self.weight) and x.device == self.weight.device,
            "unmatched rehearsal inputs",
        )
        return x.detach().double() @ self.weight

    def propose(self, off, strength, *, buffer=0.01, width=0.01):
        """Calibrate on supplied negative lines. Recheck their stored precision."""
        require(
            _matrix(off)
            and off.size(1) == 2
            and all(_num(v) for v in (strength, buffer, width))
            and buffer > 0
            and width > 0,
            "invalid strength or guard",
        )
        t = self.weight.new_tensor([1.0, strength])
        w = (self.weight @ t).float()
        edge = float((off.double() @ t.to(off.device)).max())
        unit = Permission(w, edge + buffer, edge + buffer + width)
        require(float(unit.bounds[0]) > edge, "rounded-away control buffer")
        return unit


@torch.no_grad()
def fit(on, off, groups, previous, *, ridge=0.03, shared=1.0, weight=0.2, max_bytes=1024**3):
    """Paired training and group omission as in selective.fit. Vary rehearsal targets."""
    require(
        _matrix(on)
        and _matrix(off)
        and _matrix(previous)
        and on.device == off.device == previous.device
        and on.shape == off.shape
        and on.size(1) == previous.size(1)
        and isinstance(groups, torch.Tensor)
        and groups.shape == (len(on),)
        and groups.device == on.device
        and groups.dtype == torch.long
        and groups.unique().numel() >= 2
        and all(_num(v) and v > 0 for v in (ridge, shared, weight)),
        "bad paired design",
    )
    n = len(on)
    count = 2 * n + len(previous)
    require(
        type(max_bytes) is int
        and max_bytes >= 8 * (7 * count * on.size(1) + 6 * count**2 + 64 * count),
        "path exceeds memory budget",
    )
    old = previous.double() * math.sqrt(weight)
    x = torch.stack([on.double(), off.double()], 1).flatten(0, 1)
    y = x.new_tensor([[1.0, 0.0], [-1.0, 0.0]]).repeat(n, 1)
    idx = torch.arange(n, device=x.device).repeat_interleave(2)
    u, v = reweight_groups(x, y, idx, mean_weight=shared)
    target = x.new_tensor([0.0, math.sqrt(weight)]).expand(len(old), -1)
    g = groups.repeat_interleave(2)
    order = torch.cat(
        [g.unique(return_inverse=True)[1], torch.arange(len(old), device=x.device) + len(g)]
    )
    model = Omit(torch.cat([u, old]), torch.cat([v, target]), ridge=ridge, max_bytes=max_bytes)
    withheld = model.group_predictions(order, max_bytes=max_bytes)[: 2 * n].unflatten(0, (n, 2))
    natural = withheld + (1.0 / math.sqrt(shared) - 1.0) * withheld.mean(1, keepdim=True)
    values = natural.flatten(0, 1).clone()
    fitted = x @ model.weight
    require(finite(values) and finite(fitted), "nonfinite validation path")
    return Path(model.weight, fitted, values, y[:, 0] > 0, g.clone())
