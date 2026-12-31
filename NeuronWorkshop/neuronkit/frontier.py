"""Find safe strengths by intersecting score inequalities, never a blind grid.

Given two sets of scores on frozen states, interpolate a single scalar in
[0,1]. Each target has to outrank every competing class by the requested
positive margin. A case can group all digits plus a stop, both axes of a
board, different batch layouts, or any conjunction of decisions. One
linear pass replaces a separate dense score pass for every strength.
"""

from __future__ import annotations
from dataclasses import dataclass
import torch
from .graft import _require
from .systems import finite
from .ranking import _expand, _matrix


@dataclass(frozen=True)
class Windows:
    # Group IDs are sorted. An empty group window has lower > upper.
    ids: torch.Tensor
    lower: torch.Tensor
    upper: torch.Tensor
    requires: torch.Tensor
    start_row: torch.Tensor
    end_row: torch.Tensor

    def _valid(self):
        _require(
            self.ids.ndim == 1
            and len(self.ids) > 0
            and self.ids.dtype == torch.long
            and (self.ids[1:] > self.ids[:-1]).all()
            and self.requires.dtype == torch.bool
            and all(
                q.shape == self.ids.shape and q.device == self.ids.device
                for q in (self.lower, self.upper, self.requires, self.start_row, self.end_row)
            )
            and finite(self.lower)
            and finite(self.upper)
            and (self.lower >= 0).all()
            and (self.upper <= 1).all(),
            "damaged windows",
        )

    def at(self, strength):
        """Boolean success per whole case at one interpolation strength."""
        self._valid()
        _require(type(strength) in (int, float) and 0 <= strength <= 1, "invalid strength")
        return (self.lower <= strength) & (self.upper >= strength)

    def protected(self):
        """Closed interval keeping every mandatory case. Return witnesses if empty."""
        self._valid()
        m = self.requires
        if not m.any():
            return dict(ok=True, lower=0.0, upper=1.0, opens=None, closes=None)
        low, i = self.lower.masked_fill(~m, -torch.inf).max(0)
        high, j = self.upper.masked_fill(~m, torch.inf).min(0)
        return dict(
            ok=bool(low <= high),
            lower=float(low),
            upper=float(high),
            opens=dict(group=int(self.ids[i]), row=int(self.start_row[i])),
            closes=dict(group=int(self.ids[j]), row=int(self.end_row[j])),
        )

    def _events(self):
        mask = self.lower <= self.upper
        return self.lower[mask].sort().values, self.upper[mask].sort().values

    def counts(self, strengths):
        """Count successes at many strengths, including unsafe points.

        The result is an integer vector, not a grid by cases matrix.
        The inputs and output stay on the same device.
        """
        self._valid()
        _require(
            isinstance(strengths, torch.Tensor)
            and strengths.ndim == 1
            and strengths.is_floating_point()
            and strengths.device == self.lower.device
            and finite(strengths)
            and (strengths >= 0).all()
            and (strengths <= 1).all(),
            "invalid strengths",
        )
        left, right = self._events()
        x = strengths.double().contiguous()
        return torch.searchsorted(left, x, right=True) - torch.searchsorted(right, x, right=False)

    def best(self):
        """Maximize passing groups inside the protected interval.

        Break ties by the widest constant-membership interval, then the
        smallest midpoint. A zero-width optimum is labelled fragile.
        Floating endpoints, rounding, nonlinear feedback or a changed
        prefix can invalidate the result. Re-evaluate stored finalists.
        """
        safe = self.protected()
        if not safe["ok"]:
            return dict(status="conflict", safe=safe)
        a, b = safe["lower"], safe["upper"]
        left, right = self._events()
        stops = torch.cat((left, right, left.new_tensor([a, b])))
        points = stops[(stops >= a) & (stops <= b)].unique(sorted=True)
        ends = points.roll(-1)
        ends[-1] = points[-1]
        candidates = torch.stack((points, points + (ends - points) * 0.5), dim=1).flatten()
        spans = torch.stack((torch.zeros_like(points), ends - points), dim=1).flatten()
        score = torch.searchsorted(left, candidates, right=True) - torch.searchsorted(
            right, candidates, right=False
        )
        peak = score.max()
        # Adjacent floating point values can have no representable midpoint.
        interior = (candidates > points.repeat_interleave(2)) & (
            candidates < ends.repeat_interleave(2)
        )
        spans.masked_fill_(~interior, 0.0)
        i = int(spans.masked_fill(score != peak, -1).argmax())
        value = float(candidates[i])
        ok = self.at(value)
        _require(
            int(peak) == int(ok.sum()) and not (self.requires & ~ok).any(),
            "event sweep inconsistency",
        )
        return dict(
            status="selected",
            strength=value,
            width=float(spans[i]),
            fragile=not bool(spans[i]),
            correct=int(peak),
            total=len(ok),
            protected=int(self.requires.sum()),
            events=len(points),
            safe=safe,
        )


def _edges(start, end, y, margin):
    a = start.double()
    b = end.double()
    # Slack against each rival at both endpoints.
    v = a.gather(1, y[:, None]) - a - margin[:, None]
    z = b.gather(1, y[:, None]) - b - margin[:, None]
    v.scatter_(1, y[:, None], 0.0)
    z.scatter_(1, y[:, None], 0.0)
    _require(finite(v) and finite(z), "score difference overflow")
    # Opposite signs only. A scaled ratio avoids overflow at large magnitudes.
    unit = torch.maximum(v.abs(), z.abs())
    unit.masked_fill_(unit == 0, 1.0)
    j = v.abs() / unit
    frac = j / (j + z.abs() / unit).clamp_min_(1.0)
    opens = (v < 0) & (z >= 0)
    closes = (v >= 0) & (z < 0)
    bad = ((v < 0) & (z < 0)).any(1)
    low = frac.masked_fill(~opens, 0.0).amax(1).masked_fill(bad, 2.0)
    high = frac.masked_fill(~closes, 1.0).amin(1).masked_fill(bad, -1.0)
    return low, high


@torch.no_grad()
def windows(
    start,
    end,
    truth,
    *,
    group=None,
    required=None,
    margin=0.001,
    max_bytes=256 * 1024**2,
    engine="torch",
):
    """One target per row. Include the maximum frozen competitor as a column.

    start and end have shape [decisions, classes]. The endpoint scores
    should include all scaling and offsets. A group passes only if every
    target in it wins. By default protect all groups where every original
    argmax is correct, including ties broken in the target's favor. Pass
    required as a Boolean per decision. Any required row protects its
    entire group. Set engine='numba' for an optional CPU loop with JIT
    startup cost. The default needs only PyTorch. Fixed activations and affine scores are assumptions.
    """
    _require(
        _matrix(start)
        and _matrix(end)
        and end.shape == start.shape
        and end.device == start.device
        and start.size(1) > 1
        and type(max_bytes) is int
        and max_bytes > 0,
        "invalid scores or budget",
    )
    n, c = start.shape
    dev = start.device

    def vector(z, t):
        return isinstance(z, torch.Tensor) and z.shape == (n,) and z.dtype == t and z.device == dev

    _require(
        vector(truth, torch.long)
        and truth.min() >= 0
        and truth.max() < c
        and (group is None or vector(group, torch.long))
        and (required is None or vector(required, torch.bool)),
        "expected aligned targets, integer groups or Boolean guards",
    )
    size = 8 * (40 * n + 16 * n * c)
    _require(size <= max_bytes, "event sweep exceeds budget")
    need = _expand(margin, n, start)
    _require((need > 0).all(), "positive target margin required")
    _require(type(engine) is str and engine in ("torch", "numba"), "invalid interval engine")
    if engine == "numba":
        from .window_cpu import run

        return run(start, end, truth, need, group, required)
    lower, upper = _edges(start, end, truth, need)
    idx = torch.arange(n, device=dev)
    current = start.argmax(1) == truth
    if group is None:
        return Windows(
            idx, lower, upper, current if required is None else required.clone(), idx, idx
        )
    ids, where = group.unique(sorted=True, return_inverse=True)

    def collapse(items, reduction, at):
        z = items.new_full((len(ids),), at)
        z.scatter_reduce_(0, where, items, reduction)
        return z

    lo = collapse(lower, "amax", 0.0)
    hi = collapse(upper, "amin", 1.0)
    keep = (
        collapse(current.long(), "amin", 1)
        if required is None
        else collapse(required.long(), "amax", 0)
    ).bool()
    a = collapse(idx.masked_fill(lower != lo[where], n), "amin", n)
    b = collapse(idx.masked_fill(upper != hi[where], n), "amin", n)
    return Windows(ids, lo, hi, keep, a, b)


@torch.no_grad()
def grid(
    start,
    end,
    truth,
    strengths,
    *,
    group=None,
    margin=0.001,
    max_bytes=256 * 1024**2,
    engine="torch",
):
    """Count complete passing groups on sorted strengths in [0,1].

    This entry point skips storing witnesses. For explanations, protection,
    maximum safe strength or unsorted queries, use windows instead. Use
    engine='numba' for the optional parallel CPU histogram. JIT and thread
    startup can dominate first use. The routine never changes thread counts.
    """
    _require(
        isinstance(strengths, torch.Tensor)
        and strengths.is_floating_point()
        and strengths.ndim == 1
        and strengths.layout == torch.strided
        and strengths.numel() > 0
        and not strengths.is_meta
        and type(engine) is str
        and engine in ("torch", "numba")
        and type(max_bytes) is int
        and max_bytes >= 64 * len(strengths),
        "need a strength vector within budget and a known backend",
    )
    if engine == "torch":
        _require((strengths[1:] >= strengths[:-1]).all(), "use nondecreasing strengths")
        return windows(
            start, end, truth, group=group, margin=margin, max_bytes=max_bytes - 64 * len(strengths)
        ).counts(strengths)

    def dense(x):
        return isinstance(x, torch.Tensor) and x.layout == torch.strided and x.device.type == "cpu"

    _require(
        all(dense(x) for x in (start, end, truth, strengths))
        and start.ndim == 2
        and start.shape == end.shape
        and len(start) > 0
        and start.size(1) > 1
        and start.is_floating_point()
        and end.is_floating_point()
        and truth.shape == (len(start),)
        and truth.dtype == torch.long
        and (
            group is None
            or dense(group)
            and group.dtype == torch.long
            and group.shape == truth.shape
        )
        and max_bytes >= 64 * len(strengths) + 256 * len(start) + 48 * start.numel(),
        "need CPU scores, labels, groups and workspace",
    )
    if isinstance(margin, torch.Tensor):
        _require(
            dense(margin)
            and margin.shape in ((), truth.shape)
            and (margin.is_floating_point() or margin.dtype in (torch.int32, torch.int64)),
            "bad required margins",
        )
    else:
        _require(type(margin) in (int, float), "bad required margin")
    m = (
        margin
        if isinstance(margin, torch.Tensor) and margin.ndim == 1
        else (torch.as_tensor(margin, dtype=torch.float64, device="cpu").expand(len(start)))
    )
    from .window_cpu import histogram

    return histogram(start, end, truth, m, group, strengths)
