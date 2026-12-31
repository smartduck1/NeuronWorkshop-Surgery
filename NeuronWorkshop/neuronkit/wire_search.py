"""Choose a replacement for each single weight using feasible activation intervals.

For a frozen linear response each case describes an interval of acceptable
replacement values, even with negative slopes. Protected intervals must
overlap. Sort the attainable endpoints, find the densest overlap and pick
one representable point in it. No grid spacing and no gradients are needed.
The result checks the chosen value by a direct response calculation. It is
a proposal for the full model, not permission to publish it.
"""

from __future__ import annotations
from dataclasses import dataclass
import torch
from .graft import _require
from .systems import finite

_TYPES = (torch.float16, torch.bfloat16, torch.float32, torch.float64)


@dataclass(frozen=True)
class Wires:
    original: torch.Tensor
    values: torch.Tensor
    count: torch.Tensor
    valid: torch.Tensor
    protected: torch.Tensor
    before: torch.Tensor
    peak: torch.Tensor
    left: torch.Tensor
    right: torch.Tensor

    def ranking(self, *, improve=True):
        """Column IDs in decreasing coverage, breaking ties by absolute change."""
        keep = self.valid.clone()
        if improve:
            keep &= self.count > self.before.sum()
        ids = keep.nonzero().flatten()
        movement = (self.values[ids].double() - self.original[ids].double()).abs()
        ids = ids[movement.argsort(stable=True)]
        return ids[self.count[ids].argsort(descending=True, stable=True)]

    def change(self, model, name, row, column):
        """Prepare one Ledger patch. Recheck the matching original row first."""
        w = model.get_parameter(name)
        _require(
            w.ndim == 2
            and type(row) is int
            and type(column) is int
            and 0 <= row < len(w)
            and 0 <= column < len(self.values)
            and self.valid[column]
            and w.dtype == self.original.dtype
            and w.device == self.original.device
            and torch.equal(w[row], self.original),
            "invalid target or drifted weight",
        )
        return {
            name: ([row * w.size(1) + column], self.values[column : column + 1].detach().clone())
        }


def _inward(x, dtype, lower):
    # Ceiling / floor in the actual storage dtype. ±inf means an empty
    # intersection when it is on the wrong side of the representable range.
    y = x.to(dtype)
    q = y.double()
    bad = q < x if lower else q > x
    direction = torch.full_like(y, torch.inf if lower else -torch.inf)
    return torch.where(bad, torch.nextafter(y, direction).double(), q)


def _vector(x, n, device):
    t = torch.as_tensor(x, dtype=torch.float64, device=device)
    _require(t.ndim == 0 or t.shape == (n,), "expected scalar or one per row")
    return t.expand(n)


def _scan(x, w, l, h, z, guard, radius, dtype, center, repeats=1):
    """X is features by cases here. Solve one vectorized feature tile."""
    maximum = torch.finfo(dtype).max
    rmin = torch.maximum(w - radius, torch.full_like(w, -maximum))
    rmax = torch.minimum(w + radius, torch.full_like(w, maximum))
    slope = torch.where(x == 0, 1.0, x)
    a = w + (l - z) / slope
    b = w + (h - z) / slope
    good = (z >= l) & (z <= h)
    lower = torch.where(x == 0, torch.where(good, -torch.inf, torch.inf), torch.minimum(a, b))
    upper = torch.where(x == 0, torch.where(good, torch.inf, -torch.inf), torch.maximum(a, b))
    lower = torch.maximum(lower, rmin)
    upper = torch.minimum(upper, rmax)
    # The intersection of all required intervals clips every other case.
    pl = torch.where(guard, lower, -torch.inf).amax(1, keepdim=True)
    ph = torch.where(guard, upper, torch.inf).amin(1, keepdim=True)
    # Guard individual successful visits, award a success only when ALL
    # replicas of that question work. The two constraints are distinct.
    if repeats > 1:
        lower = lower.reshape(len(x), repeats, -1).amax(1)
        upper = upper.reshape(len(x), repeats, -1).amin(1)
    stable = good.reshape(repeats, -1).all(0) if repeats > 1 else good
    left = _inward(torch.maximum(lower, pl), dtype, True)
    right = _inward(torch.minimum(upper, ph), dtype, False)
    possible = (left <= right) & torch.isfinite(left) & torch.isfinite(right)
    # Sorting upper limits separately handles repeated endpoints inclusively.
    start = torch.where(possible, left, torch.inf).sort(1).values
    stop = torch.where(possible, right, torch.inf).sort(1).values
    ended = torch.searchsorted(stop, start, right=False)
    coverage = torch.arange(1, len(stable) + 1, device=z.device) - ended
    coverage.masked_fill_(~torch.isfinite(start), 0)
    peak = coverage.amax(1, keepdim=True)
    # For a peak starting at s the first remaining upper endpoint is the
    # end of this connected region. Prefer the peak closest to old weight.
    end = stop.gather(1, ended.clamp_max_(len(stable) - 1))
    dist = torch.maximum(start - w, w - end).clamp_min_(0.0)
    dist.masked_fill_(coverage != peak, torch.inf)
    j = dist.argmin(1, keepdim=True)
    p = start.gather(1, j)
    q = end.gather(1, j)
    peak_found = (peak > 0) & torch.isfinite(p) & torch.isfinite(q) & (q >= p)
    p = torch.where(peak_found, p, w)
    q = torch.where(peak_found, q, w)
    nearest = torch.minimum(torch.maximum(w, p), q)
    if center:
        # Avoid huge midpoints when one end is only the dtype's limit.
        mid = p * 0.5 + q * 0.5
        bounded = (p.abs() < maximum) & (q.abs() < maximum)
        v = torch.where(bounded, mid, nearest)
    else:
        v = nearest
    picked = v.to(dtype).double().clamp(min=p, max=q)

    def check(new):
        pred = z + x * (new - w)
        hit = (pred >= l) & (pred <= h) & torch.isfinite(pred)
        ok = (hit | ~guard).all(1, keepdim=True) & torch.isfinite(pred).all(1, keepdim=True)
        ok &= (new - w).abs() <= radius
        if repeats > 1:
            hit = hit.reshape(len(x), repeats, -1).all(1)
        return hit.sum(1, keepdim=True), ok

    count, valid = check(picked)
    # An analytically computed endpoint can miss after floating arithmetic.
    # Try the plateau interior before giving up. Never claim the unverified peak.
    retry = peak_found & (~valid | (count < peak))
    if retry.any():
        alt = (p * 0.5 + q * 0.5).to(dtype).double().clamp(min=p, max=q)
        hits, allowed = check(alt)
        replace = retry & allowed & (~valid | (hits > count))
        picked = torch.where(replace, alt, picked)
        count = torch.where(replace, hits, count)
        valid = valid | replace
    # No action is preferable to an equal or worse outcome if possible.
    stay = (good | ~guard).all() & (~valid | (count <= stable.sum()))
    picked = torch.where(stay, w, picked)
    count = torch.where(stay, stable.sum(), count)
    valid = valid | stay
    valid &= torch.isfinite(picked)
    picked = torch.where(valid, picked, w)
    count = torch.where(valid, count, -1)
    return tuple(v.flatten() for v in (picked.to(dtype), count, valid, peak, p, q))


@torch.no_grad()
def scan_row(
    weight,
    slopes,
    lower,
    upper,
    *,
    origin=None,
    required=None,
    radius=torch.inf,
    center=True,
    max_bytes=256 * 1024**2,
):
    """Explore *independent* single-cell edits for one weight row.

    weight is [features]. slopes is [cases, features] or
    [repeats, cases, features] in aligned case order. A case with response
    z sees z + slopes[i,j] * (value - weight[j]) when replacing column j.
    z defaults to slopes @ weight computed in float64. Supply origin for a
    measured starting value or constant offset. The default protection set
    is every currently feasible case. Explicit required overrides it.

    With repeats, supply lower, upper and required as [repeats,cases]
    (bounds may also be scalar). Each required visit is protected even if a
    different visit for that question was wrong. Counts and before are per
    question, requiring the intersection across repeats. The reported
    protected mask retains both axes. Track case IDs independently.

    radius is an absolute change limit per cell or a scalar. The scratch
    budget excludes caller inputs, return arrays and vendor sort workspace.
    peak is the analytical overlap count, count is the rechecked value
    (or -1 if ineligible). Report rounding discrepancies. Never stack
    proposals from the same sweep without re-evaluating them together.
    """
    _require(
        isinstance(weight, torch.Tensor)
        and weight.ndim == 1
        and weight.dtype in _TYPES
        and finite(weight)
        and isinstance(slopes, torch.Tensor)
        and slopes.ndim in (2, 3)
        and slopes.size(-1) == len(weight)
        and slopes.dtype in _TYPES
        and slopes.device == weight.device
        and finite(slopes)
        and type(max_bytes) is int
        and type(center) is bool,
        "invalid weight, inputs or budget",
    )
    shape = slopes.shape[:-1]
    repeats = 1 if slopes.ndim == 2 else slopes.size(0)
    n, d = slopes.numel() // len(weight), len(weight)
    dev = weight.device
    batch = max_bytes // (n * 288 + 2048)
    _require(batch > 0, "workspace too small for a single coordinate")

    def bounds(t):
        a = torch.as_tensor(t, dtype=torch.float64, device=dev)
        _require(a.shape in ((), shape), "expected scalar or one bound per visit")
        return a.expand(shape).reshape(-1)

    lo, hi = map(bounds, (lower, upper))
    _require(((hi >= lo) & (hi > -torch.inf) & (lo < torch.inf)).all(), "invalid response interval")
    cap = _vector(radius, d, dev)
    _require((cap >= 0).all(), "negative radius")
    if origin is None:
        # Avoid forcing conversion of an entire large input panel at once.
        rows = max(1, max_bytes // (d * 16))
        _require(d * 16 <= max_bytes, "workspace too small to form baseline")
        z = torch.cat(
            [
                x.double() @ weight.double()
                for a in (slopes if slopes.ndim == 3 else (slopes,))
                for x in a.split(rows)
            ]
        )
    else:
        z = origin
        _require(
            isinstance(z, torch.Tensor)
            and z.shape == shape
            and z.is_floating_point()
            and z.device == dev,
            "unaligned origin",
        )
        z = z.double().reshape(-1)
    _require(finite(z), "nonfinite baseline")
    good = (z >= lo) & (z <= hi)
    must = good.view(shape) if required is None else required
    _require(
        isinstance(must, torch.Tensor)
        and must.shape == shape
        and must.device == dev
        and must.dtype == torch.bool,
        "invalid protection mask",
    )
    batches = []
    for j in range(0, d, batch):
        s = slice(j, j + batch)
        x = slopes[..., s].reshape(n, -1).T.double().contiguous()
        batches.append(
            _scan(
                x,
                weight[s, None].double(),
                lo,
                hi,
                z,
                must.reshape(-1),
                cap[s, None],
                weight.dtype,
                center,
                repeats,
            )
        )
    v, c, ok, peak, p, q = map(torch.cat, zip(*batches))
    return Wires(
        weight.detach().clone(),
        v,
        c,
        ok,
        must.clone(),
        good.reshape(repeats, -1).all(0),
        peak,
        p,
        q,
    )
