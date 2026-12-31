"""Which individual changes can meet every bound? Which rows disagree?

One streaming pass gives the limiting pair of requirements for each
incoming weight. A discrepancy can be a genuine impossibility for a
single-cell edit, a storage gap or a numerical boundary. A second tool
tries progressively larger subsets of the same row. No edits are applied.
"""

from __future__ import annotations
import math
from dataclasses import dataclass
import torch
from .graft import _require
from .systems import finite
from .bounds import _inputs, _probe, repair
from .wire_search import _inward, _TYPES


@dataclass(frozen=True)
class Windows:
    lower: torch.Tensor
    upper: torch.Tensor
    first: torch.Tensor
    last: torch.Tensor
    smallest: torch.Tensor
    largest: torch.Tensor
    real: torch.Tensor
    stored: torch.Tensor

    def reasons(self, feature):
        """Rows can be -1 when a radius or dtype limit is the active constraint."""
        _require(type(feature) is int and 0 <= feature < len(self.real), "invalid feature")
        a = bool(self.real[feature])
        b = bool(self.stored[feature])

        def unpack(x):
            v = float(x[feature])
            return v if math.isfinite(v) else ("+inf" if v > 0 else "-inf")

        return dict(
            lower_case=int(self.first[feature]),
            upper_case=int(self.last[feature]),
            lower=unpack(self.lower),
            upper=unpack(self.upper),
            status="candidate" if b else "rounding" if a else "conflict",
        )


@torch.no_grad()
def windows(weight, states, lower, upper, *, radius=None, tolerance=0.0, max_bytes=256 * 1024**2):
    """Admissible replacements for each weight in isolation, without sorting.

    Returns replacement values in weight units. Uses double arithmetic,
    including the original x @ w. Endpoints near rounding boundaries must
    be checked with the actual kernel before trusting feasibility. The byte
    budget controls the temporary feature tiles.
    """
    lo, hi = _inputs(weight, states, lower, upper, radius, tolerance)
    n, d = states.shape
    _require(
        weight.dtype in _TYPES and type(max_bytes) is int and max_bytes >= d * 144,
        "insufficient budget",
    )
    rows = max(1, max_bytes // (144 * d))
    base = weight.double()
    a = base - radius if radius is not None else torch.full_like(base, -torch.inf)
    b = base + radius if radius is not None else torch.full_like(base, torch.inf)
    first = torch.full((d,), -1, device=base.device, dtype=torch.long)
    last = first.clone()
    for j in range(0, n, rows):
        s = slice(j, j + rows)
        x = states[s].double()
        z = x @ base
        _require(finite(z), "drive overflow")
        l = (lo[s] - tolerance - z)[:, None]
        h = (hi[s] + tolerance - z)[:, None]
        nonzero = x != 0
        slope = torch.where(nonzero, x, 1.0)
        lower = torch.where(x >= 0, l, h) / slope
        upper = torch.where(x >= 0, h, l) / slope
        lower = torch.where(nonzero, lower, torch.where(l <= 0, -torch.inf, torch.inf))
        upper = torch.where(nonzero, upper, torch.where(h >= 0, torch.inf, -torch.inf))
        u, ia = lower.max(0)
        v, ib = upper.min(0)
        ca, cb = base + u, base + v
        first = torch.where(ca > a, j + ia, first)
        last = torch.where(cb < b, j + ib, last)
        a = torch.maximum(a, ca)
        b = torch.minimum(b, cb)
    real = (a <= b) & (a < torch.inf) & (b > -torch.inf)
    # Infinite open sides include all finite values of the storage dtype.
    maxval = torch.finfo(weight.dtype).max
    low = _inward(a.clamp_min(-maxval), weight.dtype, True)
    high = _inward(b.clamp_max(maxval), weight.dtype, False)
    stored = real & (low <= high) & torch.isfinite(low) & torch.isfinite(high)
    return Windows(a, b, first, last, low, high, real, stored)


@dataclass(frozen=True)
class Sparse:
    weight: torch.Tensor | None
    indices: torch.Tensor
    report: dict
    original: torch.Tensor

    def change(self, model, name, row, previous):
        """Build a sparse patch after checking the original row. Reject a no-op."""
        _require(self.weight is not None and len(self.indices), "empty or failed sparse repair")
        w = model.get_parameter(name)
        _require(
            w.ndim == 2
            and type(row) is int
            and 0 <= row < len(w)
            and w.dtype == previous.dtype == self.weight.dtype
            and w.device == previous.device == self.weight.device
            and torch.equal(w[row], previous)
            and torch.equal(previous, self.original)
            and torch.equal((self.weight != previous).nonzero().flatten(), self.indices),
            "different baseline or row",
        )
        return {
            name: (
                (row * w.size(1) + self.indices).tolist(),
                self.weight[self.indices].detach().clone(),
            )
        }


@torch.no_grad()
def sparse_repair(
    weight,
    states,
    lower,
    upper,
    *,
    order=None,
    sizes=(1, 2, 4, 8, 16, 32, 64, 128),
    tolerance=0.0,
    clearance=0.0,
    radius=None,
    chunk=4096,
    refine=True,
    **options,
):
    """Try a ranked sequence of support sizes with complete stored-weight checks.

    Choose a feature ordering or let the solver rank the movement in a
    dense pilot. If refine is enabled, bisect a successful prefix. Failed
    searches are not infeasibility proofs. A returned support is a feasible
    instance, with no general claim of minimum cardinality. All other kwargs
    pass to bounds.repair. No automatic relaxation or replacement of guards.
    """
    lo, hi = _inputs(weight, states, lower, upper, radius, tolerance)
    d = len(weight)
    _require(
        type(chunk) is int
        and chunk > 0
        and type(refine) is bool
        and math.isfinite(clearance)
        and clearance >= 0
        and isinstance(sizes, (list, tuple))
        and len(sizes) > 0
        and all(type(k) is int and k > 0 for k in sizes),
        "invalid support schedule",
    )
    levels = sorted({min(k, d) for k in sizes})
    x0 = _probe(states, weight, chunk)
    good = (x0 >= lo - tolerance) & (x0 <= hi + tolerance)
    empty = torch.empty(0, device=weight.device, dtype=torch.long)
    report = dict(initial_misses=int((~good).sum()), trace=[], status="unresolved")
    if good.all():
        report["status"] = "unchanged"
        return Sparse(weight.clone(), empty, report, weight.detach().clone())
    config = dict(radius=radius, tolerance=tolerance, clearance=clearance, chunk=chunk, **options)
    if order is None:
        pilot = repair(weight, states, lo, hi, **config)
        report["pilot"] = pilot.report
        if pilot.weight is None:
            return Sparse(None, empty, report, weight.detach().clone())
        order = (
            (pilot.weight.double() - weight.double()).abs().argsort(descending=True, stable=True)
        )
    else:
        _require(
            isinstance(order, torch.Tensor)
            and order.ndim == 1
            and order.dtype == torch.long
            and len(order) >= levels[-1]
            and len(order) == len(order.unique())
            and order.min() >= 0
            and order.max() < d,
            "invalid feature ordering",
        )
        order = order.to(weight.device)

    def attempt(k):
        i = order[:k]
        x = states.index_select(1, i)
        fixed = x0 - _probe(x, weight[i], chunk)
        r = repair(weight[i], x, lo - fixed, hi - fixed, **config)
        info = dict(
            allowed=k,
            status=r.report["status"],
            steps=len(r.report["trace"]),
            misses=r.report["trace"][-1]["misses"],
        )
        report["trace"].append(info)
        if r.weight is None:
            return
        full = weight.detach().clone()
        full[i] = r.weight
        movement = float((full.double() - weight.double()).norm())
        values = _probe(states, full, chunk)
        violation = torch.maximum(lo - values, values - hi).clamp_min_(0.0)
        ok = violation <= tolerance
        info.update(movement=movement, misses=int((~ok).sum()), worst=float(violation.max()))
        if not ok.all() or not math.isfinite(movement) or radius is not None and movement > radius:
            info["status"] = "recheck_failed"
            return
        return full

    small = 0
    best = None
    for k in levels:
        full = attempt(k)
        if full is None:
            small = k
            continue
        best = full
        if refine:
            high = k
            while high - small > 1:
                mid = (high + small) // 2
                full = attempt(mid)
                if full is None:
                    small = mid
                else:
                    best = full
                    high = mid
        break
    if best is None:
        return Sparse(None, empty, report, weight.detach().clone())
    ids = (best != weight).nonzero().flatten()
    report.update(
        status="accepted", size=len(ids), movement=float((best.double() - weight.double()).norm())
    )
    return Sparse(best, ids, report, weight.detach().clone())
