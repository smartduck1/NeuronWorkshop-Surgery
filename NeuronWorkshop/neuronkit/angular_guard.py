"""Fit a small change of cross Gram coordinates while protecting individual events.

Only a subset of angular criteria admits this reduction. With grant
factors s in [minimum,maximum], both directional supports <=1 and
half-angle sum <=90 degrees, simultaneous local acceptability is a single
lower bound on the cosine between the two writes. The bound can differ
at every row because older and newer signal strengths differ.

Use a linear program with separation of both case constraints and the
spectral-norm ball. A numerical failure or exhausted iteration limit
returns no proposal. Always recheck the rounded physical columns.
"""

from __future__ import annotations
from dataclasses import dataclass
import math
import torch
from .angular_mix import _box, _valid, _pos
from .cross_gram import CrossGram
from .object_store import require
from .systems import finite


def required(ratio, earlier_tangent, incoming_tangent, *, minimum=1.0, maximum=8.0):
    """Return the smallest allowed cosine for each positive old/new norm ratio.

    If phi is the angle between old and new, the allowable rays overlap
    exactly when phi does not exceed the sum of the two half-angles.
    Further restrict phi using the extreme sums u+minimum*v and
    u+maximum*v. For an angular limit alpha the sine law gives an upper
    bound alpha+asin(min(1,scale*sin(alpha))). Only nonnegative cosines
    can qualify in this regime.
    """
    _box(minimum, maximum)
    require(
        _valid(ratio)
        and ratio.ndim == 1
        and bool((ratio > 0.0).all())
        and all(_pos(t) and 1.0e-6 <= t <= 1.0e6 for t in (earlier_tangent, incoming_tangent))
        and earlier_tangent * incoming_tangent <= 1.0,
        "need positive ratios and acute combined aperture",
    )
    r = ratio.double()
    a = math.atan(earlier_tangent)
    b = math.atan(incoming_tangent)

    def minimum_dot(theta, x):
        sin = math.sin(theta)
        z = (x * sin).clamp_max(1.0)
        return math.cos(theta) * (1.0 - z.square()).clamp_min(0.0).sqrt() - sin * z

    return torch.maximum(minimum_dot(a, r / minimum), minimum_dot(b, maximum / r)).clamp_min(
        0.0 if earlier_tangent * incoming_tangent == 1.0 else math.cos(a + b)
    )


@dataclass(frozen=True)
class Conditions:
    ids: torch.Tensor
    x: torch.Tensor
    y: torch.Tensor
    score: torch.Tensor
    floor: torch.Tensor

    def good(self):
        return self.score >= self.floor

    def nearest(self, k):
        """Choose near misses for a first trial, indexed in the original data."""
        require(type(k) is int and k > 0, "need a positive target count")
        missed = torch.where(~self.good())[0]
        return self.ids[missed[(self.floor[missed] - self.score[missed]).argsort(stable=True)[:k]]]


@torch.no_grad()
def conditions(design, old, new, earlier_tangent, incoming_tangent, *, minimum=1.0, maximum=8.0):
    require(isinstance(design, CrossGram), "need a cross Gram design")
    both, x, y = design.activity(old, new)
    lh = (old.double() @ design.A.T).norm(dim=1)
    rh = (new.double() @ design.B.T).norm(dim=1)
    level = required(
        lh[both] / rh[both], earlier_tangent, incoming_tangent, minimum=minimum, maximum=maximum
    )
    z = ((x @ design.original) * y).sum(1)
    return Conditions(torch.where(both)[0], x, y, z, level)


@dataclass(frozen=True)
class Trial:
    projection: torch.Tensor | None
    report: dict


def _program(n, limit, edges, gaps):
    try:
        import numpy as np
        import scipy.sparse as sp
        from scipy.optimize import linprog
    except ImportError as exc:
        raise ImportError("This optional guarded angular program needs scipy and numpy.") from exc
    eye = sp.eye(n, format="csr")
    bounds = sp.hstack([sp.vstack([eye, -eye]), -np.ones((2 * n, 1))], format="csr")
    a = torch.cat(edges, dim=0).reshape(-1, n).detach().numpy()
    b = torch.cat(gaps).detach().numpy()
    task = sp.hstack([-a, sp.csr_matrix((len(b), 1))], format="csr")
    matrix = sp.vstack((bounds, task), format="csr")
    rhs = np.concatenate((np.zeros(2 * n), -b))
    c = np.zeros(n + 1)
    c[-1] = 1.0
    return linprog(
        c,
        A_ub=matrix,
        b_ub=rhs,
        bounds=[(-limit, limit)] * n + [(0.0, limit)],
        method="highs",
        options={"primal_feasibility_tolerance": 1.0e-9, "dual_feasibility_tolerance": 1.0e-9},
    )


@torch.no_grad()
def solve(
    design,
    old,
    new,
    targets,
    *,
    earlier_tangent=2.0,
    incoming_tangent=0.5,
    minimum=1.0,
    maximum=8.0,
    slack=0.001,
    shift=0.02,
    cap=0.9998,
    rounds=20,
    add=24,
    max_bytes=512 * 1024**2,
):
    """Minimize the largest absolute entry shift for a requested set of recoveries.

    Every earlier success on a coactive pair is protected. A margin of
    slack is requested on the targets. On earlier successes request up to
    half the prior clearance, capped at slack. This search optimizes the
    continuous local criterion, before quantization.
    """
    require(
        type(targets) is torch.Tensor
        and targets.device.type == "cpu"
        and targets.dtype == torch.long
        and targets.ndim == 1
        and targets.numel()
        and len(targets.unique()) == len(targets)
        and type(slack) in (int, float)
        and 1.0e-6 <= slack <= 0.5
        and _pos(shift)
        and shift <= 2.0
        and _pos(cap)
        and cap < 1.0
        and type(rounds) is int
        and 1 <= rounds <= 256
        and type(add) is int
        and 1 <= add <= 4096
        and type(max_bytes) is int
        and max_bytes > 0,
        "bad angular guard settings",
    )
    states = conditions(
        design, old, new, earlier_tangent, incoming_tangent, minimum=minimum, maximum=maximum
    )
    z = states.score
    floor = states.floor
    goal = torch.isin(states.ids, targets)
    keep = states.good()
    require(
        int(goal.sum()) == len(targets) and not bool((goal & keep).any()),
        "use distinct coactive misses as targets",
    )
    n = design.original.numel()
    maximum_edges = min(len(z), rounds * add + len(targets)) + rounds
    require(
        96 * (maximum_edges + 4) * n + 256 * (len(z) + n) + design.base_bytes <= max_bytes,
        "guarded program exceeds declared array budget",
    )
    # The budget covers the arrays supplied to SciPy. HiGHS may need
    # additional workspace outside this process-level estimate.
    margin = torch.where(goal, slack, ((z - floor) * 0.5).clamp(0.0, slack))
    demand = floor + margin
    protected = goal | keep
    edges = []
    gaps = []
    fitted = torch.zeros_like(keep)
    root = design.original

    def include(idx):
        edges.append(states.x[idx, :, None] * states.y[idx, None, :])
        gaps.append(demand[idx] - z[idx])
        fitted[idx] = True

    include(torch.where(goal)[0])
    meta = dict(rows=len(z), prior=int(keep.sum()), targets=len(targets), cap=cap, maximum=shift)
    for it in range(rounds):
        meta.update(iteration=it + 1, edges=sum(len(t) for t in gaps))
        result = _program(n, shift, edges, gaps)
        if not result.success:
            return Trial(None, dict(**meta, status="inconclusive", solver_code=int(result.status)))
        change = torch.from_numpy(result.x[:-1].copy()).reshape_as(root)
        p = root + change
        new_score = ((states.x @ p) * states.y).sum(1)
        require(finite(p) and finite(new_score), "nonfinite solution")
        u, s, vt = torch.linalg.svd(p, full_matrices=False)
        gap = demand - new_score
        missing = protected & (gap > 1.0e-8)
        drop = torch.where(missing & ~fitted)[0]
        take = drop[gap[drop].argsort(descending=True)[:add]]
        if not missing.any() and s[0] <= cap + 1.0e-8:
            hit = new_score >= floor
            if (keep & ~hit).any() or (goal & ~hit).any():
                return Trial(None, dict(**meta, status="numerical"))
            return Trial(
                p,
                dict(
                    **meta,
                    status="local",
                    largest_change=float(change.abs().max()),
                    peak=float(s[0]),
                    retained=int((keep & hit).sum()),
                    gained=int((~keep & hit).sum()),
                ),
            )
        if len(take):
            include(take)
        if s[0] > cap + 1.0e-8:
            # -u.T delta v >= u.T root v - cap.
            row = u[:, 0, None] * vt[0, None, :]
            edges.append(-row[None])
            gaps.append(((row * root).sum() - cap).reshape(1))
        elif not len(take):
            return Trial(None, dict(**meta, status="numerical"))
    return Trial(None, dict(**meta, status="limit"))
