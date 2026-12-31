"""How much class margin can a linear readout possibly express?

For a chosen class k, a feasible hidden vector gives a lower bound on
the best margin over a Euclidean ball. Any convex combination of its
rivals gives an upper bound. A large requested margin can therefore be
ruled out without assuming the upstream network can visit every state.
Use read=[width,classes] with effective class gains already included.

These are numerical witnesses in float64, not interval proofs. Inspect
the gap and verify both witnesses after any projection or storage change.
"""

from __future__ import annotations
from dataclasses import dataclass
import math

import torch
from .object_store import require
from .systems import finite


def _matrix(x):
    return isinstance(x, torch.Tensor) and x.ndim == 2 and x.is_floating_point() and finite(x)


def _positive(x):
    return type(x) in (int, float) and math.isfinite(x) and x > 0


def _settings(read, target, radius, bias, budget):
    require(
        _matrix(read)
        and type(target) is int
        and read.size(1) > 1
        and 0 <= target < read.size(1)
        and _positive(radius)
        and type(budget) is int
        and budget >= 8 * (3 * read.numel() + 24 * read.size(1) + 20 * read.size(0)),
        "bad readout, target, radius or budget",
    )
    require(
        bias is None
        or (
            isinstance(bias, torch.Tensor)
            and bias.dtype in (torch.float64, torch.float32, torch.float16, torch.bfloat16)
            and bias.shape == (read.size(1),)
            and bias.device == read.device
            and finite(bias)
        ),
        "wrong offset",
    )
    return read.detach().double(), (
        read.new_zeros(read.size(1), dtype=torch.double) if bias is None else bias.detach().double()
    )


@dataclass(frozen=True)
class Reach:
    target: int
    radius: float
    direction: torch.Tensor
    mixture: torch.Tensor
    lower: float
    upper: float
    steps: int

    def status(self, request, *, slack=1.0e-8):
        require(
            _positive(request) and _positive(slack),
            "request a positive margin and numerical buffer",
        )
        if self.upper + slack < request:
            return "outside"
        if self.lower >= request + slack:
            return "witness"
        return "unresolved"

    def record(self):
        live = self.mixture.nonzero().flatten()
        return dict(
            target=self.target,
            radius=self.radius,
            lower=self.lower,
            upper=self.upper,
            gap=self.upper - self.lower,
            steps=self.steps,
            rivals=live.tolist(),
            weights=self.mixture[live].tolist(),
        )


def _margin(read, bias, k, x):
    s = x @ read + bias
    own = s[k].clone()
    s[k] = -torch.inf
    result = own - s.max()
    require(torch.isfinite(result), "nonfinite margin")
    return float(result)


def _check_bounds(q, bias, k, radius, x, p):
    require(
        isinstance(x, torch.Tensor)
        and isinstance(p, torch.Tensor)
        and x.shape == (q.size(0),)
        and p.shape == (q.size(1),)
        and x.device == q.device == p.device
        and x.dtype == p.dtype == torch.double
        and finite(x)
        and finite(p)
        and x.norm() <= radius * (1.0 + 1.0e-12)
        and p[k] == 0
        and p.min() >= 0
        and abs(float(p.sum()) - 1.0) <= 1.0e-12,
        "invalid primal or rival witness",
    )
    lo = _margin(q, bias, k, x)
    hi = float(bias[k] - bias @ p + radius * (q[:, k] - q @ p).norm())
    require(
        math.isfinite(hi) and lo <= hi + 1.0e-10 * max(1.0, abs(hi), abs(lo)),
        "unstable reach bounds",
    )
    return lo, hi


@torch.no_grad()
def verify(read, result, *, bias=None, max_bytes=512 * 1024**2):
    require(isinstance(result, Reach), "missing reach witnesses")
    q, b = _settings(read, result.target, result.radius, bias, max_bytes)
    lo, hi = _check_bounds(q, b, result.target, result.radius, result.direction, result.mixture)
    require(
        math.isclose(lo, result.lower, rel_tol=1.0e-11, abs_tol=1.0e-11)
        and math.isclose(hi, result.upper, rel_tol=1.0e-11, abs_tol=1.0e-11),
        "changed readout or bounds",
    )
    return dict(lower=lo, upper=hi)


@torch.no_grad()
def analyze(
    read, target, *, bias=None, radius=1.0, tolerance=1.0e-7, steps=512, max_bytes=512 * 1024**2
):
    """Pairwise conditional gradients on the rival simplex, with line search.

    Bias is a baseline score per class. The trial adds read.T @ direction.
    Supply B.T @ read to analyze a user-specified subspace B. In that case
    the radius constrains *coefficients*, not the norm of B @ direction,
    unless B is orthonormal. A low upper bound applies only to that model.
    Any returned dual vector is useful even if the search is interrupted
    at the specified step budget. Recompute after numerical conversion.
    """
    q, b = _settings(read, target, radius, bias, max_bytes)
    require(
        _positive(tolerance) and type(steps) is int and 1 <= steps <= 100000,
        "invalid optimization budget",
    )
    # Avoid constructing a square class Gram matrix.
    center = q[:, target]
    distances = q.square().sum(0) - 2 * (center @ q) + center.square().sum()
    cost = radius * distances.clamp_min(0.0).sqrt() + b[target] - b
    require(finite(cost), "overflowing score geometry")
    cost[target] = torch.inf
    p = torch.zeros_like(b)
    p[cost.argmin()] = 1.0
    best_p = p.clone()
    best_x = center.new_zeros(center.shape)
    low = _margin(q, b, target, best_x)
    high = math.inf
    tiny = max(1.0e-18, tolerance * 0.01 / radius)
    for t in range(steps):
        y = center - q @ p
        size = float(y.norm())
        val = float(b[target] - b @ p) + radius * size
        require(math.isfinite(val) and math.isfinite(size), "numerical instability in rival search")
        if val < high:
            high = val
            best_p = p.clone()
        # Smoothed norm is used only to choose a primal direction.
        # Always report the original (unsmoothed) dual objective.
        x = y * (radius / math.hypot(size, tiny))
        s = x @ q + b
        require(finite(s), "unstable primal directions")
        own = s[target].clone()
        s[target] = -torch.inf
        i = int(s.argmax())
        objective = float(own - s[i])
        if objective > low:
            low = objective
            best_x = x
        if high - low <= tolerance:
            break
        j = int(s.masked_fill(p <= 0.0, torch.inf).argmin())
        if i == j:
            break
        # Send mass from the easiest active rival to the hardest one.
        delta = q[:, j] - q[:, i]
        c = float(delta @ delta)
        slope = float(b[j] - b[i]) / radius
        bound = float(p[j])
        if slope <= -math.sqrt(c):
            amount = bound
        elif slope >= math.sqrt(c):
            break
        else:
            pivot = -float(y @ delta) / c
            vertical = math.hypot(float((y + pivot * delta).norm()), tiny)
            amount = min(bound, pivot - slope * vertical / math.sqrt(c * (c - slope * slope)))
        if not math.isfinite(amount) or amount <= 0.0:
            break
        p[i] += amount
        p[j] -= amount
        if t % 32 == 31:
            p.clamp_min_(0.0)
            p /= p.sum()
    best_p /= best_p.sum()
    lo, hi = _check_bounds(q, b, target, radius, best_x, best_p)
    return Reach(target, radius, best_x.clone(), best_p, lo, hi, t + 1)


@dataclass(frozen=True)
class Connection:
    column: torch.Tensor | None
    report: dict


@torch.no_grad()
def seed(
    read,
    target,
    states,
    margin,
    *,
    radius=1.0,
    directions=None,
    warmth=0.7,
    reserve=0.02,
    tolerance=1.0e-7,
    steps=512,
    redirect=0,
    max_bytes=512 * 1024**2,
):
    """Try a new path for one class, protecting unique observed top-1s.

    For a feasible vector v in the radius ball the minimum one-column
    change at v is parallel to v. Try the best discovered witness plus
    an optional matrix of proposed *rows* (normalized in this function).
    Round to the original storage type before checking the margin and
    preservation of at least warmth times every old gap to the affected
    channel. With redirect > 0, repair a rejected column by projecting onto
    the worst guard constraint in the plane orthogonal to v, preserving
    the requested signal at v. A zero-length starting witness permits
    a trial along the signed mean of the calibration states. Bounded
    projections can stall, especially after rounding. No global optimum or upstream guarantee. No mutation.
    """
    require(
        _matrix(read)
        and _matrix(states)
        and states.size(1) == read.size(0)
        and states.device == read.device
        and _positive(margin)
        and _positive(reserve)
        and _positive(warmth)
        and warmth <= 1.0
        and type(max_bytes) is int
        and type(redirect) is int
        and 0 <= redirect <= 10000,
        "bad rehearsal or margin",
    )
    d, c = read.shape
    require(
        directions is None
        or (
            _matrix(directions)
            and directions.size(1) == d
            and directions.device == read.device
            and (directions.norm(dim=1) > 0).all()
        ),
        "invalid proposed directions",
    )
    nrows = 1 if directions is None else len(directions) + 1
    require(
        8
        * (
            4 * d * c
            + 4 * len(states) * c
            + 2 * states.numel()
            + 16 * len(states)
            + nrows * (5 * d + 20)
            + 20 * d
        )
        <= max_bytes,
        "connection rehearsal over budget",
    )
    prior = analyze(
        read, target, radius=radius, tolerance=tolerance, steps=steps, max_bytes=max_bytes
    )
    q = read.double()
    x = states.double()
    initial = q[:, target].clone()
    scores = x @ q
    old = scores[:, target].clone()
    scores[:, target] = -torch.inf
    rest = scores.amax(1)
    gap = old - rest
    require(finite(gap) and (gap != 0).all(), "tied or nonfinite affected scores")
    before = gap.sign()
    attempts = []
    probes = [prior.direction]
    if directions is not None:
        probes.extend(directions.double().unbind())
    best = None
    column = None
    goal = margin + reserve
    if redirect and float(prior.direction.norm()) < 1.0e-18:
        probes[0] = before @ x
    floor = warmth * gap.abs()
    for i, probe in enumerate(probes):
        v = probe.norm()
        if float(v) < 1.0e-18:
            continue
        u = probe * (radius / v)
        strength = _margin(q, q.new_zeros(c), target, u)
        change = max(0.0, goal - strength)
        candidate = initial + u * (change / (radius * radius))
        corrections = 0
        if redirect:
            # Protect signed old margins. Each row defines a half-space.
            # Project the continuous parameter and check stored precision.
            # Keep a small safety margin where warmth allows it.
            safe = floor + (gap.abs() - floor) * 0.02
            for _ in range(redirect):
                stored = candidate.to(read.dtype).double()
                diff = (x @ stored - rest) * before - floor
                if diff.min() >= 0.0:
                    break
                bad = int(diff.argmin())
                normal = x[bad] * before[bad]
                tangent = normal - u * ((normal @ u) / (radius * radius))
                divisor = float(tangent @ tangent)
                if divisor <= 1.0e-18 * max(1.0, float(normal @ normal)):
                    break
                candidate = candidate + tangent * ((safe[bad] - floor[bad] - diff[bad]) / divisor)
                corrections += 1
        proposed = candidate.to(read.dtype)
        require(finite(proposed), "cannot store candidate")
        delta = proposed.double() - initial
        amount = float(delta.norm())
        achieved = strength + float(u @ delta)
        new = (x @ proposed.double() - rest) * before
        require(finite(new) and math.isfinite(achieved), "projection overflow")
        lost = int((new <= 0).sum())
        weak = int((new < warmth * gap.abs()).sum())
        ok = achieved >= margin and weak == 0
        attempts.append(
            dict(
                index=i,
                step=amount,
                achieved=achieved,
                minimum=float(new.min()),
                lost=lost,
                below_guard=weak,
                kept=ok,
                corrections=corrections,
            )
        )
        if ok and (best is None or amount < best["step"]):
            best = attempts[-1]
            column = proposed.contiguous().clone()
    return Connection(
        column,
        dict(
            status="witness" if best is not None else "unresolved",
            previous=prior.record(),
            minimum_required_movement=max(0.0, (margin - prior.upper) / radius),
            selected=best,
            checks=attempts,
            rows=len(states),
            margin=margin,
            reserve=reserve,
            warmth=warmth,
            redirect=redirect,
        ),
    )
