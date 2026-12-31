"""Select interacting weight edits under per-answer retention constraints.

Deltas are score changes relative to a shared origin on *fixed* inputs.
All comparisons use an explicitly bounded sum of absolute coefficients.
Each optional group receives a single integer decision, so completing ten
digits of one question cannot outweigh a second solved question. A guard
has no opt-out variable. Training, selection and release data stay separate.

Solving the compact problem uses scipy.optimize.milp (optional). A solved
problem is a statement about the chosen affine approximation and anchors,
not an accuracy guarantee. Replay the rounded weights on the full network.
"""

from __future__ import annotations
from dataclasses import dataclass
import math
import torch
from .graft import _require
from .systems import finite
from .ranking import _matrix, _accept, _anchor, _expand


@dataclass(frozen=True)
class Mixture:
    coefficients: torch.Tensor | None
    report: dict

    @torch.no_grad()
    def combine(self, base, candidates, *, max_bytes=512 * 1024**2):
        """Mix full endpoint tensors, rounding once into the base storage dtype.

        Order must match the supplied score changes. Do not pass delta tensors
        as candidate weights. The original parameter is never modified.
        """
        a = self.coefficients
        _require(
            isinstance(a, torch.Tensor)
            and a.ndim == 1
            and len(a) > 0
            and finite(a)
            and isinstance(base, torch.Tensor)
            and base.is_floating_point()
            and base.numel() > 0
            and isinstance(candidates, torch.Tensor)
            and candidates.dtype == base.dtype
            and candidates.device == base.device
            and candidates.shape == (len(a), *base.shape)
            and type(max_bytes) is int
            and max_bytes >= 40 * base.numel()
            and finite(base),
            "wrong candidate bank or budget",
        )
        z = base.double()
        w = z.clone()
        for r, target in zip(a.tolist(), candidates, strict=True):
            _require(finite(target), "invalid candidate")
            if r:
                w.add_(target.double() - z, alpha=r)
        result = w.to(base.dtype)
        _require(finite(result), "storage overflow")
        return result


def _solve(A, b, lo, optional, reward, budget, nodes, time_limit):
    """Each row is A x >= b. lo is a lower bound on A x over the simplex."""
    try:
        import numpy as np
        from scipy.optimize import milp, Bounds, LinearConstraint
        from scipy.sparse import csc_matrix, hstack, vstack
    except ImportError as exc:
        raise ImportError(
            "Joint blend optimization requires scipy with scipy.optimize.milp"
        ) from exc
    r, k = A.shape
    q = len(reward)
    # For a declined group the relaxed inequality is automatic, using
    # the tightest per-comparison lower bound over the whole simplex.
    pick = np.flatnonzero(optional >= 0)
    factor = np.maximum(0.0, b[pick] - lo[pick])
    slack = csc_matrix((factor, (pick, optional[pick])), shape=(r, q))
    full = hstack((csc_matrix(A), slack), format="csc")
    line = csc_matrix(np.r_[np.ones(k), np.zeros(q)][None, :])
    B = vstack((full, line), format="csc")
    constraints = LinearConstraint(B, np.r_[b, -np.inf], np.r_[np.full(r, np.inf), budget])
    # Integer priorities. A movement tie-breaker can cost at most .25.
    c = np.r_[np.full(k, 0.25 / budget), reward]
    result = milp(
        c,
        integrality=np.r_[np.zeros(k), np.ones(q)],
        constraints=constraints,
        bounds=Bounds(np.zeros(k + q), np.r_[np.full(k, budget), np.ones(q)]),
        options=dict(node_limit=nodes, time_limit=float(time_limit), mip_rel_gap=0.0),
    )
    meta = dict(status=int(result.status), nodes=getattr(result, "mip_node_count", None))
    for name in ("mip_gap", "fun", "mip_dual_bound"):
        value = getattr(result, name, None)
        meta[name] = float(value) if value is not None and math.isfinite(value) else None
    if result.status not in (0, 1) or result.x is None:
        return None, meta
    x = torch.from_numpy(np.array(result.x, copy=True))
    _require(
        finite(x)
        and x.min() >= -1e-6
        and x[:k].sum() <= budget + 1e-6
        and (x[k:] <= 1.0 + 1e-6).all()
        and ((x[k:] - x[k:].round()).abs() < 1e-5).all(),
        "invalid numerical solution",
    )
    # Snap tiny sign residuals. All constraints are audited after this step.
    y = x[:k].clamp_min(0.0)
    if y.sum() > budget:
        y *= budget / y.sum()
    return (y, x[k:].round().bool()), meta


@torch.no_grad()
def choose(
    scores,
    deltas,
    accepted,
    *,
    groups=None,
    require=None,
    priority=None,
    margin=0.05,
    budget=1.0,
    signed=False,
    nodes=5000,
    time_limit=25.0,
    max_bytes=512 * 1024**2,
):
    """Find a common blend, optionally allowing negative coefficients.

    scores is [decisions, classes], deltas is [edits, decisions, classes].
    Include a column for the strongest frozen competitor when needed.
    Accepted classes can be a vector of labels or a Boolean matrix. Each
    comparison anchors the original strongest accepted class. Other valid
    answers may win, but this conservative search does not rely on them.
    Any True require flag protects its entire group. By default protect
    each originally correct group. Each group's reward is the maximum
    nonnegative integer priority of its members, default one. Zero ignores
    a group unless it is protected. Use positive per-decision margins.
    Pass CPU tensors. The budget covers major tensor workspaces, excluding
    inputs, library allocations and solver internals. Never open test
    outcomes to decide the coefficients.
    """
    _require(
        _matrix(scores)
        and scores.device.type == "cpu"
        and len(scores) > 0
        and scores.size(1) > 1
        and isinstance(deltas, torch.Tensor)
        and deltas.ndim == 3
        and deltas.shape[1:] == scores.shape
        and deltas.device == scores.device
        and deltas.is_floating_point()
        and len(deltas) > 0
        and type(max_bytes) is int
        and max_bytes > 0
        and type(signed) is bool
        and type(nodes) is int
        and nodes > 0
        and type(budget) in (int, float)
        and math.isfinite(budget)
        and 1e-8 <= budget <= 1e8
        and type(time_limit) in (float, int)
        and math.isfinite(time_limit)
        and time_limit > 0,
        "invalid score bank, settings or workspace",
    )
    k, n, c = deltas.shape
    size = 8 * (n * c * (3 * k + 28) + 128 * n)
    _require(
        size <= max_bytes and finite(deltas), "score bank exceeds budget or contains invalid values"
    )

    def vec(x, dtype):
        return (
            isinstance(x, torch.Tensor)
            and x.shape == (n,)
            and x.device == scores.device
            and x.dtype == dtype
        )

    _require(
        (groups is None or vec(groups, torch.long))
        and (require is None or vec(require, torch.bool))
        and (
            priority is None
            or vec(priority, torch.long)
            and priority.min() >= 0
            and priority.max() <= 10**6
        ),
        "expected integer groups, Boolean guards and bounded integer rewards",
    )
    if groups is None:
        groups = torch.arange(n)
    ids, g = groups.unique(sorted=True, return_inverse=True)

    def collapse(x, op):
        return torch.zeros_like(ids).scatter_reduce_(0, g, x.long(), op, include_self=False)

    valid = _accept(accepted, scores)
    prior = valid.gather(1, scores.argmax(1, keepdim=True)).flatten()
    old = collapse(prior, "amin").bool()
    must = old if require is None else collapse(require, "amax").bool()
    reward = torch.ones_like(ids) if priority is None else collapse(priority, "amax")
    want = (reward > 0) & ~must
    floor = _expand(margin, n, scores)
    _require((floor > 0).all(), "require a positive margin")
    chosen = _anchor(scores, valid)
    origin = scores.double()
    gaps = origin.gather(1, chosen) - origin
    required = floor[:, None] - gaps
    h = deltas.double()
    slope = h.gather(2, chosen.unsqueeze(0).expand(k, -1, -1)) - h
    high = slope.amax(0).clamp_min(0.0)
    low = slope.amin(0).clamp_max(0.0)
    if signed:
        high = high.maximum(-low)
        low = -high
    high = high * budget
    low = low * budget
    _require(
        finite(slope) and finite(required) and finite(high) and finite(low),
        "overflow in comparisons",
    )
    impossible = collapse(((high < required) & ~valid).any(1), "amax").bool()
    useful = want & ~impossible
    active = (~valid) & (low < required) & (must | useful)[g, None]
    opt = useful & collapse(active.any(1), "amax").bool()
    labels = torch.full_like(ids, -1)
    labels[opt] = torch.arange(int(opt.sum()))
    facts = dict(
        groups=len(ids),
        comparisons=int((~valid).sum()),
        active=int(active.sum()),
        directions=k,
        protected=int(must.sum()),
        before=int(old.sum()),
        budget=float(budget),
        signed=signed,
        optional=int(opt.sum()),
        anchors_with_alternatives=int((valid.sum(1) > 1).sum()),
        unreachable=ids[impossible & want].tolist(),
        conflicts=ids[impossible & must].tolist(),
    )
    if facts["conflicts"]:
        return Mixture(None, dict(status="blocked by individual bound", **facts))
    coeff = torch.zeros(k, dtype=torch.double)
    promised = must | useful
    if active.any():
        rows, other = active.nonzero().T
        total = size + 8 * len(rows) * (12 * k * (2 if signed else 1) + 64)
        _require(total <= max_bytes, "compact optimization problem exceeds workspace")
        facts["estimate"] = total
        A = slope[:, rows, other].T.contiguous()
        if signed:
            A = torch.cat((A, -A), 1)
        sol, details = _solve(
            A.numpy(),
            required[rows, other].numpy(),
            low[rows, other].numpy(),
            labels[g[rows]].numpy(),
            reward[opt].numpy(),
            budget,
            nodes,
            time_limit,
        )
        facts["solver"] = details
        if sol is None:
            return Mixture(None, dict(status="no verified solution", **facts))
        y, declined = sol
        promised[opt] = ~declined
        coeff = y[:k] - y[k:] if signed else y
    # Verify every original constraint, including all comparisons removed
    # by pruning. Check even time-limited incumbents. Independently report
    # raw answer correctness versus margin clearance.
    updated = origin + (coeff @ h.flatten(1)).reshape(n, c)
    rival = updated.masked_fill(valid, -torch.inf).amax(1)
    gap = updated.gather(1, chosen).flatten() - rival
    hit = collapse(valid.gather(1, updated.argmax(1, keepdim=True)).flatten(), "amin").bool()
    meets = collapse(gap >= floor - 1e-6, "amin").bool() & hit
    facts.update(
        mass=float(coeff.abs().sum()),
        after=int(hit.sum()),
        protected_lost=ids[must & ~hit].tolist(),
        gained=ids[hit & ~old].tolist(),
        lost=ids[old & ~hit].tolist(),
        promised=int(promised.sum()),
        shortfall=ids[promised & ~meets].tolist(),
        met=int(meets.sum()),
        score=int(reward[meets & want].sum()),
    )
    if (
        not finite(updated)
        or not finite(gap)
        or facts["shortfall"]
        or facts["mass"] > budget + 1e-7
    ):
        return Mixture(None, dict(status="failed complete verification", **facts))
    return Mixture(coeff, dict(status="candidate", **facts))
