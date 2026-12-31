"""Fit a class-specific correction matrix in an activation metric without retaining examples."""

import math
import torch
from .graft import _require
from .systems import RidgeMap, finite


@torch.no_grad()
def class_gates(states, positives, *, avoid=(), ridge=0.007, steps=380, on=20.0, off=35.0):
    """One boolean column per output class. Avoid entries are (states, weight, negative margin)."""
    _require(
        states.ndim == 2
        and states.size(0) > 0
        and states.size(1) > 0
        and states.is_floating_point()
        and finite(states),
        "invalid states",
    )
    _require(
        positives.dtype == torch.bool
        and positives.ndim == 2
        and positives.size(0) == len(states)
        and positives.size(1) > 0
        and positives.device == states.device
        and (positives.sum(1) <= 1).all(),
        "expected disjoint boolean targets",
    )
    _require(
        type(steps) is int
        and steps >= 0
        and all(math.isfinite(a) and a > 0 for a in (ridge, on, off)),
        "invalid solver settings",
    )
    x = [states.float()]
    y = [positives.float() * (on + off) - off]
    for t, w, margin in avoid:
        _require(
            t.ndim == 2
            and t.size(1) == states.size(1)
            and t.device == states.device
            and finite(t)
            and t.is_floating_point()
            and all(math.isfinite(v) and v > 0 for v in [w, margin]),
            "bad negative panel",
        )
        x.append(t.float() * w)
        y.append(y[0].new_full((len(t), positives.size(1)), -margin * w))
    h = torch.cat(x)
    goal = torch.cat(y)
    sign = goal.sign()
    if len(h) * 2 < h.size(1):
        # Every update is in the span of the training rows. Iterate in that
        # span, then materialize actual weights once and recheck rounded drives.
        solver = RidgeMap(h, ridge, borrowed=True, precision=torch.float64)
        shrink = solver.ridge * torch.cholesky_inverse(solver.L)
        total = goal.double()
        sign64 = sign.double()
        target = total.clone()
        # In signed coefficient space, an inactive constraint keeps its
        # coefficient. An active one jumps to target + lambda G^-1 total.
        # This form avoids subtracting two nearly equal drives.
        for _ in range(steps):
            proposal = torch.addmm(target, shrink, total)
            total = torch.where(sign64 * (proposal - total) > 0, proposal, total)
        weights = solver.fit(total)
    else:
        solver = RidgeMap(h, ridge, borrowed=True, mode="primal")
        # Keep validation outside the inner loop. Factorization may have
        # fallen back to double precision for a poorly conditioned design.
        x = solver.x
        transposed = x.T
        goal = goal.to(x)
        sign = sign.to(x)
        weights = solver._solve(transposed @ goal)
        for _ in range(steps):
            error = (sign * (goal - x @ weights)).clamp_min_(0)
            weights += solver._solve(transposed @ (sign * error))
        sign = sign.float()
        weights = weights.float()
    signed = sign * (h @ weights)
    _require(torch.isfinite(signed).all(), "nonfinite result")
    return weights.T.contiguous(), dict(
        wrong_side=int((signed <= 0).sum()),
        below_margin=int((signed < goal.abs()).sum()),
        minimum_signed=float(signed.min()),
    )
