"""Study and repair a model's learned decision to finish an answer.

No token filtering. This changes one ordinary affine output row and leaves
all competitors untouched. A model with tied input and output weights must
be replayed from the first layer. This local calculation cannot certify
such a change. Always test free answers for overrun *and* early termination,
with open reasoning, code, chat and alternate valid endings as controls.
"""

from __future__ import annotations
import torch
import math
from .graft import _require
from .systems import finite
from .bounds import repair
from .coupled import Proposal


@torch.no_grad()
def rivals(scores, index):
    """Record an endpoint logit and the strongest other score, without mutation."""
    _require(
        isinstance(scores, torch.Tensor)
        and scores.ndim == 2
        and scores.size(1) > 1
        and type(index) is int
        and 0 <= index < scores.size(1)
        and scores.is_floating_point()
        and finite(scores),
        "supply full finite scores and the endpoint column",
    )
    best = scores.topk(2)
    which = (best.indices[:, 0] == index).long()
    n = torch.arange(len(scores), device=scores.device)
    return scores[:, index].clone(), best.values[n, which], best.indices[n, which]


def _rows(x, d=None):
    return (
        isinstance(x, torch.Tensor)
        and x.ndim == 2
        and min(x.shape) > 0
        and (d is None or x.size(1) == d)
        and x.is_floating_point()
        and finite(x)
    )


@torch.no_grad()
def boundary(
    weight,
    states,
    endpoint,
    rival,
    should_end,
    *,
    scale=1.0,
    min_end=0.2,
    min_more=0.2,
    guard=None,
    protect=0.1,
    clearance=0.02,
    radius=None,
    limit=512,
    add=64,
    passes=16,
    iterations=300,
    max_bytes=512 * 1024**2,
):
    """Fit on lawful endings and interior states against their frozen competitors.

    weight is the stored [features] vector. scales are in actual logit
    units. endpoint and rival are pre-edit full-head scores; this fits the
    change in measured lead. The first-order estimate assumes unchanged
    hidden states and fixed scaling. guard rows additionally require
    abs(change) <= protect. Zero is not an explicit stop or continuation
    label. Use a Boolean should_end, no padding or masked decisions.
    """
    _require(
        isinstance(weight, torch.Tensor)
        and weight.ndim == 1
        and weight.is_floating_point()
        and finite(weight)
        and _rows(states, len(weight))
        and states.device == weight.device
        and all(
            isinstance(t, torch.Tensor)
            and t.shape == (len(states),)
            and t.device == states.device
            and t.is_floating_point()
            and finite(t)
            for t in (endpoint, rival)
        )
        and isinstance(should_end, torch.Tensor)
        and should_end.dtype == torch.bool
        and should_end.device == states.device
        and should_end.shape == endpoint.shape
        and should_end.any()
        and (~should_end).any(),
        "supply aligned states, scores and both kinds of decision",
    )
    _require(
        type(scale) in (int, float)
        and math.isfinite(scale)
        and scale != 0
        and all(
            type(t) in (int, float) and math.isfinite(t) and t > 0
            for t in (min_end, min_more, protect)
        )
        and type(clearance) in (int, float)
        and math.isfinite(clearance)
        and clearance >= 0
        and all(type(t) is int and t > 0 for t in (limit, add, passes, iterations, max_bytes))
        and (guard is None or (_rows(guard, len(weight)) and guard.device == states.device)),
        "invalid boundary settings",
    )
    n, d = states.shape
    total = n if guard is None else n + len(guard)
    m = min(total, limit)
    estimate = 8 * (3 * total * d + 24 * total + 9 * m * d + 9 * m * m + 32 * d)
    _require(estimate <= max_bytes, "boundary workspace exceeds budget")
    x = states.double()
    if guard is not None:
        x = torch.cat((x, guard.double()))
    before = endpoint.double() - rival.double()
    raw = x @ weight.double()
    # Convert bounds in score space into absolute, unscaled row drives.
    lo = torch.where(should_end, min_end - before, -torch.inf)
    hi = torch.where(should_end, torch.inf, -min_more - before)
    if guard is not None:
        lo = torch.cat((lo, lo.new_full((len(guard),), -protect)))
        hi = torch.cat((hi, hi.new_full((len(guard),), protect)))
    if scale < 0:
        lo, hi = hi, lo
    a = raw + lo / scale
    b = raw + hi / scale
    ans = repair(
        weight,
        x,
        a,
        b,
        clearance=clearance / abs(scale),
        radius=radius,
        max_active=m,
        add_rows=add,
        passes=passes,
        iterations=iterations,
    )

    def summary(g):
        return dict(
            too_early=int((g[~should_end] >= 0).sum()),
            overrun=int((g[should_end] <= 0).sum()),
            end_lead=float(g[should_end].min()),
            continue_lead=float(-g[~should_end].max()),
        )

    rec = dict(
        status=ans.report["status"],
        local=ans.report,
        before=summary(before),
        positions=n,
        guards=total - n,
        estimate=estimate,
        scale=scale,
        affine_estimate=True,
    )
    w = ans.weight
    if w is not None:
        movement = w.double() - weight.double()
        delta = (x @ movement) * scale
        after = before + delta[:n]
        hit = summary(after)
        leak = float(delta[n:].abs().max()) if total > n else 0.0
        rec.update(
            after=hit,
            guard_shift=leak,
            changed=int(movement.count_nonzero()),
            movement=float(movement.norm()),
        )
        # Recheck *changes* directly to catch cancellation in absolute bounds.
        if (
            not finite(delta)
            or not finite(after)
            or hit["end_lead"] < min_end
            or hit["continue_lead"] < min_more
            or leak > protect
        ):
            rec["status"] = "roundoff"
            w = None
    return Proposal(weight.detach().clone(), w, rec)
