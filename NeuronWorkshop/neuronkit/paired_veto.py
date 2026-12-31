"""Give each counterexample family a chance to inhibit a learned route.

Learn a low-dimensional basis from paired changes while accounting for
variation on all guarded activations. In that space, try to separate each
opposing family from the full protected set. The resulting half spaces
are checked again after conversion to float32 and used as a conjunction
of allowances. Only a hidden vector enters the resulting Defer module.
"""

from __future__ import annotations
import math
import torch
from torch.nn import functional as F
from .stateflow import _tensor
from .systems import finite, RidgeMap
from .committee import separate
from .deference import Plan
from .object_store import require


def _amount(x):
    return type(x) in (int, float) and math.isfinite(x) and x > 0.0


@torch.no_grad()
def fit(
    positive,
    negative,
    groups,
    protected,
    *,
    ridge=0.02,
    steps=96,
    reserve=0.16,
    ramp=0.24,
    max_bytes=1 << 30,
):
    """Return a deference plan for compatible/incompatible activation pairs.

    positive[i] and negative[i] are measured at the same depth for two
    tasks on the same input. groups[i] identifies the changed task family.
    Full allowance is required for every positive and protected vector.
    A family with no measured gap cannot contribute an inhibition axis.
    A reserve of .16 keeps 16 percent of each observed gap for drift on
    positive states. ramp is the fraction used for a linear transition.
    The remaining gap is for negative drift. max_bytes bounds major arrays,
    excluding allocator, backend workspaces and the inputs. Evaluate held
    out families before using a plan. There is no unseen-state guarantee.
    """
    require(
        all(_tensor(a, 2) and a.layout == torch.strided for a in (positive, negative, protected))
        and positive.shape == negative.shape
        and positive.size(1) == protected.size(1)
        and isinstance(groups, torch.Tensor)
        and groups.shape == (len(positive),)
        and groups.dtype == torch.long
        and groups.layout == torch.strided
        and positive.device == negative.device == groups.device == protected.device,
        "expected aligned pairs, integer family labels and protected activations",
    )
    require(
        _amount(ridge)
        and _amount(reserve)
        and _amount(ramp)
        and reserve + ramp < 1.0
        and type(max_bytes) is int
        and max_bytes > 0
        and type(steps) is int
        and 1 <= steps <= 100000,
        "invalid regularization, gap allocation, step count or budget",
    )
    ids, ix, num = torch.unique(groups, sorted=True, return_inverse=True, return_counts=True)
    n, d = positive.shape
    m = len(protected) + n
    rows = m + n
    k = len(ids)
    estimate = 8 * (
        4 * rows * d
        + 3 * min(rows, d) ** 2
        + 8 * d * k
        + 10 * rows * k
        + 8 * k * k
        + 20 * n
        + 64 * k
    )
    require(estimate <= max_bytes, "paired fit exceeds max_bytes")
    with torch.autocast(device_type=positive.device.type, enabled=False):
        safe = torch.cat([positive.double(), protected.double()])
        foe = negative.double()
        held = safe.float()
        deny = foe.float()
        require(finite(held) and finite(deny), "activation lost in float32")
        data = torch.cat([safe, foe])
        data -= data.mean(0)
        energy = float(data.square().sum() / rows)
        require(_amount(energy) and _amount(energy * ridge), "degenerate or unbounded design")
        gaps = safe.new_zeros(k, d).index_add_(0, ix, foe - safe[:n])
        gaps.div_(num[:, None])
        metric = RidgeMap(data, energy * ridge, borrowed=True, max_bytes=max_bytes)
        basis = metric.inverse(gaps.T)
        # A common length scale keeps the within-family variations in
        # proportion. Do not normalize away a vanishing contrast.
        scale = basis.norm(dim=0).amax()
        require(finite(scale) and scale > 0, "no paired contrast")
        basis /= scale
        attempt = separate(foe @ basis, safe @ basis, groups, steps=steps, max_bytes=max_bytes)
        require(torch.equal(ids, attempt.labels), "changed family order")
        # Negate the separating axes because Defer expects high scores
        # on compatible requests. Check all constraints in storage precision.
        raw = -(attempt.directions @ basis.T)
        w = F.normalize(raw, dim=1).float()
        yes = F.linear(held, w)
        no = F.linear(deny, w)
        minimum = yes.amin(0)
        maximum = no.new_full((k,), -torch.inf)
        maximum.scatter_reduce_(0, ix, no.gather(1, ix[:, None]).flatten(), reduce="amax")
        gap = minimum - maximum
        high = minimum - reserve * gap
        low = high - ramp * gap
        keep = (maximum < low) & (low < high) & (high < minimum)
        require(
            finite(yes) and finite(no) and finite(low) and finite(high) and keep.any(),
            "no separable counterexamples in the measured subspace",
        )
        weight = w[keep].contiguous()
        limits = torch.stack([low[keep], high[keep]], 1).contiguous()
        # Kernel shape may change when failed directions are removed.
        margin = (F.linear(held, weight) - limits[:, 1]).amin()
        scores = F.linear(deny, weight)
        stopped = (scores <= limits[:, 0]).any(1)
        index = torch.cumsum(keep.to(torch.long), 0) - 1
        bound = (
            limits[index[ix[keep[ix]]], 0]
            - scores[keep[ix]].gather(1, index[ix[keep[ix]], None]).flatten()
        ).amin()
        require(
            finite(scores) and finite(margin) and finite(bound) and margin > 0 and bound > 0,
            "selected directions changed under storage arithmetic",
        )
    return Plan(
        weight,
        limits,
        dict(
            families=k,
            accepted=ids[keep].tolist(),
            skipped=ids[~keep].tolist(),
            positives=n,
            protected=len(protected),
            rejected=int(stopped.sum()),
            opponents=n,
            clearance=float(margin),
            counter_clearance=float(bound),
            estimated_bytes=estimate,
            geometry=metric.describe(),
        ),
    )
