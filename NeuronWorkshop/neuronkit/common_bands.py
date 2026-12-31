"""One threshold per donor direction across independently measured conditions.

Consider an active projection p with sensitivity r and a protected
projection q with sensitivity s. A common cut can separate these scores
at perturbation radius e only if p - e*r >= q + e*s. Thus the maximum
radius for one positive is min_q (p-q)/(r+s). Compute it against the
strongest protected record in every environment. Computing each
environment's best cut and intersecting *chosen rows* alone is unsafe.

Supply strictly positive finite sensitivities. For additive perturbations
in hidden-state L2 norm, use the measured norm of each stored direction.
The bound concerns one scalar projection at a time. Re-evaluate stored
thresholds, host rounding and the actual network before promotion.
"""

from __future__ import annotations
from dataclasses import dataclass
import math
import torch

from .support_cover import strongest, Cover
from .stateflow import _tensor
from .systems import finite
from .object_store import require


@dataclass(frozen=True)
class Shared:
    proof: Cover
    bands: torch.Tensor | None
    report: dict


def _layout(positive, negative, sensitivity, maximum):
    require(
        all(_tensor(t, 3) and t.device.type == "cpu" for t in (positive, negative))
        and _tensor(sensitivity, 2)
        and sensitivity.device.type == "cpu"
        and type(maximum) is int
        and sensitivity.min() > 0
        and positive.shape[0] == negative.shape[0]
        and positive.shape[2] == negative.shape[2]
        and sensitivity.shape == (positive.shape[0], positive.shape[2]),
        "invalid environment scores",
    )
    b, n, m = positive.shape
    needed = 8 * b * (10 * n * m + 3 * negative.size(1) * m + 16 * m + 6 * n)
    require(needed < maximum, "insufficient score budget")
    return needed


def _radius(p, q, r):
    a = p.double()
    s = r.double()
    peaks = q.max(1).values.double()
    result = torch.full_like(a, torch.inf)
    for level, size in zip(peaks, s, strict=True):
        diff = a - level
        denom = (s + size)[:, None, :]
        require(finite(denom) and finite(diff), "unsafe distance scale")
        torch.minimum(result, diff / denom, out=result)
    require(finite(result), "invalid radius, rescale the inputs")
    return result


@torch.no_grad()
def radii(positive, negative, sensitivity, *, max_bytes=1024**3):
    """Return [environment, required positive, candidate] signed radii.

    Negative examples can occupy different columns of the sample axis
    in each environment. Candidate columns must correspond exactly.
    """
    _layout(positive, negative, sensitivity, max_bytes)
    return _radius(positive, negative, sensitivity)


@torch.no_grad()
def fit(
    positive,
    negative,
    sensitivity,
    *,
    limit=3,
    transition=0.2,
    minimum=0.0,
    engine="portable",
    max_nodes=100_000,
    max_bytes=1024**3,
):
    """Learn fp32 endpoints. Report all required empirical support checks.

    minimum constrains the zero-width cut radius. The achieved radius
    after reserving a nonzero transition is smaller. Returned bands are
    in proof.chosen order. Absent bands indicate no verified solution.
    """
    used = _layout(positive, negative, sensitivity, max_bytes)
    require(
        all(type(v) in (int, float) and math.isfinite(v) for v in (transition, minimum))
        and 0.0 < transition < 1.0
        and minimum >= 0.0,
        "invalid transition or radius",
    )
    values = _radius(positive, negative, sensitivity)
    search = strongest(
        values.flatten(0, 1),
        limit=limit,
        max_nodes=max_nodes,
        max_bytes=max_bytes - used,
        engine=engine,
    )
    info = dict(
        conditions=len(values),
        selected=list(search.chosen),
        lower=search.lower,
        upper=search.upper,
        estimate=search.stats["estimate"] + used,
        minimum=minimum,
        transition=transition,
        worst=[divmod(i, values.size(1)) for i in search.stats["bottlenecks"]],
        exact=search.stats["exact"],
        status="unresolved",
    )
    if search.upper <= minimum:
        info["status"] = "blocked"
        return Shared(search, None, info)
    if search.lower <= minimum:
        return Shared(search, None, info)
    chosen = list(search.chosen)
    p = positive[:, :, chosen].double()
    q = negative[:, :, chosen].double()
    r = sensitivity[:, chosen].double()
    gap = search.lower
    strongest_negative, owners = (q.max(1).values + gap * r).max(0)
    witness = q.argmax(1).gather(0, owners[None]).flatten()
    span = r.amin(0) * (transition * gap)
    band = torch.stack((strongest_negative - span, strongest_negative + span), 1).float()
    info.update(
        status="precision", controls=list(zip(owners.tolist(), witness.tolist(), strict=True))
    )
    a, b = band.unbind(1)
    if not all(finite(v) for v in (band, b - a, p.float(), q.float())) or not (b > a).all():
        return Shared(search, None, info)
    positive_margin = (((p - b.double()) / r[:, None, :]).amax(2)).amin(1)
    negative_margin = ((a.double() - q) / r[:, None, :]).amin((1, 2))
    left = torch.minimum(positive_margin, negative_margin)
    fired = ((p.float() - a) / (b - a)).amax(2)
    quiet = ((q.float() - a) / (b - a)).amax(2)
    if not (
        finite(left)
        and finite(fired)
        and finite(quiet)
        and (left > 0).all()
        and (fired >= 1.0).all()
        and (quiet <= 0.0).all()
    ):
        return Shared(search, None, info)
    info.update(
        status="verified",
        radius=float(left.min()),
        positive=positive_margin.tolist(),
        negative=negative_margin.tolist(),
    )
    return Shared(search, band.contiguous(), info)
