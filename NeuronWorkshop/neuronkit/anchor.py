"""Restore the response of selected old connections on one activation while anchoring the rest."""

import math
import torch
from .graft import Surgery, _require
from .systems import finite, inverse_metric


def _states(x, d):
    _require(
        isinstance(x, torch.Tensor)
        and x.ndim == 2
        and x.size(0) > 0
        and x.size(1) == d
        and x.is_floating_point()
        and not x.is_meta
        and finite(x),
        "invalid activation rows",
    )
    z = x.detach().float()
    _require(x.dtype != torch.float64 or finite(z), "activation overflow")
    return z


@torch.no_grad()
def anchor_direction(query, protected, *, ridge=0.05, feature_limit=None):
    """Find a low-response input direction with unit response at query.
    The metric is the protected second moment plus a ridge scaled by mean feature power.
    The optional coordinate screen selects high squared query / protected power.
    """
    _require(
        isinstance(query, torch.Tensor) and query.ndim == 1 and query.numel() > 0,
        "expected a vector",
    )
    d = len(query)
    h = _states(query[None], d)[0]
    x = _states(protected, d)
    _require(
        h.device == x.device and math.isfinite(ridge) and ridge > 0,
        "bad ridge or device",
    )
    _require(
        feature_limit is None or type(feature_limit) is int and 1 <= feature_limit <= d,
        "bad feature limit",
    )
    power = x.square().mean(0)
    floor = ridge * power.mean().clamp_min(1e-10)
    k = d if feature_limit is None else feature_limit
    active = (
        (h.square() / (power + floor)).argsort(descending=True, stable=True)[:k]
        if k < d
        else slice(None)
    )
    xk = x[:, active]
    silent = power[active] == 0
    if bool(silent.any()):
        # Squaring a tiny nonzero control can underflow.
        silent = (xk == 0).all(0)
    quiet = h[active] * silent
    # If a coordinate is exactly silent on all controls, use the minimum-norm
    # solution in that subspace when it also has adequate query energy.
    if float(quiet.norm()) >= 0.25 * float(h.norm()):
        z = quiet
    else:
        z = inverse_metric(xk, h[active], float(floor) * len(xk), scaled=True)
    normalizer = h[active] @ z
    _require(
        torch.isfinite(normalizer) and float(normalizer) > 0.0,
        "no usable direction",
    )
    u = torch.zeros_like(h)
    u[active] = z / normalizer
    _require(torch.isfinite(u).all() and abs(float(u @ h) - 1) < 0.002, "unstable direction")
    response = x @ u
    return u, dict(
        ridge=ridge,
        features=k,
        protected=len(x),
        anchor_rms=float(response.square().mean().sqrt()),
        anchor_peak=float(response.abs().max()),
        target=float(h @ u),
    )


@torch.no_grad()
def rewire_row(original, edited, query, direction, fraction):
    """Move toward the original drive for this input. Keep unaffected coordinates at their edited values."""
    _require(
        all(
            isinstance(x, torch.Tensor)
            and x.ndim == 1
            and x.shape == edited.shape
            and x.is_floating_point()
            and torch.isfinite(x).all()
            for x in (original, edited, query, direction)
        ),
        "row mismatch",
    )
    _require(
        edited.dtype == original.dtype
        and edited.dtype in (torch.float16, torch.bfloat16, torch.float32),
        "incompatible weights",
    )
    _require(
        all(v.device == edited.device for v in (original, query, direction))
        and math.isfinite(fraction)
        and 0 <= fraction <= 1,
        "bad dose or device",
    )
    h = query.float()
    u = direction.float()
    _require(abs(float(u @ h) - 1) < 0.002, "direction does not match query")
    gap = (original.float() - edited.float()) @ h
    new = (edited.float() + fraction * gap * u).to(edited.dtype)
    _require(torch.isfinite(new).all(), "overflow in new weights")
    return new, dict(
        fraction=fraction,
        original=float(original.float() @ h),
        before=float(edited.float() @ h),
        after=float(new.float() @ h),
        coefficients=int(new.ne(edited).sum()),
        l2=float((new.float() - edited.float()).norm()),
    )


def replace_connection(plan, tensor, row_id, value):
    """Make an independent cumulative patch. Other cells stay at their proposed values."""
    _require(not plan.active and plan.edits, "expected inactive plan")
    new = Surgery(plan.net)
    found = False
    for e in plan.edits:
        plan._check(e, e.old)
        a = e.new
        if tensor == e.name:
            _require(
                e.axis == 0
                and e.old.ndim == 2
                and type(row_id) is int
                and row_id in e.ids.tolist(),
                "unknown gate row",
            )
            _require(
                isinstance(value, torch.Tensor)
                and value.ndim == 1
                and value.shape == e.old[0].shape,
                "expected one row",
            )
            a = a.clone()
            a[e.ids.tolist().index(row_id)] = value.detach().to(a)
            found = True
        new.stage(e.name, e.axis, e.ids, a)
    _require(found, "unknown tensor")
    return new


def compare_successes(parent, proposal, trial, goal):
    """Exact case-level union of the parent and proposal. Predictions must be one-dimensional."""
    items = []
    for seq in (parent, proposal, trial, goal):
        if isinstance(seq, torch.Tensor):
            _require(seq.ndim == 1, "expected one prediction per case")
            seq = seq.detach().cpu().tolist()
        vals = list(seq)
        _require(all(isinstance(v, (str, int)) for v in vals), "use token IDs or labels")
        items.append(vals)
    a, b, c, y = items
    _require(len(y) > 0 and len(a) == len(b) == len(c) == len(y), "mismatched panels")
    lost = []
    regained = []
    fresh = []
    protected = 0
    hits = 0
    for i, (p, q, r, t) in enumerate(zip(a, b, c, y)):
        must = p == t or q == t
        protected += int(must)
        hits += int(r == t)
        if must and r != t:
            lost.append(i)
        if p == t and q != t and r == t:
            regained.append(i)
        if not must and r == t:
            fresh.append(i)
    return dict(
        total=len(y),
        protected=protected,
        hits=hits,
        lost=lost,
        restored=regained,
        fresh=fresh,
        complete=not lost,
    )
