"""Search a normalized hidden edit against a complete linear vocabulary.

Keep all accepted choices and a superset of every possible strongest
competitor over the entire activation segment. This is a numerical bound
for the supplied real-valued model. Quantization, extra nonlinearities,
GPU rounding and autoregressive continuation require independent replay.
"""

from __future__ import annotations

from dataclasses import dataclass
from math import isfinite

import torch

from .curves import Line, _validate
from .object_store import require
from .systems import finite

_LIMIT = 512 * 1024**2


def _positive(x):
    return type(x) in (float, int) and isfinite(x) and x > 0


def _matrix(x, device):
    return (
        isinstance(x, torch.Tensor) and x.device == device and x.is_floating_point() and finite(x)
    )


@torch.no_grad()
def trajectory(
    x,
    z,
    power,
    activation,
    endpoint,
    rate,
    send,
    *,
    inner=1e-6,
    post=1e-6,
    final=1e-6,
    max_bytes=_LIMIT,
):
    """Reduce a change in gated activity to a path in hidden coordinates.

    Use the same inputs as NormPath. The old down projection columns
    remain fixed. Return a Line *before* the unmodified linear readout.
    Its relative(t) has the right direction but uses the initial norm,
    so only ranks and margins in starting units can be inferred.
    """
    require(
        isinstance(x, torch.Tensor)
        and x.ndim == 2
        and x.size(1) > 1
        and all(_matrix(t, x.device) for t in (x, z, power, activation, endpoint, rate, send))
        and all(_positive(v) for v in (inner, post, final)),
        "invalid state or stabilizer",
    )
    n, d = x.shape
    require(
        activation.ndim == 2
        and activation.shape == endpoint.shape
        and len(activation) == n
        and power.shape == (n,)
        and z.shape == x.shape
        and rate.shape == (d,)
        and send.shape == (d, activation.size(1)),
        "misaligned states",
    )
    h = activation.size(1)
    require(
        type(max_bytes) is int and 8 * (n * (18 * d + 10 * h + 32) + 2 * d * h) <= max_bytes,
        "trajectory exceeds workspace",
    )
    a = activation.double()
    p = power.double()
    require((a.square().sum(1) <= p * (1 + 1.0e-5)).all(), "selected power exceeds total")
    denom = (p + inner).sqrt()[:, None]
    delta = (endpoint.double() - a) / denom
    slope = delta @ send.double().T
    z = z.double()
    q = z.square().sum(1) + post
    g = (z * slope).sum(1) + post * ((a / denom) * delta).sum(1)
    h2 = slope.square().sum(1) + post * delta.square().sum(1)
    base = (1.0 - rate.double()) * x.double()
    anchor = rate.double() * z
    scale = ((q.sqrt()[:, None] * base + anchor).square().sum(1) + final * q).sqrt()
    return Line(base, anchor, rate.double() * slope, torch.stack((q, g, h2), dim=1), scale)


def _root(line):
    # r(t) is the length of an affine vector. Its secant is above it.
    # secant^2 - r(t)^2 = 2*t*(1-t)*(r0*r1 - q - g).
    # Divide by a lower bound for secant + r(t).
    q, g, h = line.q.unbind(1)
    lo = torch.where(h > 0, (-g / h).clamp(0, 1), torch.zeros_like(q))
    floor = (q + lo * (2 * g + lo * h)).sqrt()
    r0, r1 = q.sqrt(), (q + 2 * g + h).sqrt()
    drift = ((r0 * r1 - q - g).clamp_min(0) * 0.5) / (floor + torch.minimum(r0, r1))
    return tuple(t[:, None] for t in (r0, r1, drift))


@dataclass(frozen=True)
class Shortlist:
    ids: torch.Tensor
    accepted: torch.Tensor
    lines: dict
    counts: torch.Tensor
    report: dict

    def winners(self, index):
        """Map local first-index choices back to original vocabulary IDs."""
        require(
            isinstance(index, torch.Tensor)
            and index.device == self.ids.device
            and index.shape == self.counts.shape
            and index.dtype == torch.long
            and index.min() >= 0
            and index.max() < self.ids.size(1),
            "bad local choices",
        )
        return self.ids.gather(1, index[:, None]).squeeze(1)


@torch.no_grad()
def shortlist(
    weight,
    layouts,
    answers,
    *,
    gain=None,
    observed=None,
    reserve=0.0,
    block=2048,
    limit=128,
    max_bytes=_LIMIT,
):
    """Project token blocks once. Remove options dominated for the whole path.

    weight [vocab, d] is the fixed, bias-free head. Supply named hidden
    trajectories in matching row order and accepted token IDs [n] or
    [n,k] padded with -1. gain optionally scales each vocabulary row.
    Callers must align the examples first. The same shortlist is used by
    every layout and token ordering is preserved, including ties. The
    last column can be repeated to make a rectangular output.

    If observed is supplied, use a dictionary of actual starting logits
    [n,vocab] for all layouts. Their difference from the analytic start
    is then a fixed offset in *starting score units*, an approximation.
    Inspect the measured residual and mismatched baselines in the report.
    reserve is a buffer for possible stronger competitors in the same units.
    limit is the allowed number of retained invalid choices per row.
    If the bound cannot fit, fail rather than return a truncated ranking.
    The budget estimates major working tensors, excluding caller inputs,
    BLAS scratch, allocator caches and Python objects.
    """
    require(
        isinstance(weight, torch.Tensor)
        and weight.ndim == 2
        and weight.size(0) > 1
        and _matrix(weight, weight.device)
        and isinstance(layouts, dict)
        and layouts
        and all(type(k) is str and k.strip() and isinstance(t, Line) for k, t in layouts.items())
        and all(type(i) is int and i > 0 for i in (block, limit, max_bytes))
        and (reserve == 0.0 and type(reserve) in (int, float) or _positive(reserve)),
        "bad vocabulary settings",
    )
    v, d = weight.shape
    dev = weight.device
    n = next(iter(layouts.values())).base.size(0)
    for line in layouts.values():
        _validate(line)
        require(line.base.shape == (n, d) and line.base.device == dev, "layout mismatch")
    require(gain is None or (_matrix(gain, dev) and gain.shape == (v,)), "invalid gain")
    require(
        observed is None
        or (
            isinstance(observed, dict)
            and set(observed) == set(layouts)
            and all(_matrix(t, dev) and t.shape == (n, v) for t in observed.values())
        ),
        "bad observed scores",
    )
    require(
        isinstance(answers, torch.Tensor)
        and answers.device == dev
        and answers.ndim in (1, 2)
        and answers.dtype == torch.long
        and len(answers) == n
        and answers.numel() > 0,
        "provide accepted token IDs",
    )
    gold = answers.reshape(n, -1)
    k = gold.size(1)
    count = len(layouts)
    b = min(v, block)
    cap = min(v, limit + 1)
    fixed = 8 * (n * (96 + 16 * count + (k + cap) * (16 + 16 * count)))
    per = 8 * (d * 3 + n * (32 + 8 * count))
    require(fixed + per <= max_bytes, "vocabulary workspace too small")
    b = min(b, (max_bytes - fixed) // per)
    ids = gold.sort(dim=1).values
    require(
        ids.min() >= -1
        and ids.max() < v
        and (ids[:, -1] >= 0).all()
        and ((ids[:, 1:] != ids[:, :-1]) | (ids[:, 1:] < 0)).all()
        and ((ids >= 0).sum(1) < v).all(),
        "invalid, duplicate or exhaustive answer list",
    )
    roots = {key: _root(t) for key, t in layouts.items()}
    indices = torch.arange(n, device=dev)
    shape = (n, cap)
    scores = weight.new_full(shape, -torch.inf, dtype=torch.double)
    rivals = ids.new_zeros(shape)
    floors = {key: scores[:, 0].clone() for key in layouts}
    data = {key: [scores.new_zeros((n, k + cap)) for _ in range(3)] for key in layouts}
    residual = {key: scores.new_zeros(()) for key in layouts}
    for j in range(0, v, b):
        end = min(j + b, v)
        size = end - j
        head = weight[j:end].double().T
        if gain is not None:
            head = head * gain[j:end].double()
        slots = (ids >= j) & (ids < end)
        local = (ids - j).clamp(0, size - 1)
        ok = torch.zeros(n, size, device=dev, dtype=torch.int64)
        ok.scatter_add_(1, local, slots.long())
        excluded = ok.bool()
        bundle = {}
        high = None
        for key, t in layouts.items():
            r0, r1, defect = roots[key]
            a = t.base @ head
            u = t.anchor @ head
            s = t.step @ head
            scale = t.scale[:, None]
            if observed is not None:
                original = observed[key][:, j:end].double()
                diff = original - (r0 * a + u) / scale
                residual[key] = torch.maximum(residual[key], diff.abs().amax())
                u = original * scale - r0 * a
            f = r0 * a + u
            last = r1 * a + u + s
            # Sag relative to the secant is one-sided. Include outward
            # numerical slack. All comparisons use starting units.
            slack = 1.0e-10 * (
                a.abs() * (torch.maximum(r0, r1) + defect) + u.abs() + s.abs() + scale
            )
            low = (torch.minimum(f, last) - a.clamp_min(0) * defect - slack) / scale
            upper = (torch.maximum(f, last) - a.clamp_max(0) * defect + slack) / scale
            require(finite(low) and finite(upper), "unstable choice envelope")
            lower = low.masked_fill(excluded, -torch.inf).amax(1)
            floors[key] = torch.maximum(floors[key], lower)
            high = upper if high is None else torch.maximum(high, upper)
            bundle[key] = (a, u, s)
        high.masked_fill_(excluded, -torch.inf)
        scores, pick = torch.cat((scores, high), 1).topk(cap, dim=1)
        old = pick < cap
        old_at = pick.clamp_max(cap - 1)
        new_at = (pick - cap).clamp_min(0)
        rivals = torch.where(old, rivals.gather(1, old_at), j + new_at)
        for key, vals in bundle.items():
            for target, field in zip(data[key], vals, strict=True):
                target[:, :k] = torch.where(slots, field.gather(1, local), target[:, :k])
                prior = target[:, k:]
                prior.copy_(torch.where(old, prior.gather(1, old_at), field.gather(1, new_at)))
    floor = torch.stack(list(floors.values())).amin(0)
    require(finite(floor) and finite(floor - reserve), "unstable discard boundary")
    use = scores >= (floor - reserve)[:, None]
    length = use.sum(1)
    require(
        length.min() >= 1 and length.max() <= limit, "vocabulary bound exceeded, increase limit"
    )
    # Pack in original order, repeating the last real entry to pad.
    kept = torch.cat([ids.masked_fill(ids < 0, v), rivals.masked_fill(~use, v)], 1)
    sizes = (kept < v).sum(1)
    width = int(sizes.max())
    order = kept.argsort(dim=1)[:, :width]
    columns = torch.minimum(torch.arange(width, device=dev), sizes[:, None] - 1)
    order = order.gather(1, columns)
    tokens = kept.gather(1, order)
    accepted = order < k
    lines = {}
    misses = {}
    for key, vals in data.items():
        t = layouts[key]
        packed = Line(*(a.gather(1, order) for a in vals), t.q.clone(), t.scale.clone())
        lines[key] = packed
        if observed is not None:
            chosen = tokens[indices, packed.relative(0.0).argmax(1)]
            misses[key] = int((chosen != observed[key].argmax(1)).sum())
    report = dict(
        rows=n,
        vocab=v,
        layouts=count,
        width=width,
        block=b,
        competitors=int(length.sum()),
        max_competitors=int(length.max()),
        baseline_mismatches=misses,
        measured=observed is not None,
        peak_adjustment={key: float(r) for key, r in residual.items()},
        reserve=reserve,
        workspace=fixed + per * b,
        replay_required=True,
    )
    return Shortlist(tokens, accepted, lines, sizes, report)
