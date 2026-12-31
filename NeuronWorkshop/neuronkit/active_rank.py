"""Repair the small set of pairwise competitions that actually bind.

For thousands of retained decisions with few violations, avoid factoring a
hidden-width matrix or expanding a row for every output. A signed-dual
active set contains (case, chosen, rival) triples. Full verification after
every update uses the *stored* weight, including rounding. See RankFit for
dense changes. See Readout for a second check with the native output head.
"""

from __future__ import annotations
import math
import torch
from .dual import solve
from .contrast_metric import ContrastPenalty
from .systems import finite
from .coupled import Proposal
from .ranking import _anchor, _accept, _matrix, _expand
from .graft import _require


def _direction(x, L):
    return x if L is None else torch.linalg.solve_triangular(L, x.T, upper=False).T


@torch.no_grad()
def repair(
    states,
    weight,
    accepted,
    margin,
    *,
    scale=None,
    initial=None,
    minimum=None,
    transport=None,
    metric=None,
    radius=None,
    clearance=0.0,
    add=48,
    limit=512,
    passes=16,
    iterations=256,
    max_bytes=512 * 1024**2,
):
    """Find a small joint edit to scaled output rows.

    With no transport, scores are initial + states @ (stored - weight).T * scale.
    For an internal edit, pass transport [cases, outputs, channels] or
    [outputs, channels]. The changed rows then control hidden channels.
    Multiply each change vector by its downstream map before applying scale.
    Supply a local Jacobian to approximate a nonlinear path. Test any actual
    intervention separately. The solver never expands a Kronecker matrix.
    If omitted, initial is states @ weight.T * scale. Treat measured
    rounded logits as locally affine estimates only. Supply a per-case
    minimum including any desired gap over *all frozen classes*. For
    multiple accepted classes, protect the original best against invalid
    rivals. Supply metric=L for a nonsingular lower Cholesky factor when
    penalizing ||(stored - weight) L||. radius uses ordinary Frobenius
    movement. Pass a prepared ContrastPenalty as metric to protect specific
    score differences. Its own storage is a caller input.
    Budgets cover major tensors, excluding caller inputs, BLAS
    scratch and allocator caches. No weight is returned after a failure.
    """
    x, w = states, weight
    _require(
        _matrix(x)
        and _matrix(w)
        and min(x.shape) > 0
        and len(w) > 0
        and x.size(1) == w.size(1)
        and x.device == w.device
        and all(type(v) is int and v > 0 for v in (add, limit, passes, iterations, max_bytes))
        and all(
            type(v) in (int, float) and math.isfinite(v) and v >= 0
            for v in ((clearance,) if radius is None else (clearance, radius))
        ),
        "invalid active rank inputs",
    )
    n, d = x.shape
    h = len(w)
    if transport is None:
        c = h
    else:
        _require(
            isinstance(transport, torch.Tensor)
            and transport.ndim in (2, 3)
            and transport.device == x.device
            and transport.size(-1) == h
            and (transport.ndim == 2 or len(transport) == n)
            and transport.is_floating_point()
            and finite(transport),
            "invalid downstream map",
        )
        c = transport.size(-2)
    _require(c >= 2, "need at least two choices")
    cap = min(limit, n * (c + 1))
    probe = metric if isinstance(metric, ContrastPenalty) else None
    if probe is not None:
        _require(
            probe.shape == (h, d) and probe.device == x.device,
            "contrast metric does not match the weight",
        )
    extra = 0 if metric is None else (probe.workspace(cap) if probe is not None else 24 * d * d)
    size = (
        8 * (n * d + 9 * n * (c + 1) + 9 * h * d + 10 * cap**2 + 8 * cap * (d + c + h + 10)) + extra
    )
    if transport is not None:
        size += 8 * (transport.numel() + n * h + cap * h * 3)
    _require(size <= max_bytes, "active rank workspace exceeds budget")
    u = x.double()
    original = w.detach().clone()
    base = original.double()
    s = torch.ones(c, device=w.device, dtype=torch.double)
    if scale is not None:
        _require(
            isinstance(scale, torch.Tensor)
            and scale.device == x.device
            and scale.shape == (c,)
            and scale.is_floating_point()
            and finite(scale),
            "need one finite gain per class",
        )
        s = scale.double()
    B = None if transport is None else transport.double()

    def project(v):
        y = u @ v.T
        if B is None:
            return y * s
        if B.ndim == 2:
            return (y @ B.T) * s
        return torch.bmm(B, y.unsqueeze(2)).squeeze(2) * s

    L = None
    if metric is not None and probe is None:
        _require(
            _matrix(metric)
            and metric.shape == (d, d)
            and metric.device == x.device
            and (metric.diagonal() > 0).all()
            and torch.equal(metric, metric.tril()),
            "expected a lower Cholesky factor",
        )
        L = metric.double()
    if initial is None:
        init = project(base)
    else:
        _require(
            _matrix(initial) and initial.shape == (n, c) and initial.device == x.device,
            "bad initial scores",
        )
        init = initial.double()
    _require(finite(init), "score overflow")
    valid = _accept(accepted, init)
    anchor = _anchor(init, valid).flatten()
    target = _expand(margin, n, u)
    _require((target > 0).all(), "need positive margins")
    floor = u.new_full((n,), -torch.inf) if minimum is None else _expand(minimum, n, u)
    start = init.gather(1, anchor[:, None]).flatten()
    seen = torch.zeros((n, c + 1), dtype=torch.bool, device=x.device)
    pairs = torch.empty(0, dtype=torch.long, device=x.device)
    z = u.new_zeros(0)
    trial = original
    scores = init
    trace = []
    info = None
    bad = None

    def finish(status, v=None):
        return Proposal(
            original,
            v,
            dict(
                status=status,
                rows=n,
                outputs=c,
                features=d,
                channels=h,
                internal=B is not None,
                estimate=size,
                active=len(pairs),
                trace=trace,
                unresolved=bad.nonzero().flatten().tolist(),
                comparisons=[
                    (k // (c + 1), k % (c + 1) if k % (c + 1) != c else None)
                    for k in pairs.tolist()
                ],
                anchored=int((valid.sum(1) > 1).sum()),
                empirical=initial is not None,
            ),
        )

    for j in range(passes + 1):
        best = scores.masked_fill(~valid, -torch.inf).amax(1)
        rival = scores.masked_fill(valid, -torch.inf)
        gap = best - rival.amax(1)
        err = torch.maximum(target - gap, floor - best).clamp_min_(0.0)
        norm = float((trial.double() - base).norm())
        _require(finite(err) and finite(gap) and math.isfinite(norm), "score or movement overflow")
        bad = err > 0
        trace.append(
            dict(
                step=j,
                active=len(pairs),
                misses=int(bad.sum()),
                worst=float(err.max()),
                movement=norm,
                margin=float(gap.min()),
                solver=info,
            )
        )
        if not bad.any():
            if radius is not None and norm > radius:
                return finish("radius")
            return finish("accepted", trial.clone())
        if j == passes:
            return finish("unresolved")
        # Find violating comparisons among ALL observations, not just in the
        # current support. A new rival can become relevant after an update.
        fixed = scores.gather(1, anchor[:, None]).flatten()
        residual = torch.cat((rival + (target - fixed)[:, None], (floor - fixed)[:, None]), dim=1)
        residual.masked_fill_(seen | ~bad[:, None], -torch.inf)
        k = min(add, cap - len(pairs), int((residual > 0).sum()))
        if k:
            fresh = residual.flatten().topk(k, sorted=True).indices
            seen.flatten()[fresh] = True
            pairs = torch.cat((pairs, fresh))
            z = torch.cat((z, z.new_zeros(k)))
            r = pairs // (c + 1)
            other = pairs % (c + 1)
            inside = other < c
            safe = other.clamp_max(c - 1)
            left = anchor[r]
            raw = init[r, safe]
            goal = torch.where(inside, target[r] + raw, floor[r]) - start[r] + clearance
            X = _direction(u[r], L)
            Q = u.new_zeros(len(r), c)
            Q.scatter_(1, left[:, None], 1.0)
            Q[inside, other[inside]] = -1.0
            Q *= s
            if B is not None:
                if B.ndim == 2:
                    Q = Q @ B
                else:
                    # Gather just the signed pair. Indexing B[r] here would
                    # allocate an unnecessary [active,outputs,channels] array.
                    Q = B[r, left] * s[left, None]
                    Q[inside] -= B[r[inside], other[inside]] * s[other[inside], None]
            if probe is None:
                length = X.norm(dim=1) * Q.norm(dim=1)
                raw_gram = (X @ X.T) * (Q @ Q.T)
            else:
                system = probe.kernel(X, Q, max_bytes=max_bytes)
                raw_gram = system.gram
                length = raw_gram.diagonal().sqrt()
            _require(finite(X) and finite(goal) and finite(length), "constraint overflow")
            if (length <= 0).any():
                return finish("silent")
            lower = goal / length
            gram = raw_gram / length[:, None] / length[None, :]
            _require(finite(gram) and finite(lower), "ill-scaled constraint")
        if not len(pairs):
            return finish("stalled")
        z, info = solve(
            gram,
            lower,
            lower.new_full(lower.shape, torch.inf),
            warm=z,
            iterations=iterations,
            max_bytes=max_bytes,
        )
        delta = (Q.T * (z / length)) @ X if probe is None else system.recovery(z / length)
        if L is not None:
            delta = torch.linalg.solve_triangular(L.T, delta.T, upper=True).T
        nxt = (base + delta).to(w.dtype).contiguous()
        if not finite(nxt):
            return finish("storage_overflow")
        if not k and torch.equal(nxt, trial):
            return finish("active_limit" if len(pairs) == cap else "stalled")
        trial = nxt
        scores = init + project(nxt.double() - base)
        _require(finite(scores), "trial score overflow")
    raise AssertionError("missing result")
