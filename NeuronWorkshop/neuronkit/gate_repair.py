"""Constrained refitting of a native SiLU input gate. No output filtering or runtime state."""

import torch
from .systems import RidgeMap, finite


def _check(t, reason):
    if not t:
        raise ValueError(reason)


def _mat(x, name, width=None):
    _check(
        isinstance(x, torch.Tensor)
        and x.ndim == 2
        and min(x.shape) > 0
        and x.is_floating_point()
        and not x.is_meta,
        name + " must be a nonempty floating matrix",
    )
    if width is not None:
        _check(x.size(1) == width, name + " width mismatch")
    _check(finite(x), name + " contains nonfinite values")
    value = x.detach().float()
    _check(x.dtype != torch.float64 or finite(value), name + " out of float32 range")
    return value


@torch.no_grad()
def refit_gate(
    weight,
    signals,
    guards,
    *,
    gain=1.0,
    margin=32.0,
    ridge=0.12,
    retention=1.0,
    mode="project",
    iterations=80,
):
    """Constrain guard drives to be negative. Preserve the old drives on signals in least squares.
    Inputs are rows from the same projection in the same coordinate system.
    weight must already include any per-cell scale. Set gain to the intended signal amplification.
    A single shared gate can be passed once. Returns a new tensor plus finite diagnostic values.
    """
    import math

    w = _mat(weight, "weight")
    n = w.shape[1]
    x = _mat(signals, "signals", n)
    p = _mat(guards, "guards", n)
    _check(x.device == w.device == p.device, "put inputs on the same device")
    _check(mode in ("project", "center", "separate"), "unsupported fit mode")
    _check(
        all(math.isfinite(a) and a > 0 for a in (gain, ridge, retention, margin))
        and type(iterations) is int
        and 0 <= iterations <= 1000,
        "invalid solver setting",
    )
    desired = w.T.contiguous() * gain
    target = x @ desired
    beta = len(x) / len(p)
    # Precondition using both empirical covariances. Keep a positive ridge even for singular states.
    goal = (
        target
        if mode != "separate"
        else target.abs().median(0, keepdim=True).values.clamp_min(1.0).expand_as(target)
    )
    if 2 * (len(x) + len(p)) < n:
        h = torch.cat([x * retention**0.5, p * beta**0.5])
        solver = RidgeMap(h, ridge, borrowed=True, precision=torch.float64)
        base = (p @ desired).double()
        shifts = base.new_zeros((len(h), len(w)))
        if mode != "project":
            shifts[: len(x)] = (goal - target).double() * retention**0.5
            shifts[len(x) :] = (-margin - base) * beta**0.5
        if iterations:
            block = solver.response()[len(x) :]
            init = base * beta**0.5 + margin * beta**0.5 + block[:, : len(x)] @ shifts[: len(x)]
            guard = shifts[len(x) :]
            response = block[:, len(x) :]
            for _ in range(iterations):
                guard.sub_((init + response @ guard).clamp_min_(0.0))
        g = desired + solver.fit(shifts)
    else:
        gram = retention * (x.T @ x) + beta * (p.T @ p)
        gram.diagonal().add_(ridge)
        factor = torch.linalg.cholesky(gram)

        def solve(rhs):
            return torch.cholesky_solve(rhs.contiguous(), factor)

        if mode == "project":
            g = desired.clone()
        else:
            rhs = retention * (x.T @ goal) - beta * margin * p.sum(0)[:, None]
            g = solve(rhs + ridge * desired)
        for _ in range(iterations):
            violation = (p @ g + margin).clamp_min_(0.0)
            g -= solve(beta * (p.T @ violation))
    new = g.T.contiguous().to(weight.dtype)
    _check(torch.isfinite(new).all(), "nonfinite stored weights")
    h = new.float().T
    real = x @ h
    guard = p @ h
    report = dict(
        fit_rows=len(x),
        guard_rows=len(p),
        max_protected_drive=float(guard.max()),
        positive_guards=int((guard.amax(1) > 0).sum()),
        active_signals=int((real.amax(1) > 0).sum()),
        relative_shift=float((real - target).norm() / target.norm().clamp_min(1e-9)),
        moved=float((h - desired).norm()),
    )
    return new, report


def compare_edits(original, stable, edited, visual, expected=None):
    """Three-way token evidence. New class tokens need review. Equality is not a semantic grade."""
    a, b, c = [list(x) for x in (original, stable, edited)]
    words = set(visual)
    _check(len(a) > 0 and len(a) == len(b) == len(c) and bool(words), "incompatible panels")
    if expected is not None:
        _check(len(expected) == len(a), "bad reference length")
    rows = []
    for j, (p, q, r) in enumerate(zip(a, b, c)):
        if p == q == r:
            continue
        if r == p:
            status = "restored"
        elif r == q:
            status = "inherited"
        elif p == q:
            status = "new"
        else:
            status = "changed_again"
        rec = dict(
            index=j,
            original=p,
            stable=q,
            edited=r,
            status=status,
            review=r in words and r != p,
            changed_to_visual=r in words and r != q,
        )
        if expected is not None:
            rec["matches_continuation"] = [v == expected[j] for v in [p, q, r]]
        rows.append(rec)
    return dict(
        n=len(a),
        rows=rows,
        reviews=sum(r["review"] for r in rows),
        changed_to_visual=sum(r["changed_to_visual"] for r in rows),
        restored=sum(r["status"] == "restored" for r in rows),
        changed_vs_stable=sum(q != r for q, r in zip(b, c)),
    )


@torch.no_grad()
def quiet_projection(
    weight,
    signals,
    guards,
    *,
    ridge=0.20,
    margin=24.0,
    boundary=0.0,
    max_steps=128,
    tolerance=0.2,
):
    """Move only as far as necessary to suppress leaking gate directions.

    Each iteration projects the most violated guard onto the negative half-space
    in the metric induced by the signal covariance. A stored-precision check
    rejects contradictory or unresolved constraints. Never mutates the input.
    """
    import math

    w = _mat(weight, "weight")
    x = _mat(signals, "signals", w.shape[1])
    p = _mat(guards, "guards", w.shape[1])
    _check(w.device == x.device == p.device, "put matrices on the same device")
    _check(
        all(math.isfinite(z) for z in (ridge, margin, boundary, tolerance))
        and ridge > 0
        and margin > 0
        and boundary >= 0
        and 0 <= tolerance < margin
        and type(max_steps) is int
        and 0 < max_steps <= 4096,
        "invalid projection options",
    )
    _check(not (p.norm(dim=1) < 1.0e-10).any(), "zero guard cannot reach a negative margin")
    entries = []
    report = []
    shared = None

    def operator(basis):
        scale = RidgeMap(
            basis,
            ridge,
            borrowed=True,
            precision=torch.float64 if len(basis) < basis.size(1) else None,
        )
        if len(p) <= 256 and p.numel() < 2**23:
            columns = scale.inverse(p.T.contiguous(), scaled=True).T.contiguous()
            return lambda j: columns[j]
        return lambda j: scale.inverse(p[j], scaled=True)

    if boundary == 0:
        shared = operator(x)
    for old in w:
        target = x @ old
        if shared is None:
            costs = 1 + boundary / (1 + (target / margin).square())
            support_at = operator(x * costs.sqrt()[:, None])
        else:
            support_at = shared
        z = old.clone()
        supported = set()
        for step in range(max_steps + 1):
            rounded = z.to(weight.dtype).float()
            y = p @ rounded
            v, j = y.max(0)
            if float(v) <= -margin + tolerance:
                break
            if step == max_steps:
                raise ValueError("unresolved guard constraints")
            a = p[j]
            support = support_at(j)
            norm = a @ support
            _check(float(norm) > 1e-12 * ridge, "degenerate direction")
            z = z - ((v + margin + 0.1) / norm) * support
            supported.add(int(j))
        after = x @ rounded
        _check(
            torch.isfinite(after).all() and torch.isfinite(y).all(),
            "non-finite correction",
        )
        entries.append(rounded)
        report.append(
            dict(
                steps=step,
                support=len(supported),
                support_rows=sorted(supported),
                guard_peak_before=float((p @ old).max()),
                guard_peak_after=float(y.max()),
                signal_shift=float((after - target).norm() / target.norm().clamp_min(1.0e-10)),
                signal_flips=int(((after > 0) != (target > 0)).sum()),
            )
        )
    return torch.stack(entries).to(weight.dtype), report
