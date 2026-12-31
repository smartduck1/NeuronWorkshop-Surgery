"""Fit gate margins over repeated recordings of the same cases. All decisions stay in the caller."""

import math
import torch
from .graft import _require
from .systems import RidgeMap, finite


def panel_report(reference, expected, choices):
    """Per-shape gains plus distinct cases and intersections. Counts are never averaged over repeats."""
    _require(
        reference.ndim == expected.ndim == 1
        and reference.shape == expected.shape
        and len(reference) > 0,
        "unaligned reference",
    )
    _require(
        choices.ndim == 2
        and len(choices) > 0
        and choices.size(1) == len(expected)
        and all(
            t.dtype in (torch.long, torch.int32) and t.device == choices.device
            for t in (reference, expected, choices)
        ),
        "provide discrete aligned choices",
    )
    hit = choices.eq(expected)
    ok = reference.eq(expected)
    indices = lambda v: torch.where(v)[0].tolist()
    rows = [
        dict(
            correct=int(q.sum()),
            lost=indices(ok & ~q),
            gained=indices(q & ~ok),
            changed=int(r.ne(reference).sum()),
        )
        for r, q in zip(choices, hit)
    ]
    allok = hit.all(0)
    anyok = hit.any(0)
    return dict(
        n=len(ok),
        protected=int(ok.sum()),
        rows=rows,
        always_correct=int(allok.sum()),
        protected_lost=indices(ok & ~allok),
        new_consistent=indices(allok & ~ok),
        unstable=indices(anyok & ~allok),
        any_correct=int(anyok.sum()),
    )


def _matrix(x):
    return (
        isinstance(x, torch.Tensor)
        and x.ndim == 2
        and min(x.shape) > 0
        and x.is_floating_point()
        and finite(x)
    )


@torch.no_grad()
def gate_envelope(
    states,
    rows,
    targets,
    *,
    positive=18.0,
    closed=-12.0,
    band=0.12,
    anchor=None,
    steps=100,
    ridge=0.008,
    strength=6.0,
):
    """Use -2 to close every gate, -1 to imitate the original drive and a row index to open one gate.
    For an inactive negative example, preserve the closed region rather than its exact negative value.
    A positive target forces all other outputs into the closed region. Use on disjoint class gates only.
    """
    _require(
        _matrix(states)
        and _matrix(rows)
        and states.size(1) == rows.size(1)
        and states.device == rows.device,
        "bad features or gates",
    )
    _require(
        targets.shape == (len(states),)
        and targets.dtype == torch.long
        and targets.device == states.device
        and targets.min() >= -2
        and targets.max() < len(rows),
        "bad target mapping",
    )
    _require(
        type(steps) is int
        and steps > 0
        and all(math.isfinite(v) for v in [positive, closed, band, ridge, strength])
        and positive > 0 > closed
        and band >= 0
        and ridge > 0
        and strength > 0,
        "bad constraints",
    )
    x = states.float()
    w = rows.float().T.contiguous().clone()
    threshold = x @ w
    fixed = targets >= 0
    lo = torch.where(threshold < closed, -torch.inf, threshold - band)
    hi = torch.where(threshold < closed, closed, threshold + band)
    lo[targets != -1] = -torch.inf
    hi[targets != -1] = closed
    which = (torch.where(fixed)[0], targets[fixed])
    lo[which] = positive
    hi[which] = torch.inf
    importance = torch.where(fixed, strength, 1.0).float()[:, None]
    if anchor is not None:
        _require(
            _matrix(anchor) and anchor.size(1) == x.size(1) and anchor.device == x.device,
            "bad anchor",
        )
        a = anchor.float()

    def violation(v):
        val = x @ v
        return torch.maximum(torch.minimum(val, hi), lo) - val

    if 2 * (len(x) + (0 if anchor is None else len(a))) < x.size(1):
        iw = importance.sqrt()
        design = iw * x
        if anchor is not None:
            design = torch.cat([design, a])
        solve = RidgeMap(design, ridge, precision=torch.float64, borrowed=True)
        R = solve.response()[: len(x), : len(x)]
        base = threshold.double()
        s = iw.double()
        low, high = lo.double(), hi.double()
        drive = torch.zeros_like(base)
        for _ in range(steps):
            val = base + (R @ drive) / s
            drive.add_((torch.maximum(torch.minimum(val, high), low) - val) * s)
        if anchor is not None:
            drive = torch.cat([drive, drive.new_zeros(len(a), len(rows))])
        w.add_(solve.fit(drive))
    else:
        g = x.T @ (x * importance)
        if anchor is not None:
            g += a.T @ a
        g.diagonal().add_(ridge)
        F = torch.linalg.cholesky_ex(g)
        _require(int(F.info) == 0, "ill-conditioned gate fit")
        for _ in range(steps):
            w.add_(torch.cholesky_solve(x.T @ (importance * violation(w)), F.L))
    trial = w.T.to(rows.dtype).contiguous()
    _require(torch.isfinite(trial).all(), "overflow storing rows")
    residual = violation(trial.T.float()).abs().amax(1)
    return trial, dict(
        requested=int(fixed.sum()),
        active_gap=float(residual[fixed].max()) if fixed.any() else 0.0,
        other_gap=float(residual[~fixed].max()) if (~fixed).any() else 0.0,
        delta_norm=float((trial.float() - rows.float()).norm()),
    )
