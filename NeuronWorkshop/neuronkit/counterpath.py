"""Specificity tests for a recovered state and its downstream readers.

The natural pair must differ on the intended variable and agree on the
question, nuisance factors, positions and intervention policy. Use the
same deterministic evaluation graph for all four arms and a separate
self-copy. Never use measurements from these diagnostics at inference.

Directly matching a stored tensor is a wiring check. Agreement beyond
that site and loss of the transfer after a downstream intervention are
additional evidence. Neither eliminates alternative mechanisms.
"""

from __future__ import annotations
from dataclasses import dataclass
import math

import torch
from .object_store import require
from .systems import finite


def _aligned(t, ref):
    return (
        isinstance(t, torch.Tensor)
        and t.dtype == ref.dtype
        and t.device == ref.device
        and t.shape == ref.shape
    )


def _permutation(index, ref):
    n = len(ref)
    ids = torch.arange(n, device=ref.device)
    require(
        _aligned(index, ids)
        and (index >= 0).all()
        and (index < n).all()
        and (index != ids).all()
        and torch.equal(index[index], ids),
        "need distinct reciprocal matched partners",
    )


@dataclass(frozen=True)
class Correspondence:
    match: torch.Tensor
    informative: torch.Tensor
    maximum: torch.Tensor
    separation: torch.Tensor
    rms: torch.Tensor
    summary: dict


@torch.no_grad()
def correspondence(
    original, swapped, peer, *, mask=None, atol=0.0, rtol=0.0, max_bytes=256 * 1024**2
):
    """Compare every monitored feature to the actual natural counterpart.

    Inputs have shape [N,...]. mask must match one or more leading
    axes with a nonempty selection per row. Each pair must use identical
    positions. The reference tolerances are absolute plus relative to
    the larger magnitude. Every feature must pass within each row.
    informative marks rows whose natural partners are distinguishable.
    """
    require(
        isinstance(original, torch.Tensor)
        and original.is_floating_point()
        and original.numel()
        and original.ndim >= 2
        and _aligned(swapped, original)
        and finite(original)
        and finite(swapped)
        and all(type(v) in (int, float) and math.isfinite(v) and v >= 0.0 for v in (atol, rtol))
        and type(max_bytes) is int,
        "invalid state comparison",
    )
    _permutation(peer, original)
    n = len(original)
    require(
        mask is None
        or (
            isinstance(mask, torch.Tensor)
            and mask.dtype == torch.bool
            and mask.device == original.device
            and 1 <= mask.ndim <= original.ndim
            and mask.shape == original.shape[: mask.ndim]
        ),
        "misaligned comparison mask",
    )
    width = original[0].numel()
    size = (max_bytes - 256 * n) // (144 * width)
    require(size >= 1, "comparison exceeds memory budget")
    result = []

    def compare(a, b):
        diff = (a - b).abs()
        threshold = atol + rtol * torch.maximum(a.abs(), b.abs())
        require(finite(diff) and finite(threshold), "comparison overflow")
        return (diff > threshold) & include, diff.masked_fill(~include, 0.0)

    for start in range(0, n, size):
        sel = slice(start, start + size)
        rows = peer[sel]
        own = original[sel].double().reshape(len(rows), -1)
        donor = original[rows].double().reshape_as(own)
        copy = swapped[sel].double().reshape_as(own)
        if mask is None:
            include = torch.ones_like(own, dtype=torch.bool)
        else:
            m = mask[sel]
            require(torch.equal(m, mask[rows]), "paired rows have unequal sampling windows")
            include = (
                m.reshape(len(rows), -1, 1).expand(-1, -1, width // m[0].numel()).reshape_as(own)
            )
        count = include.sum(1)
        require((count > 0).all(), "empty observation")
        wrong, err = compare(donor, copy)
        diff, sep = compare(own, donor)
        rms = (err.square().sum(1) / count).sqrt()
        require(finite(rms), "distance overflow")
        result.append((~wrong.any(1), diff.any(1), err.amax(1), sep.amax(1), rms))
    same, live, err, apart, rms = [torch.cat(t) for t in zip(*result)]
    paired = same & same[peer]
    report = dict(
        total=n,
        matched=int(same.sum()),
        informative=int(live.sum()),
        distinguishable_match=int((live & same).sum()),
        pairs=n // 2,
        both=int(paired.sum() // 2),
        informative_pairs=int(live.sum() // 2),
        both_informative=int((live & paired).sum() // 2),
        maximum=float(err.max()),
        median_rms=float(rms.median()),
        largest_natural=float(apart.max()),
        atol=atol,
        rtol=rtol,
    )
    return Correspondence(same, live, err, apart, rms, report)


@torch.no_grad()
def contrast(original, swapped, blocked, both, *, copy, active=None, tolerance=0.0):
    """Four measured scores per case with a fifth identity control.

    Use a signed logit difference or other consistently oriented measure
    on all five arms. Measure transfer with both the ordinary downstream
    path and the blocked path. The interaction is their difference. A
    zero blocked effect and an ordinary effect are required to count a
    clean loss. Report opposite changes and identity drift separately.
    """
    require(
        isinstance(original, torch.Tensor)
        and original.ndim == 1
        and original.is_floating_point()
        and original.numel()
        and all(
            _aligned(v, original) and finite(v) for v in (original, swapped, blocked, both, copy)
        )
        and type(tolerance) in (int, float)
        and math.isfinite(tolerance)
        and tolerance >= 0.0,
        "invalid interaction measurements",
    )
    if active is None:
        active = torch.ones_like(original, dtype=torch.bool)
    require(
        isinstance(active, torch.Tensor)
        and active.dtype == torch.bool
        and active.shape == original.shape
        and active.device == original.device
        and active.any(),
        "misaligned activity mask",
    )
    a, b, u, v, w = (z.double() for z in (original, swapped, blocked, both, copy))
    live = b - a
    cut = v - u
    control = w - a
    interaction = live - cut
    require(all(finite(z) for z in (live, cut, control, interaction)), "nonfinite contrast")
    stable = control.abs() <= tolerance
    change = live > tolerance
    zero = cut.abs() <= tolerance
    follows = stable & change & zero

    def record(z):
        return dict(
            mean=float(z.mean()),
            max_abs=float(z.abs().max()),
            median=float(z.median()),
            positive=int((z > tolerance).sum()),
            negative=int((z < -tolerance).sum()),
        )

    arms = dict(live=live, blocked=cut, interaction=interaction, copy=control)
    report = {
        name: {k: record(z[row]) for k, z in arms.items()}
        | dict(
            rows=int(row.sum()),
            positive_vanishes=int(follows[row].sum()),
            stable_copy=int(stable[row].sum()),
            quiet_after_block=int(zero[row].sum()),
        )
        for name, row in [("selected", active), ("others", ~active)]
        if row.any()
    }
    return report, dict(**arms, vanishes=follows)
