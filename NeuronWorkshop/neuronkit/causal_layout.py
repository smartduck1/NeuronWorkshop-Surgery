"""Separate dependence on a later suffix from numerical row-layout drift.

Supply pairs of equal prefix rows with different suffixes. Replay, permute
the suffixes at fixed rows, duplicate the first row of each pair, and
optionally erase the future with a constant filler. Report exact results
separately, without treating a small difference as equality.
"""

from __future__ import annotations
from dataclasses import dataclass
import math
import torch
from .graft import _require
from .systems import finite


@dataclass(frozen=True)
class LayoutAudit:
    summary: dict
    changes: dict


def _valid(record, n):
    return (
        isinstance(record, dict)
        and record
        and all(
            type(k) is str
            and k
            and isinstance(v, torch.Tensor)
            and v.is_floating_point()
            and v.ndim >= 2
            and v.size(0) == n
            and finite(v)
            for k, v in record.items()
        )
    )


@torch.no_grad()
def audit(ids, at, observer, *, mate=None, erase=None, atol=0.0, max_bytes=256 * 1024**2):
    """Observe the SAME prefix position through changed suffixes and row positions.

    IDs [batch,width] and last prefix positions [batch] are long tensors.
    Adjacent rows are paired by default. Otherwise give a fixed-point-free
    involution. observer(ids, at) must return one floating vector per row
    per named location, taken from at or earlier. Never give it the grade.
    Supply erase to replace suffixes with a constant token as one more test.
    Work on an isolated deterministic eval model with no cache. A changed
    repeat makes a causal result inconclusive. Look at 'duplicate_rows' to
    compare identical inputs across positions. All findings are empirical.
    max_bytes excludes the observer and its initial result.
    """
    _require(
        isinstance(ids, torch.Tensor)
        and ids.ndim == 2
        and min(ids.shape) > 0
        and ids.dtype == torch.long
        and not ids.is_meta
        and ids.min() >= 0
        and len(ids) % 2 == 0
        and isinstance(at, torch.Tensor)
        and at.dtype == torch.long
        and at.device == ids.device
        and at.shape == (len(ids),)
        and at.min() >= 0
        and at.max() < ids.size(1) - 1
        and callable(observer)
        and (erase is None or type(erase) is int and 0 <= erase < 2**63)
        and type(max_bytes) is int
        and max_bytes > 0
        and type(atol) in (float, int)
        and math.isfinite(atol)
        and atol >= 0,
        "invalid prefix experiment",
    )
    n = len(ids)
    base_size = 64 * ids.numel() + 96 * n
    _require(base_size <= max_bytes, "paired input exceeds budget")
    order = torch.arange(n, device=ids.device)
    if mate is None:
        mate = order ^ 1
    _require(
        isinstance(mate, torch.Tensor)
        and mate.shape == order.shape
        and mate.device == ids.device
        and mate.dtype == torch.long
        and mate.min() >= 0
        and mate.max() < n
        and (mate != order).all()
        and torch.equal(mate[mate], order)
        and torch.equal(at, at[mate]),
        "invalid pairing or unequal boundaries",
    )
    early = torch.arange(ids.size(1), device=ids.device)[None, :] <= at[:, None]
    diff = ids != ids[mate]
    _require(
        (~(diff & early)).all() and diff.any(1).all(),
        "each pair needs identical prefixes and different suffixes",
    )

    def measure(tokens, reference=None):
        seen = observer(tokens.clone(), at.clone())
        _require(_valid(seen, n), "invalid observation")
        if reference is not None:
            _require(
                seen.keys() == reference.keys()
                and all(
                    seen[k].shape == v.shape
                    and seen[k].device == v.device
                    and seen[k].dtype == v.dtype
                    for k, v in reference.items()
                ),
                "observation shape or type changed",
            )
        _require(
            base_size + 144 * sum(v.numel() for v in seen.values()) <= max_bytes,
            "observations exceed budget",
        )
        return {k: v.detach().clone() for k, v in seen.items()}

    baseline = measure(ids)
    changes = {}
    summary = {}

    def compare(name, current, *, left=None, right=None):
        log = {}
        masks = {}
        for k, v in baseline.items():
            u = v if left is None else current[k][left]
            y = current[k] if right is None else current[k][right]
            delta = (u.double() - y.double()).abs().reshape(len(u), -1)
            _require(finite(delta), "difference overflow")
            worst = delta.amax(1)
            altered = worst > 0
            masks[k] = altered.cpu()
            log[k] = dict(
                rows=len(u),
                changed=int(altered.sum()),
                outside=int((worst > atol).sum()),
                maximum=float(worst.max()),
                median=float(worst.median()),
            )
        changes[name] = masks
        summary[name] = log

    compare("repeat", measure(ids, baseline))
    compare("suffix_swap", measure(ids[mate], baseline))
    if erase is not None:
        compare("erase", measure(torch.where(early, ids, erase), baseline))
    one = order[order < mate]
    other = mate[one]
    compare("paired_rows", baseline, left=one, right=other)
    pair = measure(ids[torch.minimum(order, mate)], baseline)
    compare("duplicate_rows", pair, left=one, right=other)
    compare("one_suffix", pair)
    repeat = any(x.any() for x in changes["repeat"].values())
    suffix = any(
        x.any()
        for j in ("suffix_swap", "erase", "one_suffix")
        if j in changes
        for x in changes[j].values()
    )
    position = any(x.any() for x in changes["duplicate_rows"].values())
    status = (
        "inconclusive"
        if repeat
        else "suffix-sensitive"
        if suffix
        else "position-sensitive"
        if position
        else "unchanged"
    )
    return LayoutAudit(
        dict(
            status=status,
            rows=n,
            atol=atol,
            repeat_drift=repeat,
            suffix_change=suffix,
            position_change=position,
            comparisons=summary,
        ),
        changes,
    )
