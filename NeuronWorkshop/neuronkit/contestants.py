"""A full vocabulary scan to discover neglected rivals of proposed writes.

A narrow panel can give a large positive margin while a word outside the
panel wins easily. Scan the isolated directions in the original head,
honoring per-row scale. Use the returned challengers to expand the fit.
Repeat this on complete hidden states and live generation. A direction
alone does not determine the outcome in context.
"""

from __future__ import annotations
from dataclasses import dataclass
import torch

from .object_store import require
from .systems import finite


@dataclass(frozen=True)
class Rivals:
    ids: torch.Tensor
    scores: torch.Tensor
    strength: torch.Tensor
    accepted: torch.Tensor
    spans: torch.Tensor

    def chosen(self):
        return self.ids.unique(sorted=True)

    def margins(self):
        return self.strength - self.scores[:, 0]


@torch.no_grad()
def scan(
    weight,
    states,
    accepted,
    *,
    gain=None,
    omit=None,
    count=4,
    chunk=4096,
    precision=torch.float64,
    max_bytes=256 * 1024**2,
):
    """Top competitors for each row of states, with stable low-index ties.

    accepted is one target per row or [rows,k] alternatives. omit is a
    shared vector of competitors to exclude. All accepted IDs are scored
    even if omitted. spans returns the per-row max minus min across the
    complete head for diagnostics. No vocabulary by batch score export.
    """
    require(
        all(
            isinstance(v, torch.Tensor)
            and v.ndim == 2
            and v.is_floating_point()
            and min(v.shape) > 0
            for v in (weight, states)
        )
        and states.size(1) == weight.size(1)
        and weight.device == states.device
        and precision in (torch.float64, torch.float32)
        and all(type(v) is int and v > 0 for v in (chunk, count, max_bytes)),
        "bad head, input directions or settings",
    )
    n, d = states.shape
    v = len(weight)
    device = weight.device
    require(
        isinstance(accepted, torch.Tensor)
        and accepted.dtype == torch.long
        and accepted.device == device
        and accepted.ndim in (1, 2)
        and len(accepted) == n
        and accepted.numel()
        and accepted.min() >= 0
        and accepted.max() < v
        and count < v,
        "bad target rows",
    )
    require(
        omit is None
        or (
            isinstance(omit, torch.Tensor)
            and omit.dtype == torch.long
            and omit.device == device
            and omit.ndim == 1
            and (not omit.numel() or (omit.min() >= 0 and omit.max() < v))
        ),
        "bad omitted IDs",
    )
    require(
        gain is None
        or (
            isinstance(gain, torch.Tensor)
            and gain.device == device
            and gain.is_floating_point()
            and gain.shape == (v,)
        ),
        "bad readout scale",
    )
    rows = min(chunk, v)
    require(
        8 * (rows * d * 2 + n * d + n * (rows + count) * 8 + 2 * v + accepted.numel() * 4 + 12 * n)
        <= max_bytes,
        "readout tile exceeds budget",
    )
    target = accepted.reshape(n, -1)
    keep = torch.ones(v, device=device, dtype=torch.bool)
    if omit is not None:
        keep[omit] = False
    ids = torch.empty(n, 0, dtype=torch.long, device=device)
    high = states.new_full((n,), -torch.inf, dtype=precision)
    low = -high
    strength = high.clone()
    values = states.new_empty(n, 0, dtype=precision)
    with torch.autocast(device.type, enabled=False):
        x = states.to(precision)
        for start in range(0, v, rows):
            end = min(start + rows, v)
            raw = x @ weight[start:end].to(precision).T
            if gain is not None:
                raw *= gain[start:end].to(precision)
            require(finite(raw), "nonfinite scores")
            high = torch.maximum(high, raw.amax(1))
            low = torch.minimum(low, raw.amin(1))
            here = (target >= start) & (target < end)
            ri, ci = here.nonzero(as_tuple=True)
            columns = target[ri, ci] - start
            score = raw[ri, columns]
            strength.scatter_reduce_(0, ri, score, reduce="amax", include_self=True)
            raw[:, ~keep[start:end]] = -torch.inf
            raw[ri, columns] = -torch.inf
            options = torch.cat([values, raw], -1)
            locations = torch.cat([ids, torch.arange(start, end, device=device).expand(n, -1)], -1)
            ix = options.argsort(dim=-1, descending=True, stable=True)[:, :count]
            values = options.gather(1, ix)
            ids = locations.gather(1, ix)
        spans = high - low
        require(
            finite(values) and finite(strength) and finite(spans),
            "not enough distinct competitors or overflow",
        )
    return Rivals(ids, values, strength, target.clone(), spans)
