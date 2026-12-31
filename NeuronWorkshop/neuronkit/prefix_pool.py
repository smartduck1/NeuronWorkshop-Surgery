"""Linear-time causal attention diagnostic for a fixed set of queries.

Calibrate coincidence signals from projected keys and values at *every*
prefix. No future token influences an earlier result. The model used
for these estimates is a positive, fixed, per-role query with normalized
keys. Recheck output gates, rotations and rounding on the real host.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
import torch

from .object_store import require
from .systems import finite


@dataclass(frozen=True)
class History:
    maximum: torch.Tensor
    mass: torch.Tensor
    sums: torch.Tensor


@dataclass(frozen=True)
class Readings:
    value: torch.Tensor
    peak: torch.Tensor
    end: History


@torch.no_grad()
def pool(scores, values, *, history=None, max_bytes=256 * 1024**2):
    """Pool [batch,time,roles,features] over all causal prefixes.

    Supply logits [batch,time,roles]. Returns pooled values, probability
    of the strongest source, and explicit resumable state. No previous
    history is changed. Use the same roles and row order when resuming.
    Double precision. Accept logits of magnitude up to 250. No position
    rotation, masking or negative query flips are inferred by this API.
    """
    require(
        all(
            isinstance(t, torch.Tensor)
            and t.is_floating_point()
            and t.device == scores.device
            and finite(t)
            for t in (scores, values)
        )
        and scores.ndim == 3
        and values.ndim == 4
        and scores.shape == values.shape[:3]
        and scores.abs().max() <= 250
        and type(max_bytes) is int
        and max_bytes >= 8 * (scores.numel() * 12 + values.numel() * 7),
        "invalid prefix logits, features or workspace",
    )
    b, _, r = scores.shape
    h = values.size(-1)
    raw = scores.double()
    maximum = raw.cummax(1).values
    weight = raw.exp()
    z = weight.cumsum(1)
    total = (values.double() * weight[:, :, :, None]).cumsum(1)
    if history is not None:
        require(
            isinstance(history, History)
            and all(
                isinstance(t, torch.Tensor)
                and t.shape == shape
                and t.device == raw.device
                and t.dtype == torch.double
                and finite(t)
                for t, shape in (
                    (history.maximum, (b, r)),
                    (history.mass, (b, r)),
                    (history.sums, (b, r, h)),
                )
            )
            and history.maximum.abs().max() <= 250
            and (history.mass > 0).all()
            and (history.maximum.exp() <= history.mass * (1.0 + 1e-10)).all(),
            "invalid prior prefix",
        )
        maximum = torch.maximum(maximum, history.maximum[:, None])
        z += history.mass[:, None]
        total += history.sums[:, None]
    end = History(*(t[:, -1].clone() for t in (maximum, z, total)))
    output = total / z[:, :, :, None]
    peak = maximum.exp() / z
    require(all(finite(t) for t in (z, total, output, peak)), "prefix overflow")
    return Readings(output, peak, end)


def response(projected, strength, *, history=None, max_bytes=256 * 1024**2):
    """Interleaved training projections [keys...,values...,anchor].

    One query reads its own role's signed value and key confidence.
    """
    require(
        isinstance(projected, torch.Tensor)
        and projected.ndim == 3
        and projected.is_floating_point()
        and projected.size(-1) >= 3
        and projected.size(-1) % 2 == 1
        and finite(projected)
        and type(strength) in (int, float)
        and math.isfinite(strength)
        and 0 < strength <= 250,
        "bad role projection",
    )
    f = projected.size(-1) // 2
    require(
        type(max_bytes) is int and max_bytes >= 8 * 19 * projected.numel(),
        "prefix workspace too small",
    )
    v = projected.double()
    k = v[:, :, :f]
    key = torch.cat([k, v[:, :, -1:]], -1)
    scale = key.norm(dim=-1, keepdim=True)
    require(finite(scale) and (scale > 0).all(), "undefined key direction")
    return pool(
        (k / scale) * strength,
        torch.stack((v[:, :, f : 2 * f], k), -1),
        history=history,
        max_bytes=max_bytes,
    )
