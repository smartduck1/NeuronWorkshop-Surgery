"""Transfer activity patterns into existing residual directions.

Uses paired features and native responses only. No vocabulary, class
labels, answer key or output weights. Compare the forward regression
with the reverse detector used as a steering direction. All claims
about causal use require tests in the host.
"""

from __future__ import annotations
from dataclasses import dataclass
import math

import torch
from .object_store import require
from .systems import finite, RidgeMap


@dataclass(frozen=True)
class Imprint:
    columns: torch.Tensor
    record: dict


def _real(x):
    return isinstance(x, torch.Tensor) and x.ndim == 2 and x.is_floating_point() and finite(x)


def _positive(x):
    return type(x) in (int, float) and math.isfinite(x) and x > 0


@torch.no_grad()
def transfer(
    features,
    response,
    *,
    method="forward",
    rate=None,
    relay=None,
    ridge=0.5,
    center=True,
    unit=True,
    max_bytes=1024**3,
):
    """Align [samples,signals] to [samples,width], emit [width,signals].

    Forward predicts native responses from signals. Reverse estimates
    directions that predict signals from native responses. Optional rate
    is the native per-channel interpolation weight. 'project' scales by
    it, 'invert' performs damped inversion with ridge as damping. Both
    target the diagonal operation alone. Evaluate normalization and
    untouched channels explicitly on the residual path afterwards.
    """
    require(
        _real(features)
        and _real(response)
        and len(features) == len(response)
        and features.device == response.device
        and len(features) >= 2
        and method in ("forward", "reverse")
        and relay in (None, "project", "invert")
        and _positive(ridge)
        and type(center) is bool
        and type(unit) is bool
        and type(max_bytes) is int,
        "invalid aligned activity survey",
    )
    n, k = features.shape
    d = response.size(1)
    require(
        (rate is None and relay is None)
        or (
            relay is not None
            and isinstance(rate, torch.Tensor)
            and rate.shape == (d,)
            and rate.device == features.device
            and rate.is_floating_point()
            and finite(rate)
        ),
        "invalid transmission coordinates",
    )
    sizes = min(n, k if method == "forward" else d)
    estimate = 8 * (3 * n * (k + d) + 5 * d * k + 5 * sizes**2)
    require(estimate <= max_bytes, "imprint estimation exceeds budget")
    x = features.double()
    y = response.double()
    if center:
        x = x - x.mean(0)
        y = y - y.mean(0)
    require((x.norm(dim=0) > 0).all(), "missing activity")
    if method == "forward":
        weight = RidgeMap(x, ridge, borrowed=True).fit(y).T
        error = (x @ weight.T - y).square().mean()
    else:
        weight = RidgeMap(y, ridge, borrowed=True).fit(x)
        error = (y @ weight - x).square().mean()
    if relay is not None:
        s = rate.double()[:, None]
        weight = weight * (s if relay == "project" else s / (s.square() + ridge))
    lengths = weight.norm(dim=0)
    require(
        finite(lengths) and lengths.min() > 1.0e-12 and torch.isfinite(error),
        "feature response vanished",
    )
    columns = (weight / lengths if unit else weight).float().contiguous()
    require(finite(columns) and (columns.norm(dim=0) > 0).all(), "transfer lost in storage")
    return Imprint(
        columns,
        dict(
            method=method,
            relay=relay,
            center=center,
            unit=unit,
            samples=n,
            signals=k,
            width=d,
            ridge=ridge,
            fit_rmse=float(error.sqrt()),
            min_norm=float(lengths.min()),
            max_norm=float(lengths.max()),
            estimate=estimate,
        ),
    )
