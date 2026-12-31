"""Separate a later state from a competing earlier one in a native linear map.

Design every training item as a full crossing, varying the first state
independently of the last for an otherwise identical input. No timestamp or
selection input is needed by the fitted linear map during inference.
"""

from __future__ import annotations
import math
import torch
from .systems import finite
from .graft import _require


def _check(data):
    _require(
        isinstance(data, torch.Tensor)
        and data.ndim == 4
        and data.size(0) >= 2
        and data.size(1) >= 2
        and min(data.shape) > 0
        and data.is_floating_point()
        and finite(data),
        "expected [last state, earlier state, context, feature] balanced tensor",
    )


@torch.no_grad()
def variance_parts(values):
    """Partition mean squared response into context, last, earlier and interaction terms.

    The temporal main effects are calculated separately within each context.
    An earlier-state effect or interaction can prevent a stable late readout.
    """
    _check(values)
    z = values.double()
    center = z.mean((0, 1), keepdim=True)
    old = z.mean(0, keepdim=True) - center
    last = z.mean(1, keepdim=True) - center
    interaction = z - center - old - last
    terms = dict(context=center, earlier=old, last=last, interaction=interaction)
    power = {k: float(v.square().mean()) for k, v in terms.items()}
    total = float(z.square().mean())
    _require(
        math.isfinite(total) and abs(total - sum(power.values())) < 1e-9 * max(1.0, total),
        "unstable variance breakdown",
    )
    den = power["last"] + power["earlier"] + power["interaction"]
    return dict(**power, total=total, last_fraction=power["last"] / den if den else None)


class TemporalReceiver:
    """Cache a small set of weighted normal equations for repeated readout fits.

    Each world pair must be represented in each context. Targets describe
    the desired *last* state in a shared sensor basis. Varying the old-state
    penalty suppresses both old-only variation and old x last interaction.
    """

    @torch.no_grad()
    def __init__(self, values, targets, *, strength=None, max_bytes=512 * 1024**2):
        _check(values)
        last, earlier, contexts, width = values.shape
        _require(
            isinstance(targets, torch.Tensor)
            and targets.ndim in (2, 3)
            and targets.is_floating_point()
            and targets.size(0) == last
            and targets.device == values.device
            and finite(targets)
            and (targets.ndim == 2 or targets.size(1) == contexts),
            "unaligned targets",
        )
        _require(
            type(max_bytes) is int
            and max_bytes >= 8 * (6 * width * width + width * targets.size(-1)),
            "dense normal matrices exceed budget, reduce feature width",
        )
        y = targets.double()
        if y.ndim == 2:
            y = y[:, None, :].expand(-1, contexts, -1)
        if strength is not None:
            _require(
                isinstance(strength, torch.Tensor)
                and strength.shape == (contexts,)
                and strength.device == values.device
                and strength.is_floating_point()
                and finite(strength)
                and (strength > 0).all(),
                "invalid context scales",
            )
            y = y * strength.double()[None, :, None]
        _require(
            finite(y) and y.mean(0).abs().max() < 1e-5 and (y.square().sum((0, 2)) > 0).all(),
            "balance final states within each context",
        )
        x = values.double()
        avg = x.mean(1)
        constant = avg.mean(0)
        dynamic = (avg - constant).reshape(-1, width)
        interference = (x - avg[:, None]).reshape(-1, width)
        self.context = (constant.T @ constant) * (earlier * last)
        self.last = (dynamic.T @ dynamic) * earlier
        self.previous = interference.T @ interference
        self.rhs = (dynamic.T @ y.flatten(0, 1)) * earlier
        _require(
            all(finite(t) for t in (self.context, self.last, self.previous, self.rhs)),
            "nonfinite sufficient statistics",
        )
        self.width = width

    @torch.no_grad()
    def fit(self, *, ridge=0.01, prior_weight=1.0, context_weight=1.0, reference=None):
        """Return [features, outputs]. Weights scale squared errors, not amplitudes."""
        _require(
            all(math.isfinite(v) and v >= 0 for v in (ridge, prior_weight, context_weight))
            and ridge > 0,
            "positive ridge and nonnegative penalty weights required",
        )
        gram = torch.add(self.last, self.previous, alpha=prior_weight)
        gram.add_(self.context, alpha=context_weight)
        gram.diagonal().add_(ridge)
        rhs = self.rhs
        if reference is not None:
            _require(
                reference.shape == rhs.shape
                and reference.device == rhs.device
                and reference.is_floating_point()
                and finite(reference),
                "invalid reference",
            )
            rhs = rhs + ridge * reference.double()
        f, err = torch.linalg.cholesky_ex(gram)
        _require(int(err) == 0 and finite(f), "ill-conditioned temporal fit")
        w = torch.cholesky_solve(rhs, f)
        _require(finite(w), "unstable temporal fit")
        return w
