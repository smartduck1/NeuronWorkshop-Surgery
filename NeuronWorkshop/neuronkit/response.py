"""Measure how one internal channel affects downstream behavior.

Pick the channel and token per example before measuring. Hold every other
channel fixed, inject values upstream of the shared normalization, and replay
the real suffix. Supply a signed margin, e.g. correct logit minus the largest
other logit. Interpolate this one-dimensional slice to triage candidate cells.
Curvature, site interactions and kernel rounding can defeat the approximation.
Every accepted edit still needs a fresh, unrestricted, whole-network test.
"""

from __future__ import annotations
from contextlib import contextmanager
from dataclasses import dataclass
import math
import torch
from .graft import _require
from .systems import finite
from .cellscan import Sweep


def _data(a):
    return isinstance(a, torch.Tensor) and a.is_floating_point() and finite(a)


@contextmanager
def channel(module, token, column, *, replacement=None, visit=0, expected=1):
    """Inspect or replace one stored activation per case for exactly one visit.

    Works on any eval-only module returning [batch, token, channel]. Use
    TiledMLP.activity to change the extra channels before normalization.
    Run only isolated evals. Rollback removes the hook even on exceptions.
    The replacement is rounded to the actual storage dtype and recorded.
    """
    _require(
        isinstance(module, torch.nn.Module)
        and not module.training
        and type(visit) is int
        and type(expected) is int
        and 0 <= visit < expected,
        "expected an eval module and a valid visit",
    )
    _require(
        isinstance(token, torch.Tensor)
        and token.dtype == torch.long
        and token.ndim == 1
        and token.numel() > 0
        and token.min() >= 0,
        "invalid token positions",
    )
    if type(column) is int:
        column = torch.full_like(token, column)
    _require(
        isinstance(column, torch.Tensor)
        and column.dtype == torch.long
        and column.shape == token.shape
        and column.min() >= 0,
        "expected one column per case",
    )
    token = token.detach().clone()
    column = column.detach().clone()
    if replacement is not None:
        _require(_data(replacement) and replacement.shape == token.shape, "invalid intervention")
        replacement = replacement.detach().clone()
    count = 0
    record = {}

    @torch.no_grad()
    def patch(mod, args, out):
        nonlocal count
        count += 1
        _require(count <= expected and not mod.training, "module call pattern changed")
        if count != visit + 1:
            return
        _require(
            isinstance(out, torch.Tensor)
            and out.is_floating_point()
            and out.ndim == 3
            and len(out) == len(token)
            and token.max() < out.size(1)
            and column.max() < out.size(2),
            "wrong module output or position",
        )
        idx = (
            torch.arange(len(out), device=out.device),
            token.to(out.device),
            column.to(out.device),
        )
        original = out[idx]
        _require(finite(original), "invalid local state")
        record["original"] = original.detach().clone()
        if replacement is None:
            return
        value = replacement.to(out)
        _require(finite(value), "intervention overflows the current precision")
        changed = out.clone()
        changed[idx] = value
        record["stored"] = value.detach().clone()
        return changed

    handle = module.register_forward_hook(patch)
    try:
        yield record
        _require(count == expected, "module visit count changed")
    finally:
        handle.remove()


@dataclass(frozen=True)
class Interval:
    """One connected bracket near the reference per case. Check every found bit."""

    lower: torch.Tensor
    upper: torch.Tensor
    found: torch.Tensor
    components: torch.Tensor

    def linear(self, gain, *, min_abs=1.0e-8):
        """Convert to bounds on x @ w if the pre-normalization value is gain * (x @ w)."""
        lo, hi = self.lower, self.upper
        _require(
            _data(gain)
            and gain.shape == lo.shape
            and gain.device == lo.device
            and math.isfinite(min_abs)
            and min_abs >= 0,
            "invalid gains",
        )
        g = gain.to(lo)
        small = g.abs() <= min_abs
        safe = torch.where(small, 1.0, g)
        x, y = lo / safe, hi / safe
        ok = self.found & torch.isfinite(x) & torch.isfinite(y) & torch.isfinite(g) & ~small
        return Interval(
            torch.where(ok, torch.minimum(x, y), -torch.inf),
            torch.where(ok, torch.maximum(x, y), torch.inf),
            ok,
            self.components.clone(),
        )

    def require(self, protected=None):
        """Refuse to silently drop unresolved rows. Optional protected mask must be explicit."""
        if protected is None:
            protected = torch.ones_like(self.found)
        _require(
            isinstance(protected, torch.Tensor)
            and protected.dtype == torch.bool
            and protected.shape == self.found.shape
            and protected.device == self.found.device
            and protected.any()
            and (self.found | ~protected).all(),
            "missing feasible intervals for required cases",
        )
        return (
            torch.where(protected, self.lower, -torch.inf),
            torch.where(protected, self.upper, torch.inf),
        )


class Response:
    """Independent piecewise-linear curves. Inputs [knots] or [knots,cases], margins [knots,cases].

    Point estimates are clipped to measured endpoints outside the range.
    Such predictions always carry an uncertainty flag. No smoothness or
    monotonicity guarantee is assumed. Each channel edit is a separate run.
    """

    @torch.inference_mode(False)
    @torch.no_grad()
    def __init__(self, knots, margins, *, max_bytes=256 * 1024**2):
        _require(
            _data(margins)
            and margins.ndim == 2
            and len(margins) > 1
            and _data(knots)
            and knots.shape in ((len(margins),), margins.shape)
            and knots.device == margins.device
            and type(max_bytes) is int
            and max_bytes >= margins.numel() * 96,
            "invalid response table or budget",
        )
        self.max_bytes = max_bytes
        self._y = margins.detach().T.double().contiguous().clone()
        x = knots if knots.ndim == 2 else knots[:, None].expand_as(margins)
        self._x = x.detach().T.double().contiguous().clone()
        _require(
            (self._x.diff(dim=1) > 0).all()
            and finite(self._x.diff(dim=1))
            and finite(self._y.diff(dim=1)),
            "knots must increase with finite differences",
        )
        self._stamp = self._identity()

    def _identity(self):
        return tuple((id(t), t._version) for t in (self._x, self._y))

    def _check(self):
        _require(self._identity() == self._stamp, "response table mutated, recapture")

    @property
    def cases(self):
        return len(self._x)

    def _row(self, a):
        t = torch.as_tensor(a, dtype=self._x.dtype, device=self._x.device)
        _require(
            t.shape in ((), (self.cases,)) and finite(t), "expected finite scalar or one per case"
        )
        return t.expand(self.cases)

    @torch.no_grad()
    def predict(self, values, *, minimum=0.0, uncertainty=0.0):
        """Return a Sweep of margins relative to minimum, not a correctness certificate."""
        self._check()
        x, y = self._x, self._y
        _require(
            _data(values)
            and values.ndim == 2
            and values.size(1) == self.cases
            and values.device == x.device
            and 112 * values.numel() <= self.max_bytes,
            "invalid candidate matrix or budget, try batches",
        )
        eps = self._row(uncertainty)
        _require(eps.min() >= 0, "negative error bound")
        v = values.T.double().contiguous()
        j = torch.searchsorted(x, v).clamp_(1, x.size(1) - 1)
        i = j - 1
        lo, hi = x.gather(1, i), x.gather(1, j)
        bounded = torch.maximum(lo, torch.minimum(v, hi))
        frac = (bounded - lo) / (hi - lo)
        z = torch.lerp(y.gather(1, i), y.gather(1, j), frac).T - self._row(minimum)
        _require(finite(z), "interpolation overflow")
        return Sweep(z.contiguous(), ((bounded != v).T | (z.abs() <= eps)).contiguous())

    @torch.no_grad()
    def skipped(self):
        """Delete each interior knot. Report absolute interpolation errors [knots-2,cases].

        These are diagnostics on the measured slice. A separate randomized
        test of actual cell replacements is required for transfer estimates.
        """
        self._check()
        x, y = self._x, self._y
        _require(x.size(1) >= 3, "need an interior knot")
        span = x[:, 2:] - x[:, :-2]
        _require(finite(span), "response span overflow")
        frac = (x[:, 1:-1] - x[:, :-2]) / span
        pred = torch.lerp(y[:, :-2], y[:, 2:], frac)
        err = (y[:, 1:-1] - pred).abs()
        _require(finite(err), "non-finite omission errors")
        return err.T.contiguous()

    @torch.no_grad()
    def intervals(self, reference, *, minimum=0.0):
        """Nearest connected interval whose estimated margin is >= minimum.

        Disjoint intervals are never joined across a low-scoring region.
        Ties choose the lower interval. Use a strictly positive minimum for
        correct-class decisions to allow for ties and precision.
        """
        self._check()
        x, y = self._x, self._y
        r = self._row(reference)
        target = self._row(minimum)[:, None]
        ok = y >= target
        change = ok[:, :-1] != ok[:, 1:]
        denom = y[:, 1:] - y[:, :-1]
        step = torch.where(change, target - y[:, :-1], 0.0) / torch.where(change, denom, 1.0)
        cut = torch.lerp(x[:, :-1], x[:, 1:], step.clamp(0, 1))
        left = torch.cat((x[:, :1], cut), 1)
        right = torch.cat((cut, x[:, -1:]), 1)
        start = ok & torch.cat((torch.ones_like(ok[:, :1]), ~ok[:, :-1]), 1)
        stop = ok & torch.cat((~ok[:, 1:], torch.ones_like(ok[:, :1])), 1)
        lower = torch.where(start, left, -torch.inf).cummax(1).values
        upper = torch.where(stop, right, torch.inf).flip(1).cummin(1).values.flip(1)
        distance = torch.maximum(lower - r[:, None], r[:, None] - upper).clamp_min(0.0)
        distance = torch.where(ok, distance, torch.inf)
        found = ok.any(1)
        best, j = distance.min(1)
        _require((torch.isfinite(best) | ~found).all(), "interval distance overflow")
        idx = (torch.arange(self.cases, device=x.device), j)
        return Interval(
            torch.where(found, lower[idx], -torch.inf),
            torch.where(found, upper[idx], torch.inf),
            found,
            start.sum(1),
        )
