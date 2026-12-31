"""Whole-trial thresholds for a neural event reader, without a dense grid.

A negative event must stay below the lower edge of the transition. A
positive event must reach the upper edge and win the intended phase. Each
trial reduces to two extrema and one veto. Repeated conditions, alternate
batch sizes or matched questions can share one trial ID. A trial counts
once, only if it passes in every supplied condition. Use fit and tuning
panels here. Re-run stored candidates with the real activation function.
"""

from __future__ import annotations
from dataclasses import dataclass
import math
import numpy as np
import torch
from .object_store import require


def _cpu(t, *, dtype=None):
    return (
        isinstance(t, torch.Tensor)
        and t.device.type == "cpu"
        and t.layout == torch.strided
        and not t.is_meta
        and not t.is_conj()
        and not t.is_neg()
        and (t.dtype == dtype if dtype else t.is_floating_point())
    )


def _dense(t, n):
    require(
        _cpu(t, dtype=torch.long) and t.shape == (n,) and int(t.min()) == 0 and int(t.max()) < n,
        "need zero-based int64 group IDs",
    )
    size = int(t.max()) + 1
    require(torch.bincount(t, minlength=size).min() > 0, "missing trial ID")
    return size


@dataclass(frozen=True)
class Sweep:
    """Per-grid counts and per-trial intervals with an exclusive end."""

    count: torch.Tensor
    start: torch.Tensor
    end: torch.Tensor

    def passing(self, index):
        require(type(index) is int and 0 <= index < len(self.count), "invalid grid index")
        return (self.start <= index) & (index < self.end)

    def choice(self):
        return int(self.count.argmax())


@dataclass(frozen=True)
class Trials:
    off: torch.Tensor
    on: torch.Tensor
    veto: torch.Tensor

    def _check(self):
        n = self.off.numel() if _cpu(self.off) else 0
        require(
            n > 0
            and self.off.shape == (n,)
            and _cpu(self.on)
            and self.on.shape == (n,)
            and _cpu(self.veto, dtype=torch.bool)
            and self.veto.shape == (n,)
            and bool((self.off < math.inf).all() & (self.on > -math.inf).all())
            and not bool(((self.off == -math.inf) & (self.on == math.inf)).any()),
            "bad trial evidence or no measurements",
        )
        return n

    def combine(self, groups, *, max_bytes=256 * 1024**2):
        """Require all listed trials in each larger group, e.g. both axes."""
        n = self._check()
        require(type(max_bytes) is int and 96 * n <= max_bytes, "group reduction exceeds budget")
        return _reduce(self.off, self.on, self.veto, groups, _dense(groups, n))

    def sweep(self, bands, *, max_bytes=256 * 1024**2):
        """Count passes at monotonically ordered (low, high) settings.

        Compared in float64 with inclusive endpoints. Materialize rounded
        thresholds before searching. Equal settings and empty windows are
        allowed. This tests the inequalities, not kernel rounding in a ramp.
        """
        n = self._check()
        require(
            _cpu(bands)
            and bands.ndim == 2
            and bands.size(1) == 2
            and len(bands) > 0
            and type(max_bytes) is int
            and max_bytes >= 144 * n + 96 * len(bands),
            "bad threshold table or budget",
        )
        grid = bands.detach().double().numpy()
        require(
            np.isfinite(grid).all()
            and (grid[1:] >= grid[:-1]).all()
            and (grid[:, 0] < grid[:, 1]).all(),
            "need finite, ordered transition bands",
        )
        start = np.searchsorted(grid[:, 0].copy(), self.off.detach().double().numpy(), side="left")
        stop = np.searchsorted(grid[:, 1].copy(), self.on.detach().double().numpy(), side="right")
        empty = (start >= stop) | self.veto.numpy()
        start[empty] = 0
        stop[empty] = 0
        change = np.bincount(start, minlength=len(grid) + 1) - np.bincount(
            stop, minlength=len(grid) + 1
        )
        return Sweep(
            torch.from_numpy(change[:-1].cumsum()), torch.from_numpy(start), torch.from_numpy(stop)
        )


def _reduce(off, on, veto, groups, count):
    def extreme(v, method, initial):
        out = torch.full((count,), initial, dtype=torch.float64)
        return out.scatter_reduce_(0, groups, v.detach().double(), method, include_self=True)

    return Trials(
        extreme(off, "amax", -math.inf),
        extreme(on, "amin", math.inf),
        torch.bincount(groups[veto], minlength=count) > 0,
    )


@torch.no_grad()
def collect(signal, phase, labels, group, *, gap=0.0, max_bytes=256 * 1024**2):
    """Use one temporal score and vector of phase scores per valid event.

    labels is an int64 vector with -1 for inactivity. group assigns each
    event to a trial. Wrong phase, exact ties and insufficient separation
    veto an entire trial regardless of threshold. No task answers needed.
    """
    require(
        _cpu(signal)
        and signal.ndim == 1
        and signal.numel()
        and _cpu(phase)
        and phase.ndim == 2
        and phase.size(0) == len(signal)
        and phase.size(1) >= 2
        and _cpu(labels, dtype=torch.long)
        and labels.shape == signal.shape
        and type(gap) in (float, int)
        and math.isfinite(gap)
        and gap >= 0.0
        and type(max_bytes) is int
        and 24 * phase.numel() + 288 * len(signal) <= max_bytes,
        "invalid phase measurements or excessive budget",
    )
    n = _dense(group, len(signal))
    require(
        int(labels.min()) >= -1
        and int(labels.max()) < phase.size(1)
        and bool(torch.isfinite(signal).all() & torch.isfinite(phase).all()),
        "invalid phase labels or activations",
    )
    top, idx = phase.double().topk(2, dim=1)
    separation = top[:, 0] - top[:, 1]
    positive = labels >= 0
    veto = positive & ((idx[:, 0] != labels) | (separation <= 0.0) | (separation < gap))
    return _reduce(
        signal.masked_fill(positive, -math.inf),
        signal.masked_fill(~positive, math.inf),
        veto,
        group,
        n,
    )
