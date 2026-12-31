"""Run matrix recurrence only when a state can change.

This is inference on fixed controls. Strictly positive event mass or
sensor uptake activates a checkpoint, including tiny positive values.
No thresholding or learned prediction is used. Negative terms are
clamped exactly as in Transition. This skips only mathematically idle
steps on finite inputs. It does not skip transformer evaluation.

Training, active diagnostic hooks and edits changing the event trace
require separate handling. Rebuild the plan whenever controls change.
An external image source may be packed in row-major order using locations.
"""

from __future__ import annotations
from dataclasses import dataclass
import torch
from .bilateral import Transition
from .contraction import Bounded
from .object_store import require
from .systems import finite


def _index(v, device):
    return (
        isinstance(v, torch.Tensor)
        and v.device == device
        and v.dtype == torch.long
        and v.numel() > 0
    )


def _validated(x, shape, like):
    return (
        isinstance(x, torch.Tensor)
        and x.shape == shape
        and x.device == like.device
        and x.dtype == like.dtype
        and (not x.numel() or finite(x))
    )


@dataclass(frozen=True)
class Trail:
    """A sparse visual trace. positions and values are in row-then-time order."""

    length: int
    initial: torch.Tensor
    positions: torch.Tensor
    values: torch.Tensor

    @property
    def bytes(self):
        return sum(
            x.numel() * x.element_size() for x in (self.initial, self.positions, self.values)
        )

    @property
    def dense_bytes(self):
        return self.initial.numel() * self.length * self.initial.element_size()

    def gather(self, rows, times, *, max_bytes=512 * 1024**2):
        """Return inclusive post-update states at arbitrary aligned batch rows and times."""
        device = self.initial.device
        require(
            _index(rows, device)
            and _index(times, device)
            and rows.shape == times.shape
            and type(max_bytes) is int
            and rows.min() >= 0
            and rows.max() < len(self.initial)
            and times.min() >= 0
            and times.max() < self.length,
            "bad visual query",
        )
        size = self.initial[0].numel() * self.initial.element_size()
        require(rows.numel() * (4 * size + 64) <= max_bytes, "excessive sensory query")
        if not len(self.positions):
            return self.initial[rows]
        key = rows * self.length + times
        j = torch.searchsorted(self.positions, key.contiguous(), right=True).sub_(1)
        take = j.clamp_min(0)
        same = (j >= 0) & (self.positions[take] >= rows * self.length)
        return torch.where(same[..., None, None], self.values[take], self.initial[rows])

    def last(self, *, max_bytes=512 * 1024**2):
        rows = torch.arange(len(self.initial), device=self.initial.device)
        return self.gather(rows, torch.full_like(rows, self.length - 1), max_bytes=max_bytes)


class Schedule:
    """Snapshot fixed detector outputs once for a family of candidate weights."""

    def __init__(self, enter, actions, *, max_bytes=512 * 1024**2):
        require(
            all(isinstance(t, torch.Tensor) and t.ndim == 3 and t.numel() for t in (enter, actions))
            and enter.shape == (*actions.shape[:2], 1)
            and enter.device == actions.device
            and enter.dtype == actions.dtype
            and enter.dtype in (torch.float32, torch.float64)
            and type(max_bytes) is int
            and finite(enter)
            and finite(actions),
            "invalid detector outputs",
        )
        n, t, k = actions.shape
        self.batch = n
        self.length = t
        self.max_bytes = max_bytes
        self.width = k
        size = actions.element_size()
        require(max_bytes >= n * t * (size + 11) + n * 64, "event scan exceeds budget")
        enter = enter.detach().squeeze(2)
        moves = actions.detach().amax(-1) > 0
        active = moves | (enter > 0)
        count = int(active.sum())
        require(
            max_bytes >= n * t * 12 + n * 64 + count * (128 + size * (k + 2)),
            "event schedule exceeds budget",
        )
        row, index = active.nonzero(as_tuple=True)
        self._positions = row * t + index
        self._rates = actions.detach()[row, index].contiguous()
        self._uptake = enter[row, index].clamp(0.0, 1.0)[:, None, None]
        self._sensors = (self._uptake[:, 0, 0] > 0.0).nonzero().flatten()
        self._row = row
        self._index = index
        per_row = active.sum(1)
        self._balanced = n == 1 or bool((per_row == per_row[0]).all())
        self._steps = ()
        if not self._balanced:
            offsets = per_row.cumsum(0) - per_row
            depth = torch.arange(count, device=row.device) - offsets[row]
            order = torch.argsort(depth, stable=True)
            lengths = depth.bincount().cpu().tolist()
            self._steps = tuple(order.split(lengths)) if lengths else ()
        self.count = count
        self.observations = len(self._sensors)

    @property
    def locations(self):
        """Row and time tensors for strictly positive sensor uptake, no motion-only rows."""
        return self._row[self._sensors], self._index[self._sensors]

    @torch.no_grad()
    def run(self, cell, supply, *, initial=None, max_bytes=None):
        """Supply [B,T,P,Q] or [observations,P,Q] packed at locations.

        Work estimate excludes inputs, previously prepared schedule,
        allocator overhead and backend scratch space. Full input validation
        scans all supplied observations. Matmul kernels can round differently
        with another batch layout. Verify tolerances on the target device.
        """
        limit = self.max_bytes if max_bytes is None else max_bytes
        rates = self._rates
        require(
            type(limit) is int
            and type(cell) in (Transition, Bounded)
            and not cell.training
            and not any(m._forward_hooks or m._forward_pre_hooks for m in cell.modules())
            and cell.left.dtype == rates.dtype
            and cell.left.device == rates.device
            and len(cell.left) == self.width,
            "need unhooked compatible eval cell",
        )
        p, q = cell.left.size(1), cell.right.size(1)
        n, t, k = self.batch, self.length, self.width
        shape = (n, p, q)
        e = self.count
        peak = n if self._balanced else len(self._steps[0])
        size = rates.element_size()
        work = (
            size * (p * q * (4 * n + 3 * e + (12 + 6 * k) * peak) + peak * k * (p * p + q * q + 4))
            + 64 * e
        )
        require(limit >= work, "sparse recurrence exceeds budget")
        packed = _validated(supply, (self.observations, p, q), rates)
        require(
            packed or _validated(supply, (n, t, p, q), rates), "wrong or nonfinite sensory input"
        )
        require(initial is None or _validated(initial, shape, rates), "bad initial state")
        start = rates.new_zeros(shape) if initial is None else initial.detach().clone()
        if not e:
            return Trail(t, start, self._positions.clone(), rates.new_empty((0, p, q)))
        if packed and self.observations == e:
            readings = supply
        else:
            readings = rates.new_zeros((e, p, q))
            readings[self._sensors] = supply if packed else supply[self.locations]
        if self._balanced:
            # A dense call on compressed time is ideal when streams advance
            # together. The all-active case is the original dense recurrence.
            steps = e // n
            y = cell(
                readings.reshape(n, steps, p, q),
                self._uptake.view(n, steps, 1),
                rates.view(n, steps, k),
                initial=start,
                max_bytes=limit,
            )
            result = y.view(e, p, q)
            require(finite(result), "nonfinite visual update")
            return Trail(t, start, self._positions.clone(), result)
        result = rates.new_empty((e, p, q))
        h = start.clone()
        with torch.autocast(rates.device.type, enabled=False):
            for active in self._steps:
                rows = self._row[active]
                y = cell._advance(h[rows], rates[active])
                z = torch.lerp(y, readings[active], self._uptake[active])
                h[rows] = z
                result[active] = z
        require(finite(result), "nonfinite visual update")
        return Trail(t, start, self._positions.clone(), result)
