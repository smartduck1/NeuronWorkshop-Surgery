"""Ragged calibration of a measured channel, preserving the real unedited point.

The intervention grid can differ per case. Identical stored values must
produce exactly identical margins for a repeated measurement. Never silently
average contradictory trajectories. Use independent tables for layouts or
seeds with different behavior.
"""

from __future__ import annotations
from dataclasses import dataclass
import math
import torch
from .graft import _require
from .response import Response, Interval, _data
from .cellscan import Sweep
from .systems import finite


@dataclass(frozen=True)
class Request:
    values: torch.Tensor
    available: torch.Tensor
    crossing: torch.Tensor
    width: torch.Tensor


class Measurements:
    """Group by number of distinct observed knots. No artificial data or padding."""

    @torch.inference_mode(False)
    @torch.no_grad()
    def __init__(self, x, y, *, max_bytes=256 * 1024**2):
        _require(
            _data(y)
            and y.ndim == 2
            and len(y) >= 2
            and _data(x)
            and x.shape in (y.shape, (len(y),))
            and x.device == y.device
            and type(max_bytes) is int
            and max_bytes >= y.numel() * 192,
            "invalid measurement bank or budget",
        )
        self.max_bytes = max_bytes
        self.device = x.device
        self.cases = y.size(1)
        x = x[:, None].expand_as(y) if x.ndim == 1 else x
        a, ix = x.detach().double().sort(dim=0, stable=True)
        b = y.detach().double().gather(0, ix)
        duplicate = a[1:] == a[:-1]
        _require(
            bool((~duplicate | (b[1:] == b[:-1])).all()),
            "conflicting observations for a stored value",
        )
        keep = torch.cat([torch.ones_like(a[:1], dtype=torch.bool), ~duplicate])
        n = keep.sum(0)
        _require(int(n.min()) >= 2, "need two distinct measurements per case")
        self._groups = []
        self.knots = int(n.sum())
        for k in torch.unique(n).tolist():
            idx = (n == k).nonzero().flatten()
            mask = keep[:, idx].T

            def select(v):
                return v[:, idx].T[mask].view(len(idx), k).T

            curve = Response(select(a), select(b), max_bytes=max_bytes)
            self._groups.append((idx, idx._version, curve))

    def _row(self, x):
        v = torch.as_tensor(x, dtype=torch.float64, device=self.device)
        _require(
            v.shape in ((), (self.cases,)) and finite(v), "expected one finite number per case"
        )
        return v.expand(self.cases)

    def _iter(self):
        for idx, version, curve in self._groups:
            _require(idx._version == version, "modified case alignment")
            curve._check()
            yield idx, curve

    @torch.no_grad()
    def predict(self, values, *, minimum=0.0, uncertainty=0.0):
        _require(
            _data(values)
            and values.device == self.device
            and values.ndim == 2
            and values.shape[1] == self.cases
            and values.numel() * 160 <= self.max_bytes,
            "invalid candidates or budget",
        )
        m, u = self._row(minimum), self._row(uncertainty)
        drive = torch.empty_like(values, dtype=torch.double)
        flags = torch.empty_like(values, dtype=torch.bool)
        for i, c in self._iter():
            a = c.predict(values[:, i], minimum=m[i], uncertainty=u[i])
            drive[:, i], flags[:, i] = a.drive, a.uncertain
        return Sweep(drive, flags)

    @torch.no_grad()
    def intervals(self, reference, *, minimum=0.0):
        r, m = self._row(reference), self._row(minimum)
        lo, hi = torch.empty_like(r), torch.empty_like(r)
        present = torch.empty_like(r, dtype=torch.bool)
        n = torch.empty_like(r, dtype=torch.long)
        for i, c in self._iter():
            v = c.intervals(r[i], minimum=m[i])
            lo[i], hi[i], present[i], n[i] = v.lower, v.upper, v.found, v.components
        return Interval(lo, hi, present, n)

    @torch.no_grad()
    def request(
        self, reference, *, minimum=0.0, dtype=torch.float32, resolution=0.0, only_crossings=False
    ):
        """Ask for an additional **real** replay per case.

        Bisect the nearest measured bracket crossing the requested margin.
        If none exists, explore the widest remaining gap unless only_crossings.
        Skip intervals without a representable interior value at this precision.
        Requests are conditional probes, never model grades. On unavailable
        rows values is a finite placeholder. Respect the available mask.
        """
        _require(
            dtype in (torch.float16, torch.float32, torch.float64, torch.bfloat16)
            and type(resolution) in (float, int)
            and math.isfinite(resolution)
            and resolution >= 0
            and type(only_crossings) is bool,
            "invalid probe settings",
        )
        r, m = self._row(reference), self._row(minimum)
        result = torch.zeros(self.cases, device=r.device, dtype=dtype)
        width = torch.zeros_like(r)
        valid = torch.zeros_like(r, dtype=torch.bool)
        crossing = torch.zeros_like(valid)
        for i, c in self._iter():
            a, b = c._x[:, :-1], c._x[:, 1:]
            ok = c._y >= m[i, None]
            cut = ok[:, :-1] != ok[:, 1:]
            z = (a * 0.5 + b * 0.5).to(dtype)
            # At a quantization boundary, the rounded midpoint can equal
            # an endpoint even if its neighbor on the other side is usable.
            z = torch.where(z.double() <= a, torch.nextafter(z, torch.full_like(z, torch.inf)), z)
            z = torch.where(z.double() >= b, torch.nextafter(z, torch.full_like(z, -torch.inf)), z)
            dist = torch.maximum(a - r[i, None], r[i, None] - b).clamp_min(0.0)
            _require(finite(dist), "reference distance overflow")
            possible = (
                torch.isfinite(z) & (z.double() > a) & (z.double() < b) & ((b - a) > resolution)
            )
            has = (possible & cut).any(1)
            used = has if only_crossings else possible.any(1)
            nearest = dist.masked_fill(~(possible & cut), torch.inf).argmin(1)
            widest = (b - a).masked_fill(~possible, -torch.inf).argmax(1)
            index = (torch.arange(len(i), device=r.device), torch.where(has, nearest, widest))
            result[i] = torch.where(used, z[index], 0.0)
            width[i] = torch.where(used, (b - a)[index], 0.0)
            valid[i] = used
            crossing[i] = has
        return Request(result, valid, crossing, width)
