"""Screen individual connections inside a SiLU-gated MLP by their effect on a linear probe.

Only for comparing independent one-cell hypotheses on a frozen input panel.
The formula is algebraically exact for the local graph in the chosen arithmetic.
It does not predict all subsequent nonlinear or recurrent effects. No hooks
are installed at inference. Confirm every selected proposal by full replay.
"""

from __future__ import annotations
import math
from dataclasses import dataclass
import torch
from torch.nn import functional as F
from .graft import _require
from .systems import finite


def _matrix(x):
    return isinstance(x, torch.Tensor) and x.ndim == 2 and x.is_floating_point() and finite(x)


@dataclass(frozen=True)
class Sweep:
    drive: torch.Tensor
    uncertain: torch.Tensor

    def assess(self, base, *, minimum=0.0, required=None):
        """Probes must already point toward the desired class. Strictly positive wins."""
        after = self.drive
        _require(
            isinstance(base, torch.Tensor)
            and base.shape == (after.size(1),)
            and base.is_floating_point()
            and base.device == after.device
            and finite(base)
            and finite(after)
            and math.isfinite(minimum)
            and minimum >= 0,
            "invalid margin probe",
        )
        good = base > minimum
        must = good
        if required is not None:
            _require(
                required.shape == good.shape
                and required.dtype == torch.bool
                and required.device == good.device,
                "wrong protected set",
            )
            must = good | required
        current = after > minimum
        wins = (current & ~good).sum(1)
        lost = (~current & good).sum(1)
        blocked = (~current & must).sum(1)
        unstable = self.uncertain.any(1)
        return dict(
            restored=wins,
            lost=lost,
            missing=blocked,
            minimum=after.amin(1),
            uncertain=unstable,
            shortlist=(wins > 0) & (blocked == 0) & ~unstable,
        )


class CellScan:
    """Local effects of bias-free gate, up or down matrix edits.

    A probe row p per example summarizes p @ down @ (SiLU(gate x) * up x).
    scale_gate and scale_up multiply the corresponding preactivations.
    eps enables shared L2 normalization. For a tiled layer, extra_power is the
    sum of squares in the frozen tile, and extra_drive is its unnormalized
    linear contribution to this same probe. offset is added *after* the norm.
    None of these may depend on the proposed cells. Supply absolute replacement
    values already rounded to the original storage dtype.
    """

    @torch.inference_mode(False)
    @torch.no_grad()
    def __init__(
        self,
        inputs,
        gate,
        up,
        down,
        probes,
        *,
        scale_gate=None,
        scale_up=None,
        eps=None,
        extra_power=None,
        extra_drive=None,
        offset=None,
        precision=torch.float64,
        max_bytes=1024**3,
    ):
        _require(
            all(_matrix(v) and v.device == inputs.device for v in (inputs, gate, up, down, probes))
            and gate.shape == up.shape
            and gate.size(1) == inputs.size(1)
            and down.size(1) == len(gate)
            and probes.shape == (len(inputs), len(down)),
            "unaligned MLP or probe panel",
        )
        _require(
            precision in (torch.float32, torch.float64)
            and type(max_bytes) is int
            and max_bytes > 0
            and (eps is None or (not isinstance(eps, bool) and math.isfinite(eps) and eps > 0))
            and (extra_power is None or eps is not None),
            "invalid precision, normalization or budget",
        )
        n, d = inputs.shape
        h = len(gate)
        item = 8 if precision == torch.float64 else 4
        matrices = (gate, up, down)
        storage = sum(v.numel() * v.element_size() for v in matrices)
        guess = storage + item * (
            max(v.numel() for v in matrices) + n * (d + len(down) + 8 * h + 12) + 2 * h
        )
        _require(guess <= max_bytes, "panel exceeds allocation budget, reduce case count")
        self.max_bytes = max_bytes
        self.device = inputs.device
        self.dtype = precision
        self._weight = dict(
            zip(("gate", "up", "down"), (v.detach().contiguous().clone() for v in matrices))
        )

        def data(v):
            return v.detach().to(dtype=precision, copy=True).contiguous()

        self._x = data(inputs).T.contiguous()
        self._p = data(probes).T.contiguous()

        def vector(v, size, fill):
            if v is None:
                return self._x.new_full((size,), fill)
            _require(
                isinstance(v, torch.Tensor)
                and v.shape == (size,)
                and v.device == self.device
                and v.is_floating_point()
                and finite(v),
                "expected a finite aligned vector",
            )
            return data(v)

        self._sg = vector(scale_gate, h, 1.0)
        self._su = vector(scale_up, h, 1.0)
        self._offset = vector(offset, n, 0.0)
        self._g = (gate.to(precision) @ self._x) * self._sg[:, None]
        self._u = (up.to(precision) @ self._x) * self._su[:, None]
        self._a = F.silu(self._g) * self._u
        self._d = down.to(precision).T @ self._p
        self._z = (self._a * self._d).sum(0) + vector(extra_drive, n, 0.0)
        self._norm = None
        if eps is not None:
            extra = vector(extra_power, n, 0.0)
            _require(extra.min() >= 0, "negative background power")
            self._norm = self._a.square().sum(0) + extra + eps
            _require(self._norm.min() > 0, "normalization underflow")
        self._base = (
            self._z + self._offset if eps is None else self._z / self._norm.sqrt() + self._offset
        )
        self._count = n
        self._item = item
        arrays = self._tensors()
        _require(all(finite(t) for t in arrays), "probe cache overflow")
        self._guard = tuple((id(t), t._version) for t in arrays)

    def _tensors(self):
        return tuple(
            t
            for t in [
                *self._weight.values(),
                self._x,
                self._p,
                self._g,
                self._u,
                self._a,
                self._d,
                self._sg,
                self._su,
                self._offset,
                self._z,
                self._base,
                self._norm,
            ]
            if t is not None
        )

    def _check(self):
        _require(
            self._guard == tuple((id(t), t._version) for t in self._tensors()),
            "cache mutated, capture again",
        )

    @property
    def base(self):
        self._check()
        return self._base.clone()

    def joint(self, changes):
        """Pack simultaneous interventions. See neuronkit.joint.Joint."""
        from .joint import Joint

        return Joint(self, changes)

    def _indices(self, part, row, col):
        self._check()
        _require(
            part in self._weight
            and isinstance(row, torch.Tensor)
            and isinstance(col, torch.Tensor)
            and row.ndim == 1
            and row.numel() > 0
            and col.shape == row.shape
            and row.device == col.device == self.device
            and row.dtype == col.dtype == torch.long,
            "expected equally long row and column IDs",
        )
        w = self._weight[part]
        _require(
            row.min() >= 0 and row.max() < len(w) and col.min() >= 0 and col.max() < w.size(1),
            "cell out of range",
        )
        return w

    @torch.no_grad()
    def score(self, part, row, col, values, *, uncertainty=1.0e-6):
        """One independent edit per row, col, value triple. Never modifies weights."""
        w = self._indices(part, row, col)
        _require(
            isinstance(values, torch.Tensor)
            and values.shape == row.shape
            and values.device == self.device
            and values.dtype == w.dtype
            and finite(values)
            and math.isfinite(uncertainty)
            and uncertainty >= 0,
            "invalid replacement values or threshold",
        )
        _require(
            len(row) * self._count * self._item * 14 <= self.max_bytes,
            "workset exceeds budget, use batches",
        )
        delta = (values.to(self.dtype) - w[row, col].to(self.dtype))[:, None]
        denom = self._norm
        if part == "down":
            shift = delta * self._p[row] * self._a[col]
            change = None
        else:
            dx = delta * self._x[col]
            if part == "gate":
                new = F.silu(self._g[row] + self._sg[row, None] * dx) * self._u[row]
            else:
                new = F.silu(self._g[row]) * (self._u[row] + self._su[row, None] * dx)
            old = self._a[row]
            shift = (new - old) * self._d[row]
            change = None if denom is None else (new - old) * (new + old)
        value = self._z + shift
        scale = self._z.abs() + shift.abs()
        eps = torch.finfo(self.dtype).eps
        noisy = torch.zeros_like(value, dtype=torch.bool)
        if denom is not None:
            if change is not None:
                adjusted = denom + change
                noisy = adjusted <= 64 * eps * (denom + change.abs())
                denom = adjusted.clamp_min(torch.finfo(self.dtype).tiny)
            norm = denom.sqrt()
            value = value / norm
            scale = scale / norm
        result = value + self._offset
        _require(finite(result) and finite(scale), "cell screen overflow")
        noisy = noisy | (result.abs() <= uncertainty + 64 * eps * (scale + self._offset.abs()))
        return Sweep(result, noisy)

    def batches(self, part, row, col, values, *, size=2048, uncertainty=1.0e-6):
        self._indices(part, row, col)
        _require(values.shape == row.shape and type(size) is int and size > 0, "invalid batch")
        size = min(size, self.max_bytes // (14 * self._item * self._count))
        _require(size > 0, "budget too small for one step")
        for j in range(0, len(row), size):
            s = slice(j, j + size)
            yield j, self.score(part, row[s], col[s], values[s], uncertainty=uncertainty)

    def change(self, model, name, part, row, col, value):
        """Convert one shortlisted hypothesis to a Ledger patch after checking this weight.

        Use a fixed model identity and recapture if any upstream inputs changed.
        This check covers the selected matrix only.
        """
        w = self._weight.get(part)
        p = model.get_parameter(name)
        _require(
            w is not None
            and p.dtype == w.dtype
            and p.device == w.device
            and torch.equal(p, w)
            and type(row) is int
            and type(col) is int
            and 0 <= row < len(w)
            and 0 <= col < w.size(1)
            and isinstance(value, torch.Tensor)
            and value.numel() == 1
            and value.dtype == p.dtype
            and finite(value),
            "live parameter drift or invalid cell",
        )
        return {name: ([row * w.size(1) + col], value.detach().reshape(1).clone())}
