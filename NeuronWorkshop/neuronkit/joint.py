"""Score simultaneous sparse changes behind one shared MLP normalization.

The packed representation groups by trial and affected hidden channel.
We recalculate SiLU after all incoming changes, then multiply by the
updated value and outgoing readout. A proposal involving three matrices
does not require copying three matrices per alternative.
"""

from __future__ import annotations
import math
import torch
from .cellscan import CellScan, Sweep
from .systems import finite
from .graft import _require


def _combine(keys, values, size):
    """Deterministic within-group order, no overlapping index writes."""
    order = keys.argsort(stable=True)
    k = keys[order]
    idx, n = torch.unique_consecutive(k, return_counts=True)
    total = values[order]
    if len(idx) != len(k):
        total = torch.segment_reduce(total, "sum", lengths=n)
    if len(idx) == size:
        return total
    out = total.new_zeros(size, total.shape[1])
    out[idx] = total
    return out


class Joint:
    """Pack {part: (trial,row,column,absolute_value)} for one CellScan.

    Each field is a 1D tensor. Use int64 coordinates, and the original
    storage dtype for absolute replacements. Trial IDs must cover 0..N-1.
    Each weight may appear once per trial. Ordering and counts can vary.
    """

    @torch.inference_mode(False)
    @torch.no_grad()
    def __init__(self, panel, changes):
        _require(
            isinstance(panel, CellScan)
            and isinstance(changes, dict)
            and changes
            and set(changes) <= set(panel._weight),
            "invalid joint edits",
        )
        panel._check()
        self._scan = panel
        values = {}
        count = 0
        n = 0
        for name in ("gate", "up", "down"):
            if name not in changes:
                continue
            entry = changes[name]
            _require(
                isinstance(entry, (tuple, list)) and len(entry) == 4, "expected a packed edit tuple"
            )
            a, r, c, v = entry
            w = panel._indices(name, r, c)
            _require(
                all(
                    isinstance(t, torch.Tensor) and t.device == panel.device and t.shape == r.shape
                    for t in (a, v)
                )
                and a.dtype == torch.long
                and a.min() >= 0
                and v.dtype == w.dtype
                and finite(v),
                "unmatched trial ID or stored value",
            )
            count = max(count, int(a.max()) + 1)
            n += len(a)
            _require(
                n * 192 <= panel.max_bytes and int(a.max()) < (2**63 - 1) // w.numel(),
                "joint plan too large",
            )
            cell = (a * len(w) + r) * w.size(1) + c
            key = cell.argsort(stable=True)
            sorted_ids = cell[key]
            _require((sorted_ids[1:] != sorted_ids[:-1]).all(), "duplicate cell in one trial")
            values[name] = tuple(t.detach()[key].contiguous() for t in entry)
        hidden = len(panel._weight["gate"])
        pairs = {
            name: entry[0] * hidden + entry[2 if name == "down" else 1]
            for name, entry in values.items()
        }
        ids = torch.cat(list(pairs.values())).unique(sorted=True)
        trial = ids // hidden
        _require(len(torch.unique_consecutive(trial)) == count, "missing trial numbers")
        self.count = count
        self.edits = n
        self.channels = len(ids)
        self._trial = trial
        self._row = ids % hidden
        self._data = values
        self._lookup = {k: torch.searchsorted(ids, v) for k, v in pairs.items()}
        self._stamp = self._signature()

    def _signature(self):
        arrays = [
            self._trial,
            self._row,
            *self._lookup.values(),
            *(v for part in self._data.values() for v in part),
        ]
        return (
            id(self._scan),
            self.count,
            self.edits,
            self.channels,
            tuple((id(v), v._version) for v in arrays),
        )

    def _check(self):
        self._scan._check()
        _require(self._stamp == self._signature(), "modified joint plan")

    @torch.no_grad()
    def score(self, *, uncertainty=1.0e-6):
        """Return a Sweep of [trials,cases]. Inspect uncertain before selection."""
        self._check()
        p = self._scan
        work = (
            p._item * p._count * (7 * self.edits + 15 * self.channels + 13 * self.count)
            + self.edits * 192
        )
        _require(
            type(uncertainty) in (float, int)
            and math.isfinite(uncertainty)
            and uncertainty >= 0
            and work <= p.max_bytes,
            "invalid threshold or joint sweep exceeds budget",
        )
        delta = {}
        for k, (a, r, c, t) in self._data.items():
            v = t.to(p.dtype) - p._weight[k][r, c].to(p.dtype)
            h = p._p[r] if k == "down" else p._x[c]
            delta[k] = _combine(self._lookup[k], h * v[:, None], self.channels)
        i = self._row
        g = p._g[i]
        u = p._u[i]
        if "gate" in delta:
            g = g + delta["gate"] * p._sg[i, None]
        if "up" in delta:
            u = u + delta["up"] * p._su[i, None]
        new = torch.nn.functional.silu(g) * u
        old = p._a[i]
        change = new - old
        effect = change * p._d[i]
        if "down" in delta:
            effect = effect + delta["down"] * new

        def accumulate(a):
            return _combine(self._trial, a, self.count)

        z = p._z + accumulate(effect)
        scale = p._z.abs() + accumulate(effect.abs())
        eps = torch.finfo(p.dtype).eps
        noisy = torch.zeros_like(z, dtype=torch.bool)
        if p._norm is not None:
            power = change * (new + old)
            norm = p._norm + accumulate(power)
            noisy = norm <= 64 * eps * (p._norm + accumulate(power.abs()))
            norm = norm.clamp_min(torch.finfo(p.dtype).tiny).sqrt()
            z = z / norm
            scale = scale / norm
        y = z + p._offset
        _require(finite(y) and finite(scale), "overflow in joint evaluation")
        noisy |= y.abs() <= uncertainty + 64 * eps * (scale + p._offset.abs())
        return Sweep(y, noisy)

    @torch.no_grad()
    def change(self, model, names, trial):
        """Convert a selected group to a single Ledger commit. Recheck all matrices."""
        self._check()
        p = self._scan
        _require(
            isinstance(names, dict)
            and set(names) == set(p._weight)
            and len(set(names.values())) == len(names)
            and type(trial) is int
            and 0 <= trial < self.count,
            "invalid mapping or trial",
        )
        out = {}
        for k, w in p._weight.items():
            name = names[k]
            v = model.get_parameter(name)
            _require(
                v.dtype == w.dtype and v.device == w.device and torch.equal(v, w),
                "model weight drift",
            )
            if k not in self._data:
                continue
            a, r, c, y = self._data[k]
            keep = (a == trial) & (y != w[r, c])
            if not keep.any():
                continue
            ids = r[keep] * w.size(1) + c[keep]
            out[name] = (ids.tolist(), y[keep].clone())
        _require(out, "empty selected change")
        return out
