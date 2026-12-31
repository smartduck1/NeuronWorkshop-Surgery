"""Audit physical MLP rows separately from actual activation.

Use before and after widening a live or saved layer. The proof compares
the five stored arrays in order, including signs of zeros. An exact prefix
does not imply a preserved answer. A finite survey cannot prove a silent
channel will never activate. Hooks can inject activity outside these reads.
"""

from __future__ import annotations
from dataclasses import dataclass
import math
import torch
from torch import nn
from .object_store import require
from .systems import finite


def arrays(layer):
    """Return live views of gate, up, down, gate scale and up scale."""
    if isinstance(layer, (list, tuple)):
        require(len(layer) in (3, 5), "supply three projections and optional scales")
        return tuple(layer)
    require(
        isinstance(layer, nn.Module)
        and all(
            isinstance(getattr(layer, key, None), nn.Linear) and getattr(layer, key).bias is None
            for key in ("gate_proj", "up_proj", "down_proj")
        ),
        "need a bias-free gated layer",
    )
    values = layer.gate_proj.weight, layer.up_proj.weight, layer.down_proj.weight
    scales = tuple(getattr(layer, key) for key in ("suv_gate", "suv_up") if hasattr(layer, key))
    require(len(scales) != 1, "incomplete scales")
    return values + scales


def _geometry(p):
    require(
        all(
            isinstance(a, torch.Tensor)
            and a.layout == torch.strided
            and not a.is_meta
            and a.device == p[0].device
            and a.is_floating_point()
            for a in p
        )
        and p[0].ndim == 2
        and min(p[0].shape) > 0
        and p[1].shape == p[0].shape
        and p[2].ndim == 2
        and p[2].size(0) > 0
        and p[2].size(1) == len(p[0])
        and all(a.shape == (len(p[0]),) for a in p[3:]),
        "invalid projection geometry",
    )
    return len(p[0])


def _channels(p):
    return (p[0], p[1], p[2].T, *p[3:])


def _indices(y):
    return torch.where(y)[0].tolist()


@dataclass(frozen=True)
class Physical:
    connected: torch.Tensor
    counts: torch.Tensor
    retained: torch.Tensor
    parts: tuple

    def report(self):
        n = len(self.retained)
        return dict(
            channels=len(self.connected),
            prior=n,
            connected=int(self.connected.sum()),
            blocked=_indices(~self.connected),
            same_prefix=int(self.retained.sum()),
            altered_prefix=_indices(~self.retained),
            missing={name: _indices(self.counts[:, i] == 0) for i, name in enumerate(self.parts)},
        )

    def require_addition(self):
        n = len(self.retained)
        require(
            0 < n < len(self.connected) and bool(self.retained.all()),
            "prior channels changed or no addition",
        )
        require(bool(self.connected[n:].all()), "new channel has a missing edge")
        return self


@torch.no_grad()
def audit(layer, *, before=None, max_bytes=128 * 1024**2):
    """Count nonzero elements per row. Optionally compare the complete prior prefix.

    Use a distinct snapshot from before the change. If the original and
    current arrays alias, the comparison is rejected. The caller owns both
    snapshots. Missing scales mean an implicit multiplier of one.
    """
    p = arrays(layer)
    n = _geometry(p)
    b = arrays(before) if before is not None else None
    m = _geometry(b) if b is not None else 0
    require(
        type(max_bytes) is int and max_bytes >= 256 * n and m <= n, "excessive or contracted audit"
    )
    if b:
        from .graft import _overlap

        require(
            len(b) == len(p)
            and all(
                u.device == v.device
                and u.dtype == v.dtype
                and u.shape[1:] == v.shape[1:]
                and not _overlap(u, v)
                for u, v in zip(_channels(b), _channels(p))
            ),
            "need independent matching storage",
        )
    require(all(finite(x) for x in p) and (not b or all(finite(x) for x in b)), "nonfinite weights")
    part = ("gate", "up", "down", "gate_scale", "up_scale")[: len(p)]
    counts = torch.empty(n, len(p), device=p[0].device, dtype=torch.long)
    kept = torch.ones(m, device=p[0].device, dtype=torch.bool)
    for j, x in enumerate(_channels(p)):
        width = x[0].numel() * x.element_size()
        chunk = (max_bytes - 192 * n) // (5 * width + 128)
        require(chunk > 0, "insufficient workspace to inspect one row")
        for start in range(0, n, chunk):
            end = min(start + chunk, n)
            values = x[start:end].contiguous().reshape(end - start, -1)
            counts[start:end, j] = torch.count_nonzero(values, dim=1)
            if start >= m:
                continue
            lim = min(end, m)
            v = _channels(b)[j][start:lim].contiguous().reshape(lim - start, -1)

            # A one-element strided view may count as contiguous yet fail a
            # dtype view. A clone with contiguous memory fixes its strides.
            def bytes_(z):
                if z.stride(-1) != 1:
                    z = z.clone(memory_format=torch.contiguous_format)
                return z.view(torch.uint8)

            same = (bytes_(v) == bytes_(values[: lim - start])).all(1)
            kept[start:lim] &= same
    return Physical((counts > 0).all(1).cpu(), counts.cpu(), kept.cpu(), part)


class Activity:
    """Per-channel incidence, sign, peak and nonfinite counts, with bounded memory.

    Observe the actual module output after its other hooks, or pass a
    selector (module, args, output) to inspect a different quantity. Peak
    and counts accumulate on device. Call report outside the timed region.
    Count only meaningful steps using the selector if padding is present.
    """

    def __init__(self, *, threshold=0.0, max_bytes=128 * 1024**2):
        require(
            type(threshold) in (float, int)
            and math.isfinite(threshold)
            and threshold >= 0.0
            and type(max_bytes) is int
            and max_bytes > 0,
            "bad activity options",
        )
        self.threshold = float(threshold)
        self.max_bytes = max_bytes
        self.steps = self.visits = 0
        self.signature = None

    @torch.no_grad()
    def add(self, z):
        require(
            isinstance(z, torch.Tensor)
            and not z.is_meta
            and z.ndim >= 2
            and z.layout == torch.strided
            and z.numel()
            and z.is_floating_point(),
            "invalid signal",
        )
        sig = z.device, z.dtype, z.size(-1)
        d = z.size(-1)
        require(self.signature is None or sig == self.signature, "changed signal layout")
        require(160 * d + 40 * z.numel() <= self.max_bytes, "excessive observation")
        if self.signature is None:
            self.signature = sig
            self.totals = torch.zeros(3, d, device=z.device, dtype=torch.long)
            self.peak = torch.zeros(d, device=z.device, dtype=torch.double)
        v = z.detach().reshape(-1, d).double()
        ok = torch.isfinite(v)
        t = self.threshold
        self.totals[0].add_(((v > t) & ok).sum(0))
        self.totals[1].add_(((v < -t) & ok).sum(0))
        self.totals[2].add_((~ok).sum(0))
        self.peak = torch.maximum(self.peak, torch.where(ok, v.abs(), 0.0).amax(0))
        self.steps += len(v)
        self.visits += 1

    def watch(self, module, select=None):
        require(
            isinstance(module, nn.Module) and (select is None or callable(select)),
            "missing activity source",
        )

        def receive(m, args, out):
            self.add(out if select is None else select(m, args, out))

        return module.register_forward_hook(receive)

    def report(self):
        require(self.steps > 0, "no signals recorded")
        pos, neg, bad = self.totals.cpu()
        seen = pos + neg
        return dict(
            channels=len(seen),
            steps=self.steps,
            calls=self.visits,
            active=int((seen > 0).sum()),
            quiet=_indices((seen == 0) & (bad == 0)),
            threshold=self.threshold,
            nonfinite=int(bad.sum()),
            invalid=bad.tolist(),
            positive=pos.tolist(),
            negative=neg.tolist(),
            peak=self.peak.tolist(),
        )
