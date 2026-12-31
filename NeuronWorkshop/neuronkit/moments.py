"""Reusable, weighted normal equations for tall activation streams.

Each named partition requires a fixed-size joint Gram matrix. Fit multiple
readers, hold out complete partitions or change their relative contribution
without keeping the original rows. Treat these matrices as sensitive data.
Use a direct QR/SVD reference on poorly conditioned problems.
"""

from __future__ import annotations
from dataclasses import dataclass
import math
import torch
from .systems import finite
from .graft import _require


@dataclass(frozen=True)
class Fit:
    weight: torch.Tensor
    groups: dict
    ridge: float
    rows: int
    mass: float
    residual: float


class Moments:
    """One transactional accumulation per partition, with no automatic eviction."""

    def __init__(self, features, outputs, *, device="cpu", max_bytes=512 * 1024**2):
        _require(
            all(type(n) is int and n > 0 for n in (features, outputs, max_bytes)),
            "positive sizes required",
        )
        self.features = features
        self.outputs = outputs
        self.max_bytes = max_bytes
        self._block = (features + outputs) ** 2 * 8
        _require(4 * self._block <= max_bytes, "insufficient Gram workspace")
        self._tables = {}
        self.device = torch.empty(0, device=device).device
        _require(self.device.type in ("cpu", "cuda"), "double precision required")

    @property
    def storage(self):
        return len(self._tables) * self._block

    def _check(self):
        for v, n, k, version in self._tables.values():
            _require((id(v), v._version) == version, "partition mutated")

    def counts(self):
        self._check()
        return {k: v[1] for k, v in self._tables.items()}

    def _capacity(self):
        # Named partitions plus a factor, aggregate, checked result and one
        # conversion tile. Backend workspaces and caller inputs excluded.
        extra = self.max_bytes - self.storage - 4 * self._block
        return extra // (8 * 3 * (self.features + self.outputs + 1))

    @torch.inference_mode(False)
    @torch.no_grad()
    def add(self, name, batches, *, chunk=8192):
        """Batches contain X,Y or X,Y,row_weights. All arrays are 2D except weights.

        Use disjoint names for disjoint groups. Duplicate observations under
        different names cannot be detected here. An error discards this addition.
        """
        self._check()
        _require(
            type(name) is str
            and name.strip()
            and name not in self._tables
            and type(chunk) is int
            and chunk > 0,
            "invalid or duplicate partition",
        )
        size = min(chunk, self._capacity())
        _require(size > 0, "partition would exceed workspace")
        d = self.features + self.outputs
        gram = torch.zeros((d, d), device=self.device, dtype=torch.float64)
        count = 0
        mass = 0.0
        for batch in batches:
            _require(
                type(batch) in (list, tuple) and len(batch) in (2, 3),
                "expected input, targets, optional weights",
            )
            x, y = batch[:2]
            _require(
                all(
                    isinstance(t, torch.Tensor)
                    and t.is_floating_point()
                    and t.ndim == 2
                    and t.shape[1] == n
                    and finite(t)
                    for t, n in zip((x, y), (self.features, self.outputs))
                )
                and len(x) == len(y),
                "unaligned stream",
            )
            weight = None
            if len(batch) == 3:
                weight = batch[2]
                _require(
                    isinstance(weight, torch.Tensor)
                    and weight.is_floating_point()
                    and weight.shape == (len(x),)
                    and finite(weight)
                    and weight.min() >= 0,
                    "invalid row weights",
                )
            for i in range(0, len(x), size):
                s = slice(i, i + size)
                xy = torch.cat([t[s].to(self.device, torch.float64) for t in (x, y)], 1)
                if weight is not None:
                    q = weight[s].to(self.device, torch.float64)
                    xy.mul_(q.sqrt()[:, None])
                    mass += float(q.sum())
                else:
                    mass += len(xy)
                gram.addmm_(xy.T, xy)
            count += len(x)
        _require(
            count > 0 and math.isfinite(mass) and mass > 0 and finite(gram),
            "empty partition or overflow",
        )
        self._check()
        _require(
            name not in self._tables and self.storage + 4 * self._block <= self.max_bytes,
            "concurrent partition change",
        )
        self._tables[name] = (gram, count, mass, (id(gram), gram._version))
        return self

    def _mix(self, groups):
        self._check()
        groups = {k: 1.0 for k in self._tables} if groups is None else groups
        _require(
            type(groups) is dict
            and groups
            and set(groups) <= self._tables.keys()
            and all(
                type(v) in (int, float) and v > 0 and math.isfinite(v) for v in groups.values()
            ),
            "specify positive weights for the partitions to include",
        )
        gram = torch.zeros_like(next(iter(self._tables.values()))[0])
        n = 0
        mass = 0.0
        for k, v in sorted(groups.items()):
            h, m, r, _ = self._tables[k]
            gram.add_(h, alpha=v)
            n += m
            mass += r * v
        _require(math.isfinite(mass) and mass > 0 and finite(gram), "weighted Gram overflow")
        return gram, n, mass, dict(groups)

    @torch.no_grad()
    def fit(self, ridge, groups=None, *, prior=None):
        """Minimize weighted squared errors plus ridge times squared distance from prior.

        A supplied groups mapping selects exactly those partitions. A missing
        mapping uses all partitions equally. No bias is appended implicitly.
        """
        _require(
            type(ridge) in (int, float) and math.isfinite(ridge) and ridge > 0,
            "positive regularization required",
        )
        gram, n, mass, tags = self._mix(groups)
        d = self.features
        a = gram[:d, :d]
        a.diagonal().add_(ridge)
        b = gram[:d, d:]
        if prior is not None:
            _require(
                isinstance(prior, torch.Tensor)
                and prior.shape == b.shape
                and prior.is_floating_point()
                and finite(prior),
                "invalid prior",
            )
            b = b + prior.to(b) * ridge
        _require(finite(a) and finite(b), "regularized system overflow")
        factor, info = torch.linalg.cholesky_ex(a)
        _require(
            int(info) == 0 and finite(factor), "unstable normal equations, increase regularization"
        )
        result = torch.cholesky_solve(b, factor)
        _require(finite(result), "nonfinite reader")
        err = float((a @ result - b).norm())
        _require(math.isfinite(err), "normal residual overflow")
        return Fit(result, tags, ridge, n, mass, err)

    @torch.no_grad()
    def error(self, weight, groups=None):
        """Weighted mean squared error per output and a roundoff diagnostic."""
        gram, _, mass, _ = self._mix(groups)
        d = self.features
        _require(
            isinstance(weight, torch.Tensor)
            and weight.is_floating_point()
            and weight.shape == (d, self.outputs)
            and finite(weight),
            "invalid weight",
        )
        w = weight.to(gram)
        a = (w * (gram[:d, :d] @ w)).sum(0)
        b = 2 * (w * gram[:d, d:]).sum(0)
        c = gram[d:, d:].diagonal()
        loss = (a - b + c) / mass
        scale = (a.abs() + b.abs() + c.abs()) / mass
        _require(finite(loss) and finite(scale), "risk overflow")
        tol = 64 * torch.finfo(loss.dtype).eps * (d + 1) * scale
        _require((loss >= -tol).all(), "catastrophic cancellation, use original cases")
        return loss.clamp_min(0.0), loss.abs() <= tol
