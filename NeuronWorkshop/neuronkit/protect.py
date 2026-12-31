"""Solve many protected edits at once, with explicit diagnostics and no implicit model mutation."""

from __future__ import annotations
import math
from dataclasses import dataclass
import torch
from .graft import _require
from .systems import RidgeMap, finite
from .anchor import _states


@dataclass(frozen=True)
class AnchorResult:
    directions: torch.Tensor
    rms: torch.Tensor
    peak: torch.Tensor
    max_error: float
    silent: int

    def report(self):
        return dict(
            queries=len(self.directions),
            features=self.directions.shape[1],
            silent=self.silent,
            worst_error=self.max_error,
            rms=self.rms.tolist(),
            peak=self.peak.tolist(),
        )


class ProtectedMetric:
    """Factor the regularized protected covariance once and solve arbitrary new queries.

    Each anchor is independent. Use coupled() when several responses must hold at once.
    A caller-supplied protected matrix is copied for the lifetime of this object.
    """

    @torch.inference_mode(False)
    @torch.no_grad()
    def __init__(self, protected, *, ridge=0.05, max_bytes=None):
        _require(
            isinstance(protected, torch.Tensor)
            and protected.ndim == 2
            and math.isfinite(ridge)
            and ridge > 0,
            "invalid protected design",
        )
        x = _states(protected, protected.shape[1]).clone(memory_format=torch.contiguous_format)
        self._protected = x
        self._version = x._version
        self.width = x.shape[1]
        self.ridge = float(ridge)
        z = x.double()
        self.floor = max(float(torch.dot(z.view(-1), z.view(-1))) / z.numel(), 1.0e-10) * ridge
        self._metric = RidgeMap(
            z,
            len(x) * self.floor,
            precision=torch.float64,
            borrowed=True,
            max_bytes=max_bytes,
            checked=True,
        )
        # If any of the first rows uses a coordinate, it cannot be silent.
        # Avoid a dense boolean copy on panels with few exact zeros.
        if not x.is_cuda and len(x) > 4:
            self._silent = x[:4].eq(0).all(0)
            if self._silent.any():
                self._silent = x.eq(0).all(0)
        else:
            self._silent = x.eq(0).all(0)
        self._any_silent = bool(self._silent.any())

    def describe(self):
        return dict(
            **self._metric.describe(), silent_coordinates=int(self._silent.sum()), ridge=self.ridge
        )

    def _checked(self, x):
        self._metric.verify()
        _require(self._protected._version == self._version, "protected panel changed")
        q = _states(x, self.width)
        _require(q.device == self._protected.device, "state/guard device mismatch")
        return q

    @torch.no_grad()
    def anchors(self, queries, *, chunk_size=128, tolerance=0.002):
        """Independent, unit-response directions. Return one row per query, in float32."""
        _require(
            type(chunk_size) is int and chunk_size > 0 and 0 < tolerance < 0.1,
            "invalid batch size or tolerance",
        )
        q = self._checked(queries)
        bank = []
        rms = []
        peak = []
        count = 0
        err = q.new_zeros(())
        for a in q.split(chunk_size):
            b = a.double()
            if self._metric.dual:
                x = self._metric.x
                v = torch.addmm(b, self._metric._solve(x @ b.T).T, x, alpha=-1.0)
            else:
                v = self._metric._solve(b.T).T
            if self._any_silent:
                quiet = b * self._silent
                mask = quiet.norm(dim=1) >= 0.25 * b.norm(dim=1)
                v = torch.where(mask[:, None], quiet, v)
                count += int(mask.sum())
            norm = (b * v).sum(1)
            _require((norm > 0).all(), "zero or degenerate query")
            w = v.div_(norm[:, None]).float().contiguous()
            err = torch.maximum(err, ((a * w).sum(1) - 1).abs().amax())
            out = self._protected @ w.T
            rms.append(out.square().mean(0).sqrt())
            peak.append(out.abs().amax(0))
            bank.append(w)
        result = AnchorResult(
            bank[0] if len(bank) == 1 else torch.cat(bank),
            torch.cat(rms),
            torch.cat(peak),
            float(err),
            count,
        )
        _require(
            result.max_error <= tolerance
            and finite(result.directions)
            and finite(result.rms)
            and finite(result.peak),
            "unstable anchor",
        )
        return result

    @torch.no_grad()
    def coupled(self, queries, *, pins=None, tolerance=0.002):
        """Smallest protected-metric update with identity response at queries and zero at pins."""
        q = self._checked(queries)
        keys = q if pins is None else torch.cat([q, self._checked(pins)])
        _require(0 < tolerance < 0.1 and len(keys) <= self.width, "incompatible constraint count")
        z = keys.double()
        x = self._metric.x
        b = (
            z.T - x.T @ self._metric._solve(x @ z.T)
            if self._metric.dual
            else self._metric._solve(z.T)
        )
        reduced = z @ b
        rhs = torch.eye(len(z), len(q), device=z.device, dtype=z.dtype)
        weights, code = torch.linalg.solve_ex(reduced, rhs)
        _require(int(code) == 0, "conflicting targets or pins")
        w = (b @ weights).float()
        residual = (keys @ w - rhs.float()).abs().amax()
        _require(finite(w) and residual <= tolerance, "inconsistent or unstable constraints")
        return w.T.contiguous(), dict(
            queries=len(q),
            pins=len(keys) - len(q),
            error=float(residual),
            rms=(self._protected @ w).square().mean(0).sqrt().tolist(),
        )

    @torch.no_grad()
    def bind(self, weight, queries, changes, *, pins=None, tolerance=0.002, guard_limit=None):
        """Return a proposed nn.Linear weight only when the *stored* weights satisfy the changes.

        changes has [queries, output] shape and specifies differences, not target values.
        guard_limit bounds the absolute new preactivation shift on every measured guard.
        """
        q = self._checked(queries)
        _require(
            weight.ndim == 2
            and weight.size(1) == self.width
            and weight.device == q.device
            and weight.is_floating_point()
            and finite(weight),
            "invalid weights",
        )
        _require(
            changes.shape == (len(q), len(weight))
            and changes.device == q.device
            and changes.is_floating_point()
            and finite(changes),
            "misaligned response changes",
        )
        _require(
            guard_limit is None or (math.isfinite(guard_limit) and guard_limit >= 0),
            "invalid guard drift limit",
        )
        D, meta = self.coupled(q, pins=pins, tolerance=tolerance)
        candidate = (weight.double() + changes.double().T @ D.double()).to(weight)
        _require(finite(candidate), "storage overflow")
        delta = candidate.double() - weight.double()
        err = float((q.double() @ delta.T - changes.double()).abs().amax())
        pin_err = 0.0 if pins is None else float((pins.double() @ delta.T).abs().amax())
        guard = float((self._protected.double() @ delta.T).abs().amax())
        ok = max(err, pin_err) <= tolerance and (guard_limit is None or guard <= guard_limit)
        meta.update(
            stored_error=err,
            pin_max=pin_err,
            guard_max=guard,
            accepted_locally=ok,
            changed_coefficients=int(candidate.ne(weight).sum()),
        )
        return (candidate if ok else None), meta


class EvidenceFit:
    """Streaming weighted ridge fit with reversible observation blocks.

    A thin Schur complement updates the Cholesky factor. No mutable inverse is stored.
    Set max_rows before ingestion. Use for a bounded calibration window where rows
    are substantially fewer than features. Save the observations for exact replay.
    """

    def __init__(self, width, outputs, *, ridge=0.05, max_rows=2048, device="cpu"):
        _require(
            all(type(k) is int and k > 0 for k in (width, outputs, max_rows))
            and math.isfinite(ridge)
            and ridge > 0,
            "invalid dimensions or ridge",
        )
        self.width = width
        self.outputs = outputs
        self.ridge = float(ridge)
        self.capacity = max_rows
        self._x = torch.empty((0, width), dtype=torch.float64, device=device)
        self._y = self._x.new_empty((0, outputs))
        self._L = self._x.new_empty((0, 0))
        self._history = []

    @property
    def rows(self):
        return len(self._x)

    @property
    def blocks(self):
        return tuple(k for k, _ in self._history)

    @torch.no_grad()
    def append(self, key, x, y, *, weight=1.0):
        _require(
            type(key) is str and key.strip() and key not in self.blocks,
            "empty or duplicate block ID",
        )
        _require(
            x.ndim == 2
            and x.size(1) == self.width
            and 0 < len(x) <= self.capacity - self.rows
            and y.shape == (len(x), self.outputs),
            "incompatible or over-budget observations",
        )
        _require(
            all(t.is_floating_point() and finite(t) and t.device == self._x.device for t in (x, y)),
            "nonfinite, non-floating or wrong device",
        )
        weights = torch.as_tensor(weight, device=x.device, dtype=torch.float64)
        _require(
            weights.shape in ((), (len(x),)) and finite(weights) and (weights > 0).all(),
            "expected a positive scalar or one weight per observation",
        )
        s = weights.sqrt().reshape(-1, 1)
        a = x.double() * s
        b = y.double() * s
        _require(finite(a) and finite(b), "weighted observations overflow")
        schur = a @ a.T
        schur.diagonal().add_(self.ridge)
        L = schur.new_zeros((self.rows + len(a),) * 2)
        if self.rows:
            off = torch.linalg.solve_triangular(self._L, self._x @ a.T, upper=False)
            schur.addmm_(off.T, off, alpha=-1.0)
            L[: self.rows, : self.rows] = self._L
            L[self.rows :, : self.rows] = off.T
        block, err = torch.linalg.cholesky_ex(schur)
        _require(int(err) == 0 and finite(block), "failed to factor observation block")
        L[self.rows :, self.rows :] = block
        old = self.rows
        X = torch.cat([self._x, a])
        Y = torch.cat([self._y, b])
        self._x, self._y, self._L = X, Y, L
        self._history.append((key, old))
        return self

    def undo(self, key):
        _require(self._history and self._history[-1][0] == key, "undo only the most recent block")
        count = self._history[-1][1]
        X, Y, L = (
            self._x[:count].clone(),
            self._y[:count].clone(),
            self._L[:count, :count].contiguous().clone(),
        )
        self._x, self._y, self._L = X, Y, L
        self._history.pop()
        return self

    @torch.no_grad()
    def solve(self, *, prior=None):
        """Return an [output,feature] float64 weight. The prior is the center of the ridge penalty."""
        _require(self.rows > 0, "need at least one block")
        r = self._y
        if prior is not None:
            _require(
                prior.shape == (self.outputs, self.width)
                and prior.is_floating_point()
                and finite(prior)
                and prior.device == r.device,
                "invalid prior",
            )
            r = r - self._x @ prior.double().T
        update = torch.cholesky_solve(r, self._L).T @ self._x
        if prior is not None:
            update += prior.double()
        _require(finite(update), "nonfinite fitted weights")
        return update.contiguous()
