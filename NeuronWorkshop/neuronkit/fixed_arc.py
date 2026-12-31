"""Local rotations with an exactly fixed collection of other columns.

Keep every other column intact, including correlated or redundant
anchors. Work in the complement of the fixed span. Fit one independent
tangent per movable column, then share an orthogonal turn across them.
Only the selected columns are written. Always inspect stored distortion
and re-evaluate the complete model with its live mixing coefficients.
"""

from __future__ import annotations
from dataclasses import dataclass
import torch
from .systems import finite
from .object_store import require
from .orbit import orbit, Rotation


def _ok(x):
    return (
        isinstance(x, torch.Tensor)
        and not x.is_meta
        and x.layout == torch.strided
        and x.ndim == 2
        and x.dtype in (torch.float32, torch.float64, torch.bfloat16, torch.float16)
        and x.numel()
        and finite(x)
    )


@dataclass(frozen=True)
class Result:
    matrix: torch.Tensor
    delta: torch.Tensor
    report: dict


@dataclass(frozen=True)
class Arc:
    origin: torch.Tensor
    index: torch.Tensor
    movable: torch.Tensor
    rotation: Rotation
    rank: int
    versions: tuple

    @torch.no_grad()
    def turn(self, amount=1.0, *, max_bytes=512 * 1024**2):
        """Materialize a candidate in the original storage format."""
        w, idx, h = self.origin, self.index, self.movable
        require(
            type(max_bytes) is int
            and max_bytes > 0
            and self.versions
            == tuple(
                q._version
                for q in (
                    w,
                    idx,
                    h,
                    self.rotation.basis,
                    self.rotation.generator,
                    self.rotation.speed,
                )
            ),
            "rotation inputs were modified",
        )
        need = 8 * (18 * w.numel() + 12 * w.size(1) ** 2)
        require(need < max_bytes, "excessive storage verification")
        rotated = self.rotation.turn(h, amount, max_bytes=max_bytes - need)
        changed = w.clone()
        before = w[:, idx].double()
        after = before + (rotated - h)
        stored = after.to(w)
        require(finite(stored), "nonfinite rotated weights")
        changed[:, idx] = stored
        old = w.double()
        new = changed.double()
        ideal = old.clone()
        ideal[:, idx] = after
        gram = old.T @ old
        error = (new.T @ new - gram).abs()
        pre = (ideal.T @ ideal - gram).abs()
        denom = gram.diagonal().clamp_min(0.0).sqrt()
        scale = denom[:, None] * denom[None, :]
        normalized = error / scale.clamp_min(torch.finfo(torch.float64).tiny)
        require(all(finite(v) for v in (error, pre, normalized)), "geometry overflow")
        delta = stored.double() - before
        return Result(
            changed,
            delta,
            dict(
                retained_rank=self.rank,
                locked=w.size(1) - len(idx),
                touched=int((delta != 0.0).sum()),
                edited_columns=idx.tolist(),
                travel=delta.norm(dim=0).tolist(),
                ideal_gram=float(pre.max()),
                stored_gram=float(error.max()),
                relative=float(normalized.max()),
                rounding=float((after - stored.double()).norm()),
            ),
        )


@torch.no_grad()
def frame(matrix, index, *, tolerance=1.0e-10, max_bytes=512 * 1024**2):
    """Return a Basis for a [feature, channel] readout and chosen channels.

    Directions are projected out of the span of all columns. The fixed
    block can have dependent columns. Selected columns must retain full
    rank after removing the anchors. Treat tolerance as a relative
    singular-value cut. Check distortion if near-dependent inputs occur.
    """
    require(
        _ok(matrix)
        and isinstance(index, torch.Tensor)
        and index.dtype == torch.long
        and index.ndim == 1
        and index.device == matrix.device
        and index.layout == torch.strided
        and 0 < len(index) < matrix.size(1) <= matrix.size(0)
        and type(max_bytes) is int
        and max_bytes > 0
        and type(tolerance) in (int, float)
        and 0.0 < tolerance <= 0.001,
        "bad fixed geometry",
    )
    d, n = matrix.shape
    require(8 * (20 * d * n + 48 * n * n) <= max_bytes, "fixed geometry workspace exceeded")
    require(
        index.unique().numel() == len(index) and int(index.min()) >= 0 and int(index.max()) < n,
        "invalid movable columns",
    )
    with torch.inference_mode(False):
        ref = matrix.detach().clone()
        idx = index.clone()
        a = ref.double()
        mask = torch.ones(n, device=matrix.device, dtype=torch.bool)
        mask[idx] = False
        u, s, _ = torch.linalg.svd(a[:, mask], full_matrices=False)
        require(finite(s) and finite(u), "failed to decompose anchors")
        r = int((s > s[0] * tolerance).sum())
        p = u[:, :r].contiguous()
        h = a[:, idx]
        strength = float(h.norm())
        h = h - p @ (p.T @ h)
        h = h - p @ (p.T @ h)
        q, t = torch.linalg.qr(h, mode="reduced")
        z = torch.linalg.svdvals(t)
        require(
            finite(z) and float(z[-1]) > strength * tolerance and r + len(idx) < d,
            "no independent rotation around fixed columns",
        )
        basis = torch.cat([p, q], 1)
        return Basis(ref, idx, h, basis, r, tuple(a._version for a in (ref, idx, h, basis)))


@dataclass(frozen=True)
class Basis:
    origin: torch.Tensor
    index: torch.Tensor
    movable: torch.Tensor
    basis: torch.Tensor
    rank: int
    versions: tuple

    @torch.no_grad()
    def normal(self, fields, *, max_bytes=512 * 1024**2):
        """Project columns of signal or derivative into the normal space."""
        require(
            self.versions
            == tuple(a._version for a in (self.origin, self.index, self.movable, self.basis)),
            "frame changed",
        )
        require(
            _ok(fields)
            and fields.device == self.origin.device
            and fields.size(0) == len(self.origin)
            and type(max_bytes) is int
            and max_bytes >= 8 * 7 * fields.numel(),
            "invalid or excessive tangent",
        )
        q = self.basis
        v = fields.double()
        for _ in range(2):
            v = v - q @ (q.T @ v)
        require(finite(v), "nonfinite projected directions")
        return v

    @torch.no_grad()
    def route(self, direction, *, travel=None, max_bytes=512 * 1024**2):
        """Use a [feature, selected] matrix. Default speed is its projected length."""
        require(
            _ok(direction) and direction.shape == self.movable.shape, "incorrect direction shape"
        )
        with torch.inference_mode(False):
            projected = self.normal(direction, max_bytes=max_bytes)
            speed = projected.norm(dim=0) if travel is None else travel
            threshold = direction.double().norm(dim=0) * 1.0e-10
            require(bool((projected.norm(dim=0) > threshold).all()), "degenerate normal direction")
            rotation = orbit(self.movable, projected, speed, max_bytes=max_bytes)
            owned = (
                self.origin,
                self.index,
                self.movable,
                rotation.basis,
                rotation.generator,
                rotation.speed,
            )
            return Arc(
                self.origin,
                self.index,
                self.movable,
                rotation,
                self.rank,
                tuple(q._version for q in owned),
            )
