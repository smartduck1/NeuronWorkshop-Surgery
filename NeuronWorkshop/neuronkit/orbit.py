"""Move interacting weights together using one shared orthogonal action.

Use when independent edits would destroy relative angles. A low-dimensional
skew operator turns every linked vector through the same transformation.
Zero travel locks a column in place. The ideal rotation conserves all
dot products before rounding. Inspect the actual error after storage.
"""

from __future__ import annotations
from dataclasses import dataclass
import math
import torch
from .object_store import require
from .systems import finite


def _panel(z):
    return (
        isinstance(z, torch.Tensor)
        and z.ndim == 2
        and z.dtype in (torch.float64, torch.float32, torch.float16, torch.bfloat16)
        and finite(z)
    )


@dataclass(frozen=True)
class Rotation:
    basis: torch.Tensor
    generator: torch.Tensor
    speed: torch.Tensor

    @torch.no_grad()
    def turn(self, matrix, amount=1.0, *, cast=False, max_bytes=512 * 1024**2):
        """Apply to another aligned [features,columns] table.

        Negative time reverses the ideal transformation. Rounding a stored
        result is lossy. Keep a checkpoint for exact restoration.
        """
        q, s = self.basis, self.generator
        require(
            _panel(matrix)
            and _panel(q)
            and _panel(s)
            and s.shape == (q.size(1),) * 2
            and q.dtype == s.dtype == torch.float64
            and matrix.device == q.device == s.device
            and len(matrix) == len(q)
            and type(amount) in (int, float)
            and math.isfinite(amount)
            and type(cast) is bool,
            "bad rotation operand",
        )
        r = q.size(1)
        require(
            type(max_bytes) is int
            and max_bytes >= 8 * (5 * matrix.numel() + 5 * matrix.size(1) * r + 48 * r * r),
            "rotation workspace exceeds budget",
        )
        eye = torch.eye(r, device=q.device, dtype=q.dtype)
        require(
            float((q.T @ q - eye).abs().max()) < 1.0e-10
            and torch.equal(s, -s.T)
            and float(s.abs().max()) * abs(amount) * r <= 4096.0,
            "invalid rotation geometry or time",
        )
        x = matrix.double()
        exp = torch.linalg.matrix_exp(s * amount)
        require(
            finite(exp) and float((exp.T @ exp - eye).abs().max()) < 1.0e-9,
            "rotation lost orthogonality",
        )
        moved = x + q @ ((exp - eye) @ (q.T @ x))
        if cast:
            moved = moved.to(matrix)
        require(finite(moved), "rotation overflow")
        return moved

    def trial(self, matrix, amount=1.0, *, max_bytes=512 * 1024**2):
        """Return rounded weights and measured distances and Gram drift."""
        require(
            _panel(matrix)
            and type(max_bytes) is int
            and max_bytes >= 8 * (8 * matrix.numel() + 10 * matrix.size(1) ** 2),
            "trial workspace exceeds budget",
        )
        y = self.turn(matrix, amount, cast=True, max_bytes=max_bytes)
        x, z = matrix.detach().double(), y.double()
        before = x.T @ x
        after = z.T @ z
        drift = after - before
        require(finite(before) and finite(after) and finite(drift), "nonfinite Gram")
        norm = x.norm(dim=0)
        require(bool((norm > 0.0).all()), "zero source column")
        distances = (z - x).norm(dim=0)
        scale = norm[:, None] * norm[None, :]
        rel = drift / scale
        require(
            finite(rel) and finite(distances) and finite(distances / norm), "nonfinite displacement"
        )
        return y, dict(
            distance=distances.tolist(),
            relative=(distances / norm).tolist(),
            gram=float(drift.abs().max()),
            scaled_gram=float(rel.abs().max()),
        )


@torch.no_grad()
def orbit(weight, direction, travel, *, min_condition=1.0e-8, max_bytes=512 * 1024**2):
    """Construct the minimal skew action with the specified normal velocity.

    Weight and direction are [D,C], D >= C. Travel is signed initial
    tangent length per column in absolute units. Discard in-span motion
    and reject ill-conditioned or infeasible requests. The exponential
    traces a rotation, so finite displacement can differ from travel.
    Cost is O(D*C^2 + C^3), with no D by D object for narrow edits.
    The budget estimates temporary tensor storage, excluding backend scratch.
    """
    require(
        _panel(weight)
        and _panel(direction)
        and weight.shape == direction.shape
        and isinstance(travel, torch.Tensor)
        and travel.is_floating_point()
        and travel.shape == (weight.size(1),)
        and finite(travel)
        and weight.device == direction.device == travel.device
        and type(min_condition) in (int, float)
        and 0.0 < min_condition <= 1.0,
        "bad rotation problem",
    )
    d, c = weight.shape
    require(
        d >= c and type(max_bytes) is int and max_bytes >= 8 * (23 * d * c + 64 * c * c),
        "wide table or rotation budget exceeded",
    )
    x = weight.double()
    z = direction.double()
    q, r = torch.linalg.qr(x, mode="reduced")
    sv = torch.linalg.svdvals(r)
    require(
        finite(sv) and float(sv[0]) > 0 and float(sv[-1] / sv[0]) >= min_condition,
        "dependent source columns",
    )
    k = z - q @ (q.T @ z)
    inc = travel.double()
    length = k.norm(dim=0)
    require(
        bool(((inc == 0.0) | (length > z.norm(dim=0) * 1.0e-10)).all()) and finite(length),
        "no available normal direction",
    )
    k = k * (inc / torch.where(inc != 0.0, length, torch.ones_like(length)))
    require(finite(k), "nonfinite tangent")
    # W = QR, K orthogonal to Q. S = K R^-1 Q' - Q R^-T K'.
    # QR may add arbitrary directions for zero or redundant tangents.
    # In the reduced basis these have zero contribution up to roundoff.
    b = torch.linalg.qr(torch.cat((q, k), 1), mode="reduced").Q
    p = torch.linalg.solve_triangular(r.T, (b.T @ k).T, upper=False).T
    v = p @ (q.T @ b)
    a = v - v.T
    require(finite(a), "generator overflow")
    velocity = b @ (a @ (b.T @ x))
    require(
        finite(velocity) and float((velocity - k).norm()) <= 1.0e-7 * max(1.0e-12, float(k.norm())),
        "requested velocity cannot be realized accurately",
    )
    return Rotation(b, a, velocity.norm(dim=0))
