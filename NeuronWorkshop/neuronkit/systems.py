"""Regularized least squares in the smaller of observation and feature space.

A design with n observations in d dimensions needs a min(n,d)-square factor.
The factorizations are local objects, never stored globally by tensor address.
"""

from __future__ import annotations
import math
import torch
from .graft import _require


def finite(x):
    """Check a nonempty dense finite tensor without allocating a tensor-sized mask."""
    if x.is_meta or x.layout != torch.strided or not x.numel():
        return False
    lo, hi = torch.aminmax(x.detach())
    return bool(torch.isfinite(torch.stack((lo, hi))).all())


def _factor(x, dual, ridge):
    g = x @ x.T if dual else x.T @ x
    g.diagonal().add_(ridge)
    L, code = torch.linalg.cholesky_ex(g)
    if int(code) or not finite(L):
        return None
    return L


class RidgeMap:
    """Fit X B ~= Y or apply (X.T X + ridge I)^(-1) to several vectors.

    The default constructor copies the design once for reuse. For local one-shot
    solves, borrowed=True avoids a copy. Mutating a borrowed design is an error.
    ridge is on the unscaled sum, not the mean. All returned solves are detached.
    """

    @torch.inference_mode(False)
    @torch.no_grad()
    def __init__(
        self,
        design,
        ridge,
        *,
        borrowed=False,
        mode="auto",
        precision=None,
        max_bytes=None,
        checked=False,
    ):
        _require(
            isinstance(design, torch.Tensor)
            and design.ndim == 2
            and min(design.shape) > 0
            and design.is_floating_point()
            and not design.is_meta
            and (checked or finite(design)),
            "invalid ridge design",
        )
        _require(
            mode in ("auto", "dual", "primal")
            and precision in (None, torch.float32, torch.float64),
            "invalid ridge strategy",
        )
        _require(
            type(borrowed) is bool
            and not isinstance(ridge, bool)
            and math.isfinite(ridge)
            and ridge > 0,
            "invalid ridge",
        )
        n, d = design.shape
        self.dual = n < d if mode == "auto" else mode == "dual"
        self.size = n if self.dual else d
        self.ridge = float(ridge)
        self.dtype = torch.float64 if design.dtype == torch.float64 else torch.float32
        dtype = precision or self.dtype
        self.max_bytes = max_bytes
        _require(
            max_bytes is None or (type(max_bytes) is int and max_bytes > 0), "invalid factor budget"
        )
        for kind in (
            [dtype, torch.float64] if dtype != torch.float64 and precision is None else [dtype]
        ):
            item = 8 if kind == torch.float64 else 4
            # Limit the dense factor plus Gram. The input and returned solution are separate.
            _require(
                max_bytes is None or 2 * self.size**2 * item <= max_bytes,
                "factor and Gram exceed max_bytes",
            )
            self.x = (
                design.detach()
                .to(dtype=kind, copy=not borrowed or design.is_inference())
                .contiguous()
            )
            self.L = _factor(self.x, self.dual, self.ridge)
            if self.L is not None:
                break
        _require(self.L is not None, "ill-conditioned design, increase ridge or rescale")
        self._version = self.x._version
        self._factor_version = self.L._version

    def verify(self):
        _require(self.x._version == self._version, "design changed after factorization")
        _require(self.L._version == self._factor_version, "factor changed after factorization")

    def _check(self, rhs, n):
        self.verify()
        _require(
            isinstance(rhs, torch.Tensor)
            and rhs.ndim in (1, 2)
            and rhs.shape[0] == n
            and rhs.is_floating_point()
            and rhs.device == self.x.device
            and finite(rhs),
            "invalid right-hand side",
        )
        return rhs.reshape(n, -1).to(self.x)

    def _finish(self, z, vector):
        result = z.to(self.dtype)
        _require(finite(result), "nonfinite regularized solution")
        return result[:, 0] if vector else result

    def _solve(self, b):
        return torch.cholesky_solve(b, self.L)

    @torch.no_grad()
    def fit(self, targets):
        """Minimize squared output error plus ridge times squared weight norm."""
        b = self._check(targets, len(self.x))
        result = self.x.T @ self._solve(b) if self.dual else self._solve(self.x.T @ b)
        return self._finish(result, targets.ndim == 1)

    @torch.no_grad()
    def inverse(self, rhs, *, scaled=False):
        """Apply the inverse metric. scaled=True returns ridge times that result."""
        v = self._check(rhs, self.x.shape[1])
        if self.dual:
            z = v - self.x.T @ self._solve(self.x @ v)
            if not scaled:
                z = z / self.ridge
        else:
            z = self._solve(v)
            if scaled:
                z = z * self.ridge
        return self._finish(z, rhs.ndim == 1)

    @torch.no_grad()
    def response(self):
        """Return X @ (X.T X + ridge I)^(-1) @ X.T on small row-space problems."""
        self.verify()
        _require(self.dual, "use a feature-space update for tall matrices")
        eye = torch.eye(self.size, device=self.x.device, dtype=self.x.dtype)
        z = eye - self.ridge * self._solve(eye)
        _require(finite(z), "nonfinite response matrix")
        return z

    def describe(self):
        return dict(
            mode="dual" if self.dual else "primal",
            observations=len(self.x),
            width=self.x.shape[1],
            factor_side=self.size,
            factor_bytes=self.L.numel() * self.L.element_size(),
            precision=str(self.L.dtype),
        )


@torch.no_grad()
def inverse_metric(design, rhs, ridge, *, scaled=False):
    """Use a double-precision dual action to resist cancellation for in-span queries."""
    z = RidgeMap(
        design,
        ridge,
        borrowed=True,
        precision=torch.float64 if len(design) < design.size(1) else None,
        checked=True,
    )
    return z.inverse(rhs, scaled=scaled)
