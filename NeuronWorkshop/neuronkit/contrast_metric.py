"""Protect selected score differences, allowing irrelevant movement.

For an edit D to a matrix, use the quadratic penalty

    ||D L||² + sum_i w_i² (q_i D x_i)²

where q_i is a measured score contrast and x_i an input state. L is an
optional shared lower triangular factor. A contrast of class A against B
can permit a common shift that preserving two absolute scores forbids.
A penalty expresses preference. Use explicit retention checks as well.

No hidden-width times vocabulary design is materialized. The smaller
kernel acts on the protected observations, and can be reused for many
candidate sets. All calculations in this module are in float64.
"""

from __future__ import annotations
from dataclasses import dataclass
import torch
from .graft import _require
from .ranking import _matrix, _expand
from .systems import finite


def _stamp(t):
    if t is None:
        return None
    return (
        id(t),
        t._version,
        t.stride(),
        t.storage_offset(),
        t.data_ptr(),
        t.shape,
        t.device,
        t.dtype,
    )


def _gram(x, q, y, r):
    return (x @ y.T) * (q @ r.T)


def _project(x, L):
    if L is None:
        return x
    return torch.linalg.solve_triangular(L, x.T, upper=False).T


class ContrastPenalty:
    """Reusable low-rank precision update for active_rank.repair(metric=...)."""

    @torch.inference_mode(False)
    @torch.no_grad()
    def __init__(self, states, directions, *, weight=1.0, metric=None, max_bytes=512 * 1024**2):
        x, q = states, directions
        _require(
            _matrix(x)
            and _matrix(q)
            and len(x) == len(q)
            and x.device == q.device
            and type(max_bytes) is int
            and max_bytes > 0,
            "aligned finite contrast observations required",
        )
        n, d = x.shape
        c = q.size(1)
        estimate = 8 * (
            6 * n * n + 5 * n * (c + d) + 128 * n + (0 if metric is None else 3 * d * d)
        )
        _require(estimate <= max_bytes, "contrast metric exceeds budget")
        L = None
        if metric is not None:
            _require(
                _matrix(metric)
                and metric.shape == (d, d)
                and metric.device == x.device
                and (metric.diagonal() > 0).all()
                and torch.equal(metric, metric.tril()),
                "need a lower factor",
            )
            L = metric.detach().to(dtype=torch.double, copy=True)
        w = _expand(weight, n, x)
        _require((w > 0).all(), "contrast weights must be positive")
        self._L = L
        self._q = q.double() * w[:, None]
        self._x = _project(x.detach().to(dtype=torch.double, copy=True), L)
        K = _gram(self._x, self._q, self._x, self._q)
        _require(finite(K) and (K.diagonal() > 0).all(), "overflow or silent observation")
        K.diagonal().add_(1.0)
        lower, info = torch.linalg.cholesky_ex(K)
        _require(
            not int(info) and finite(lower), "ill-conditioned metric, use smaller contrast weights"
        )
        self._lower = lower
        self._stamp = self._signature()
        self.estimate = estimate

    def _signature(self):
        return tuple(_stamp(t) for t in (self._L, self._q, self._x, self._lower))

    def _valid(self):
        _require(self._stamp == self._signature(), "prepared metric changed")

    @property
    def shape(self):
        self._valid()
        return self._q.size(1), self._x.size(1)

    @property
    def device(self):
        self._valid()
        return self._x.device

    def workspace(self, n):
        """Additional bytes for applying this metric to n active comparisons."""
        self._valid()
        return 8 * (
            4 * n * len(self._x)
            + 2 * n * n
            + 4 * n * (sum(self.shape) + 8)
            + 4 * len(self._x)
            + 3 * self.shape[0] * self.shape[1]
        )

    @torch.inference_mode(False)
    @torch.no_grad()
    def kernel(self, states, directions, *, max_bytes=512 * 1024**2):
        """Return a system with Gram A M^-1 A.T and a primal recovery map."""
        self._valid()
        x, q = states, directions
        _require(
            _matrix(x)
            and _matrix(q)
            and len(x) == len(q)
            and x.device == q.device == self.device
            and self.shape == (q.size(1), x.size(1))
            and type(max_bytes) is int
            and self.workspace(len(x)) <= max_bytes,
            "invalid active comparisons or excessive workspace",
        )
        u = _project(x.detach().to(dtype=torch.double, copy=True), self._L)
        a = q.detach().to(dtype=torch.double, copy=True)
        cross = _gram(self._x, self._q, u, a)
        r = torch.linalg.solve_triangular(self._lower, cross, upper=False)
        g = _gram(u, a, u, a)
        raw = g.diagonal().clone()
        g.addmm_(r.T, r, alpha=-1.0)
        # Cancellation at a nearly hard projection is not a reliable
        # zero. Decline to solve those rows with an unstable metric.
        _require(
            finite(g) and finite(r) and (g.diagonal() >= raw * 1e-12).all(),
            "contrast penalty loses rank at this precision, use a smaller weight",
        )
        return Kernel(self, u, a, r, g, tuple(_stamp(t) for t in (u, a, r, g)))


@dataclass(frozen=True)
class Kernel:
    metric: ContrastPenalty
    x: torch.Tensor
    q: torch.Tensor
    projection: torch.Tensor
    gram: torch.Tensor
    stamp: tuple

    @torch.no_grad()
    def recovery(self, alpha):
        """Compute the weight movement M^-1 A.T alpha for dual coefficients."""
        m = self.metric
        m._valid()
        _require(
            tuple(_stamp(t) for t in (self.x, self.q, self.projection, self.gram)) == self.stamp
            and isinstance(alpha, torch.Tensor)
            and alpha.shape == (len(self.x),)
            and alpha.is_floating_point()
            and alpha.device == m.device
            and finite(alpha),
            "invalid dual or modified contrast system",
        )
        a = alpha.double()
        z = torch.linalg.solve_triangular(
            m._lower.T, (self.projection @ a)[:, None], upper=True
        ).flatten()
        d = (self.q.T * a) @ self.x - (m._q.T * z) @ m._x
        if m._L is not None:
            d = torch.linalg.solve_triangular(m._L.T, d.T, upper=True).T
        _require(finite(d), "nonfinite recovered movement")
        return d


@torch.no_grad()
def competitors(scores, scale, *, maximum, include=None):
    """Build top-vs-nearest variable contrasts for a calibration matrix.

    scores includes scaled editable classes AND any fixed competition.
    scale gives the signed gain per class, with zero for frozen classes.
    Exclude padding by passing a Boolean include mask. Returns source
    indices, directions in weight units, and the original positive or
    zero gaps. Selection is by smallest logit gap, then source order.
    """
    _require(
        _matrix(scores)
        and scores.size(1) > 1
        and isinstance(scale, torch.Tensor)
        and scale.shape == (scores.size(1),)
        and scale.is_floating_point()
        and scale.device == scores.device
        and finite(scale)
        and (scale != 0).any()
        and type(maximum) is int
        and maximum > 0,
        "bad scores, gain or count",
    )
    n = len(scores)
    if include is not None:
        _require(
            isinstance(include, torch.Tensor)
            and include.dtype == torch.bool
            and include.shape == (n,)
            and include.device == scores.device
            and include.any(),
            "bad selection",
        )
    z = scores.double()
    top = z.argmax(1)
    allowed = (scale[top, None] != 0) | (scale[None, :] != 0)
    allowed.scatter_(1, top[:, None], False)
    alt = z.masked_fill(~allowed, -torch.inf).argmax(1)
    i = torch.arange(n, device=z.device)
    gap = z[i, top] - z[i, alt]
    _require(finite(gap), "gap overflow")
    if include is not None:
        i = i[include]
    k = i[gap[i].argsort(stable=True)[:maximum]]
    directions = z.new_zeros(len(k), z.size(1))
    directions.scatter_(1, top[k, None], 1.0)
    directions.scatter_(1, alt[k, None], -1.0)
    return k, directions * scale.double(), gap[k]
