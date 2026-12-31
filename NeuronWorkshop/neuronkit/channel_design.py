"""Choose a low-interference subspace for routing a group of neural signals.

For a local residual h = background + (signal @ send.T) * rate, find
orthonormal sender columns and a reader with unit transfer. Penalize
reader energy on measured background states and optionally prohibit direct
sender response on protected read directions. No zero variance assumption.
Repeat the test on actual finite changes after normalization and rounding.
"""

from __future__ import annotations
from dataclasses import dataclass
import math
import torch
from .systems import finite, RidgeMap
from .graft import _require


def _ok(x):
    return isinstance(x, torch.Tensor) and x.ndim == 2 and x.is_floating_point() and finite(x)


@dataclass(frozen=True)
class Channels:
    send: torch.Tensor
    read: torch.Tensor
    transfer: torch.Tensor
    noise: torch.Tensor
    cost: float
    drift: float
    condition: float

    def report(self):
        return dict(
            width=len(self.send),
            channels=self.send.size(1),
            transfer_error=float(
                (self.transfer - torch.eye(self.send.size(1), device=self.send.device)).abs().max()
            ),
            rms=self.noise.tolist(),
            objective=self.cost,
            protected_peak=self.drift,
            condition=self.condition,
        )


class ChannelDesign:
    """Prepare once for several widths or existing sender directions.

    Rows of background are the features which tend to be present without
    a new message, including any meaningful offset (no centering). rate
    scales the added coordinates. Supply quiet as [features, constraints].
    The protected subspace applies to send only. All matrices use float64.
    """

    @torch.inference_mode(False)
    @torch.no_grad()
    def __init__(self, background, rate, *, quiet=None, ridge=0.01, max_bytes=512 * 1024**2):
        _require(
            _ok(background)
            and isinstance(rate, torch.Tensor)
            and rate.shape == (background.size(1),)
            and rate.device == background.device
            and rate.is_floating_point()
            and finite(rate)
            and type(max_bytes) is int
            and max_bytes > 0
            and type(ridge) in (int, float)
            and math.isfinite(ridge)
            and ridge > 0,
            "bad channel design",
        )
        n, d = background.shape
        _require(
            quiet is None
            or (
                _ok(quiet)
                and quiet.size(0) == d
                and quiet.device == rate.device
                and quiet.size(1) < d
            ),
            "invalid quiet directions",
        )
        m = 0 if quiet is None else quiet.size(1)
        self._base_bytes = 8 * (n * d + 3 * min(n, d) ** 2 + 5 * d * (m + 1))
        _require(self._base_bytes < max_bytes, "design exceeds byte budget")
        self._budget = max_bytes
        self._rate = rate.detach().to(dtype=torch.double, copy=True)
        self._quiet = None
        self._basis = None
        if m:
            self._quiet = quiet.detach().to(dtype=torch.double, copy=True) * self._rate[:, None]
            _require(finite(self._quiet), "nonfinite quiet directions")
            U, s, _ = torch.linalg.svd(self._quiet, full_matrices=False)
            self._basis = U[:, s > s.max() * 1e-11].contiguous()
        self._cov = RidgeMap(background, ridge, precision=torch.float64, max_bytes=max_bytes)
        self._ridge = ridge

    def _project(self, x):
        if self._basis is None:
            return x
        q = self._basis
        return x - q @ (q.T @ x)

    @torch.no_grad()
    def fit(self, count, *, seed=123, steps=8, initial=None):
        """Block power iteration in the quiet subspace.

        Start from a seeded trial or a caller supplied [width,count]
        matrix. steps=0 just projects and orthonormalizes the start.
        Uses small QR and linear solves. Never forms a dense inverse.
        """
        self._cov.verify()
        rate = self._rate[:, None]
        d = len(rate)
        n = len(self._cov.x)
        free = d - (0 if self._basis is None else self._basis.size(1))
        _require(
            type(count) is int
            and 1 <= count <= free
            and type(seed) is int
            and 0 <= seed < 2**63
            and type(steps) is int
            and steps >= 0,
            "invalid channel count or iteration settings",
        )
        _require(
            self._base_bytes + 8 * count * (12 * d + 4 * n + 6 * count) <= self._budget,
            "channel solve exceeds budget",
        )
        if initial is None:
            start = torch.randn(
                d, count, generator=torch.Generator().manual_seed(seed), dtype=torch.double
            ).to(rate)
        else:
            _require(_ok(initial) and initial.shape == (d, count), "bad starting basis")
            start = initial.detach().to(rate)

        def orth(v):
            w = self._project(v)
            _require(finite(w), "projection overflow")
            q, r = torch.linalg.qr(w, mode="reduced")
            s = torch.linalg.svdvals(r)
            _require(s[-1] > v.norm() * 1e-11, "requested channel group has deficient rank")
            return q * torch.sign(r.diagonal())[None]

        # inverse() returns the design's original dtype. Use the actual
        # double factor to avoid a storage cast inside the iteration.
        def inverse(z):
            m = self._cov
            if m.dual:
                return (z - m.x.T @ m._solve(m.x @ z)) / m.ridge
            return m._solve(z)

        send = orth(start)
        for _ in range(steps):
            send = orth(rate * inverse(rate * send))
        bridge = rate * send
        candidate = inverse(bridge)
        gram = bridge.T @ candidate
        _require(finite(gram), "channel metric overflow")
        s = torch.linalg.svdvals(gram)
        _require(s[-1] > s[0] * 1e-11, "unidentifiable sender")
        read = torch.linalg.solve(gram.T, candidate.T).T
        transfer = bridge.T @ read
        x = self._cov.x
        noise = x @ read
        rms = noise.square().mean(0).sqrt()
        cost = float(noise.square().sum() + self._ridge * read.square().sum())
        drift = 0.0 if self._quiet is None else float((self._quiet.T @ send).abs().max())
        _require(
            all(finite(t) for t in (read, transfer, rms))
            and math.isfinite(cost)
            and math.isfinite(drift)
            and (transfer - torch.eye(count, device=rate.device)).abs().max() < 1.0e-6,
            "inaccurate channel solve",
        )
        return Channels(send, read, transfer, rms, cost, drift, float(s[0] / s[-1]))
