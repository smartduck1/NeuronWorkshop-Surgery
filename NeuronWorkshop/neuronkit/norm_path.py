"""Finite changes in a normalized MLP without replaying its full width.

Change any subset of activations whose downstream columns are fixed. The
only wide operation is building the cache. Every subsequent score and
derivative uses the selected channel count and number of read directions.
Both normalizations and competition with unchanged channels are included.
No assumption that a finite change has the sign of the initial gradient.
"""

from __future__ import annotations
import math
import torch
from .graft import _require
from .systems import finite
from .relay import _panel


def _positive(a):
    return type(a) in (int, float) and math.isfinite(a) and a > 0


class NormPath:
    """Cache a local map in float64 using only Gram matrices and projections.

    x is the input [n,d]. z is the whole normalized MLP output after
    down projection [n,d]. power [n] is the squared norm of the gated
    neurons before inner normalization, including the selected columns.
    activation [n,h] holds their old values. send [d,h] contains their
    original down projection columns. read [d,c] projects the final
    normalized state onto scores. rate [d] mixes the post-normalized z
    and x. All three epsilons must be positive.

    This is an algebraic model, exact over real numbers for those fixed
    operations. It neither simulates host rounding nor accounts for any
    later nonlinear layers. Recheck a stored edit by actual inference.
    The workspace budget covers major tensor storage, excluding caller
    inputs, library scratch space and allocator caches.
    """

    @torch.no_grad()
    def __init__(
        self,
        x,
        z,
        power,
        activation,
        rate,
        read,
        send,
        *,
        inner=1e-6,
        post=1e-6,
        final=1e-6,
        chunk=2048,
        max_bytes=512 * 1024**2,
    ):
        _panel(x, z, rate, post)
        n, d = x.shape
        _require(
            all(
                isinstance(v, torch.Tensor)
                and v.device == x.device
                and v.is_floating_point()
                and finite(v)
                for v in (activation, power, send, read)
            )
            and activation.ndim == 2
            and len(activation) == n
            and power.shape == (n,)
            and power.min() >= 0
            and send.shape == (d, activation.size(1))
            and read.ndim == 2
            and len(read) == d
            and all(_positive(e) for e in (inner, post, final))
            and type(chunk) is int
            and chunk > 0
            and type(max_bytes) is int
            and max_bytes > 0,
            "invalid normalized path",
        )
        h, c = activation.size(1), read.size(1)
        # Build projections in bounded row chunks. Keep no d-wide inputs.
        fixed = 8 * (n * (4 * h + 2 * c + 5) + 3 * d * (1 + c + h) + 4 * h * h + 2 * h * c)
        per = 8 * (10 * d + 6 * (h + c) + 16)
        _require(fixed + per <= max_bytes, "normalized path setup exceeds workspace")
        block = min(chunk, (max_bytes - fixed) // per)
        dtype = torch.double
        self.n, self.h, self.c = n, h, c
        self.max_bytes = max_bytes
        self.device = x.device
        self._state = {}

        def keep(k, t):
            _require(finite(t), "nonfinite path moment")
            self._state[k] = t
            return t

        a, b, p = read.double(), send.double(), rate.double()
        w = p[:, None] * b
        S = keep("spatial", b.T @ b)
        S.diagonal().add_(post)
        keep("residual", w.T @ w)
        keep("mapped", w.T @ a)

        def panel(key, k):
            return keep_empty(key, torch.empty(n, k, dtype=dtype, device=self.device))

        def keep_empty(k, t):
            self._state[k] = t
            return t

        old = panel("old", h)
        div = panel("divisor", 1)
        base = panel("base", c)
        move = panel("move", c)
        beta = panel("beta", 1)
        offset = panel("offset", 1)
        quadratic = panel("quadratic", 1)
        unit = panel("unit", 1)
        direction = panel("direction", h)
        cross = panel("cross", h)
        mass = panel("mass", h)
        for i in range(0, n, block):
            j = slice(i, i + block)
            v = x[j].double() * (1 - p)
            q = z[j].double()
            t = q * p
            a0 = activation[j].double()
            total = power[j].double()[:, None]
            _require(
                (a0.square().sum(1, keepdim=True) <= total * (1 + 1e-5)).all(),
                "selected power exceeds whole MLP power",
            )
            old[j] = a0
            div[j] = (total + inner).sqrt()
            base[j] = v @ a
            move[j] = t @ a
            beta[j] = v.square().sum(1, keepdim=True) + final
            offset[j] = (v * t).sum(1, keepdim=True)
            quadratic[j] = t.square().sum(1, keepdim=True)
            unit[j] = q.square().sum(1, keepdim=True) + post
            direction[j] = q @ b + post * (a0 / div[j])
            cross[j] = v @ w
            mass[j] = t @ w
        _require(all(finite(t) for t in self._state.values()), "nonfinite panel")
        self.bytes = sum(t.numel() * t.element_size() for t in self._state.values())

    @torch.no_grad()
    def _calculate(self, activation, derivative, gate):
        m = self._state
        if activation is None:
            activation = m["old"]
        _require(
            isinstance(activation, torch.Tensor)
            and activation.device == self.device
            and activation.ndim in (2, 3)
            and activation.shape[-2:] == (self.n, self.h)
            and activation.is_floating_point()
            and finite(activation),
            "invalid replacement",
        )
        _require(
            gate is None
            or (
                derivative
                and isinstance(gate, torch.Tensor)
                and gate.device == self.device
                and gate.shape in (activation.shape, (self.n, self.h))
                and gate.is_floating_point()
                and finite(gate)
            ),
            "invalid row multiplier",
        )
        rows = activation.numel() // self.h
        size = self.bytes + 8 * rows * (
            18 * self.h + 8 * self.c + 32 + (8 * self.h * self.c if derivative else 0)
        )
        _require(size <= self.max_bytes, "path trial exceeds workspace, split the candidate batch")
        u = (activation.double() - m["old"]) / m["divisor"]

        def dot(a, b):
            return (a * b).sum(-1, keepdim=True)

        # u=(a_new-a_old)/sqrt(old_power+inner). The new post-norm
        # denominator, rescaled by the ratio of the two inner denominators,
        # is r. This folds the post epsilon into the activation Gram.
        ug = u @ m["spatial"]
        linear = 2 * dot(u, m["direction"])
        square = dot(u, ug)
        r2 = m["unit"] + linear + square
        tol = 128 * torch.finfo(torch.double).eps * (self.h + 1)
        _require(
            (r2 > tol * (m["unit"] + linear.abs() + square.abs())).all(),
            "unstable post normalization",
        )
        r = r2.sqrt()
        q = m["offset"] + dot(u, m["cross"])
        vg = u @ m["residual"]
        move = m["quadratic"] + dot(u, 2 * m["mass"] + vg)
        core = r2 * m["beta"]
        mix = 2 * r * q
        s2 = core + mix + move
        _require(
            (s2 > tol * (core.abs() + mix.abs() + move.abs())).all(), "unstable final normalization"
        )
        scale = s2.rsqrt()
        score = (r * m["base"] + m["move"] + u @ m["mapped"]) * scale
        _require(finite(score), "score overflow")
        if not derivative:
            return score
        dr = (m["direction"] + ug) / r
        ds = ((m["beta"] * r + q) * dr + r * m["cross"] + m["mass"] + vg) / s2
        jac = (m["mapped"].T + m["base"].unsqueeze(-1) * dr.unsqueeze(-2)) * scale.unsqueeze(-1)
        jac -= score.unsqueeze(-1) * ds.unsqueeze(-2)
        jac /= m["divisor"].unsqueeze(-1)
        if gate is not None:
            jac *= gate.double().unsqueeze(-2)
        _require(finite(jac), "derivative overflow")
        return score, jac

    def scores(self, activation=None):
        """Return [n,c], optionally with a leading candidate dimension."""
        return self._calculate(activation, False, None)

    def linearize(self, activation=None, *, gate=None):
        """Return scores and Jacobians [...,n,c,h] at the requested point.

        gate can include a fixed SiLU multiplier or a local gate derivative.
        Use a single Jacobian batch as active_rank.repair(transport=...).
        """
        return self._calculate(activation, True, gate)

    @torch.no_grad()
    def line(self, endpoint, *, start=None):
        """Reduce an activation segment to one shared square root per case.

        The curve keeps every competition and initial score scale. The
        final norm is common to all choices at a given strength. A curve
        describes the supplied activations, not independent re-quantizing
        of the weights at each intermediate point.
        """
        from .curves import Line

        m = self._state
        if start is None:
            start = m["old"]
        _require(
            all(
                isinstance(a, torch.Tensor)
                and a.device == self.device
                and a.shape == (self.n, self.h)
                and a.is_floating_point()
                and finite(a)
                for a in (start, endpoint)
            ),
            "expected two finite activation panels",
        )
        _require(
            self.bytes + 8 * self.n * (20 * self.h + 8 * self.c + 36) <= self.max_bytes,
            "line exceeds workspace",
        )
        u = (start.double() - m["old"]) / m["divisor"]
        v = (endpoint.double() - start.double()) / m["divisor"]

        def dot(a, b):
            return (a * b).sum(-1)

        g = u @ m["spatial"]
        q = m["unit"].flatten() + dot(u, 2 * m["direction"] + g)
        slope = dot(v, m["direction"] + g)
        accel = dot(v, v @ m["spatial"])
        anchor = m["move"] + u @ m["mapped"]
        step = v @ m["mapped"]
        # Initial denominator expressed after multiplying the combined
        # state by the square root of q.
        h = u @ m["residual"]
        d = q * m["beta"].flatten() + 2 * q.sqrt() * (m["offset"].flatten() + dot(u, m["cross"]))
        d += m["quadratic"].flatten() + dot(u, 2 * m["mass"] + h)
        return Line(
            m["base"].clone(), anchor, step, torch.stack([q, slope, accel], dim=1), d.sqrt()
        )
