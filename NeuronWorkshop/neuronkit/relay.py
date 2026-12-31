"""Local inverse for transferring learned signals through a normalized residual.

Let F(x,z)=norm(x+r*(norm(z)-x)), norm(u)=u/sqrt(dot(u,u)+eps).
Estimate a static set of outgoing columns O so the mean first derivative of
F(x, z+v@O.T) @ read with respect to v is the identity. Optional extra
directions should have zero mean first derivative. This solves for real
weights. A caller must test finite steps after storage, including side effects.
"""

from __future__ import annotations
from dataclasses import dataclass
import math
import torch
from .graft import _require
from .systems import finite


def _panel(x, z, rate, eps):
    _require(
        all(
            isinstance(t, torch.Tensor)
            and t.device == x.device
            and t.is_floating_point()
            and finite(t)
            for t in (x, z, rate)
        )
        and x.ndim == 2
        and z.shape == x.shape
        and rate.shape == (x.size(1),)
        and type(eps) in (int, float)
        and math.isfinite(eps)
        and eps >= 0,
        "invalid residual panel",
    )


def _unit(x, eps):
    div = torch.rsqrt(x.square().sum(1, keepdim=True) + eps)
    return x * div, div


def normalized(x, z, rate, *, eps=1e-6):
    """Reference smooth update. Does not simulate quantization."""
    _panel(x, z, rate, eps)
    u, _ = _unit(z, eps)
    h, _ = _unit(x + rate * (u - x), eps)
    _require(finite(h), "undefined normalized state")
    return h


@dataclass(frozen=True)
class Relay:
    weight: torch.Tensor
    mean_gradient: torch.Tensor
    sensitivity: torch.Tensor
    singular_values: torch.Tensor
    residual: float


def _back(v, unit, scale):
    # v can be broadcast over the sample axis. eps is already in unit.
    return (v - unit[:, :, None] * (v * unit[:, :, None]).sum(1, keepdim=True)) * scale[:, :, None]


@torch.no_grad()
def relay(
    x, z, rate, read, *, quiet=None, eps=1e-6, rcond=1e-7, chunk=128, max_bytes=512 * 1024**2
):
    """Least-norm outgoing columns in the identifiable subspace.

    x is [samples,width], z is the same shape BEFORE post-update normalization,
    rate is [width]. read and optional quiet have shape [width,directions].
    Uses float64 and blocks samples to avoid [samples,width,width] Jacobians.
    The byte limit bounds explicit batch derivative work, excluding library
    workspace, the input, thin matrix decompositions and returned tensors.
    Throws when the specified directions cannot be independently controlled.
    """
    _panel(x, z, rate, eps)
    _require(
        all(
            isinstance(v, torch.Tensor)
            and v.is_floating_point()
            and finite(v)
            and v.device == x.device
            and v.ndim == 2
            and len(v) == x.size(1)
            for v in (read, quiet)
            if v is not None
        )
        and read is not None
        and type(chunk) is int
        and chunk > 0
        and type(max_bytes) is int
        and max_bytes > 0
        and type(rcond) in (float, int)
        and 0 < rcond < 1,
        "invalid directions or budget",
    )
    r = read.shape[1]
    k = r + (0 if quiet is None else quiet.shape[1])
    width = x.shape[1]
    per = 8 * width * (12 * k + 16)
    _require(k <= width and max_bytes >= per, "too many directions or insufficient budget")
    chunk = min(chunk, max_bytes // per)
    a = read.double() if quiet is None else torch.cat([read.double(), quiet.double()], 1)
    p = rate.double()
    total = torch.zeros_like(a)
    for i in range(0, len(z), chunk):
        xs = x[i : i + chunk].double()
        b, r0 = _unit(z[i : i + chunk].double(), eps)
        h, r1 = _unit(xs + p * (b - xs), eps)
        v = _back(a[None], h, r1) * p[None, :, None]
        total.add_(_back(v, b, r0).sum(0))
    mean = total / len(z)
    length = mean.norm(dim=0)
    _require(finite(length) and bool((length > 0).all()), "unidentifiable residual direction")
    u, d, vh = torch.linalg.svd(mean / length, full_matrices=False)
    _require(float(d[-1]) > rcond * float(d[0]), "nearly dependent residual directions")
    weight = (u / d) @ vh[:, :r] / length[:r]
    sensitivity = mean.T @ weight
    expected = torch.eye(k, r, dtype=a.dtype, device=a.device)
    _require(finite(weight) and finite(sensitivity), "nonfinite inverse")
    return Relay(weight, mean, sensitivity, d, float((sensitivity - expected).abs().max()))


@torch.no_grad()
def transport(
    x,
    z,
    rate,
    read,
    send,
    *,
    power=None,
    activation=None,
    gate=None,
    eps=1e-6,
    mid_eps=1e-6,
    chunk=1024,
    max_bytes=512 * 1024**2,
):
    """Per-example Jacobian through two unit norms and an optional MLP norm.

    Both send and read have width as their first axis. The result has
    shape [cases,outputs,channels] for active_rank.repair(transport=...).
    By default each column of send perturbs z directly. For an internal
    neuron supply power [cases], the sum of squares across ALL channels
    before the MLP norm, including the proposed channels, and activation
    [cases,channels], their current values before that norm (default zero).
    In this mode z is the result of applying the whole output projection
    AFTER the MLP norm. send contains the affected columns of that matrix.
    Optional gate [cases,channels] multiplies the derivative, e.g. by a
    fixed SiLU drive times up-row scales. No detach or graph reconstruction
    is required at inference. This calculation assumes smooth arithmetic.

    Each normalization subtracts a rank-one term. Applying these terms
    between the thin matrices avoids both [width,width] Jacobians and
    [cases,width,outputs] full gradients. Workspace covers large explicit
    tensors and the result, excluding inputs and backend scratch storage.
    """
    _panel(x, z, rate, eps)
    n, d = x.shape
    _require(
        all(
            isinstance(a, torch.Tensor)
            and a.is_floating_point()
            and finite(a)
            and a.ndim == 2
            and a.size(0) == d
            and a.device == x.device
            for a in (read, send)
        )
        and type(mid_eps) in (int, float)
        and math.isfinite(mid_eps)
        and mid_eps >= 0
        and all(type(v) is int and v > 0 for v in (chunk, max_bytes)),
        "invalid skinny maps or budget",
    )
    c, h = read.size(1), send.size(1)
    _require(
        all(
            v is None
            or (
                isinstance(v, torch.Tensor)
                and v.is_floating_point()
                and finite(v)
                and v.device == x.device
                and v.shape == shape
            )
            for v, shape in ((power, (n,)), (activation, (n, h)), (gate, (n, h)))
        )
        and (activation is None or power is not None)
        and (power is None or power.min() >= 0),
        "invalid normalized activation data",
    )
    fixed = 8 * (n * c * h + 4 * d * (c + h + 1) + 2 * c * h)
    per = 8 * (10 * d + 12 * (c + h) + 8 * c * h + 30)
    _require(fixed + per <= max_bytes, "transport exceeds workspace")
    chunk = min(chunk, (max_bytes - fixed) // per)
    a = read.double()
    b = send.double()
    p = rate.double()
    left = a * p[:, None]
    direct = left.T @ b
    out = x.new_empty(n, c, h, dtype=torch.double)
    for i in range(0, n, chunk):
        sl = slice(i, i + chunk)
        t = x[sl].double()
        u, s = _unit(z[sl].double(), eps)
        v, r = _unit(t + p * (u - t), eps)
        av = v @ a
        ub = u @ b
        # read.T (I-vv.T) diag(rate) (I-uu.T) send
        correction = u @ left - av * ((u * v * p).sum(1, keepdim=True))
        j = (
            direct[None]
            - av[:, :, None] * ((v * p) @ b)[:, None, :]
            - correction[:, :, None] * ub[:, None, :]
        )
        j *= (s * r)[:, :, None]
        if power is not None:
            total = power[sl].double()[:, None]
            _require((total + mid_eps > 0).all(), "undefined hidden norm")
            beta = torch.rsqrt(total + mid_eps)
            j *= beta[:, :, None]
            if activation is not None:
                q = activation[sl].double()
                _require(
                    (q.square().sum(1, keepdim=True) <= total * (1 + 1.0e-5)).all(),
                    "activation exceeds total power",
                )
                # dF/dz @ z = r * eps * s**2 * (I-vv.T) diag(rate) u
                term = correction * (r * eps * s.square())
                j -= term[:, :, None] * (q * beta.square())[:, None, :]
        if gate is not None:
            j *= gate[sl].double()[:, None, :]
        out[sl] = j
    _require(finite(out), "nonfinite residual Jacobian")
    return out
