"""Small, differentiable transmission models for a bank of MLP columns.

All nonlinear normalizations are retained. The host is observed without
the new neurons. A proposed graft has fixed input activations but unknown
outgoing weights in a supplied basis. After setup only the dimension of
that basis, number of receptors, and read directions enter candidate
evaluation. No answer score is an input to the host or compiled graft.
"""

from __future__ import annotations
from dataclasses import dataclass
import math
import torch

from .object_store import require
from .norm_path import NormPath
from .systems import finite


def _matrix(x):
    return isinstance(x, torch.Tensor) and x.ndim == 2 and x.is_floating_point() and finite(x)


def _positive(x):
    return type(x) in (int, float) and math.isfinite(x) and x > 0


def _dot(x, y):
    return (x * y).sum(dim=-1, keepdim=True)


class Transmission:
    """Cache exact real-arithmetic moments for *outgoing* weight trials.

    Supply the old normalized MLP output z, old channel power, and
    prospective gate-times-up features f. The actual outgoing matrix has
    shape [width,features] and equals basis @ coefficients. The coefficients
    do not change activation power. The original, unmodified score differs
    slightly from that of a zero matrix if post epsilon is nonzero.

    Exact host precision is not assumed. Always recheck rounded matrices
    on the host with the full readout, without masks or supplied responses.
    """

    @torch.inference_mode(False)
    @torch.no_grad()
    def __init__(
        self,
        x,
        z,
        power,
        features,
        rate,
        read,
        basis,
        *,
        inner=1.0e-6,
        post=1.0e-6,
        final=1.0e-6,
        chunk=1024,
        max_bytes=512 * 1024**2,
    ):
        require(
            _matrix(x)
            and _matrix(features)
            and len(features) == len(x)
            and features.device == x.device
            and _matrix(basis)
            and basis.size(0) == x.size(1)
            and basis.device == x.device
            and type(max_bytes) is int
            and max_bytes > 0,
            "bad channel signals or transmission basis",
        )
        n, h = features.shape
        d, k = basis.shape
        overhead = 8 * (k * d + 3 * n * h + 8 * n * k + 12 * n + 4 * k * k)
        require(max_bytes > overhead, "transmission over setup budget")
        reader = NormPath(
            x,
            z,
            power,
            x.new_zeros(n, k),
            rate,
            read,
            basis,
            inner=inner,
            post=post,
            final=final,
            chunk=chunk,
            max_bytes=max_bytes - overhead,
        )
        m = self._m = reader._state
        self.baseline = reader.scores()
        self.basis = basis.detach().double().clone()
        self.shape = k, h
        self.device = x.device
        self.f = features.detach().double() / m["divisor"]
        self.norm2 = m["unit"] - post
        self.gram = m["spatial"].clone()
        self.gram.diagonal().sub_(post)
        # Only the new receptor activity enters the shared MLP denominator.
        self.constant = m["unit"] + post * _dot(self.f, self.f)
        self.bytes = reader.bytes + 8 * (n * reader.c + k * d + n * h + 2 * n + k * k)
        self.limit = max_bytes
        self.row_size = 8 * (10 * k + 5 * reader.c + 25)
        require(
            finite(self.f) and finite(self.constant) and finite(self.gram),
            "non-finite transmission cache",
        )

    def _check(self, c, *, grad=False):
        k, h = self.shape
        require(
            isinstance(c, torch.Tensor)
            and c.ndim in (2, 3)
            and c.shape[-2:] == (k, h)
            and c.device == self.device
            and c.is_floating_point()
            and finite(c),
            "wrong basis coefficients",
        )
        need = self.row_size * len(self.f) * (1 if c.ndim == 2 else len(c))
        if grad:
            need *= 4
        require(self.bytes + need <= self.limit, "transmission trial over budget")
        return c.double()

    def columns(self, c):
        """Expand once, after selection. Shape [width,features] or a batch."""
        c = self._check(c)
        require(
            self.bytes + 8 * self.basis.size(0) * c.numel() // self.shape[0] <= self.limit,
            "transmission output over budget",
        )
        out = self.basis @ c
        require(finite(out), "bad transmitted columns")
        return out

    def _evaluate(self, c, *, validate):
        m = self._m
        u = self.f @ c.transpose(-1, -2)
        raw = _dot(u, u @ self.gram)
        cross = 2 * _dot(u, m["direction"])
        r2 = self.constant + cross + raw
        tol = 128 * torch.finfo(torch.double).eps * (self.shape[0] + 1)
        if validate:
            require(
                (r2 > tol * (self.constant + cross.abs() + raw.abs())).all(),
                "unstable first normalization",
            )
        r = r2.sqrt()
        a = r2 * m["beta"]
        b = 2 * r * (m["offset"] + _dot(u, m["cross"]))
        d = m["quadratic"] + _dot(u, 2 * m["mass"] + u @ m["residual"])
        t = a + b + d
        if validate:
            require(
                (t > tol * (a.abs() + b.abs() + d.abs())).all(), "unstable second normalization"
            )
        scores = (r * m["base"] + m["move"] + u @ m["mapped"]) * t.rsqrt()
        if validate:
            require(finite(scores), "transmission overflow")
        return scores, raw

    def scores(self, c):
        """Scores at candidate coefficients. Supports autograd by design."""
        coeff = self._check(c, grad=c.requires_grad if isinstance(c, torch.Tensor) else False)
        return self._evaluate(coeff, validate=True)[0]

    def movement(self, c):
        """Local RMS and peak pre-normalization drive relative to old branch.

        This is the relative norm of the additive vector in the old
        denominator, before the shared post-update normalization. It is
        not the relative residual change, a total drift budget or a guarantee.
        """
        a = self._check(c)
        require((self.norm2 > 1.0e-20).all(), "no old branch energy")
        _, amount = self._evaluate(a, validate=True)
        return (amount / self.norm2).clamp_min(0.0).sqrt().squeeze(-1)


@dataclass(frozen=True)
class Candidate:
    coefficients: torch.Tensor | None
    report: dict


def _losses(y, target):
    a = y.masked_fill(~target, -torch.inf).amax(-1)
    b = y.masked_fill(target, -torch.inf).amax(-1)
    return a - b


@torch.inference_mode(False)
@torch.enable_grad()
def fit(
    path,
    target,
    *,
    margin=1.0,
    initial=None,
    offset=None,
    rivals=None,
    steps=180,
    step=0.5,
    clearance=0.1,
    cap=128.0,
    cost=0.01,
    peak=0.1,
):
    """Seek a small transmission satisfying every observed comparison.

    target marks one or more acceptable responses per row. offset
    calibrates the modeled directions to observed score units. rivals
    optionally appends constant nuisance scores that are never accepted.
    Frozen rivals remain an approximation. Recheck the entire readout.
    The clipped optimizer is a search and never certifies infeasibility.
    Returns no deployable coefficients when no tested step cleared the
    required margins. cap is a per-receptor *coefficient* norm limit,
    so orthonormal bases make it a column L2 limit as well.
    """
    require(
        isinstance(path, Transmission)
        and isinstance(target, torch.Tensor)
        and target.device == path.device
        and target.dtype == torch.bool
        and target.shape == path.baseline.shape
        and target.any(1).all()
        and type(steps) is int
        and 1 <= steps <= 100000
        and all(_positive(a) for a in (step, cap, clearance, cost, peak)),
        "invalid fitted transmission",
    )
    require((path.norm2 > 1.0e-20).all(), "fit needs nonzero base power")
    target = target.clone()
    if rivals is not None:
        require(
            _matrix(rivals)
            and len(rivals) == len(target)
            and rivals.device == path.device
            and rivals.numel() * 64 + path.bytes <= path.limit,
            "bad rivals",
        )
        rivals = rivals.detach().double().clone()
        target = torch.cat([target, torch.zeros_like(rivals, dtype=torch.bool)], -1)
    else:
        require((~target).any(1).all(), "no competing output")
    require(
        offset is None
        or (
            _matrix(offset) and offset.device == path.device and offset.shape == path.baseline.shape
        ),
        "bad score correction",
    )
    fix = offset.detach().double().clone() if offset is not None else 0.0
    if _positive(margin):
        requested = path.baseline.new_full((len(target),), margin)
    else:
        require(
            isinstance(margin, torch.Tensor)
            and margin.device == path.device
            and margin.shape == (len(target),)
            and margin.is_floating_point()
            and finite(margin)
            and margin.min() > 0,
            "provide strictly positive margins",
        )
        requested = margin.detach().double().clone()
    require(
        initial is None or (_matrix(initial) and initial.shape == path.shape),
        "wrong initial coefficients",
    )
    seed = initial if initial is not None else path.baseline.new_zeros(path.shape)
    z = path._check(seed, grad=True).detach().clone()
    require(z.norm(dim=0).max() <= cap, "seed exceeds cap")
    fast = torch.zeros_like(z)
    slow = fast.clone()
    chosen = None
    trace = []
    best = None
    for i in range(steps + 1):
        c = z.requires_grad_(True)
        y, d = path._evaluate(c, validate=False)
        y = y + fix
        if rivals is not None:
            y = torch.cat([y, rivals], -1)
        gap = _losses(y, target)
        violations = (requested - gap).detach()
        cost2 = d / path.norm2
        move = cost2.mean()
        top = cost2.amax()
        deficit = (requested + clearance - gap).clamp_min(0.0)
        energy = deficit.square()
        # Reaching one last hard case should not depend on the size of
        # the panel. After feasibility, reduce movement while preserving it.
        loss = energy.mean() + peak * energy.amax() + cost * (move + 0.025 * top)
        require(torch.isfinite(loss), "unstable coefficient step")
        missed = int((violations > 0).sum())
        worst = float(violations.max())
        penalty = float((move + 0.025 * top).detach())
        key = (missed != 0, max(0.0, worst), missed, penalty)
        if best is None or key < best:
            chosen = z.detach().clone()
            best = key
            mark = dict(
                step=i,
                missing=missed,
                shortfall=worst,
                minimum=float(gap.detach().min()),
                rms=math.sqrt(max(0.0, float(move.detach()))),
                peak=math.sqrt(max(0.0, float(top.detach()))),
                maximum=float(chosen.norm(dim=0).max()),
            )
            trace.append(mark)
        if i == steps:
            break
        gradient = torch.autograd.grad(loss, c)[0]
        require(finite(gradient), "unstable transmission gradient")
        with torch.no_grad():
            fast.mul_(0.88).add_(gradient, alpha=0.12)
            slow.mul_(0.99).addcmul_(gradient, gradient, value=0.01)
            rate = step * (0.1 + 0.9 * math.cos(0.5 * math.pi * i / steps) ** 2)
            rate *= math.sqrt(1.0 - 0.99 ** (i + 1)) / (1.0 - 0.88 ** (i + 1))
            z = z - rate * fast / (slow.sqrt() + 1.0e-10)
            z = z * (cap / z.norm(dim=0, keepdim=True).clamp_min(cap))
    y = path.scores(chosen) + fix
    if rivals is not None:
        y = torch.cat([y, rivals], -1)
    hit = (_losses(y, target) >= requested).all()
    valid = bool(hit) and float(chosen.norm(dim=0).max()) <= cap * (1.0 + 1.0e-12)
    return Candidate(
        chosen if valid else None,
        dict(
            status="feasible" if valid else "unresolved",
            selected=trace[-1],
            trace=trace,
            steps=steps,
            step=step,
            clearance=clearance,
            cap=cap,
            cost=cost,
            peak=peak,
            constant_rivals=rivals is not None,
        ),
    )
