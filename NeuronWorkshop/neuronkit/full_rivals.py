"""Vocabulary-wide comparisons of competing hypothetical output paths.

A widened, unit-normalized MLP can be written as a mixture of three
vectors. Cache the two per-position vectors and each candidate column
separately. Only the scalar coefficients depend on the joint assignment.
A readout tile can score every assignment with 2N+K wide projections
instead of N*K, with shared reductions and bounded storage.

Compare on a real decoder afterwards. History, future activations, finite
precision reductions, and nonlinear steps outside the supplied model are
not included. Correct historical answers must be measured separately.
"""

from __future__ import annotations
from dataclasses import dataclass
import math
import torch

from .object_store import require
from .systems import finite


def _float(x):
    return isinstance(x, torch.Tensor) and x.is_floating_point() and x.numel() and finite(x)


def _positive(value):
    return type(value) in (float, int) and math.isfinite(value) and value > 0


@dataclass(frozen=True)
class Verdict:
    target: torch.Tensor
    highest: torch.Tensor
    rival: torch.Tensor
    margin: torch.Tensor
    trials: int
    budget: int

    def describe(self, threshold=0.0):
        require(type(threshold) in (float, int) and math.isfinite(threshold), "bad alert level")
        return dict(
            choices=list(self.margin.shape),
            comparisons=self.trials,
            smallest=float(self.margin.min()),
            ties=int((self.margin == 0).sum()),
            failures=int((self.margin < 0.0).sum()),
            warnings=int((self.margin <= threshold).sum()),
            budget=self.budget,
        )


@dataclass(frozen=True)
class Blend:
    first: torch.Tensor
    second: torch.Tensor
    columns: torch.Tensor
    scale: torch.Tensor
    offset: torch.Tensor | None = None

    def _inspect(self):
        a, b, c, h, p = self.first, self.second, self.columns, self.scale, self.offset
        require(
            all(_float(v) for v in (a, b, c, h))
            and a.ndim == b.ndim == c.ndim == 2
            and a.shape == b.shape
            and a.size(1) == c.size(1)
            and h.shape == (len(a), len(c), 3)
            and a.dtype in (torch.float64, torch.float32)
            and all(v.dtype == a.dtype and v.device == a.device for v in (b, c, h))
            and (
                p is None
                or (
                    _float(p) and p.shape == a.shape and p.dtype == a.dtype and p.device == a.device
                )
            ),
            "unaligned or nonfinite response factors",
        )
        return len(a), len(c), a.size(1)

    def dense(self, *, max_bytes=256 * 1024**2):
        """Reconstruct the complete response panel. Only for small controls."""
        n, k, d = self._inspect()
        require(
            type(max_bytes) is int and max_bytes >= 4 * self.first.element_size() * n * k * d,
            "dense panel exceeds budget",
        )
        with torch.autocast(self.first.device.type, enabled=False):
            a, b, c = [v.unsqueeze(-1) for v in self.scale.unbind(-1)]
            response = a * self.first[:, None] + b * self.second[:, None] + c * self.columns
            if self.offset is not None:
                response.add_(self.offset[:, None])
            require(finite(response), "dense reconstruction overflow")
            return response

    @torch.no_grad()
    def compare(
        self,
        weight,
        target,
        *,
        gain=None,
        chunk=4096,
        rows=64,
        max_bytes=512 * 1024**2,
        multiply=None,
        progress=None,
    ):
        """Find the strongest rival over all words. One required ID per column.

        Choice of multiply dtype affects wide products, not stored factors.
        Set it to the desired half precision only for approximate screening.
        Ties return the first rival in vocabulary order. If supplied,
        progress(completed_words, total_words) is called once per head tile.
        """
        n, k, d = self._inspect()
        r = self.first
        require(
            isinstance(weight, torch.Tensor)
            and weight.ndim == 2
            and weight.size(1) == d
            and len(weight) > 1
            and weight.is_floating_point()
            and weight.device == r.device
            and isinstance(target, torch.Tensor)
            and target.shape == (k,)
            and target.dtype == torch.long
            and target.device == r.device
            and target.min() >= 0
            and target.max() < len(weight)
            and all(type(v) is int and v > 0 for v in (chunk, rows, max_bytes))
            and (progress is None or callable(progress)),
            "bad readout or control geometry",
        )
        v = len(weight)
        require(
            gain is None or (_float(gain) and gain.shape == (v,) and gain.device == r.device),
            "bad readout scale",
        )
        mult = r.dtype if multiply is None else multiply
        require(
            mult in (torch.float64, torch.float32, torch.float16, torch.bfloat16),
            "bad product precision",
        )
        m, l = min(rows, n), min(chunk, v)
        # Calculation workspace, excluding supplied factors and backend scratch.
        used = 8 * (
            2 * l * d
            + 6 * m * k * l
            + 12 * m * l
            + 4 * k * l
            + 5 * m * d
            + 2 * k * d
            + 10 * n * k
            + 10 * k
        )
        require(used <= max_bytes, "readout tile exceeds budget")
        high = r.new_full((n, k), -torch.inf)
        want = high.clone()
        who = target.new_zeros((n, k))
        # Keep a compact sentinel. Inactive and nonwinning words still
        # have to be finite, even for a reduced precision projection.
        valid = torch.ones((), device=r.device, dtype=torch.bool)
        local = torch.arange(k, device=r.device)
        with torch.autocast(r.device.type, enabled=False):
            for start in range(0, v, chunk):
                end = min(start + chunk, v)
                tile = weight[start:end].to(mult)
                gains = None if gain is None else gain[start:end].to(r.dtype)

                def project(x):
                    z = (x.to(mult) @ tile.T).to(r.dtype)
                    return z if gains is None else z * gains

                c = project(self.columns)
                choice = (target >= start) & (target < end)
                j = (target - start).clamp(0, end - start - 1)
                for top in range(0, n, rows):
                    s = slice(top, top + rows)
                    a = project(self.first[s])
                    b = project(self.second[s])
                    x, y, z = self.scale[s].split(1, -1)
                    raw = torch.addcmul(x * a[:, None, :], y, b[:, None, :])
                    raw.addcmul_(z, c[None, :, :])
                    if self.offset is not None:
                        raw.add_(project(self.offset[s])[:, None, :])
                    # Two reductions avoid materializing isfinite over all
                    # vocabulary entries and catch both signed infinities.
                    lo, hi = torch.aminmax(raw)
                    valid.logical_and_(torch.isfinite(lo) & torch.isfinite(hi))
                    selected = raw[:, local, j]
                    want[s] = torch.where(choice, selected, want[s])
                    raw[:, local, j] = torch.where(choice, -torch.inf, selected)
                    best, idx = raw.max(2)
                    better = best > high[s]
                    who[s] = torch.where(better, idx + start, who[s])
                    high[s] = torch.maximum(best, high[s])
                    del raw
                if progress is not None:
                    progress(end, v)
        delta = want - high
        require(valid and finite(delta), "readout overflow, increase precision")
        return Verdict(want, high, who, delta, n * k * (v - 1), used)


@torch.no_grad()
def response(
    x,
    z,
    power,
    drive,
    rate,
    columns,
    *,
    native=None,
    inner=1.0e-6,
    post=1.0e-6,
    final=1.0e-6,
    precision=torch.float64,
    rows=512,
    max_bytes=1024**3,
):
    """Prepare joint trials with one extra active feature per hypothesis.

    x is the original residual, z is the old MLP output before its second
    normalization, power is the old full bank's sum of squared activations.
    drive is [positions] for a shared drive or [positions,choices].
    columns is [width,choices]. rate is the blend of the post-normalized
    branch into the residual. native, if supplied, adds a fixed correction
    for baseline projection mismatch, before the readout.
    """
    require(
        _float(x)
        and x.ndim == 2
        and all(_float(v) and v.device == x.device for v in (z, power, drive, rate, columns))
        and z.shape == x.shape
        and columns.ndim == 2
        and power.shape == (len(x),)
        and (power >= 0).all()
        and drive.shape in ((len(x),), (len(x), columns.size(1)))
        and rate.shape == (x.size(1),)
        and columns.size(0) == x.size(1)
        and (
            native is None
            or (_float(native) and native.shape == x.shape and native.device == x.device)
        )
        and type(rows) is int
        and rows > 0
        and all(_positive(q) for q in (inner, post, final))
        and type(max_bytes) is int
        and precision in (torch.float32, torch.float64),
        "bad response setup",
    )
    n, d = x.shape
    k = columns.size(1)
    estimate = 8 * (
        (2 + int(native is not None)) * n * d
        + 4 * n * k
        + 3 * d * k
        + min(n, rows) * (14 * d + 32 * k + 22)
    )
    require(estimate <= max_bytes, "response preparation exceeds budget")
    a = x.new_empty(x.shape, dtype=precision)
    b = torch.empty_like(a)
    offset = None if native is None else torch.empty_like(a)
    factors = a.new_empty(n, k, 3)
    with torch.autocast(x.device.type, enabled=False):
        p = rate.to(precision)
        delta = columns.T.to(precision).contiguous()
        c = delta * p

        def snorm(t):
            return t.square().sum(-1, keepdim=True)

        for top in range(0, n, rows):
            s = slice(top, top + rows)
            q = z[s].to(precision)
            old = power[s].to(precision)[:, None] + inner
            a[s] = x[s].to(precision) * (1.0 - p)
            b[s] = q * p
            v = drive[s].to(precision).reshape(len(q), -1) * old.rsqrt()
            extra = v.square() * (snorm(delta).T + post)
            cross = 2.0 * v * (q @ delta.T)
            norm = snorm(q) + post
            energy = norm + extra + cross
            # Penalize cancellation by rejecting uncertain near-zero paths.
            tol = 64 * torch.finfo(precision).eps
            require(
                (energy > tol * (norm + extra + cross.abs())).all(),
                "unstable channel normalization",
            )
            g = energy.rsqrt()
            h = g * v
            one = snorm(a[s]) + final
            two = snorm(b[s]) * g.square() + snorm(c).T * h.square()
            three = 2.0 * (
                g * (a[s] * b[s]).sum(-1, keepdim=True) + h * (a[s] @ c.T) + g * h * (b[s] @ c.T)
            )
            total = one + two + three
            require(
                (total > tol * (one + two + three.abs())).all(), "unstable residual normalization"
            )
            scale = total.rsqrt()
            factors[s] = torch.stack([scale, scale * g, scale * h], -1)
            if offset is not None:
                before = a[s] + b[s] * norm.rsqrt()
                offset[s] = native[s].to(precision) - before * (snorm(before) + final).rsqrt()
    out = Blend(a, b, c, factors, offset)
    out._inspect()
    return out
