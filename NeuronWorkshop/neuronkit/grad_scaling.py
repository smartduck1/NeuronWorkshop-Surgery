"""Check a suffix derivative at more than one power-of-two loss scale."""

from __future__ import annotations
from dataclasses import dataclass
import math
import torch
from .systems import finite
from .object_store import require


@dataclass(frozen=True)
class Audit:
    scale: torch.Tensor
    witness: torch.Tensor
    relative: torch.Tensor
    absolute: torch.Tensor
    silent: torch.Tensor
    overflow: torch.Tensor
    backward_calls: int


def _ok(value):
    return type(value) in (int, float) and math.isfinite(value)


def certify(y, raw, scales, rtol, atol, *, max_bytes):
    """Compute VJPs for independent rows of y by differentiating each column.

    Keep each row's first finite result after undoing its scale. Check it
    against a second finite result. Disagreement and missing evidence both
    fail closed. A finite *zero* can be an underflow, so report all zeros
    explicitly. Try a greater starting scale if you suspect a small signal.
    This reuses and retains the computation graph until references expire.
    """
    require(
        isinstance(y, torch.Tensor)
        and y.is_floating_point()
        and y.requires_grad
        and y.ndim == 2
        and finite(y)
        and isinstance(raw, torch.Tensor)
        and raw.is_floating_point()
        and raw.requires_grad
        and raw.ndim >= 2
        and len(y) == len(raw)
        and raw.device == y.device
        and finite(raw)
        and isinstance(scales, (list, tuple))
        and 2 <= len(scales) <= 32
        and all(_ok(s) and 2.0**-24 <= s <= 32768 and math.frexp(s)[0] == 0.5 for s in scales)
        and all(a > b for a, b in zip(scales, scales[1:]))
        and _ok(rtol)
        and 0.0 <= rtol < 1.0
        and _ok(atol)
        and atol >= 0.0,
        "invalid suffix, tolerance or scaling ladder",
    )
    n, m = y.shape
    require(
        type(max_bytes) is int and max_bytes >= 8 * ((m + 14) * raw.numel() + 16 * n * m + 26 * n),
        "backward audit exceeds workspace budget",
    )
    dtype = torch.float64 if raw.dtype == torch.float64 else torch.float32
    dev = raw.device
    out = torch.zeros((n, m, *raw.shape[1:]), device=dev, dtype=dtype)
    scale = torch.zeros_like(y, dtype=torch.float64)
    witness = torch.zeros_like(scale)
    rel = torch.zeros_like(scale)
    gap = torch.zeros_like(scale)
    silent = torch.zeros_like(scale, dtype=torch.bool)
    faults = torch.zeros_like(scale, dtype=torch.long)
    calls = 0
    for i in range(m):
        ref = out[:, i]
        selected = scale[:, i]
        test = witness[:, i]
        for f in scales:
            # The forward scores themselves are never multiplied or rounded.
            fresh = (
                torch.autograd.grad(
                    y[:, i], raw, grad_outputs=torch.full_like(y[:, i], f), retain_graph=True
                )[0]
                .detach()
                .to(dtype)
                / f
            )
            calls += 1
            live = test == 0.0
            ok = torch.isfinite(fresh).flatten(1).all(1)
            faults[:, i] += (live & ~ok).long()
            first = live & ok & (selected == 0.0)
            check = live & ok & ~first
            ref[first] = fresh[first]
            selected[first] = f
            if bool(check.any()):
                a = ref[check].flatten(1).double()
                b = fresh[check].flatten(1).double()
                err = (a - b).norm(dim=1)
                base = torch.maximum(a.norm(dim=1), b.norm(dim=1))
                require(
                    finite(err) and finite(base) and bool((err <= atol + rtol * base).all()),
                    "inconsistent scaled derivatives",
                )
                rel[check, i] = err / torch.where(base > 0.0, base, torch.ones_like(base))
                gap[check, i] = err
                silent[check, i] = (a == 0.0).all(1)
                test[check] = f
            if bool((test != 0.0).all()):
                break
        require(bool((test != 0.0).all()), "no second finite derivative scale")
    require(finite(out) and finite(rel) and finite(gap), "invalid verified derivative")
    return out, Audit(scale, witness, rel, gap, silent, faults, calls)
