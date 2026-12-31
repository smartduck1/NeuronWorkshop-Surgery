"""Separate a blocked gate from the upstream value it scales.

For selected channels of a SiLU(gate * sg) * (up * su) projection,
fit the gate on protected contexts first. Then recompute the real
stored gate's gain to plan the value weights. An almost closed gate
can make a small required downstream change look extremely expensive.
There is no runtime router. The output is two ordinary weight tensors.
"""

from __future__ import annotations
from dataclasses import dataclass
import torch
from torch.nn.functional import silu
from .graft import _require
from .coupled import Coupled, Proposal
from .splitting import split_fit
from .systems import finite


def _ok(t):
    return isinstance(t, torch.Tensor) and t.is_floating_point() and finite(t)


def _scale(t, w):
    z = torch.as_tensor(t, dtype=torch.float64, device=w.device)
    _require(z.shape in ((), (len(w),)) and finite(z), "invalid scale")
    return z.expand(len(w))


def _access(x, g, u, which):
    _require(
        _ok(x)
        and _ok(g)
        and _ok(u)
        and x.ndim == g.ndim == 2
        and g.shape == u.shape
        and g.size(1) == x.size(1)
        and isinstance(which, torch.Tensor)
        and which.dtype == torch.long
        and which.shape == (len(x),)
        and which.min() >= 0
        and which.max() < len(g)
        and x.device == g.device == u.device == which.device,
        "invalid gated projection",
    )


@dataclass(frozen=True)
class Factorization:
    gate: Proposal | None
    value: Proposal | None
    report: dict

    def change(self, model, gate_name, value_name):
        """Build one atomic Ledger edit, omitting any unchanged parameter."""
        _require(
            self.gate is not None
            and self.value is not None
            and self.gate.weight is not None
            and self.value.weight is not None
            and gate_name != value_name,
            "incomplete gated edit",
        )
        edits = {}
        for item, name in ((self.gate, gate_name), (self.value, value_name)):
            if not torch.equal(item.weight, item.original):
                edits.update(item.change(model, name))
            else:
                p = model.get_parameter(name)
                _require(
                    p.dtype == item.original.dtype
                    and p.device == item.original.device
                    and torch.equal(p, item.original),
                    "unchanged factor drifted",
                )
        _require(edits, "empty factorization")
        return edits


@torch.no_grad()
def measure(inputs, gate, up, which, *, scale_gate=1.0, scale_up=1.0, max_bytes=512 * 1024**2):
    """Return per-case gain and the observed linear drive, in float64."""
    _access(inputs, gate, up, which)
    sg, su = _scale(scale_gate, gate), _scale(scale_up, up)
    system = Coupled.columns(
        inputs, len(gate), borrowed=not inputs.is_inference(), max_bytes=max_bytes
    )
    idx = torch.arange(len(which), device=which.device), which
    gain = silu(system.project(gate)[idx] * sg[which]) * su[which]
    out = gain * system.project(up)[idx]
    _require(finite(gain) and finite(out), "nonfinite activation")
    return gain, out


@torch.no_grad()
def refactor(
    inputs,
    gate,
    up,
    which,
    lower,
    upper,
    *,
    contexts,
    gate_low,
    gate_high,
    scale_gate=1.0,
    scale_up=1.0,
    gate_options=None,
    value_options=None,
    max_bytes=512 * 1024**2,
):
    """Fit two factors separately with every hard constraint checked.

    inputs [n,width] and which [n] choose the observed channel in each
    calibration case. Projected-drive bounds are one per case. The gate
    sees a separate context panel, e.g. inputs followed by every unrelated
    guard token. gate_low/high are on raw linear output [m,channels].
    Include constraints on *other* channels there too. Changes in those
    channels and downstream nonlinearities require full model verification.
    Options pass through to split_fit. The budget applies to each solve.
    """
    _access(inputs, gate, up, which)
    _require(
        _ok(contexts)
        and contexts.ndim == 2
        and contexts.size(1) == inputs.size(1)
        and contexts.device == inputs.device,
        "wrong gate contexts",
    )
    scale_gate = _scale(scale_gate, gate)
    scale_up = _scale(scale_up, up)
    before, _ = measure(
        inputs, gate, up, which, scale_gate=scale_gate, scale_up=scale_up, max_bytes=max_bytes
    )
    gates = Coupled.columns(
        contexts, len(gate), borrowed=not contexts.is_inference(), max_bytes=max_bytes
    )
    r = split_fit(gates, gate, gate_low, gate_high, **(gate_options or {}))
    del gates
    info = dict(gate=r.report, minimum_before=float(before.abs().min()))
    if r.weight is None:
        return Factorization(None, None, info | dict(status="blocked_gate"))
    gain, prior = measure(
        inputs, r.weight, up, which, scale_gate=scale_gate, scale_up=scale_up, max_bytes=max_bytes
    )
    info.update(
        minimum_after=float(gain.abs().min()),
        negative=int((gain < 0).sum()),
        zero=int((gain == 0).sum()),
    )
    _require(len(inputs) * len(up) * 8 * 3 <= max_bytes, "channel probes exceed budget")
    q = torch.zeros((len(inputs), len(up)), device=inputs.device, dtype=torch.float64)
    q.scatter_(1, which[:, None], gain[:, None])
    values = Coupled(
        inputs, q, borrowed=not inputs.is_inference() and not q.is_inference(), max_bytes=max_bytes
    )
    s = split_fit(values, up, lower, upper, **(value_options or {}))
    info.update(value=s.report)
    if s.weight is None:
        return Factorization(None, None, info | dict(status="blocked_value"))
    _, result = measure(
        inputs,
        r.weight,
        s.weight,
        which,
        scale_gate=scale_gate,
        scale_up=scale_up,
        max_bytes=max_bytes,
    )
    low, hi = values._bounds(result, lower, upper)
    err = torch.maximum(low - result, result - hi).clamp_min(0.0)
    _require(finite(err), "nonfinite verification")
    info.update(
        misses=int((err > s.report["tolerance"]).sum()),
        absolute=float(err.max()),
        peak_value_change=float((prior - result).abs().max()),
    )
    if info["misses"]:
        return Factorization(None, None, info | dict(status="precision"))
    return Factorization(r, s, info | dict(status="accepted"))
