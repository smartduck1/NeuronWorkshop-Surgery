"""Separate a transferred signal from its context with a balanced crossed experiment.

Run the same prefixes with each of several alternative upstream states.
The rows of the target matrix describe only the states being inserted.
No final answer labels are needed. Diagnose the orientation of the
receiver and refit it with penalties for specific kinds of interference.
"""

from __future__ import annotations
import torch
from .graft import _require
from .moments import Moments
from .systems import finite


def _panel(states, targets):
    _require(
        isinstance(states, torch.Tensor)
        and states.ndim == 3
        and min(states.shape[:2]) >= 2
        and states.is_floating_point()
        and finite(states)
        and isinstance(targets, torch.Tensor)
        and targets.ndim == 2
        and targets.is_floating_point()
        and len(targets) == len(states)
        and targets.device == states.device
        and finite(targets),
        "need a balanced intervention by context panel",
    )
    y = targets.double()
    _require(((y - y.mean(0)).abs().amax(0) > 0).all(), "each target coordinate must vary")
    return y


def _split(t):
    centre = t.mean((0, 1), keepdim=True)
    main = t.mean(1, keepdim=True) - centre
    cases = t.mean(0, keepdim=True) - centre
    return centre, main, cases, t - centre - main - cases


@torch.no_grad()
def design(states, targets, *, max_bytes=512 * 1024**2):
    """Return Moments partitions mean, signal, context and interaction.

    Equal weights reproduce ordinary ridge on the full balanced table.
    Raising the context weight discourages a consistent response to a
    particular prompt across all transfers. Raising interaction discourages
    changing the meaning of a signal for different prompts. Additional
    real observations or blank controls can be inserted with Moments.add().
    Caller is responsible for matching the prompt identities and alignment
    across rows. max_bytes bounds the stored and scratch normal equations.
    """
    y = _panel(states, targets)
    k, n, d = states.shape
    m = y.size(1)
    fit = Moments(d, m, device=states.device, max_bytes=max_bytes)
    _require(
        type(max_bytes) is int and 8 * (d + m) ** 2 * 8 < max_bytes, "crossed design exceeds budget"
    )
    # Two passes. No double precision copy of the whole [k,n,d] panel.
    grand = states.mean(dim=1, dtype=torch.double)
    centre = grand.mean(0, keepdim=True)
    column = states.mean(dim=0, dtype=torch.double) - centre

    def one(name, x, z, mass):
        fit.add(name, [(x, z, z.new_full((len(x),), float(mass)))])

    one("mean", centre, y.mean(0, keepdim=True), k * n)
    one("signal", grand - centre, y - y.mean(0), n)
    one("context", column, y.new_zeros(n, m), k)

    def residuals():
        zero = y.new_zeros(n, m)
        for a, b in zip(states, grand):
            yield a.double() - b - column, zero

    fit.add("interaction", residuals())
    return fit


@torch.no_grad()
def assess(states, targets, weight, *, chunk=2048):
    """Diagnostics on the supplied panel. Use a separate panel to measure transfer."""
    y = _panel(states, targets)
    k, n, d = states.shape
    _require(
        isinstance(weight, torch.Tensor)
        and weight.shape == (d, y.size(1))
        and weight.is_floating_point()
        and finite(weight)
        and weight.device == states.device
        and type(chunk) is int
        and chunk > 0,
        "bad crossed receiver",
    )
    w = weight.double()
    z = torch.stack([torch.cat([s.double() @ w for s in t.split(chunk)]) for t in states])
    parts = _split(z)

    def rms(x):
        p = x.square().mean((0, 1)).sqrt()
        _require(finite(p), "crossed measurement overflow")
        return p.tolist()

    same = (z * y[:, None] > 0) | (y[:, None] == 0)
    return dict(
        interventions=k,
        contexts=n,
        constant=rms(parts[0]),
        signal=rms(parts[1]),
        context=rms(parts[2]),
        interaction=rms(parts[3]),
        error=rms(z - y[:, None]),
        nonzero_targets=int(y.ne(0).sum()),
        matches=int(same.all(2).sum()),
        all_signs=int(same.flatten(2).all(2).all(0).sum()),
    )
