"""Collect a local derivative after a physical intervention point.

Run the prefix under no_grad and only record the suffix. Differentiate
held-out margins with respect to a tapped linear response. Keep compact
input and output-gradient factors. No parameter .grad fields are written.
Scores and annotations enter only after the model has finished.

Requires an isolated, differentiable suffix and independent batch rows.
No inference_mode, cross-sample mixing, checkpoint recomputation,
mutable training state, or recurrence back into the tapped module.
A derivative is local. Check actual reloaded decisions at multiple scales.
"""

from __future__ import annotations
from contextlib import ExitStack
from dataclasses import dataclass
from collections.abc import Callable

import torch
from torch import nn

from .systems import finite
from .object_store import require


@dataclass(frozen=True)
class Factors:
    entry: torch.Tensor
    upstream: torch.Tensor
    scores: torch.Tensor

    def shape(self):
        a, b, s = self.entry, self.upstream, self.scores
        require(
            isinstance(a, torch.Tensor)
            and isinstance(b, torch.Tensor)
            and isinstance(s, torch.Tensor)
            and a.ndim == 3
            and b.ndim == 4
            and s.ndim == 2
            and min(a.shape) > 0
            and min(b.shape) > 0
            and s.shape == b.shape[:2]
            and a.size(1) == b.size(2)
            and len(a) == len(s)
            and all(
                z.device == a.device and z.is_floating_point() and not z.requires_grad
                for z in (a, b, s)
            ),
            "bad derivative factors",
        )
        return (len(a), s.size(1), a.size(1), b.size(-1), a.size(-1))

    def dense(self, *, max_bytes=512 * 1024**2):
        """Return [batch,objectives,output,input] per-example gradients."""
        n, k, t, d, c = self.shape()
        need = 8 * n * k * (2 * d * c + t * (d + c))
        require(type(max_bytes) is int and max_bytes >= need, "dense derivative budget exceeded")
        v = self.upstream.double().transpose(-1, -2) @ self.entry.double()[:, None]
        require(finite(v), "nonfinite derivative")
        return v

    def predict(self, change, *, max_bytes=512 * 1024**2):
        """Predict the score change for one matrix [output,input]."""
        n, k, t, d, c = self.shape()
        require(
            isinstance(change, torch.Tensor)
            and change.shape == (d, c)
            and change.is_floating_point()
            and change.device == self.entry.device
            and type(max_bytes) is int
            and max_bytes >= 8 * (d * c + n * t * (k * (2 * d + 2) + c + d)),
            "invalid change or working budget",
        )
        z = self.entry.double() @ change.double().T
        v = (self.upstream.double() * z[:, None]).sum((-1, -2))
        require(finite(v), "nonfinite predicted change")
        return v

    def columns(self, *, max_bytes=512 * 1024**2):
        """Reduce to directions.steer for examples using at most one column.

        Silent examples receive zero sensitivity in column zero. Reject
        ambiguous support. Small values are never rounded away.
        """
        n, k, t, d, c = self.shape()
        require(
            type(max_bytes) is int
            and max_bytes >= 8 * n * (t * (c + 2 * k * d) + 2 * k * d + 4 * c),
            "column derivative budget exceeded",
        )
        a = self.entry
        active = (a != 0.0).any(1)
        require((active.sum(1) <= 1).all(), "mixed columns require joint fitting")
        slot = active.long().argmax(1)
        ix = torch.arange(n, device=slot.device)
        y = a[ix, :, slot].double()
        g = (self.upstream.double() * y[:, None, :, None]).sum(2)
        require(finite(g), "nonfinite column derivative")
        return g.flatten(0, 1), slot.repeat_interleave(k)


def measure(site: nn.Linear, execute: Callable, score: Callable, *, max_bytes=512 * 1024**2):
    """Run execute() once. score(result) must return [batch,objectives].

    The tapped layer has inputs [batch,time,input] and no parameter sharing
    with other executed operations. Attach at a raw linear output before
    any later edit hooks. The byte cap covers stored factors and excludes
    host memory, gradient tape and backward workspaces.
    """
    return _measure(site, execute, score, max_bytes, None)


def checked(
    site: nn.Linear,
    execute: Callable,
    score: Callable,
    *,
    max_bytes=512 * 1024**2,
    scales=(1.0, 0.125, 0.015625, 0.001953125),
    rtol=0.01,
    atol=1.0e-7,
):
    """Like measure, also require two finite matching backward scales per row.

    Return (Factors, Audit). A retry reuses the same suffix tape. Only use
    deterministic backward passes with independent examples and no mutable
    state. Agreement is a stability screen and cannot prove a true gradient.
    """
    return _measure(site, execute, score, max_bytes, (scales, rtol, atol))


def _measure(site, execute, score, max_bytes, checks):
    require(
        type(site) is nn.Linear
        and not site.training
        and callable(execute)
        and callable(score)
        and type(max_bytes) is int
        and max_bytes > 0
        and not torch.is_inference_mode_enabled(),
        "need eval linear and recording outside inference mode",
    )
    slot = {}
    # Autograd state changes are scoped to this call and thread.
    with torch.no_grad(), ExitStack() as ctx:

        def start(mod, args, out):
            require(
                not slot
                and len(args) == 1
                and isinstance(out, torch.Tensor)
                and out.ndim == 3
                and min(out.shape) > 0
                and args[0].ndim == 3
                and args[0].shape[:2] == out.shape[:2]
                and out.is_floating_point()
                and args[0].is_floating_point()
                and args[0].size(2) == site.in_features
                and out.size(2) == site.out_features,
                "not an independent single-use temporal projection",
            )
            require(
                max_bytes
                >= args[0].numel() * args[0].element_size() + 2 * out.numel() * out.element_size(),
                "minimum factor capture exceeds budget",
            )
            slot["in"] = args[0].detach().clone()
            ctx.enter_context(torch.enable_grad())
            slot["out"] = out.detach().requires_grad_()
            return slot["out"]

        ctx.enter_context(site.register_forward_hook(start, prepend=True))
        answer = execute()
        require("out" in slot, "missing layer")
        raw = slot["out"]
        y = score(answer)
        require(
            isinstance(y, torch.Tensor)
            and y.ndim == 2
            and y.size(0) == len(raw)
            and y.size(1) > 0
            and y.is_floating_point()
            and y.device == raw.device
            and y.requires_grad
            and finite(y)
            and finite(slot["in"])
            and finite(raw),
            "invalid or detached objective",
        )
        n = y.size(1)
        need = (
            slot["in"].numel() * slot["in"].element_size()
            + 2 * n * raw.numel() * raw.element_size()
            + y.numel() * y.element_size()
        )
        require(max_bytes >= need, "capture exceeds budget")
        if checks is not None:
            from .grad_scaling import certify

            budget = (
                max_bytes
                - slot["in"].numel() * slot["in"].element_size()
                - y.numel() * y.element_size()
            )
            dy, audit = certify(y, raw, *checks, max_bytes=budget)
            return Factors(slot["in"], dy, y.detach().clone()), audit
        rows = [
            torch.autograd.grad(y[:, i].sum(), raw, retain_graph=i + 1 < n)[0].detach()
            for i in range(n)
        ]
        gradients = torch.stack(rows, 1)
        require(finite(gradients), "nonfinite derivative")
        return Factors(slot["in"], gradients, y.detach().clone())
