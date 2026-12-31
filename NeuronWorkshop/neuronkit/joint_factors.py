"""Partial derivatives for the appended columns of a split linear readout.

Assume independent examples and one use of the projection. Differentiate
the score with respect to the projection output and record the tail of
its actual input. At a dynamic merge this holds the mixing coefficients
fixed. Stay tangent to their invariants or measure the full model again
after each edit. In particular this is never a total derivative through
a shared Gram policy. Hooks on the returned output remain in the graph.
"""

from contextlib import ExitStack
import torch
from .object_store import require
from .gqa import _Split
from .tailgrad import Factors
from .systems import finite


def measure(
    projection,
    execute,
    score,
    *,
    width=None,
    max_bytes=512 * 1024**2,
    verify=False,
    scales=(1.0, 0.125, 0.015625, 0.001953125),
    rtol=0.01,
    atol=1.0e-7,
):
    """Return factored partials and optional stability audit for a split output."""
    require(
        type(projection) is _Split
        and projection.axis == 1
        and not projection.training
        and callable(execute)
        and callable(score)
        and type(max_bytes) is int
        and max_bytes > 0
        and type(verify) is bool
        and not torch.is_inference_mode_enabled(),
        "need eval split projection with backward support",
    )
    d = projection.in_features
    start = projection.split
    if width is None:
        width = d - start
    require(type(width) is int and 0 < width <= d and 0 < start < d, "invalid retained width")
    data = {}
    with torch.no_grad(), ExitStack() as ctx:

        def after(m, args, out):
            require(
                not data
                and len(args) == 1
                and args[0].ndim == 3
                and args[0].numel() > 0
                and out.shape == (*args[0].shape[:2], projection.out_features)
                and args[0].size(2) == d
                and out.is_floating_point(),
                "expected one batched split linear",
            )
            tail = args[0][..., -width:]
            require(
                max_bytes
                >= 2 * out.numel() * out.element_size() + tail.numel() * tail.element_size(),
                "partial capture exceeds budget",
            )
            data["entry"] = tail.detach().contiguous().clone()
            ctx.enter_context(torch.enable_grad())
            data["out"] = out.detach().requires_grad_()
            return data["out"]

        ctx.enter_context(projection.register_forward_hook(after, prepend=True))
        z = execute()
        require(len(data) == 2, "missing split projection")
        y = score(z)
        v, x = data["out"], data["entry"]
        require(
            isinstance(y, torch.Tensor)
            and y.ndim == 2
            and len(y) == len(x)
            and y.numel() > 0
            and y.is_floating_point()
            and y.requires_grad
            and y.device == v.device
            and finite(y)
            and finite(x)
            and finite(v),
            "bad objective",
        )
        size = v.numel() * v.element_size()
        budget = max_bytes - x.numel() * x.element_size() - y.numel() * y.element_size()
        require((2 * y.size(1) + 1) * size <= budget, "derivatives exceed budget")
        if verify:
            from .grad_scaling import certify

            dy, report = certify(y, v, scales, rtol, atol, max_bytes=budget)
        else:
            rows = [
                torch.autograd.grad(y[:, i].sum(), v, retain_graph=i + 1 < y.size(1))[0].detach()
                for i in range(y.size(1))
            ]
            dy = torch.stack(rows, dim=1)
            require(finite(dy), "nonfinite partial")
            report = None
        return Factors(x, dy, y.detach().clone()), report
