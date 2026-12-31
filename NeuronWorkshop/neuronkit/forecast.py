"""Fit a hidden visual forecast from paired view and transition demonstrations."""

import torch, math
from .envelope import _matrix
from .graft import _require
from .systems import RidgeMap


def _solve(x, y, ridge):
    return RidgeMap(
        x,
        ridge,
        borrowed=True,
        precision=torch.float64 if len(x) < x.size(1) else None,
        checked=True,
    ).fit(y)


@torch.no_grad()
def forecast_rows(
    states,
    before,
    motion,
    after,
    trigger,
    *,
    ridge=0.005,
    contrast=1.0,
    spread=4.0,
    amplitude=0.03,
    max_rows=2048,
):
    """Learn a transition from hidden states into a sensor coordinate frame.
    The same input state trains initial features and motion. The second solve only sees future features.
    A pair of oppositely offset gates provides interaction terms. No transition table at inference.
    """
    arrays = (states, before, motion, after, trigger)
    _require(
        all(_matrix(t) and t.device == states.device for t in arrays),
        "finite matrices on one device required",
    )
    _require(
        len(states) == len(before) == len(after) == len(motion)
        and trigger.shape == (states.size(1), 1),
        "unaligned training states",
    )
    _require(
        all(math.isfinite(x) and x > 0 for x in (ridge, contrast, spread, amplitude)),
        "invalid solver settings",
    )
    width = 2 * (before.size(1) + motion.size(1) + 1) ** 2
    _require(
        type(max_rows) is int and 0 < width <= max_rows,
        "row budget exceeded, reduce the feature rank or raise max_rows",
    )
    x = states.float()
    t = torch.cat([before.float(), motion.float(), torch.ones_like(x[:, :1])], 1)
    q = _solve(x, t, ridge)
    n = q.size(1)
    ids = torch.eye(n, device=x.device)
    first = ids.repeat_interleave(n, dim=0)
    other = ids.repeat(n, 1)
    g = trigger.float() + spread * q @ torch.cat([first, -first]).T
    u = amplitude * q @ other.repeat(2, 1).T
    v = torch.nn.functional.silu(x @ g) * (x @ u)
    diff = v[:, : n * n] - v[:, n * n :]
    pair = v[:, : n * n] + v[:, n * n :]
    y = torch.cat([diff, pair / contrast], 1)
    # Duplicate products are normal in the lifted representation. Form this small Gram matrix in double precision.
    W = _solve(y.double(), after.double(), 0.004 * amplitude**2).float()
    a, b = W.chunk(2)
    factor = torch.cat([a + b / contrast, -a + b / contrast])
    _require(all(torch.isfinite(z).all() for z in (g, u, factor)), "ill-conditioned output")
    return g.contiguous(), u.contiguous(), factor.contiguous(), q.contiguous()


@torch.no_grad()
def visual_basis(images, rank):
    """Whiten the differences of the same training textures appearing at distinct locations."""
    _require(
        images.ndim == 3
        and images.size(1) > 0
        and images.is_floating_point()
        and torch.isfinite(images).all(),
        "use position x texture x feature",
    )
    _require(
        type(rank) is int and 0 < rank <= min(len(images) - 1, images.size(2)),
        "bad visual rank",
    )
    x = images.float().mean(1)
    center = x.mean(0)
    u, s, v = torch.linalg.svd(x - center, full_matrices=False)
    _require(s[rank - 1] > 1e-6, "indistinguishable inputs")
    code = u[:, :rank] * len(x) ** 0.5
    return code, code.T @ (x - center) / len(x), center
