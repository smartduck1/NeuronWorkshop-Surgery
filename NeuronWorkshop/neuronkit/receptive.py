"""Does a candidate path provide any way to reach the requested words?

Use repeated restricted optimizations with a small set of rival tokens.
A solution over a few rivals can already bound a full vocabulary from
above. Its actual margin on *all* rivals is a lower bound. The budget
controls how many can enter the optimization. It never reduces the
vocabulary used to check a witness. See neuronkit.reach for conventions.
"""

from dataclasses import dataclass
import math
import torch

from .object_store import require
from .reach import Reach, analyze, _matrix, _positive, verify
from .systems import finite


@dataclass(frozen=True)
class Projection:
    basis: torch.Tensor
    reduced: torch.Tensor
    mismatch: float
    count: int

    def lift(self, vector):
        """Return the represented hidden displacement, with no rounding."""
        require(
            isinstance(vector, torch.Tensor)
            and vector.shape == (self.basis.size(1),)
            and vector.device == self.basis.device
            and vector.dtype == torch.double
            and finite(vector),
            "wrong projection coordinate",
        )
        return self.basis @ vector


@torch.no_grad()
def project(weight, paths, *, gain=None, relative=1.0e-12, block=1024, max_bytes=512 * 1024**2):
    """Reduce a wide vocabulary to an orthonormal basis of candidate paths.

    weight [classes,width] has the usual PyTorch orientation. paths
    [width,columns] is in the *final hidden space*, after any Jacobian
    or residual scaling. Gains multiply classes independently. Bounds
    apply in the retained span only. Inspect mismatch for truncated
    directions. Memory limits estimate extra tensor storage excluding
    caller data and library workspace. Rows are read in blocks.
    """
    require(
        _matrix(paths)
        and isinstance(weight, torch.Tensor)
        and weight.ndim == 2
        and weight.is_floating_point()
        and weight.shape[1] == paths.size(0) >= paths.size(1) > 0
        and weight.size(0) >= 2
        and weight.device == paths.device
        and type(block) is int
        and block > 0
        and _positive(relative)
        and relative < 1.0
        and type(max_bytes) is int,
        "wrong vocabulary, path or budget",
    )
    total, width = weight.shape
    require(
        gain is None
        or (
            isinstance(gain, torch.Tensor)
            and gain.shape == (total,)
            and gain.is_floating_point()
            and gain.device == paths.device
            and finite(gain)
        ),
        "invalid class gain",
    )
    count = paths.size(1)
    fixed = 8 * (10 * paths.numel() + total * count + count * 20)
    per = 8 * (3 * width + 3 * count + 8)
    require(fixed + per <= max_bytes, "projection over budget")
    block = min(block, (max_bytes - fixed) // per)
    x = paths.detach().double()
    u, s, v = torch.linalg.svd(x, full_matrices=False)
    r = int((s > relative * s.max()).sum())
    require(r > 0 and finite(u) and finite(s), "path has no stable direction")
    q = u[:, :r].contiguous().clone()
    lost = float((x - q @ (q.T @ x)).norm() / x.norm())
    require(math.isfinite(lost), "unstable span")
    result = q.new_empty(r, total)
    for i in range(0, total, block):
        t = slice(i, i + block)
        raw = weight[t].double()
        require(finite(raw), "nonfinite output weights")
        a = raw @ q
        if gain is not None:
            a.mul_(gain[t].double()[:, None])
        require(finite(a), "projection overflow")
        result[:, t] = a.T
    return Projection(q, result, lost, count)


@dataclass(frozen=True)
class Search:
    result: Reach
    trace: tuple

    def report(self, request):
        return dict(
            status=self.result.status(request),
            certificate=self.result.record(),
            rounds=len(self.trace),
            history=list(self.trace),
        )


@torch.no_grad()
def search(
    read,
    target,
    *,
    bias=None,
    radius=1.0,
    request=None,
    initial=4,
    block=8,
    budget=96,
    tolerance=1.0e-6,
    steps=128,
    max_bytes=512 * 1024**2,
):
    """Search a [coordinates, classes] map. Add the worst excluded rivals.

    Use request to stop when the supplied threshold can already be decided.
    Omit it to refine the numeric interval. Each returned certificate is
    recomputed on the complete input, independently of search termination.
    No pair of witnesses certifies what an upstream model will actually do.
    """
    require(
        _matrix(read)
        and type(target) is int
        and read.size(0) > 0
        and read.size(1) >= 2
        and 0 <= target < read.size(1)
        and all(type(v) is int and v >= 1 for v in (initial, block, budget, steps, max_bytes))
        and initial <= budget
        and _positive(radius)
        and _positive(tolerance)
        and (request is None or _positive(request)),
        "bad coordinate map, target or search limits",
    )
    d, n = read.shape
    require(
        bias is None
        or (
            isinstance(bias, torch.Tensor)
            and bias.is_floating_point()
            and bias.device == read.device
            and bias.shape == (n,)
            and finite(bias)
        ),
        "bad offsets",
    )
    count = min(budget, n - 1)
    reserve = 8 * (4 * d * n + 32 * n + 40 * d + 512 + 16 * count)
    require(reserve <= max_bytes, "search over budget")
    x = read.detach().double()
    b = x.new_zeros(n) if bias is None else bias.detach().double()
    k = x[:, target]
    # The nearest single rival gives an immediate dual bound.
    dist = x.square().sum(0) + (k @ k) - 2 * (k @ x)
    cost = b[target] - b + radius * dist.clamp_min_(0.0).sqrt_()
    require(finite(cost), "nonfinite distances")
    cost[target] = torch.inf
    ix = cost.topk(min(initial, count), largest=False).indices
    ix = torch.cat([ix.new_tensor([target]), ix])
    best = None
    lower = -math.inf
    upper = math.inf
    records = []
    while True:
        sub = analyze(
            x[:, ix],
            0,
            radius=radius,
            bias=b[ix],
            steps=steps,
            tolerance=tolerance * 0.5,
            max_bytes=max_bytes,
        )
        if best is None or sub.upper < upper:
            upper = sub.upper
            best = b.new_zeros(n)
            best[ix] = sub.mixture
        scores = sub.direction @ x + b
        own = scores[target].clone()
        scores[target] = -torch.inf
        value = float(own - scores.amax())
        require(math.isfinite(value), "unstable full projection")
        if value > lower:
            lower = value
            where = sub.direction
        records.append(dict(rivals=len(ix) - 1, steps=sub.steps, lower=lower, upper=upper))
        stop = request is not None and (upper + tolerance < request or lower > request + tolerance)
        if stop or upper - lower <= tolerance or len(ix) > count:
            break
        # Refine only if an outside rival contests the local solution.
        scores[ix] = -torch.inf
        bad, ids = scores.topk(min(count + 1 - len(ix), block))
        others = ids[bad > own - sub.lower - tolerance * 0.25]
        if not len(others):
            break
        ix = torch.cat([ix, others])
    # Recompute both bounds using full-sized witnesses.
    from .reach import _check_bounds

    low, high = _check_bounds(x, b, target, radius, where, best)
    result = Reach(target, radius, where, best, low, high, sum(v["steps"] for v in records))
    verify(read, result, bias=bias, max_bytes=max_bytes)
    return Search(result, tuple(records))
