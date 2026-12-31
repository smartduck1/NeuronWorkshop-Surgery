"""Fit the margin of a valid class over every invalid rival in one operation.

There is no single fixed target score. At each step every offending rival
can share the correction with the target. Other valid answers are free.
An anchor for each row is chosen once from its acceptable classes. Failure
with those anchors is inconclusive. Check the real outputs after surgery.
"""

from __future__ import annotations
from dataclasses import dataclass
import math
import torch
from .coupled import Proposal
from .graft import _require
from .systems import finite, RidgeMap


def _matrix(x):
    return isinstance(x, torch.Tensor) and x.ndim == 2 and x.is_floating_point() and finite(x)


def _expand(x, n, ref):
    value = torch.as_tensor(x, device=ref.device, dtype=torch.float64)
    _require(value.shape in ((), (n,)) and finite(value), "expected scalar or one value per case")
    return value.expand(n)


def _accept(y, ref):
    n, c = ref.shape
    _require(
        isinstance(y, torch.Tensor) and y.device == ref.device and c >= 2,
        "expected answers on the same device",
    )
    if y.dtype == torch.long:
        _require(y.shape == (n,) and y.min() >= 0 and y.max() < c, "invalid answer index")
        return torch.zeros_like(ref, dtype=torch.bool).scatter_(1, y[:, None], True)
    _require(
        y.dtype == torch.bool
        and y.shape == ref.shape
        and y.any(dim=1).all()
        and (~y).any(dim=1).all(),
        "each answer set needs at least one allowed and one disallowed choice",
    )
    return y


def _anchor(scores, ok):
    return scores.masked_fill(~ok, -torch.inf).argmax(1, keepdim=True)


def _gap(scores, ok):
    return scores.masked_fill(~ok, -torch.inf).amax(1) - scores.masked_fill(ok, -torch.inf).amax(1)


@torch.no_grad()
def gaps(scores, accepted):
    """Best acceptable score minus best unacceptable score, in float64."""
    _require(_matrix(scores), "invalid score matrix")
    value = _gap(scores.double(), _accept(accepted, scores))
    _require(finite(value), "margin overflow")
    return value


def _project(v, ok, anchor, margin, minimum, count):
    # Minimize |target-a|^2 + sum(max(b+margin-target,0)^2).
    # The pooling threshold is the largest running mean with the
    # original anchor included. Ignored entries sort to the right.
    x = v.gather(1, anchor)
    rivals = (v + margin[:, None]).masked_fill(ok, -torch.inf).sort(dim=1, descending=True).values
    merged = (x + rivals.cumsum(1)) / count
    cut = torch.maximum(x, merged.amax(1, keepdim=True)).maximum(minimum[:, None])
    z = torch.where(ok, v, v.minimum(cut - margin[:, None]))
    return z.scatter_(1, anchor, cut)


@torch.no_grad()
def project(scores, accepted, margin, *, minimum=None):
    """Nearest scores with a fixed leading valid choice beating all invalid ones.

    With a tie we pick the lowest-index valid leader. minimum optionally
    lower-bounds the valid score, e.g. to clear a frozen vocabulary tail.
    """
    _require(_matrix(scores), "invalid score matrix")
    s = scores.double()
    n, c = s.shape
    ok = _accept(accepted, s)
    lo = s.new_full((n,), -torch.inf) if minimum is None else _expand(minimum, n, s)
    m = _expand(margin, n, s)
    _require((m >= 0).all(), "invalid margin")
    count = torch.arange(2, c + 2, dtype=s.dtype, device=s.device)
    q = _project(s, ok, _anchor(s, ok), m, lo, count)
    _require(finite(q), "projection overflow")
    return q


@dataclass(frozen=True)
class Assessment:
    margin: torch.Tensor
    deficit: torch.Tensor
    anchor: torch.Tensor


class RankFit:
    """Jointly edit selected output rows for a fixed panel of hidden states.

    A dual proximal step uses the metric X.T X + ridge I. The biggest
    matrix factored has side min(observations,features), independent of
    the number of classes. max_bytes limits estimated tensor workspace,
    excluding the caller's tensors, allocator overhead and BLAS scratch.
    """

    @torch.no_grad()
    def __init__(self, states, *, ridge=0.10, max_bytes=512 * 1024**2):
        _require(
            _matrix(states) and type(max_bytes) is int and max_bytes > 0,
            "invalid training states or budget",
        )
        n, d = states.shape
        self._reserved = 8 * (n * d + 3 * min(n, d) ** 2)
        _require(self._reserved <= max_bytes, "factor workspace exceeds budget")
        self._model = RidgeMap(states, ridge, precision=torch.float64, max_bytes=max_bytes)
        self._limit = max_bytes
        self._comp = None
        if self._model.dual:
            self._comp = torch.cholesky_inverse(self._model.L) * ridge

    @torch.no_grad()
    def solve(
        self,
        weight,
        accepted,
        margin,
        *,
        minimum=None,
        offset=None,
        clearance=0.0,
        steps=256,
        check_every=8,
        radius=None,
    ):
        """For each case require a valid score ahead by at least margin (>0).

        weight is [classes, features]. Optional offset is a fixed score
        matrix (e.g. other unedited paths). Optional minimum is the absolute
        lower bound including any desired margin over a frozen outside class.
        A storage round trip precedes every acceptance test. On failure
        the result contains a diagnosis and no deployable weight.
        """
        m = self._model
        m.verify()
        x = m.x
        n, d = x.shape
        _require(
            _matrix(weight)
            and weight.device == x.device
            and weight.size(1) == d
            and len(weight) >= 2
            and all(type(i) is int and i > 0 for i in (steps, check_every))
            and all(
                type(i) in (int, float) and math.isfinite(i) and i >= 0
                for i in (clearance,) + (() if radius is None else (radius,))
            ),
            "bad projection or search settings",
        )
        c = len(weight)
        estimate = self._reserved + 8 * (18 * n * c + 6 * d * c + 16 * n)
        _require(estimate <= self._limit, "score workspace exceeds budget")
        prior = weight.detach().clone()
        initial = prior.T.double()
        base = x @ initial
        if offset is not None:
            _require(
                _matrix(offset) and offset.device == x.device and offset.shape == base.shape,
                "invalid frozen scores",
            )
            base = base + offset.double()
        _require(finite(base), "nonfinite initial scores")
        ok = _accept(accepted, base)
        anchor = _anchor(base, ok)
        target = _expand(margin, n, x)
        _require((target > 0).all(), "require a strictly positive margin")
        low = x.new_full((n,), -torch.inf) if minimum is None else _expand(minimum, n, x)
        counts = torch.arange(2, c + 2, device=x.device, dtype=x.dtype)

        def audit(q):
            score = _gap(q, ok)
            best = q.masked_fill(~ok, -torch.inf).amax(1)
            deficit = (target - score).maximum(low - best).clamp_min_(0)
            _require(finite(score) and finite(deficit), "nonfinite ranking")
            return Assessment(score, deficit, _anchor(q, ok)[:, 0])

        records = []
        dual = torch.zeros_like(base)
        z = dual
        t = 1.0

        def finish(status, result=None):
            return Proposal(
                prior,
                result,
                dict(
                    status=status,
                    trace=records,
                    estimate=estimate,
                    rows=n,
                    width=d,
                    outputs=c,
                    ridge=m.ridge,
                    clearance=clearance,
                    mode=m.describe()["mode"],
                    radius=radius,
                    ambiguous=int((ok.sum(1) > 1).sum()),
                    anchors=anchor[:, 0].tolist(),
                    unresolved=(last.deficit > 0).nonzero().flatten().tolist(),
                ),
            )

        stored = prior
        for step in range(steps + 1):
            if step % check_every == 0 or step == steps:
                scores = base
                if step:
                    delta = (x.T @ m._solve(dual)) if m.dual else m._solve(x.T @ dual)
                    stored = (initial + delta).T.to(weight).contiguous()
                    if not finite(stored):
                        return finish("storage_overflow")
                    scores = x @ stored.T.double()
                    if offset is not None:
                        scores = scores + offset.double()
                last = audit(scores)
                error = last.deficit
                length = float((stored.double() - prior.double()).norm())
                _require(math.isfinite(length), "movement overflow")
                records.append(
                    dict(
                        step=step,
                        misses=int((error > 0).sum()),
                        maximum=float(error.max()),
                        above=int((last.margin > 0).sum()),
                        minimum=float(last.margin.min()),
                        movement=length,
                        other_valid=int((last.anchor != anchor[:, 0]).sum()),
                    )
                )
                if not error.any() and (radius is None or length <= radius):
                    return finish("accepted", stored.clone())
            if step == steps:
                break
            residual = self._comp @ z if m.dual else z - x @ m._solve(x.T @ z)
            center = base - residual
            new = _project(center, ok, anchor, target + clearance, low + clearance, counts) - center
            _require(finite(new), "dual overflow")
            t2 = (1.0 + math.sqrt(1.0 + 4 * t * t)) / 2.0
            z = torch.lerp(new, dual, (1.0 - t) / t2)
            t = t2
            dual = new
        return finish("unresolved")
