"""Local attention counterfactuals and value readers.

For a frozen attention row, cache the contribution of every key except
one. A single-key logit and/or value can then be changed in O(head_dim)
time per query. The most-attended key uses a separately normalized tail:
subtracting a rounded probability of one would lose the entire context.
These are algebraic after-softmax results in float64. They are not
predictions for edits that move many keys or for later network layers.
"""

from __future__ import annotations
from dataclasses import dataclass
import torch
from .graft import _require
from .systems import finite


def _floating(x, ndim):
    return isinstance(x, torch.Tensor) and x.ndim == ndim and x.is_floating_point() and finite(x)


def _tag(t):
    return (id(t), t._version, t.shape, t.stride(), t.data_ptr(), t.device, t.dtype)


@torch.no_grad()
def weighted_states(states, weights, *, last=None, atol=1e-5, max_bytes=512 * 1024**2):
    """Read the training states a fixed attention pattern actually visits.

    states [cases, positions, hidden], weights [cases, positions, heads].
    Returns [cases, heads, hidden], linear in a proposed V matrix per head.
    last contains inclusive causal cutoffs. Future weights must be exactly
    zero even when callers tolerate small normalization errors.
    """
    _require(
        _floating(states, 3)
        and _floating(weights, 3)
        and states.device == weights.device
        and states.shape[:2] == weights.shape[:2]
        and type(atol) in (int, float)
        and 0 <= atol < 0.1
        and type(max_bytes) is int
        and max_bytes > 0,
        "wrong weighted-state geometry",
    )
    n, p, d = states.shape
    r = weights.size(2)
    _require(8 * (n * r * d + p * (d + r) * 2) <= max_bytes, "weighted read exceeds budget")
    _require(weights.min() >= 0, "negative attention mass")
    if last is not None:
        _require(
            isinstance(last, torch.Tensor)
            and last.shape == (n,)
            and last.dtype == torch.long
            and 0 <= last.min()
            and last.max() < p,
            "invalid cutoffs",
        )
    result = torch.empty(n, r, d, dtype=torch.double, device=states.device)
    chunk = max(1, (max_bytes // 8 - n * r * d) // (2 * p * (d + r)))
    for i in range(0, n, chunk):
        sl = slice(i, i + chunk)
        w = weights[sl].double()
        _require((w.sum(1) - 1).abs().max() <= atol, "bad attention mass")
        if last is not None:
            late = torch.arange(p, device=w.device)[None, :] > last[sl, None].to(w.device)
            _require(not w[late].any(), "attention looked ahead")
        torch.bmm(w.transpose(1, 2), states[sl].double(), out=result[sl])
        del w
    _require(finite(result), "overflow")
    return result


@dataclass(frozen=True)
class KeyPrediction:
    values: torch.Tensor
    probability: torch.Tensor


@dataclass(frozen=True)
class LogitBounds:
    lower: torch.Tensor
    upper: torch.Tensor
    feasible: torch.Tensor
    candidate: torch.Tensor
    verified: torch.Tensor
    before: torch.Tensor
    after: torch.Tensor

    def require(self):
        """Use only after the model has been checked for single-logit geometry."""
        _require(self.verified.all() and self.feasible.all(), "blocked or unverified key edits")
        return self.lower.clone(), self.upper.clone()


class KeySweep:
    """scores [rows,keys] and values [rows,keys,width] or shared [keys,width].

    Supply the true logits after scaling, rotation and any finite bias.
    Mark masked keys with -inf. Never mix cached rows from different weights,
    inputs, cutoffs, positions, precision policies or dropout samples. Copies
    inputs once. max_bytes covers estimated working tensors per operation,
    excluding caller inputs, previous results and backend scratch space.
    """

    @torch.inference_mode(False)
    @torch.no_grad()
    def __init__(self, scores, values, *, max_bytes=512 * 1024**2):
        _require(
            isinstance(scores, torch.Tensor)
            and scores.is_floating_point()
            and scores.ndim == 2
            and min(scores.shape) > 0
            and isinstance(values, torch.Tensor)
            and values.ndim in (2, 3)
            and values.is_floating_point()
            and scores.device == values.device
            and type(max_bytes) is int
            and max_bytes > 0,
            "invalid attention",
        )
        n, k = scores.shape
        d = values.size(-1)
        _require(d > 0 and values.shape in ((n, k, d), (k, d)), "unaligned values")
        self._limit = max_bytes
        self._reserved = 8 * (values.numel() + n * (2 * k + 4 * d + 16))
        _require(
            self._reserved + 8 * n * (5 * k + 3 * d + 8) <= max_bytes,
            "attention workspace exceeds budget",
        )
        _require(
            finite(values)
            and not scores.isnan().any()
            and not scores.isposinf().any()
            and scores.isfinite().any(dim=1).all(),
            "nonfinite values or empty attention row",
        )
        self._values = values.detach().to(dtype=torch.double, copy=True).contiguous()
        self._scores = scores.detach().to(dtype=torch.double, copy=True).contiguous()
        self._peak, self._index = self._scores.max(1)
        shifts = self._scores - self._peak[:, None]
        self._weights = shifts.exp()
        self._mass = self._weights.sum(1)

        def contract(w):
            return (
                w @ self._values
                if self._values.ndim == 2
                else torch.bmm(w[:, None, :], self._values)[:, 0]
            )

        self._sum = contract(self._weights)
        # Excluding the largest term can erase the entire probability
        # mass. A different key can dominate in value space (see _terms).
        lo, hi = torch.aminmax(self._values)
        self._large = bool(torch.maximum(lo.abs(), hi.abs()) > 4096.0)
        tail = self._scores.scatter(1, self._index[:, None], -torch.inf)
        self._next = tail.amax(1)
        weights = (tail - self._next.nan_to_num(neginf=0.0)[:, None]).exp()
        self._count = weights.sum(1)
        self._tail = contract(weights) / self._count.clamp_min(1)[:, None]
        _require(finite(self._sum) and finite(self._tail), "unstable weighted values")
        self._versions = self._snapshot()

    def _snapshot(self):
        return tuple(
            _tag(t)
            for t in (
                self._values,
                self._scores,
                self._peak,
                self._index,
                self._weights,
                self._mass,
                self._sum,
                self._next,
                self._count,
                self._tail,
            )
        )

    def _check(self):
        _require(self._versions == self._snapshot(), "modified attention cache")

    @property
    def baseline(self):
        self._check()
        return self._sum / self._mass[:, None]

    @torch.no_grad()
    def evaluate(self, rows, keys, *, score=None, value=None):
        """One independent edit per pair of indices, with duplicates allowed.

        score is an absolute replacement for the specified logit, or -inf
        to omit that key. value is the new value at just that same key.
        A masked key cannot be enabled and the last key cannot be removed.
        """
        _require(score is not None or value is not None, "missing edit")
        old, anchor, log_mass, other, replacement = self._terms(rows, keys, value)
        if score is None:
            new = old
        else:
            _require(
                isinstance(score, torch.Tensor)
                and score.shape == rows.shape
                and score.is_floating_point()
                and not score.isnan().any()
                and not score.isposinf().any(),
                "invalid replacement logit",
            )
            new = score.to(old)
        return self._evaluate(new, anchor, log_mass, other, replacement)

    def _terms(self, rows, keys, value):
        self._check()
        n, k = self._scores.shape
        d = self._values.size(-1)
        _require(
            isinstance(rows, torch.Tensor)
            and rows.ndim == 1
            and len(rows) > 0
            and isinstance(keys, torch.Tensor)
            and keys.shape == rows.shape
            and rows.dtype == keys.dtype == torch.long
            and rows.min() >= 0
            and rows.max() < n
            and keys.min() >= 0
            and keys.max() < k,
            "invalid edits",
        )
        length = len(rows)
        _require(
            self._reserved + length * 8 * (10 * d + 24) <= self._limit, "edit batch exceeds budget"
        )
        i = rows.to(self._scores.device)
        j = keys.to(i.device)
        old = self._scores[i, j]
        _require(finite(old), "cannot select masked keys")
        v = self._values[j] if self._values.ndim == 2 else self._values[i, j]
        if value is None:
            replacement = v
        else:
            _require(_floating(value, 2) and value.shape == (length, d), "wrong replacement values")
            replacement = value.to(v)
        peak = self._index[i] == j
        weight = self._weights[i, j]
        mass = (self._mass[i] - weight).clamp_min(1.0)
        other = (self._sum[i] - weight[:, None] * v) / mass[:, None]
        other = torch.where(peak[:, None], self._tail[i], other)
        if self._large:
            # Removing a large value can erase a small residual even when
            # probabilities are well conditioned. Recompute affected rows.
            risky = (
                (weight[:, None] * v).abs() > 4096.0 * mass[:, None] * (1.0 + other.abs())
            ).any(1) & ~peak
            if risky.any():
                _require(
                    self._reserved + 8 * (length * (10 * d + 24) + 3 * k) <= self._limit,
                    "stable attention recomputation exceeds budget",
                )
                for pos in risky.nonzero().flatten().tolist():
                    row = int(i[pos])
                    z = self._scores[row].clone()
                    z[j[pos]] = -torch.inf
                    data = self._values if self._values.ndim == 2 else self._values[row]
                    other[pos] = z.softmax(0) @ data
        anchor = torch.where(peak, self._next[i], self._peak[i])
        log_mass = torch.where(peak, self._count[i], mass).clamp_min(1.0).log()
        return old, anchor, log_mass, other, replacement

    @staticmethod
    def _evaluate(new, anchor, log_mass, other, replacement):
        empty = anchor.isneginf()
        _require(not (empty & new.isneginf()).any(), "cannot remove the final key")
        # Subtract the anchor before taking a logarithm of the relative
        # mass. Forming anchor + log(mass) first can lose an exact tie.
        delta = (new - anchor) - log_mass
        # Compute the two fractions separately, preserving small tail terms.
        weight = torch.exp(-delta.abs())
        denom = weight + 1.0
        leading = denom.reciprocal()
        trailing = weight / denom
        prob = torch.where(delta >= 0, leading, trailing)
        complement = torch.where(delta >= 0, trailing, leading)
        result = other * complement[:, None] + replacement * prob[:, None]
        _require(finite(result) and finite(prob), "nonfinite prediction")
        return KeyPrediction(result, prob)

    @torch.no_grad()
    def bounds(self, rows, keys, probe, lower, upper, *, value=None):
        """Invert a scalar margin or interval to independent finite logit ranges.

        probe is [width] or [edits,width]. Bounds are scalars or [edits].
        The projected response varies affinely with probability. Invert the
        feasible segment in closed form, then check a representative score.
        verified can be false even on a real interval due to rounding.
        Infinite score endpoints denote open limits. These independent ranges
        can drive bounds.repair if a single linear row sets the specified logit
        in each case, without moving any other key, value, query or bias.
        """
        old, anchor, mass, other, chosen = self._terms(rows, keys, value)
        _require(
            isinstance(probe, torch.Tensor)
            and probe.is_floating_point()
            and probe.shape in ((other.shape[1],), other.shape)
            and finite(probe),
            "bad scalar probe",
        )
        shape = old.shape

        def vector(v):
            a = torch.as_tensor(v, device=old.device, dtype=torch.double)
            _require(a.shape in ((), shape), "need scalar or one limit per edit")
            return a.expand(shape)

        lo, hi = vector(lower), vector(upper)
        _require(((lo <= hi) & (lo < torch.inf) & (hi > -torch.inf)).all(), "empty target range")
        p = probe.to(other)

        def read(q):
            return (q * p).sum(1)

        left = read(other)
        right = read(chosen)
        slope = right - left
        _require(finite(left) and finite(right) and finite(slope), "probe overflow")
        single = anchor.isneginf()
        fixed = single | (slope == 0)
        inverse = torch.where(fixed, 1.0, slope)
        a = (lo - left) / inverse
        b = (hi - left) / inverse
        low = torch.where(fixed, 0.0, a.minimum(b).clamp_min(0.0))
        high = torch.where(fixed, 1.0, a.maximum(b).clamp_max(1.0))
        ok = (low <= high) & (low < 1.0) & (high > 0.0) & (~fixed | ((lo <= right) & (right <= hi)))
        loc = torch.where(single, 0.0, anchor)

        def score(v):
            return loc + (mass + torch.logit(v.clamp(0.0, 1.0)))

        L = score(low)
        H = score(high)
        L = torch.where(ok, L, torch.inf)
        H = torch.where(ok, H, -torch.inf)
        before = read(self._evaluate(old, anchor, mass, other, chosen).values)
        midpoint = score((low + high) * 0.5)
        use = ok & ((before < lo) | (before > hi)) & midpoint.isfinite()
        pick = torch.where(use, midpoint, old)
        after = read(self._evaluate(pick, anchor, mass, other, chosen).values)
        _require(finite(before) and finite(after), "response overflow")
        verified = ok & (L <= pick) & (pick <= H) & (after >= lo) & (after <= hi)
        return LogitBounds(L, H, ok, pick, verified, before, after)
