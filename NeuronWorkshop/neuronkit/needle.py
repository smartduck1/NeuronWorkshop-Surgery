"""Rank exact single-coordinate proposals for a factored local model.

Each score has derivative output[row] outer source[row]. Improve every
requested score in its requested orientation, maximizing the smallest
weighted increase. A protected row may lose at most its supplied slack.
A proposal includes the absolute stored scalar, its radius, the limiting
row and the arithmetic used. This is a ranking of *linear predictions*.
Retest the true edited model including changes of rivals and precision.

The search constructs matching sign classes, then prunes whole rectangles
by their best possible gain. It never allocates the observation-by-weight
Jacobian. Tied gains are ranked by row, then column. A budget stop returns
a bound on every unseen option and never certifies an unresolved top k.
"""

from __future__ import annotations
from dataclasses import dataclass
import heapq
import math
import numpy as np
import torch
from .object_store import require
from .systems import finite


def _valid(x, rank):
    return (
        isinstance(x, torch.Tensor)
        and x.dtype in (torch.float16, torch.float32, torch.float64)
        and (x.ndim == rank and x.device.type == "cpu" and finite(x))
    )


@dataclass(frozen=True)
class Choice:
    row: int
    column: int
    old: float
    value: float
    gain: float
    blocker: int
    limiter: int


@dataclass(frozen=True)
class Result:
    choices: tuple[Choice, ...]
    certified: bool
    remaining: float
    cells: int
    aligned: int
    examined: int
    visited: int


def _group(factors):
    # A positive step must agree with the first request. Every remaining
    # request must have the same relative sign on the two sides.
    live = (factors != 0.0).all(axis=0)
    ids = np.flatnonzero(live)
    if not len(ids):
        return {}
    if len(factors) == 1:
        return {b"": ids}
    bits = factors < 0.0
    code = np.packbits((bits[1:] != bits[:1]).T, axis=1)
    key = code.view(("V", code.shape[1])).ravel()[ids]
    order = np.argsort(key, kind="stable")
    key = key[order]
    ids = ids[order]
    edges = np.r_[0, np.flatnonzero(key[1:] != key[:-1]) + 1, len(key)]
    return {key[l].tobytes(): ids[l:r] for l, r in zip(edges[:-1], edges[1:])}


def _inside(old, sign, cap, dtype):
    # Round the binary64 endpoint towards the base in the specified format.
    # Also require the *measured* movement to fit the binary64 bound.
    origin = sign * old
    end = origin + cap
    end = np.where(end - origin > cap, np.nextafter(end, -np.inf), end)
    end = np.minimum(end, np.finfo(dtype).max)
    near = end.astype(dtype)
    above = near.astype("d") > end
    near[above] = np.nextafter(near[above], dtype.type(-np.inf))
    move = near.astype("d") - origin
    require((move >= 0.0).all() and (move <= cap).all(), "step arithmetic out of range")
    return near.astype("d") * sign, move


class Finder:
    """Copy a snapshot of [out,in], [cases,out], [cases,in] and [cases].

    Source and output may be half precision. All products and constraints
    use binary64. A finite nonnegative slack bounds allowed loss per case.
    Reuse for any target set within this snapshot. Check snapshot identity
    before applying a candidate. Memory caps exclude caller tensors, the
    interpreter and low-level allocator scratch.
    """

    @torch.no_grad()
    def __init__(self, weight, output, source, slack, *, max_bytes=512 * 1024**2):
        require(
            _valid(weight, 2)
            and _valid(output, 2)
            and _valid(source, 2)
            and _valid(slack, 1)
            and len(output) == len(source) == len(slack)
            and weight.shape == (output.size(1), source.size(1))
            and bool((slack >= 0.0).all()),
            "need matching finite CPU matrices and nonnegative slack",
        )
        total = sum(v.numel() * v.element_size() for v in (weight, output, source)) + 8 * len(slack)
        require(type(max_bytes) is int and max_bytes >= total, "snapshot exceeds budget")

        def array(v):
            if v.dtype == torch.float64:
                low, high = torch.aminmax(v.detach())
                require(
                    max(abs(float(low)), abs(float(high))) <= 1.0e60, "snapshot scale too large"
                )
            z = v.detach().numpy().copy(order="C")
            z.setflags(write=False)
            return z

        self._w = array(weight)
        self._a = array(output)
        self._b = array(source)
        self._g = array(slack.double())
        self.bytes = total

    def matches(self, weight):
        """Require exact numerical and dtype identity before live installation."""
        return bool(
            _valid(weight, 2)
            and weight.detach().numpy().dtype == self._w.dtype
            and np.array_equal(self._w, weight.detach().numpy())
        )

    def score(self, choice):
        """Reconstruct one candidate's per-row linear changes independently."""
        require(
            isinstance(choice, Choice)
            and type(choice.row) is int
            and type(choice.column) is int
            and 0 <= choice.row < len(self._w)
            and 0 <= choice.column < self._w.shape[1]
            and float(self._w[choice.row, choice.column]) == choice.old
            and type(choice.value) in (float, int)
            and math.isfinite(choice.value)
            and abs(choice.value) <= np.finfo(self._w.dtype).max
            and self._w.dtype.type(choice.value).item() == choice.value,
            "invalid or stale coordinate",
        )
        y = (
            self._a[:, choice.row].astype("d")
            * self._b[:, choice.column].astype("d")
            * (choice.value - choice.old)
        )
        require(np.isfinite(y).all(), "nonfinite prediction")
        return torch.from_numpy(y)

    def _batch(self, i, j, sign, radius):
        x = self._a[:, i].astype("d")
        x *= self._b[:, j]
        x *= sign
        positive = x < 0.0
        x *= -1.0
        # A protective limit is defined by division. Check the actual
        # product too. Tighten one ulp if a tie rounds against a guard.
        with np.errstate(over="ignore", under="ignore"):
            limit = np.divide(self._g[:, None], x, out=np.full_like(x, np.inf), where=positive)
            rounded = positive & (x * np.minimum(radius, limit) > self._g[:, None])
            limit[rounded] = np.nextafter(limit[rounded], 0.0)
            b = limit.argmin(0)
            cap = limit[b, np.arange(len(j))]
            blocked = np.where(cap <= radius, b, -1)
            value, delta = _inside(
                self._w[i, j].astype("d"), sign, np.minimum(radius, cap), self._w.dtype
            )
            require((x * delta <= self._g[:, None]).all(), "unsafe rounded proposal")
        return value, delta, blocked

    def rank(
        self,
        targets,
        *,
        radius,
        importance=None,
        k=8,
        tile=12,
        max_cells=2**17,
        max_nodes=4096,
        max_bytes=256 * 1024**2,
    ):
        """Rank up to k distinct cells. Jointly zero or mixed signs cannot help.

        Importance is a positive multiplier on each target derivative.
        A row can be prioritized without changing its protection. The
        positive gain is the smallest weighted slope times the storage
        movement. Retain every non-target guard as well.
        """
        n, d = self._a.shape
        c = self._b.shape[1]
        require(
            isinstance(targets, (tuple, list))
            and 0 < len(targets) <= n
            and all(type(t) is int and 0 <= t < n for t in targets)
            and len(set(targets)) == len(targets)
            and type(radius) in (int, float)
            and math.isfinite(radius)
            and 0.0 < radius <= 1.0e60
            and all(type(t) is int and t > 0 for t in (k, tile, max_cells, max_nodes, max_bytes)),
            "invalid targets or search controls",
        )
        if importance is None:
            importance = [1.0] * len(targets)
        require(
            isinstance(importance, (list, tuple))
            and len(importance) == len(targets)
            and all(type(v) in (int, float) and 0.0 < v <= 1.0e60 for v in importance),
            "invalid target importance",
        )
        t = len(targets)
        cells = d * c
        m = min(tile, cells)
        cost = 8 * (12 * t * (d + c) + 5 * m * n + 16 * m * t + 20 * m + 4 * k) + 512 * (
            max_nodes + 2 * (d + c) + k
        )
        require(max_bytes >= cost, "search exceeds workspace budget")
        A = self._a[list(targets)].astype("d") * np.array(importance, dtype="d")[:, None]
        B = self._b[list(targets)].astype("d")
        L, R = _group(A), _group(B)
        winners = []
        frontier = []
        serial = aligned = done = visits = 0

        def add(i, j):
            nonlocal serial
            # Every leaf's nonnegative magnitude and actual movement are
            # bounded by the same binary64 operations on these upper bounds.
            u = np.abs(A[:, i]).max(axis=1)
            v = np.abs(B[:, j]).max(axis=1)
            bound = float((u * v).min()) * radius
            if bound <= 0.0 or len(winners) == k and -winners[-1][0] > bound:
                return
            serial += 1
            heapq.heappush(frontier, (-bound, serial, i, j))

        for sig, i in L.items():
            j = R.get(sig)
            if j is None:
                continue
            aligned += len(i) * len(j)
            # Order by the tightest root target. Bounding still uses
            # every target at every split. Sorting is a heuristic only.
            u = np.abs(A[:, i])
            v = np.abs(B[:, j])
            piv = int((u.max(1) * v.max(1)).argmin())
            add(i[np.argsort(-u[piv])], j[np.argsort(-v[piv])])
        remaining = 0.0
        while frontier:
            neg, _, i, j = heapq.heappop(frontier)
            if len(winners) == k and -neg < -winners[-1][0]:
                break
            count = len(i) * len(j)
            if visits >= max_nodes or done >= max_cells:
                remaining = -neg
                break
            visits += 1
            if count > min(tile, max_cells - done):
                if len(i) >= len(j):
                    mid = len(i) // 2
                    add(i[:mid], j)
                    add(i[mid:], j)
                else:
                    mid = len(j) // 2
                    add(i, j[:mid])
                    add(i, j[mid:])
                continue
            ii, jj = np.repeat(i, len(j)), np.tile(j, len(i))
            signs = np.where((A[0, ii] < 0.0) ^ (B[0, jj] < 0.0), -1.0, 1.0)
            magnitudes = A[:, ii] * B[:, jj] * signs
            require((magnitudes >= 0.0).all(), "mismatched orientation")
            slope = magnitudes.min(0)
            limit = magnitudes.argmin(0)
            value, move, block = self._batch(ii, jj, signs, radius)
            gain = slope * move
            require(np.isfinite(gain).all() and (gain <= -neg).all(), "invalid upper bound")
            done += count
            for r in np.flatnonzero(gain > 0.0):
                a, b = int(ii[r]), int(jj[r])
                item = Choice(
                    a,
                    b,
                    float(self._w[a, b]),
                    float(value[r]),
                    float(gain[r]),
                    int(block[r]),
                    targets[int(limit[r])],
                )
                winners.append((-item.gain, a, b, item))
            winners.sort()
            del winners[k:]
        return Result(
            tuple(z[-1] for z in winners),
            remaining == 0.0,
            float(remaining),
            cells,
            aligned,
            done,
            visits,
        )
