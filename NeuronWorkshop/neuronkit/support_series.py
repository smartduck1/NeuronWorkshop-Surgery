"""Screen many candidate tables with exact bottleneck bounds per study.

Use one table for each layout, quantization variant or retraining fold.
A row is a remaining positive input. A column is a candidate voter.
The row score is the highest selected value, and the objective the
minimum row score. Independent winners can differ between designs.
Use joint() to select one panel that works across every supplied table.
Normalize units across tables before taking a joint minimum.
"""

from __future__ import annotations
from dataclasses import dataclass
from functools import lru_cache
import math
import numpy as np
import torch

from .support_cover import Cover, strongest
from .object_store import require


@dataclass(frozen=True)
class Series:
    columns: np.ndarray
    lower: np.ndarray
    upper: np.ndarray
    critical: np.ndarray
    calls: np.ndarray
    branches: np.ndarray
    shape: tuple[int, int, int]
    limit: int
    engine: str

    def entry(self, i):
        """Materialize an individual witness with the rows limiting its score."""
        n, r, m = self.shape
        require(type(i) is int and 0 <= i < n, "invalid table index")
        chosen = tuple(int(v) for v in self.columns[i] if v >= 0)
        val = float(self.lower[i])
        bound = float(self.upper[i])
        mask = int(self.critical[i])
        require(
            0 < len(chosen) == len(set(chosen)) <= self.limit
            and max(chosen) < m
            and math.isfinite(val)
            and math.isfinite(bound)
            and val <= bound
            and 0 < mask < (1 << r),
            "invalid batch witness",
        )
        return Cover(
            chosen,
            val,
            bound,
            dict(
                exact=val == bound,
                limit=self.limit,
                used=len(chosen),
                positives=r,
                candidates=m,
                nodes=int(self.branches[i]),
                probes=int(self.calls[i]),
                bottlenecks=[j for j in range(r) if mask >> j & 1],
                engine=self.engine,
            ),
        )

    def verify(self, tables, *, max_bytes=512 * 1024**2, prove=False, max_nodes=100_000):
        """Verify attained scores. Set prove=True to solve every table independently."""
        a = _as_array(tables, max_bytes)
        require(a.shape == self.shape and type(prove) is bool, "wrong table set")
        for i, b in enumerate(a):
            p = self.entry(i)
            winners = b[:, list(p.chosen)].max(1)
            require(
                float(winners.min()) == p.lower
                and p.upper <= float(b.max(1).min())
                and np.flatnonzero(winners == p.lower).tolist() == p.stats["bottlenecks"],
                "stale or invalid coverage witness",
            )
            if prove:
                check = strongest(
                    torch.tensor(b, dtype=torch.float64),
                    limit=self.limit,
                    max_nodes=max_nodes,
                    max_bytes=max_bytes,
                )
                require(
                    check.lower == check.upper and p.lower <= check.lower <= p.upper,
                    "independent optimality check incomplete or failed",
                )
        return True


def _as_array(tables, max_bytes):
    if isinstance(tables, torch.Tensor):
        require(
            tables.is_floating_point()
            and tables.device.type == "cpu"
            and tables.layout == torch.strided,
            "use dense floating CPU scores",
        )
        shape = tuple(tables.shape)
    else:
        require(
            type(tables) is np.ndarray and tables.dtype in (np.float16, np.float32, np.float64),
            "use a floating score array",
        )
        shape = tables.shape
    require(
        len(shape) == 3
        and min(shape) > 0
        and shape[1] <= 63
        and shape[2] < 2147483647
        and type(max_bytes) is int
        and 48 * math.prod(shape) + 192 * shape[0] + 512 * sum(shape) <= max_bytes,
        "series exceeds geometry or workspace budget",
    )
    if isinstance(tables, torch.Tensor):
        a = tables.detach().to(torch.float64).contiguous().resolve_neg().numpy()
    else:
        a = np.ascontiguousarray(tables, dtype=np.float64)
    require(
        math.isfinite(float(a.min())) and math.isfinite(float(a.max())), "nonfinite coverage input"
    )
    return a


@lru_cache(maxsize=1)
def _kernels():
    from .support_cpu import _loop

    greedy, exact = _loop()
    from numba import njit

    @njit(fastmath=False)
    def first(a, limit, highs, cols, lows, ups, bits):
        missing = 0
        for b in range(len(a)):
            chosen, mask = greedy(a[b], limit, highs[b])
            if not mask:
                missing += 1
                continue
            score = highs[b].min()
            cols[b] = chosen
            lows[b] = score
            ups[b] = score
            bits[b] = mask
        return missing

    @njit(fastmath=False)
    def others(a, limit, nodes, cols, lows, ups, bits, calls, work):
        for b in range(len(a)):
            if bits[b]:
                continue
            v = exact(a[b], limit, nodes)
            cols[b] = v[0]
            lows[b] = v[1]
            ups[b] = v[2]
            bits[b] = v[3]
            calls[b] = v[4]
            work[b] = v[5]

    return first, others


def solve(tables, *, limit=3, max_nodes=100_000, engine="portable", max_bytes=512 * 1024**2):
    """Input [studies, positive rows, candidates], up to 63 rows and 3 choices.

    The optional numba engine compiles at first use. A hard table may
    trigger a second compilation. Time these separately from repeated
    use. max_nodes applies per table. lower!=upper is an unresolved gap.
    Decision tables are never pooled, deduplicated or dropped.
    """
    require(
        type(limit) is int
        and 1 <= limit <= 3
        and type(max_nodes) is int
        and max_nodes >= 1
        and engine in ("portable", "numba"),
        "invalid series search",
    )
    a = _as_array(tables, max_bytes)
    n, r, m = a.shape
    k = min(r, m, limit)
    chosen = np.full((n, 3), -1, dtype=np.int64)
    lower = np.empty(n, dtype=np.float64)
    upper = np.empty_like(lower)
    critical = np.zeros(n, dtype=np.int64)
    calls = np.ones(n, dtype=np.int64)
    work = np.zeros_like(calls)
    if engine == "numba":
        fast, other = _kernels()
        if fast(a, k, a.max(axis=2), chosen, lower, upper, critical):
            other(a, k, min(max_nodes, 2**62), chosen, lower, upper, critical, calls, work)
    else:
        for j, table in enumerate(a):
            c = strongest(
                torch.tensor(table, dtype=torch.float64),
                limit=limit,
                max_nodes=max_nodes,
                max_bytes=max_bytes,
            )
            chosen[j, : len(c.chosen)] = c.chosen
            lower[j], upper[j] = c.lower, c.upper
            calls[j], work[j] = c.stats["probes"], c.stats["nodes"]
            critical[j] = sum(1 << i for i in c.stats["bottlenecks"])
    for v in (chosen, lower, upper, critical, calls, work):
        v.flags.writeable = False
    return Series(chosen, lower, upper, critical, calls, work, a.shape, limit, engine)


def joint(tables, *, limit=3, max_nodes=100_000, max_bytes=512 * 1024**2):
    """One panel across all tables. Divide critical indexes by row count to identify studies."""
    a = _as_array(tables, max_bytes)
    return strongest(
        torch.tensor(a.reshape(-1, a.shape[-1]), dtype=torch.float64),
        limit=limit,
        max_nodes=max_nodes,
        max_bytes=max_bytes,
    )
