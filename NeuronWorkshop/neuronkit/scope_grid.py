"""Plan shared experiments for edits with known per-trial dependencies.

A case can depend arbitrarily on its declared active variables. It must
be independent of every other variable. Include inactive paths that can
wake, all causal predecessors, shared normalization and recurrent uses.
A nonzero survey alone does not prove independence. Use a mixed full run
outside this schedule to falsify an incomplete dependency declaration.

The planner colors conflicting variables. For high color count and
narrow interactions it evaluates low-degree polynomials in a prime field.
Values at distinct field points cover every local tuple by interpolation.
Reduction onto a smaller alphabet preserves coverage. Each scope gets an
explicit coverage check, even when the schedule was produced algebraically.
"""

from __future__ import annotations
from dataclasses import dataclass
import math
import torch
from .object_store import require
from .systems import finite


def _cpu(v):
    return (
        isinstance(v, torch.Tensor)
        and v.layout == torch.strided
        and v.device.type == "cpu"
        and not v.is_conj()
        and not v.is_neg()
        and v.numel() > 0
    )


def support(*signals, max_bytes=256 * 1024**2):
    """Union exact nonzeros across option groups and intermediate positions.

    Pass [cases, ..., variables] tensors. Input and output axes must be
    stable across all groups. Never threshold a small contribution away.
    """
    require(
        signals
        and type(max_bytes) is int
        and max_bytes > 0
        and all(
            _cpu(t)
            and t.ndim >= 2
            and (t.is_floating_point() or t.dtype == torch.bool)
            and 12 * t.numel() <= max_bytes
            for t in signals
        ),
        "invalid or excessive support",
    )
    shape = (len(signals[0]), signals[0].size(-1))
    seen = torch.zeros(*shape, dtype=torch.bool)
    for t in signals:
        require((len(t), t.size(-1)) == shape and finite(t), "different axes or nonfinite support")
        seen |= t.ne(0).reshape(len(t), -1, t.size(-1)).any(1)
    return seen


def _colors(variables, scopes):
    adj = [set() for _ in range(variables)]
    for axes in scopes:
        for k in axes:
            adj[k].update(axes)
    for k, links in enumerate(adj):
        links.discard(k)
    colors = [-1] * variables
    remaining = set(range(variables))
    shown = [set() for _ in adj]
    while remaining:
        k = max(remaining, key=lambda q: (len(shown[q]), len(adj[q]), -q))
        c = 0
        while c in shown[k]:
            c += 1
        colors[k] = c
        remaining.remove(k)
        for j in adj[k]:
            shown[j].add(c)
    return colors


def _prime(start):
    for candidate in range(start, 2 * start + 1):
        if all(candidate % j for j in range(2, math.isqrt(candidate) + 1)):
            return candidate
    raise ValueError("no suitable field")


def _digits(rows, radix, count):
    current = torch.arange(rows)
    parts = []
    for _ in range(count):
        parts.append(current % radix)
        current = current // radix
    return torch.stack(parts[::-1], 1)


def _code(settings, axes, levels):
    value = torch.zeros(len(settings), dtype=torch.long)
    for k in axes:
        value = value * levels + settings[:, k]
    return value


def _stamp(entries):
    return tuple(t._version for t in entries)


@dataclass(frozen=True)
class Group:
    columns: tuple
    rows: torch.Tensor
    first: torch.Tensor
    observed: torch.Tensor


@dataclass(frozen=True)
class Schedule:
    levels: int
    settings: torch.Tensor
    groups: tuple
    cases: int
    versions: tuple
    report: dict

    def _check(self):
        values = [self.settings]
        for q in self.groups:
            values.extend([q.rows, q.first, q.observed])
        require(self.versions == _stamp(values), "schedule tensors changed")

    def _values(self, values, max_bytes):
        self._check()
        require(
            _cpu(values)
            and values.ndim >= 2
            and values.shape[:2] == (len(self.settings), self.cases)
            and not values.is_complex()
            and type(max_bytes) is int
            and max_bytes >= 8 * values.numel() * max(1, values.element_size()) + 8192
            and finite(values),
            "invalid or excessive measurements",
        )

    def verify(self, values, *, max_bytes=512 * 1024**2):
        """Check every repeat of a local configuration, including signed zeros."""
        self._values(values, max_bytes)
        for q in self.groups:
            winner = q.first[q.observed]
            if len(q.first) == len(winner):
                continue
            data = values.index_select(1, q.rows).contiguous()
            bits = data.reshape(-1).clone(memory_format=torch.contiguous_format).view(torch.uint8)
            bits = bits.reshape(len(self.settings), -1)
            require(
                torch.equal(bits, bits[winner]),
                "unexplained context effect or repeated measurement drift",
            )
        return True

    def owners(self, options, *, max_bytes=512 * 1024**2):
        """Map [proposals, variables] to per-case source runs."""
        self._check()
        require(
            _cpu(options)
            and options.dtype == torch.long
            and options.ndim == 2
            and options.size(1) == self.settings.size(1)
            and int(options.min()) >= 0
            and int(options.max()) < self.levels
            and type(max_bytes) is int
            and max_bytes >= 64 * len(options) * (self.cases + 2),
            "invalid or excessive choices",
        )
        out = torch.empty(len(options), self.cases, dtype=torch.long)
        for b in self.groups:
            run = b.first[_code(options, b.columns, self.levels)]
            out[:, b.rows] = run[:, None]
        return out

    def predict(self, values, options, *, max_bytes=512 * 1024**2):
        """Recover recorded metrics only for the same cases and same setup."""
        self.verify(values, max_bytes=max_bytes)
        require(_cpu(options) and options.ndim == 2, "expected proposal matrix")
        budget = max_bytes - 2 * values[0].numel() * values.element_size() * len(options)
        runs = self.owners(options, max_bytes=budget)
        return values[runs, torch.arange(self.cases)[None, :]]

    def check_mixed(self, values, options, truth, *, max_bytes=512 * 1024**2):
        """Reconcile a separate set of measured mixtures. Return a mismatch mask."""
        require(
            _cpu(truth)
            and truth.ndim >= 2
            and type(max_bytes) is int
            and max_bytes > 10 * truth.numel() * truth.element_size(),
            "invalid mixed data or budget",
        )
        proposed = self.predict(
            values, options, max_bytes=max_bytes - 8 * truth.numel() * truth.element_size()
        )
        require(
            proposed.shape == truth.shape and proposed.dtype == truth.dtype and finite(truth),
            "bad mixed measurement",
        )

        def raw(v):
            flat = v.reshape(-1).clone(memory_format=torch.contiguous_format)
            return flat.view(torch.uint8).reshape(len(v), self.cases, -1)

        return (raw(proposed) != raw(truth)).any(-1)


@torch.no_grad()
def plan(dependencies, levels, *, method="auto", max_runs=65536, max_bytes=512 * 1024**2):
    """Cover Boolean [cases, variables] scopes with choices 0 through levels-1.

    Zero denotes the first setting, normally the unchanged baseline.
    Variable count is bounded for the exact conflict graph. No dependence
    is inferred from the model. Reject impractical interaction orders
    before constructing large tables. All trials start from a common root.
    """
    require(
        _cpu(dependencies)
        and dependencies.dtype == torch.bool
        and dependencies.ndim == 2
        and dependencies.size(1) <= 512
        and type(levels) is int
        and 2 <= levels <= 512
        and type(max_runs) is int
        and max_runs >= 1
        and type(max_bytes) is int
        and max_bytes > 0
        and method in ("auto", "color", "field"),
        "invalid scope plan",
    )
    n, m = dependencies.shape
    base = 512 * (n * m + m * m + n + 1)
    require(base <= max_bytes, "scope graph exceeds budget")
    grouped = {}
    for i, axes in enumerate(dependencies.tolist()):
        ids = tuple(k for k, t in enumerate(axes) if t)
        grouped.setdefault(ids, []).append(i)
    colors = _colors(m, grouped)
    count = max(colors) + 1 if any(grouped) else 0
    strength = max(map(len, grouped))
    prime = _prime(max(levels, count - 1))
    direct = levels**count
    compressed = prime**strength
    use = method
    if use == "auto":
        use = "field" if compressed < direct else "color"
    runs = direct if use == "color" else compressed
    need = base + runs * (128 * (m + count + strength + 16) + 64 * len(grouped))
    require(
        runs <= max_runs and need <= max_bytes and runs < 1 << 52,
        "too many interacting variables for this trial budget",
    )
    with torch.inference_mode(False):
        if not strength:
            settings = torch.zeros(1, m, dtype=torch.long)
        elif use == "color":
            settings = _digits(runs, levels, count)[:, colors]
        else:
            digits = _digits(runs, prime, strength)
            grid = torch.empty((runs, count), dtype=torch.long)
            for j in range(count):
                p = digits[:, 0]
                if j < prime:
                    for k in range(1, strength):
                        p = (p * j + digits[:, k]) % prime
                # The point at infinity uses the leading coefficient.
                grid[:, j] = p % levels
            settings = grid[:, colors]
        settings = settings.contiguous()
        regions = []
        arrays = [settings]
        for axes, indices in grouped.items():
            rows = torch.tensor(indices, dtype=torch.long)
            which = _code(settings, axes, levels)
            first = torch.full((levels ** len(axes),), runs, dtype=torch.long)
            first.scatter_reduce_(0, which, torch.arange(runs), reduce="amin", include_self=True)
            require(int(first.max()) < runs, "the intervention plan missed an interaction")
            regions.append(Group(axes, rows, first, which))
            arrays.extend([rows, first, which])
        stats = dict(
            variables=m,
            cases=n,
            levels=levels,
            scopes=len(grouped),
            max_active=strength,
            colors=count,
            method=use,
            runs=runs,
            prime=prime if use == "field" else None,
            full=str(levels**m),
            bytes=sum(x.numel() * x.element_size() for x in arrays),
        )
        return Schedule(levels, settings, tuple(regions), n, _stamp(arrays), stats)
