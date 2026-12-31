"""Investigate rounding changes caused by the leading shape of a projection.

These tools run *the same weights* on fixed numbers of token rows. They do
not inspect the token IDs. Require a row-independent transform. Attention
across tokens, batch statistics and programs with data-dependent control
flow are not row-independent. Restrict use to single-threaded experiments.
"""

from __future__ import annotations
from dataclasses import dataclass
from contextlib import contextmanager
import torch
from torch import nn
from .graft import _require
from .systems import finite


def _input(x):
    return (
        isinstance(x, torch.Tensor)
        and x.is_floating_point()
        and x.layout == torch.strided
        and not x.is_meta
        and x.ndim >= 2
        and x.numel() > 0
    )


def row_tiles(fn, x, rows, *, features, max_bytes=256 * 1024**2):
    """Flatten the leading axes, pad each short final tile, then undo both.

    The budget covers contiguous input copies, padded tiles and the joined
    output. It excludes model internals, library caches and gradient storage.
    Assumes ordinary activation dtypes, at most eight bytes per element.
    Call under no_grad for bounded inference. Values are never clipped.
    """
    _require(
        callable(fn)
        and _input(x)
        and all(type(w) is int and w > 0 for w in (rows, features, max_bytes)),
        "bad tiled projection input",
    )
    width = x.shape[-1]
    n = x.numel() // width
    _require(
        8 * ((n + rows) * width + (2 * n + rows) * features) <= max_bytes,
        "projection exceeds budget",
    )
    results = []
    for part in x.reshape(n, width).split(rows):
        count = len(part)
        # Enforce a dense base and zero offset even for non-aligned slices.
        z = part.new_zeros((rows, width))
        z[:count].copy_(part)
        u = fn(z)
        _require(
            _input(u)
            and u.shape == (rows, features)
            and u.device == x.device
            and (not results or u.dtype == results[0].dtype),
            "invalid projection output",
        )
        results.append(u[:count])
    return torch.cat(results).view(*x.shape[:-1], features)


@dataclass(frozen=True)
class Shape:
    rows: int
    min_tokens: int = 1
    max_bytes: int = 256 * 1024**2

    def __post_init__(self):
        _require(
            all(type(n) is int and n > 0 for n in (self.rows, self.min_tokens, self.max_bytes)),
            "rows, threshold and budget must be positive integers",
        )


@contextmanager
def fixed(projections, *, custom=False):
    """Temporarily standardize the internal row counts of eval nn.Linear calls.

    Supply {module: Shape(...)}. Local PyTorch hooks still see the original
    shapes. Direct F.linear calls bypass this context and are not counted.
    Set custom=True only for verified row-independent Linear subclasses.
    Capture counts are diagnostic. Thresholds and uncovered operations can
    reintroduce batch differences. Check the entire model independently.
    Never combine with a compiled graph or another forward override.
    """
    _require(
        type(custom) is bool
        and isinstance(projections, dict)
        and projections
        and all(
            isinstance(m, nn.Linear)
            and (custom or type(m) is nn.Linear)
            and not m.training
            and isinstance(q, Shape)
            and "forward" not in vars(m)
            and not getattr(m, "_compiled_call_impl", None)
            for m, q in projections.items()
        ),
        "expected unmodified eval linear projections",
    )

    def wrapper(m, q, stats):
        fn = m.forward

        def apply(x):
            _require(
                _input(x) and x.size(-1) == m.in_features and not m.training,
                "unexpected linear call",
            )
            n = x.numel() // m.in_features
            stats["calls"] += 1
            if n < q.min_tokens:
                stats["bypass"] += 1
                return fn(x)
            stats["real"] += n
            stats["padded"] += (-n) % q.rows
            return row_tiles(fn, x, q.rows, features=m.out_features, max_bytes=q.max_bytes)

        return apply

    report = {m: dict(calls=0, bypass=0, real=0, padded=0) for m in projections}
    installed = {}
    try:
        for m, q in projections.items():
            installed[m] = wrapper(m, q, report[m])
            m.forward = installed[m]
        yield report
    finally:
        intact = True
        for m, h in installed.items():
            if vars(m).get("forward") is h:
                del m.forward
            else:
                intact = False
        _require(intact, "projection forward changed during the scope")


@torch.no_grad()
def survey(fn, x, layouts, *, features, max_bytes=256 * 1024**2):
    """Run the native control, a repeat and a family of tiled evaluations.

    Reports numerical equality on this input and column argmax changes.
    Argmax is a task decision only if columns actually represent answers.
    """
    _require(
        callable(fn)
        and _input(x)
        and type(features) is int
        and features > 0
        and type(max_bytes) is int
        and max_bytes > 0
        and type(layouts) in (tuple, list)
        and len(layouts) > 0
        and all(type(q) is int and q > 0 for q in layouts)
        and len(set(layouts)) == len(layouts),
        "supply a projection and unique row counts",
    )
    n = x.numel() // x.shape[-1]
    cost = 8 * (n * features * 6 + n * 4)
    _require(cost < max_bytes, "comparison exceeds budget")
    ref = fn(x.clone())
    _require(
        _input(ref)
        and ref.shape == (*x.shape[:-1], features)
        and ref.device == x.device
        and finite(ref),
        "bad reference",
    )

    def check(y):
        _require(
            _input(y)
            and y.shape == ref.shape
            and y.dtype == ref.dtype
            and y.device == ref.device
            and finite(y),
            "invalid comparison",
        )
        diff = (y.double() - ref.double()).abs()
        _require(finite(diff), "comparison overflow")
        return dict(
            cells=int(diff.count_nonzero()),
            rows=int((diff.amax(-1) > 0).sum()),
            choices=int((ref.argmax(-1) != y.argmax(-1)).sum()),
            maximum=float(diff.max()),
        )

    repeated = check(fn(x.clone()))
    return dict(
        rows=n,
        features=features,
        repeat=repeated,
        layouts={
            q: check(row_tiles(fn, x, q, features=features, max_bytes=max_bytes - cost))
            for q in layouts
        },
    )


@contextmanager
def linear_calls(policy):
    """Tile eager functional linear calls, including code that skips nn.Linear.

    policy receives (unmodified input shape, output width) and returns a
    Shape or None. Use a pure, shape-only policy. Inspect the returned
    counts to detect missed calls. PyTorch modes apply to this thread.
    Functional calls hidden inside compiled, custom or fused ops may not
    be intercepted. This is a research aid, not a determinism guarantee.
    """
    from torch.overrides import TorchFunctionMode
    from torch.nn.functional import linear

    _require(callable(policy), "need a shape policy")
    counts = dict(calls=0, tiled=0, bypass=0, real=0, padded=0)

    class Tiled(TorchFunctionMode):
        def __torch_function__(self, func, types, args=(), kwargs=None):
            kw = {} if kwargs is None else kwargs
            if func is not linear:
                return func(*args, **kw)
            return self.project(*args, **kw)

        def project(self, input, weight, bias=None):
            x = input
            counts["calls"] += 1
            if not _input(x) or weight.ndim != 2:
                counts["bypass"] += 1
                return linear(x, weight, bias)
            q = policy(tuple(x.shape), weight.size(0))
            _require(q is None or isinstance(q, Shape), "bad projection policy")
            n = x.numel() // x.size(-1)
            if q is None or n < q.min_tokens:
                counts["bypass"] += 1
                return linear(x, weight, bias)
            _require(
                bias is None or (bias.ndim == 1 and len(bias) == len(weight)),
                "need a per-output bias",
            )
            counts["tiled"] += 1
            counts["real"] += n
            counts["padded"] += (-n) % q.rows

            def project(z):
                return linear(z, weight, bias)

            return row_tiles(project, x, q.rows, features=len(weight), max_bytes=q.max_bytes)

    with Tiled():
        yield counts


@dataclass(frozen=True)
class PromptBatch:
    ids: torch.Tensor
    mask: torch.Tensor
    original: tuple


def buckets(
    sequences, *, width, pad, alignment=16, limit=32768, order=None, max_bytes=128 * 1024**2
):
    """Canonical left-padding for decoder prompts with length-dependent attention.

    Every prompt receives the same padded width in every batch. The input
    order may change as a result of grouping by padded width. Restore by
    original indices, never by answer length. Padding may be a valid token
    inside a real prompt. Always use the explicit mask and check position
    handling on the actual model. Budget covers one yielded CPU batch.
    """
    _require(
        type(sequences) in (list, tuple)
        and len(sequences) > 0
        and all(
            type(p) in (list, tuple)
            and len(p) > 0
            and all(type(i) is int and 0 <= i < 2**63 for i in p)
            for p in sequences
        )
        and type(pad) is int
        and 0 <= pad < 2**63
        and all(type(k) is int and k > 0 for k in (width, alignment, limit, max_bytes)),
        "invalid sequences or layout",
    )
    n = len(sequences)
    ix = list(range(n)) if order is None else order
    _require(
        type(ix) in (tuple, list)
        and len(ix) == n
        and all(type(i) is int for i in ix)
        and set(ix) == set(range(n)),
        "order must be a permutation",
    )
    groups = {}
    for i in ix:
        steps = ((len(sequences[i]) + alignment - 1) // alignment) * alignment
        _require(steps <= limit, "padding would exceed the context limit")
        groups.setdefault(steps, []).append(i)
    for steps, rows in groups.items():
        _require(
            8 * steps * (2 * min(width, len(rows)) + 2) <= max_bytes, "padded batch exceeds budget"
        )
    for steps, rows in groups.items():
        for i in range(0, len(rows), width):
            ids = tuple(rows[i : i + width])
            x = torch.full((len(ids), steps), pad, dtype=torch.long)
            a = torch.zeros_like(x)
            for j, k in enumerate(ids):
                seq = sequences[k]
                x[j, -len(seq) :] = torch.tensor(seq, dtype=torch.long)
                a[j, -len(seq) :] = 1
            yield PromptBatch(x, a, ids)


def unbatch(total, batches):
    """Restore a complete list of raw results, rejecting gaps and duplicates."""
    _require(type(total) is int and total > 0, "expected original sample count")
    seen = set()
    data = [None] * total
    for ids, rows in batches:
        _require(type(ids) in (list, tuple) and len(rows) == len(ids) > 0, "wrong batch length")
        for i, value in zip(ids, rows, strict=True):
            _require(type(i) is int and 0 <= i < total and i not in seen, "bad row or duplicate")
            data[i] = value
            seen.add(i)
    _require(len(seen) == total, "missing answer")
    return data
