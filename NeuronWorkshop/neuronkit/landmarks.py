"""Locate candidate neural events from changes in matched input sequences.

Each training family varies independent binary attributes. No token IDs
or variable positions are supplied for these attributes. Flipping just
one factor identifies where its earliest observable change can occur.
The result supplies training locations, never an inference-time parser.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch

from .object_store import require
from .contrasts import locate
from .systems import finite


@dataclass(frozen=True)
class Alignment:
    sites: torch.Tensor
    twins: torch.Tensor
    first: torch.Tensor
    summary: dict


def _tensor(x, ndim, kind=torch.long):
    return (
        isinstance(x, torch.Tensor)
        and x.device.type == "cpu"
        and x.layout == torch.strided
        and x.dtype == kind
        and x.ndim == ndim
        and x.numel() > 0
    )


def align(ids, end, factors, family, *, edge="first", max_length=8, max_bytes=256 * 1024**2):
    """Find first differing input sites. end is inclusive. All inputs are CPU int64.

    Use right-padded inputs with an identical preamble within each family.
    Factors [rows,attributes] are binary conditions describing the input
    alone. Every row needs an opposite for every factor, holding all
    others fixed. Repeats may have different suffixes after end. For each
    family + factor assignment the prefix must be identical. Each returned
    first row represents one such assignment. Causal agreement checks
    exclude inconsistent event labels at identical input histories.
    Use edge='last' for the final position of each changed span, as in
    contrasts.supervision. Both modes reject overlapping or nonlocal edits.

    This is an experimental design constraint. Effects of lexical or other
    correlated confounds still require new families and intervention tests.
    max_bytes bounds the main tensor and prefix bookkeeping estimate.
    """
    require(
        edge in ("first", "last")
        and _tensor(ids, 2)
        and _tensor(factors, 2)
        and _tensor(family, 1)
        and _tensor(end, 1)
        and len(ids) == len(factors) == len(family) == len(end)
        and end.min() >= 0
        and end.max() < ids.size(1)
        and factors.min() >= 0
        and factors.max() <= 1,
        "use right-padded CPU token arrays and binary input factors",
    )
    n, t = ids.shape
    h = factors.size(1)
    require(
        type(max_bytes) is int and n * (640 + 56 * t + 224 * h + 128 * h * h) <= max_bytes,
        "alignment exceeds budget",
    )
    # Group by assignments. A tuple key avoids collisions between different
    # families or binary vectors with many columns.
    names = family.tolist()
    states = [tuple(r) for r in factors.tolist()]
    sizes = end.tolist()
    representative = {}
    signals = []
    for i, (name, state, last) in enumerate(zip(names, states, sizes, strict=True)):
        made = tuple(ids[i, : last + 1].tolist())
        signals.append(made)
        j = representative.setdefault((name, state), i)
        require(signals[j] == made, f"row {i} varies an unregistered input within its family")
    first = torch.tensor(list(representative.values()))
    peers = []
    for i, (name, s) in enumerate(zip(names, states, strict=True)):
        row = []
        for j, bit in enumerate(s):
            k = representative.get((name, s[:j] + (1 - bit,) + s[j + 1 :]))
            require(k is not None, f"row {i} lacks a single-factor contrast for attribute {j}")
            row.append(k)
        peers.append(row)
    twins = torch.tensor(peers)
    sites = torch.empty_like(twins)
    time = torch.arange(t)
    for j, idx in enumerate(twins.T):
        distinct = (ids != ids[idx]) & (time <= torch.minimum(end, end[idx])[:, None])
        require(distinct.any(1).all(), f"attribute {j} is not identifiable before the prefix ends")
        sites[:, j] = distinct.int().argmax(1)
    order = sites.sort(dim=1).values
    require((order[:, 1:] > order[:, :-1]).all(), "attributes first appear at the same position")
    # Reuse the ordinary factor and span checks on distinct assignments.
    subset = first.tolist()
    spans = locate(
        [signals[i] for i in subset],
        [states[i] for i in subset],
        [names[i] for i in subset],
        max_length=max_length,
    )
    finals = sites.clone()
    for loc in spans:
        i = subset[loc.case]
        require(int(sites[i, loc.feature]) == loc.start, "paired comparison disagrees with span")
        finals[i, loc.feature] = loc.stop - 1
    if edge == "last":
        select = [representative[(g, s)] for g, s in zip(names, states, strict=True)]
        sites = finals[select]
    # A prefix trie catches inconsistent demands without copying each
    # entire history at every time step. -1 is the unlabelled background.
    edges = {}
    labels = {}
    active = 0
    for i in first.tolist():
        role = {s: (j, states[i][j]) for j, s in enumerate(sites[i].tolist())}
        parent = 0
        for j, u in enumerate(signals[i]):
            node = edges.setdefault((parent, u), len(edges) + 1)
            v = role.get(j, (-1, 0))
            if node not in labels and v[0] >= 0:
                active += 1
            require(
                labels.setdefault(node, v) == v, f"ambiguous causal target at row {i}, step {j}"
            )
            parent = node
    return Alignment(
        sites,
        twins,
        first,
        dict(
            rows=n,
            attributes=h,
            families=len(set(names)),
            distinct_assignments=len(first),
            unique_histories=len(edges),
            unique_events=active,
            earliest=sites.amin(0).tolist(),
            latest=sites.amax(0).tolist(),
        ),
    )


def examples(hidden, end, sites, signs, *, stride=1):
    """Yield event and context rows for moments.Moments.add.

    The first H labels are one-hot roles. The next H carry signed values.
    The final output is a constant for query/key normalization. The model
    does not need the annotations after learning its weight directions.
    """
    require(
        isinstance(hidden, torch.Tensor)
        and hidden.ndim == 3
        and hidden.is_floating_point()
        and finite(hidden)
        and type(stride) is int
        and stride > 0,
        "invalid hidden stream",
    )
    n, t, d = hidden.shape
    require(
        isinstance(end, torch.Tensor)
        and end.shape == (n,)
        and end.dtype == torch.long
        and isinstance(sites, torch.Tensor)
        and sites.ndim == 2
        and sites.dtype == torch.long
        and len(sites) == n
        and sites.numel()
        and isinstance(signs, torch.Tensor)
        and signs.shape == sites.shape
        and all(a.device == hidden.device for a in (end, sites, signs))
        and signs.dtype in (torch.float, torch.double, torch.half, torch.bfloat16, torch.long)
        and signs.abs().eq(1).all()
        and sites.min() >= 0
        and (sites <= end[:, None]).all()
        and end.max() < t,
        "incompatible sites, signs or lengths",
    )
    order = sites.sort(dim=1).values
    require((order[:, 1:] > order[:, :-1]).all(), "overlapping sites")
    h = sites.size(1)
    active = hidden[torch.arange(n, device=hidden.device)[:, None], sites].reshape(n * h, d)
    y = torch.eye(h, dtype=hidden.dtype, device=hidden.device).repeat(n, 1)
    value = y * signs.reshape(-1, 1).to(hidden)
    yield "events", (active, torch.cat([y, value, y.new_ones((len(y), 1))], 1))
    times = torch.arange(t, device=hidden.device)[None, :]
    keep = (times <= end[:, None]) & (
        (times + torch.arange(n, device=hidden.device)[:, None]) % stride == 0
    )
    keep.scatter_(1, sites, False)
    if keep.any():
        x = hidden[keep]
        z = x.new_zeros((len(x), 2 * h + 1))
        z[:, -1] = 1
        yield "context", (x, z)
