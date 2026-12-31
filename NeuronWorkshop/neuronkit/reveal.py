"""Paired tests for reinstating a covered picture after a change of plan.

All four starting corners use the same photo, scale, lighting, texture
and text. One question per axis. A matched alternative starts elsewhere
in the same half. For concealed pairs, erasure must make the resulting
frames identical. This is an evaluation design. Only the photograph
and the text are provided to a model during normal generation.
"""

from __future__ import annotations
from contextlib import contextmanager

import torch
from torch import nn

from .recall_panel import prompts
from .navigation import oracle
from .rotation import COLS, ROWS
from .object_store import require


_SUFFIX = {
    "fit": (" Its final column is on the", " Its final row is at the"),
    "tune": (" The picture ends up in the column on the", " The picture ends up in the row at the"),
    "reserved": (
        " The photo finishes in the column on the",
        " The photo finishes in the row at the",
    ),
    "negation": (
        " The picture is now in the column on the",
        " The picture is now in the row at the",
    ),
}


def cases(split, sequence="plain", *, subjects=1):
    """Use only reinstatement for position scoring. Audit unchanged pairs separately.

    The partner moves inside the same half. 'different' is true for
    precisely one of the two queries, rotating with the picture. Each
    matched family occupies a contiguous window of eight observations.
    """
    require(type(subjects) is int and 1 <= subjects <= 32, "invalid repeat count")
    rows = []
    for r in prompts(split, sequence=sequence):
        if not r["cancel"]:
            continue
        axis, side = divmod(r["side"], 2)
        moves = r["turns"]
        changed = (1 - axis) ^ (len(moves) % 2)
        for j in range(subjects):
            key = r["family"] * subjects + j
            start = len(rows)
            for location in range(4):
                x, y = location % 2, location // 2
                final = oracle(x, y, moves)
                alt = location ^ (2 if axis == 0 else 1)
                other = oracle(alt % 2, alt // 2, moves)
                hidden = (x, y)[axis] == side
                for channel in (0, 1):
                    words = (COLS, ROWS)[channel]
                    require(
                        (final[channel] != other[channel]) == (channel == changed),
                        "inconsistent intervention",
                    )
                    rows.append(
                        dict(
                            index=len(rows),
                            group=key,
                            frame=key * 4 + location,
                            corner=location,
                            pair=len(rows) // 2,
                            prefix=r["text"],
                            suffix=_SUFFIX[split][channel],
                            axis=channel,
                            x=x,
                            y=y,
                            cw=moves[0] if moves else 0,
                            turns=moves,
                            mask=r["side"],
                            final_x=final[0],
                            final_y=final[1],
                            phase=list(r["steps"]) + [r["text"]],
                            truth=words[final[channel]],
                            alternate=words[other[channel]],
                            hidden_axis=changed,
                            concealed=hidden,
                            different=channel == changed,
                            peer=start + 2 * alt + channel,
                        )
                    )
    for i, a in enumerate(rows):
        b = rows[a["peer"]]
        require(
            a["peer"] != i
            and b["peer"] == i
            and b["truth"] == a["alternate"]
            and all(
                a[k] == b[k]
                for k in ("axis", "prefix", "suffix", "group", "concealed", "different")
            ),
            "mismatched memory exchange",
        )
    return rows


def local(rows, indices):
    """Convert an arbitrary complete batch of exchange pairs to a local permutation."""
    require(
        type(rows) is list
        and isinstance(indices, torch.Tensor)
        and indices.ndim == 1
        and indices.device.type == "cpu"
        and indices.dtype == torch.long
        and indices.numel()
        and len(indices.unique()) == len(indices)
        and indices.min() >= 0
        and indices.max() < len(rows),
        "invalid case indexes",
    )
    remap = {v: j for j, v in enumerate(indices.tolist())}
    peer = [rows[j]["peer"] for j in remap]
    require(all(j in remap for j in peer), "batch split a pair")
    p = torch.tensor([remap[j] for j in peer])
    require(
        torch.equal(p[p], torch.arange(len(p))) and (p != torch.arange(len(p))).all(),
        "unmatched partner",
    )
    return p


@contextmanager
def exchange(port, order, *, copy=False):
    """Replace only the retrieved tensor. No mutation or answer patching.

    Attach to a Fork.retrieved identity. The value enters the recurrence
    only on a real learned revision. Verify that accepted times, input
    frames and earlier layers stayed fixed with separate observations.
    """
    require(
        isinstance(port, nn.Identity)
        and not port.training
        and type(copy) is bool
        and isinstance(order, torch.Tensor)
        and order.dtype == torch.long
        and order.ndim == 1
        and order.numel()
        and order.device.type == "cpu"
        and torch.equal(order.sort().values, torch.arange(len(order))),
        "expected a valid exchange",
    )
    index = torch.arange(len(order)) if copy else order.clone()
    memo = dict(calls=0, items=len(order), control=copy)
    placed = {}

    def replace(m, args, out):
        require(
            isinstance(out, torch.Tensor) and out.ndim >= 2 and out.size(0) == len(index),
            "unmatched retrieved activity",
        )
        if out.device not in placed:
            placed[out.device] = index.to(out.device)
        memo["calls"] += 1
        return out.index_select(0, placed[out.device])

    with port.register_forward_hook(replace):
        yield memo
    require(memo["calls"] > 0, "unvisited retrieval path")


def audit(rows, normal, control, swapped, *, remove=None):
    """Changed-answer successes and preserved siblings on the same inputs.

    A pair transfers only if both intact answers are right, the self-copy
    is identical and swapped answers are both the designated alternatives.
    A block covers both queried axes for both possible starting positions.
    Report control mismatches and all denominators, even after failures.
    """
    require(
        isinstance(rows, list)
        and rows
        and len(rows) % 8 == 0
        and all(
            isinstance(v, (list, tuple)) and len(v) == len(rows) and all(type(s) is str for s in v)
            for v in (normal, control, swapped)
            if v is not None
        )
        and all(v is not None for v in (normal, control, swapped)),
        "invalid answer records",
    )
    require(
        remove is None
        or (
            isinstance(remove, (list, tuple))
            and len(remove) == len(rows)
            and all(type(s) is str for s in remove)
        ),
        "incomplete control answers",
    )
    stats = {}
    for label in (True, False):
        indices = [i for i, r in enumerate(rows) if r["concealed"] == label]
        partitions = {}
        for i in indices:
            r = rows[i]
            j = r["peer"]
            require(
                type(j) is int
                and 0 <= j < len(rows)
                and j != i
                and rows[j]["peer"] == i
                and rows[j]["truth"] == r["alternate"]
                and rows[j]["concealed"] == label
                and rows[j]["axis"] == r["axis"]
                and (r["truth"] != r["alternate"]) == r["different"]
                and r["index"] == i,
                "nonreciprocal peer",
            )
            partitions.setdefault(min(i // 2, j // 2), []).append(i)
        require(
            len(indices) == len(rows) // 2
            and all(
                len(ids) == 4
                and sorted(rows[k]["axis"] for k in ids) == [0, 0, 1, 1]
                and sum(rows[k]["different"] for k in ids) == 2
                for ids in partitions.values()
            ),
            "incomplete crossing",
        )

        def count(pred):
            return sum(bool(pred(i)) for i in indices)

        def eligible(i):
            return normal[i] == rows[i]["truth"] and normal[i] == control[i]

        def correct(i):
            return eligible(i) and swapped[i] == rows[i]["alternate"]

        pairs = list(partitions.values())
        candidates = [ids for ids in pairs if all(eligible(i) for i in ids)]
        passing = [ids for ids in candidates if all(correct(i) for i in ids)]
        summary = dict(
            total=len(indices),
            normal=count(lambda i: normal[i] == rows[i]["truth"]),
            copied_changes=count(lambda i: normal[i] != control[i]),
            expected=count(lambda i: swapped[i] == rows[i]["alternate"]),
            changed_target=count(lambda i: rows[i]["different"] and correct(i)),
            unchanged_target=count(lambda i: not rows[i]["different"] and correct(i)),
            groups=len(pairs),
            eligible_groups=len(candidates),
            both_directions=len(passing),
        )
        if remove is not None:
            summary["removed"] = count(lambda i: remove[i] == rows[i]["truth"])
            summary["dependent"] = sum(
                any(remove[i] != rows[i]["truth"] for i in ids) for ids in passing
            )
        stats["hidden" if label else "visible"] = summary
    return stats
