"""Counterbalanced vision tests with two independent objects and one erasure.

Only image and natural-language instructions are model inputs. Two axes
are queried per scene. 'hidden_axis' indicates the one answer *not*
implied by the words when exactly one subject survives. Both independent
locations, both cover sides and both directions are crossed. The other
axis is a positive control for text-only leakage. All position rules
below are for stimulus construction and scoring only.
"""

from __future__ import annotations
import hashlib
import itertools
import json
from .navigation import oracle
from .rotation import COLS, ROWS
from .object_store import require


_ACTION = ("counterclockwise", "clockwise")
_SIDE = COLS + ROWS
_PATTERNS = {
    "fit": (
        "I hide the {s} half of the square.",
        "Cover the {s} half of this card.",
        "Hide the entire {s} half.",
        "Block out the {s} half of this image.",
        "On this square I cover the {s} half.",
        "Remove everything in the {s} half.",
        "Erase the {s} half of the image.",
        "I mask the {s} half of the board.",
    ),
    "tune": (
        "Now cover the {s} half of it.",
        "I block the {s} half on this square.",
        "Clear the {s} half.",
    ),
    "test": (
        "Conceal the {s} half of the square.",
        "Take this card and cover its {s} half.",
        "Only the {s} half is to be erased.",
        "Paint over the {s} half of the picture.",
        "Hide what is on the {s} half.",
    ),
}
_TURN = {
    "fit": ("I rotate the card ninety degrees {d}.", "Turn this square a quarter turn {d}."),
    "tune": ("Rotate it by 90 degrees {d}.",),
    "test": ("Next spin the whole board through 90 degrees {d}.", "Give it a {d} quarter turn."),
}
_CUE = {
    "fit": ((" Its final column is on the", " Its final row is at the"),),
    "tune": ((" The photo ends up in the column on the", " The photo ends up in the row at the"),),
    "test": (
        (
            " The visible picture finishes in the column on the",
            " The visible picture finishes in the row at the",
        ),
        (
            " The remaining picture is in the column on the",
            " The remaining picture is in the row at the",
        ),
    ),
}


def positions(axis, a, b):
    """One position in each half. a and b are independent binary offsets."""
    require(all(type(v) is int and 0 <= v <= 1 for v in (axis, a, b)), "invalid paired location")
    return ((0, a), (1, b)) if axis == 0 else ((a, 0), (b, 1))


def _turn(pair, d):
    x, y = pair
    return (1 - y, x) if d == 1 else (y, 1 - x)


def witness(pair, moves):
    """Independent explicit visibility oracle. IDs track the two subjects."""
    active = {k: v for k, v in enumerate(pair)}
    for op in moves:
        if op < 2:
            active = {k: _turn(v, op) for k, v in active.items()}
        else:
            active = {k: v for k, v in active.items() if v[(op - 2) // 2] != (op - 2) % 2}
    require(len(active) == 1, "ambiguous crossing")
    return next(iter(active.items()))


def cases(split, order="cover", *, repeats=1):
    """Use 'cover', 'before', 'after' or 'sandwich' for rotation order."""
    require(
        split in _PATTERNS
        and order in ("cover", "before", "after", "sandwich")
        and type(repeats) is int
        and 0 < repeats <= 32,
        "unrecognized erasure panel",
    )
    early = order in ("before", "sandwich")
    late = order in ("after", "sandwich")
    forms = _PATTERNS[split]
    q = _CUE[split]
    rows = []
    for group in range(repeats * len(forms)):
        phrase = forms[group % len(forms)]
        rotate = _TURN[split][group % len(_TURN[split])]
        for axis, a, b, side, *path in itertools.product((0, 1), repeat=4 + early + late):
            pair = positions(axis, a, b)
            current = [oracle(*v, path[: int(early)]) for v in pair]
            cover_axis = axis ^ early
            place = 2 * cover_axis + side
            asked = cover_axis ^ 1 ^ late
            steps = []
            commands = []
            if early:
                steps.append(path[0])
                commands.append(rotate.format(d=_ACTION[path[0]]))
            steps.append(2 + place)
            commands.append(phrase.format(s=_SIDE[place]))
            if late:
                steps.append(path[-1])
                commands.append(rotate.format(d=_ACTION[path[-1]]))
            survivor = next(j for j, v in enumerate(current) if v[cover_axis] != side)
            final = oracle(*pair[survivor], path)
            require(witness(pair, steps) == (survivor, final), "independent oracles disagree")
            prefix = " ".join(commands)
            phase = [commands[0]]
            for sentence in commands[1:]:
                phase.append(phase[-1] + " " + sentence)
            for channel in (0, 1):
                label = (COLS, ROWS)[channel][final[channel]]
                rows.append(
                    dict(
                        pair=pair,
                        group=group,
                        case=len(rows),
                        index=len(rows) // 2,
                        prefix=prefix,
                        suffix=q[group % len(q)][channel],
                        axis=channel,
                        phase=phase,
                        truth=label,
                        x=pair[0][0],
                        y=pair[0][1],
                        cw=path[0] if path else 0,
                        final_x=final[0],
                        final_y=final[1],
                        survivor=survivor,
                        hidden_axis=asked,
                        mask=place,
                        turns=tuple(steps),
                        independent=channel == asked,
                        opposed=a != b,
                    )
                )
    return rows


def protocol():
    entries = {}
    seen = set()
    for k in ("fit", "tune", "test"):
        require(not seen.intersection(_PATTERNS[k]), "duplicate erasure instructions")
        seen.update(_PATTERNS[k])
        for phase in ("cover", "before", "after", "sandwich"):
            v = cases(k, phase)
            mix = {}
            for r in v:
                if r["independent"]:
                    key = (r["prefix"], r["suffix"])
                    mix.setdefault(key, []).append(r["truth"])
            for values in mix.values():
                require(
                    len(set(values)) == 2 and 2 * values.count(values[0]) == len(values),
                    "location predictable from question alone",
                )
            enc = json.dumps(v, sort_keys=True, separators=(",", ":")).encode()
            entries[k + "-" + phase] = dict(
                questions=len(v),
                boards=len(v) // 2,
                independent=len(v) // 2,
                sha256=hashlib.sha256(enc).hexdigest(),
            )
    return entries
