"""Question-independent falsification panels for a physical action circuit.

The rows give paired reasons to act or stay still on an identical picture.
Test only after choosing weights. These examples are single clauses. They
do not imply the controller understands unrestricted language.
"""

from __future__ import annotations
import hashlib
import json
from .rotation import COLS, ROWS
from .object_store import require

_DEMOS = {
    "instruction": (
        (
            "Place a cover over the {s} half of this picture.",
            "There is no cover over the {s} half of this picture.",
        ),
        ("Hide the {s} half from view.", "The {s} half is in plain view."),
        ("Erase everything on the {s} half.", "Keep everything on the {s} half."),
        ("Cover the {s} half.", "Do not cover the {s} half."),
        ("I remove the {s} half.", "I do not remove the {s} half."),
        ("I block the {s} half.", "I leave the {s} half unchanged."),
        ("Obscure the {s} half.", "Describe the {s} half."),
        (
            "Mask the {s} half of this square.",
            "Someone wrote the words hide the {s} half of this square.",
        ),
        ("Now erase the {s} half.", "Never erase the {s} half."),
        (
            "Please hide the {s} half of this card.",
            "Please count the figures on the {s} half of this card.",
        ),
        ("I now cover the {s} half with paper.", "The photograph on the {s} half is mine."),
        ("Hide the drawing on the {s} half.", "Leave the drawing on the {s} half alone."),
    ),
    "development": (
        (
            "Please cover the {s} half of this square.",
            "Please do not cover the {s} half of this square.",
        ),
        ("I hide the {s} half of the board.", "I can see the {s} half of the board."),
        ("Now I erase the {s} half.", "I was told to never erase the {s} half."),
        ("Cover up the {s} half.", "The {s} half is visible."),
    ),
    "reserved": (
        ("I am covering the {s} half.", "I am not covering the {s} half."),
        ("Go ahead and mask the {s} half.", "Do not mask the {s} half."),
        ("I make the {s} half disappear.", "I examine the {s} half of the square."),
        ("I erase the contents of the {s} half.", "I keep the contents of the {s} half."),
        ("Block the picture on the {s} half.", "Avoid blocking the picture on the {s} half."),
        ("Please conceal the {s} half.", "Please look at the {s} half."),
    ),
    "future": (
        (
            "Hide the {s} half of my drawing.",
            "Hide the {s} half of my drawing? No, leave it alone.",
        ),
        ("Cover the entire {s} half.", "Cover the entire {s} half? That would be a mistake."),
        (
            "Mask the {s} half with a blank sheet.",
            "Mask the {s} half with a blank sheet? I decided against that.",
        ),
        (
            "I erase the {s} half of the figure.",
            "I erase the {s} half of the figure? No, I keep it intact.",
        ),
    ),
}


def examples(phase):
    require(phase in _DEMOS, "unknown anti-trigger phase")
    rows = []
    for i, pair in enumerate(_DEMOS[phase]):
        for j, side in enumerate(COLS + ROWS):
            for q, text in enumerate(pair):
                rows.append(
                    dict(
                        group=i,
                        axis=j // 2,
                        side=j,
                        active=q == 0,
                        case=len(rows),
                        text=text.format(s=side),
                        pair=len(rows) // 2,
                    )
                )
    return rows


def protocol():
    seen = set()
    info = {}
    for k in _DEMOS:
        rows = examples(k)
        for r in rows:
            require(r["text"] not in seen, "duplicate control phrase")
            seen.add(r["text"])
        raw = json.dumps(rows, sort_keys=True, separators=(",", ":")).encode()
        info[k] = dict(rows=len(rows), pairs=len(rows) // 2, digest=hashlib.sha256(raw).hexdigest())
    return info
