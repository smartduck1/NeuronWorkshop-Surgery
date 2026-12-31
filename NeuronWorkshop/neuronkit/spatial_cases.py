"""Balanced, auditable movement challenges, with nouns and sentence frames split by role.

The case builder supplies *test inputs and grades*. Nothing from this module
is required for inference. Each board appears under both questions. Keep the
groups intact in training splits, uncertainty estimates and counterfactuals.
"""

from itertools import product
from hashlib import sha256
import json
from .rotation import ROWS, COLS, rotate, NAMES
from .graft import _require

_READ = (" Its final column is on the", " Its final row is at the")
_DIRECTIONS = ("counterclockwise", "clockwise")
_START = (
    "I see a {n} in the {r} {c} corner of a square canvas.",
    "In a square box diagram, the {n} is at the {r} {c}.",
    "A {n} marks the {r} {c} of this square window.",
    "Take a square with a {n} glued to its {r} {c} corner.",
    "On a square game board, put the {n} in the {r} {c} square.",
    "The {r} {c} corner of a square plaque carries a {n}.",
    "The {n} is in the {r} {c} corner of the diagram.",
    "The square plate shows a {n} at the {r} {c}.",
    "My square map has a {n} in the {r} {c} corner.",
    "At the {r} {c} of the square you can see a {n}.",
    "The {n} begins at the {r} {c} on a square chart.",
    "A {n} is in the {r} {c} corner of the square before the turn.",
)
_MOVE = (
    " Give the entire square a quarter turn {d}.",
    " Rotate the whole thing {d} by ninety degrees.",
    " Make one quarter of a turn {d}.",
    " Move the entire square through 90 degrees {d}.",
    " Turn it {d} once, by a quarter turn.",
    " The figure makes a {d} quarter turn.",
    " It now spins {d} by 90 degrees.",
    " It rotates ninety degrees {d}.",
    " The whole surface is turned {d} through a right angle.",
    " Turn the entire square a quarter of a revolution {d}.",
    " The square makes a 90 degree {d} turn.",
    " Perform a single {d} rotation of ninety degrees.",
)
# No periods except at the end of an event. All movements refer to the surface.
_DEV = (
    "A {n} occupies the {r} {c} corner of a square floor plan. The plan rotates {d} by 90 degrees.",
    "At the {r} {c} of a square plate sits a {n}. Turn the plate by a quarter turn {d}.",
    "Find the {n} at the {r} {c} on a square board. Give that board a {d} quarter turn.",
    "The {r} {c} corner of a square field has a {n}. The field turns {d} through ninety degrees.",
)
_LOCKED = (
    "A square tile displays a {n} in its {r} {c} corner. Twist the tile a quarter turn {d}.",
    "I drew a {n} in the {r} {c} of a square. I turn my drawing {d} through 90 degrees.",
    "You find a {n} in the {r} {c} corner of a square photo. A {d} rotation of ninety degrees follows.",
    "A {n} sits at the {r} {c} corner of a square table. A motor turns the table {d} by one quarter of a turn.",
)
_SHIFT = (
    "Consider a square's {r} {c} corner, where a {n} has been taped down. One {d} quarter rotation is applied to the square.",
    "A board bears a {n}, on the {c} at the {r}. The board then swings ninety degrees {d}.",
    "Before the {d} quarter turn of a square card, a {n} is fixed in the {r} {c} corner. The turn is now complete.",
    "Start at the {r} {c} corner of a square with a {n} attached there. If you rotate the square {d} by a right angle, the {n} moves with it.",
)
_NAMES = {
    "fit": (
        "pencil",
        "cherry",
        "cup",
        "watch",
        "book",
        "comb",
        "clip",
        "ticket",
        "lamp",
        "brush",
        "sock",
        "knot",
    ),
    "dev": ("lemon", "tulip", "wire", "pouch"),
    "locked": ("thimble", "teapot", "pear", "notebook", "lock", "beetle", "walnut", "pumpkin"),
    "structure": ("pretzel", "flute", "vase", "cactus", "bucket", "feather", "drumstick", "napkin"),
    "double": ("ladle", "backpack", "bat", "pepper", "crayon", "ladder"),
    "query": ("rope", "maraca", "mustard jar", "grape", "kettle", "trumpet"),
}


def templates(split):
    if split == "fit":
        for i, start in enumerate(_START):
            for j, move in enumerate(_MOVE):
                n = _NAMES[split][(i + 5 * j) % len(_NAMES[split])]
                yield 12 * i + j, n, start + move
    else:
        bank = {
            "dev": _DEV,
            "locked": _LOCKED,
            "structure": _SHIFT,
            "query": _LOCKED,
            "double": _LOCKED,
        }[split]
        for k, txt in enumerate(bank):
            for n in _NAMES[split]:
                yield k, n, txt


def cases(split):
    _require(split in _NAMES, "unknown panel")
    out = []
    for k, n, template in templates(split):
        for x, y, cw in product(range(2), repeat=3):
            a, b = rotate(x, y, cw)
            initial = template.format(n=n, c=COLS[x], r=ROWS[y], d=_DIRECTIONS[cw])
            for turn in (0, 1) if split == "double" else (None,):
                ex, ey = a, b
                story = initial
                if turn is not None:
                    ex, ey = rotate(a, b, turn)
                    story += " It makes a second quarter turn " + _DIRECTIONS[turn] + "."
                for axis in range(2):
                    suffix = _READ[axis]
                    if split == "query":
                        suffix = (
                            " Its new horizontal position is on the",
                            " Its new vertical position is at the",
                        )[axis]
                    rec = dict(
                        prefix=story,
                        suffix=suffix,
                        axis=axis,
                        truth=(COLS[ex] if not axis else ROWS[ey]),
                        x=x,
                        y=y,
                        cw=cw,
                        final_x=ex,
                        final_y=ey,
                        pair=len(out) // 2,
                        form=k,
                        noun=n,
                        group=f"{split}/{k}/{n}",
                        case=f"{split}/{len(out)}",
                    )
                    if turn is not None:
                        rec.update(cw2=turn, middle=a + 2 * b, first=initial)
                    out.append(rec)
    return out


def protocol():
    """Count and fingerprint the complete prompts and labels before scoring."""
    prior = set(NAMES)
    seen = set()
    record = {}
    for name in _NAMES:
        nouns = set(_NAMES[name])
        _require(nouns.isdisjoint(prior), "overlapping nouns")
        prior.update(nouns)
        rows = cases(name)
        keys = {v["prefix"] + v["suffix"] for v in rows}
        _require(len(keys) == len(rows) and seen.isdisjoint(keys), "duplicate question")
        seen.update(keys)
        raw = json.dumps(rows, sort_keys=True, ensure_ascii=False, separators=(",", ":")).encode()
        record[name] = dict(
            nouns=len(nouns),
            questions=len(rows),
            boards=len(rows) // 2,
            groups=len({v["group"] for v in rows}),
            sha256=sha256(raw).hexdigest(),
        )
    return record
