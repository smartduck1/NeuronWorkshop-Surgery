"""Balanced rigid rotations. The question and labels are never included in the shared prefix."""

from itertools import product

NAMES = (
    "dot",
    "star",
    "circle",
    "square",
    "sticker",
    "cross",
    "spot",
    "mark",
    "arrow",
    "triangle",
    "heart",
    "flag",
    "ring",
    "disk",
    "pin",
    "button",
    "stamp",
    "symbol",
    "diamond",
    "coin",
    "magnet",
    "emblem",
    "badge",
    "token",
    "pebble",
    "bead",
    "label",
    "flower",
    "gem",
    "key",
    "chip",
    "stone",
    "light",
    "ribbon",
    "patch",
    "block",
    "rose",
    "bell",
    "leaf",
    "sun",
    "moon",
    "comet",
    "spark",
    "ball",
    "marble",
    "crystal",
    "cloud",
    "shell",
    "drum",
    "drone",
    "boat",
    "wheel",
)
ROWS = ("top", "bottom")
COLS = ("left", "right")
FORMS = (
    "A {n} is fixed at the {r} {c} corner of a square board. The board rotates a quarter turn {d}.",
    "The {n} starts in the {r} {c} corner of a square tile. Turn the tile 90 degrees {d}.",
    "A square card has a {n} at its {r} {c} corner. Rotate the card one quarter turn {d}.",
    "On a square panel the {n} occupies the {r} {c} corner. The panel turns 90 degrees {d}.",
    "The {n} is attached at the {r} {c} corner of a square. Spin the square a quarter turn {d}.",
    "A {n} sits in the {r} {c} corner of a square board. Give the board a 90 degree {d} rotation.",
    "At the {r} {c} corner of a square sheet is a {n}. Someone turns the sheet {d} through ninety degrees.",
    "A {n} marks the {r} {c} corner of a square picture. The entire picture makes one {d} quarter turn.",
)


def rotate(x, y, clockwise):
    return (1 - y, x) if clockwise else (y, 1 - x)


def make_cases(split):
    """Each group contains every start, turn and question. Reserve both nouns and phrasing."""
    limits = {
        "train": (range(20), range(4), 2),
        "dev": (range(20, 26), [1, 4], 2),
        "novel": (range(26, 34), [0, 2], 2),
        "transfer": (range(34, 46), [5, 6, 7], 2),
    }
    names, forms, repeats = limits[split]
    data = []
    for i in names:
        for f in forms:
            for x, y, d in product([0, 1], repeat=3):
                a, b = rotate(x, y, d)
                story = FORMS[f].format(
                    n=NAMES[i],
                    r=ROWS[y],
                    c=COLS[x],
                    d="clockwise" if d else "counterclockwise",
                )
                for axis in range(repeats):
                    query = (
                        " Its final column is on the"
                        if axis == 0
                        else " Its final row is at the"
                    )
                    data.append(
                        dict(
                            prefix=story,
                            suffix=query,
                            x=x,
                            y=y,
                            cw=d,
                            final_x=a,
                            final_y=b,
                            noun=NAMES[i],
                            form=f,
                            axis=axis,
                            truth=COLS[a] if not axis else ROWS[b],
                            pair=len(data) // 2,
                        )
                    )
    return data
