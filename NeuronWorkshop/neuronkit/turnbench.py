"""Second prospective language transfer challenge for spatial circuits.

A stand-alone test generator. The inference path does not import this code.
Every frame crosses all four corners with both directions and both questions.
Second turns include both undo and repeat. Rehearsal and reserved nouns do not
overlap any earlier rotation task. Report every panel, including poor ones.
"""

import json
from hashlib import sha256
from itertools import product
from .graft import _require
from .rotation import COLS, ROWS, NAMES, rotate
from .spatial_cases import _NAMES as PREVIOUS

OTHER_HISTORY = (
    "amulet",
    "kite",
    "acorn",
    "crown",
    "sprout",
    "apricot",
    "swan",
    "turtle",
    "walnut",
    "cup",
    "spoon",
    "blueberry",
    "candle",
    "raven",
    "violet",
    "pinecone",
    "horse",
    "skate",
    "moth",
    "cherry",
)
PRACTICE = ("bridge", "bridge2")
DEVELOP = ("tune", "tune2")
RESERVED = ("plain", "syntax", "ask", "two")
NOUNS = {
    "bridge": (
        "blackberry",
        "bowl",
        "broom",
        "carrot",
        "cupcake",
        "dice bag",
        "fish",
        "fork",
        "frog",
        "hammer",
        "jacket",
        "knife",
        "mouse",
        "nail",
        "pot",
        "shovel",
    ),
    "bridge2": (
        "brooch",
        "cookie",
        "medal",
        "sail",
        "toad",
        "ticket stub",
        "watchband",
        "watermelon",
    ),
    "tune": ("guitar", "horn", "jug", "piggy bank"),
    "tune2": ("kitten", "shamrock", "butterfly", "radish"),
    "plain": ("banana", "compass", "glove", "hat", "pan", "plum", "snail", "squirrel"),
    "syntax": ("crab", "daisy", "mushroom", "potato", "sandal", "snowflake", "van", "whistle"),
    "ask": ("bone", "bracelet", "donut", "flamingo", "lizard", "mitt", "ruler", "yogurt"),
    "two": ("bottle", "corkscrew", "fossil", "helmet", "parrot", "panda", "shoe", "violin"),
}
_WORDS = ("counterclockwise", "clockwise")
_ASK = (
    (" Its final column is on the", " Its final row is at the"),
    (" After the turn, its column is on the", " After the turn, its row is at the"),
    (" The column it now occupies is on the", " The row it now occupies is at the"),
    (" Horizontally, the mark is now on the", " Vertically, the mark is now at the"),
    (" The new column is on the", " The new row is at the"),
    (
        " Looking at the columns, the {n} is now on the",
        " Looking at the rows, the {n} is now at the",
    ),
    (" Its new horizontal position is on the", " Its new vertical position is at the"),
)
_FRAMES = (
    "In the {r} {c} corner of my square sketch there is a {n}. The sketch goes through a quarter turn {d}.",
    "A {n} is on the {c} at the {r} of a square card. Rotate that card ninety degrees {d}.",
    "On the {c} side of a square, at the {r}, there is a {n}. Spin this square {d} by a quarter turn.",
    "Take a drawing of a {n} on a square piece of paper at the {r} {c}. Turn the paper {d} by ninety degrees.",
    "You rotate a square photo a quarter turn {d}. Just before you turned it, a {n} was in its {r} {c} corner.",
    "A square plaque is rotated 90 degrees {d} from its starting position. At the start a {n} marked its {r} {c} corner.",
    "In a two by two layout, put the {n} in the {r} row, {c} column. Rotate that layout 90 degrees {d}.",
    "The square diagram has a {n} in the {c} column and the {r} row. Apply a {d} rotation by a right angle.",
    "Now look at a square. On its {r} {c} is a {n}. Rotate the square a quarter turn {d} and stop.",
    "The {r} {c} of the square has a {n} attached. After a ninety degree {d} turn, the square stops.",
    "A {n} starts out at the {r} {c} of a square, which spins {d} through 90 degrees.",
    "If a square shows a {n} in the {r} {c} corner and the square rotates {d} by a quarter turn, the {n} moves with the square.",
    "I put the {n} in the {c} corner at the {r} of a square. I turn the square {d} by 90 degrees.",
    "Somebody drew a {n} near the {r} {c} corner of a square. They spin the entire square ninety degrees {d}.",
    "The square carries a {n} on its {r} edge at the {c} end. It rotates one quarter of a turn {d}.",
    "To make a 90 degree {d} turn, I spin a square whose {r} {c} corner holds a {n}. The rotation is complete.",
)
_TUNE = (
    "A {n} is drawn at the {r} {c} of this square. Twist it {d} by a quarter of a turn.",
    "I turn a square plate ninety degrees {d}, starting with the {n} at the {r} {c} corner.",
    "The {n} is in the {r} row on the {c} of this square. The square makes one 90 degree turn {d}.",
    "In the {r} {c} corner a square holds a {n}. The square is spun {d} by 90 degrees, then held still.",
)
_PLAIN = (
    "A {n} is painted at the {r} {c} of a square frame. Rotate that frame {d} by 90 degrees.",
    "The square image has a {n} at the {r} {c}. Give this image a quarter turn {d}.",
    "In a square drawing, the {r} {c} corner shows a {n}. The drawing rotates 90 degrees {d}.",
    "Put a {n} in the {r} {c} corner of a square sheet. Then turn the sheet a quarter turn {d}.",
    "At the {r} {c} of the square sits a {n}. It moves with the square through a {d} turn of ninety degrees.",
    "A square magnet features a {n} in the {r} {c} corner. The magnet spins {d} a quarter turn.",
)
_SHIFT = (
    "Rotate a square tile {d} by one quarter turn starting with a {n} at the {r} {c} of it.",
    "The square map includes a {n} in the {c} column, {r} row. Swing the map a quarter of a circle {d}.",
    "The {n} started in the {r} {c} corner. Its square has since turned 90 degrees {d} and come to rest.",
    "A square with a {n} on its {c} side at the {r} spins through a right angle {d}.",
    "We have just turned a square tray a quarter turn {d}. Originally a {n} was stuck to its {r} {c} corner.",
    "Imagine the {r} {c} corner of a square marked by a {n}. Turn the square by ninety degrees in the {d} direction.",
)
_READ = (
    (" Its final horizontal position is on the", " Its final vertical position is at the"),
    (" The {n} ends up in the column on the", " The {n} ends up in the row at the"),
    (" Judging by column, it is now on the", " Judging by row, it is now at the"),
    (" Its column after rotating is on the", " Its row after rotating is at the"),
    (" Find the new column. It is on the", " Find the new row. It is at the"),
    (" Horizontally it ends on the", " Vertically it ends at the"),
)
_SECOND = (
    " Now apply a second 90 degree turn {d}.",
    " Then rotate the square by a quarter turn {d}.",
    " Next comes a {d} turn through ninety degrees.",
    " It turns 90 degrees {d} once more.",
)
_LATE = (
    " A second rotation moves it {d} by ninety degrees.",
    " Finally, turn the square a quarter turn {d}.",
    " After this, the square spins {d} through 90 degrees.",
    " It then rotates by another 90 degrees, this time {d}.",
)


def designs(panel):
    nouns = NOUNS[panel]
    if panel in PRACTICE:
        # A different assortment of names, endings and second turns per stem.
        for i, stem in enumerate(_FRAMES):
            for j in range(6 if panel == "bridge" else 2):
                noun = nouns[(3 * i + j) % len(nouns)]
                query = _ASK[(2 * i + j) % len(_ASK) if j else 0]
                later = _SECOND[(i + j) % 4] if panel == "bridge2" else None
                yield i, noun, stem, query, later
        return
    family = _TUNE if panel in DEVELOP else (_SHIFT if panel == "syntax" else _PLAIN)
    if panel == "two":
        family = family[:4]
    for i, stem in enumerate(family):
        for j, noun in enumerate(nouns):
            question = (
                _ASK[(i + j) % len(_ASK)]
                if panel in DEVELOP
                else _READ[i]
                if panel == "ask"
                else _ASK[0]
            )
            later = (
                _SECOND[(2 * i + j) % 4]
                if panel == "tune2"
                else _LATE[i]
                if panel == "two"
                else None
            )
            yield i, noun, stem, question, later


def cases(panel):
    """Return gradeable examples with the true question, prefix and both coordinates."""
    _require(panel in NOUNS, "unknown second movement panel")
    result = []
    for i, noun, stem, ask, second in designs(panel):
        for x, y, cw in product((0, 1), repeat=3):
            first = stem.format(n=noun, c=COLS[x], r=ROWS[y], d=_WORDS[cw])
            a, b = rotate(x, y, cw)
            for cw2 in (0, 1) if second else (None,):
                ex, ey = (a, b) if second is None else rotate(a, b, cw2)
                prefix = first if second is None else first + second.format(d=_WORDS[cw2])
                for axis in range(2):
                    row = dict(
                        x=x,
                        y=y,
                        cw=cw,
                        final_x=ex,
                        final_y=ey,
                        axis=axis,
                        form=i,
                        noun=noun,
                        group=f"{panel}/{i}/{noun}",
                        case=f"{panel}/{len(result)}",
                        pair=len(result) // 2,
                        prefix=prefix,
                        suffix=ask[axis].format(n=noun),
                        truth=(COLS[ex] if axis == 0 else ROWS[ey]),
                    )
                    if second:
                        row.update(first=first, middle=a + 2 * b, cw2=cw2)
                    result.append(row)
    return result


def protocol():
    """Seal wordings, case order, labels and partitions together before an experiment."""
    seen = set(NAMES).union(OTHER_HISTORY, *map(set, PREVIOUS.values()))
    all_text = set()
    report = {}
    for panel in PRACTICE + DEVELOP + RESERVED:
        names = set(NOUNS[panel])
        _require(seen.isdisjoint(names), "duplicate noun")
        seen.update(names)
        rows = cases(panel)
        text = {v["prefix"] + v["suffix"] for v in rows}
        _require(len(text) == len(rows) and all_text.isdisjoint(text), "duplicate question")
        all_text.update(text)
        raw = json.dumps(rows, sort_keys=True, ensure_ascii=False, separators=(",", ":")).encode()
        report[panel] = dict(
            sha256=sha256(raw).hexdigest(),
            nouns=len(names),
            questions=len(rows),
            groups=len({r["group"] for r in rows}),
            boards=len(rows) // 2,
        )
    return dict(
        practice=list(PRACTICE), development=list(DEVELOP), reserved=list(RESERVED), panels=report
    )
