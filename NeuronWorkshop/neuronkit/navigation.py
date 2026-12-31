"""Third spatial transfer study. Seal before fitting or viewing any results.

All graded positions follow from rotating a corner on the page viewed
from the front. A second, independent oracle uses a cycle of four corners.
Each prefix is tested twice, once per axis. The interference set flips
one irrelevant object to isolate sensitivity to that distractor.
No words, positions, labels or other annotations from these scripts are
inputs to any learned weights at inference time, except the question.
"""

from hashlib import sha256
from itertools import product
import json

from .object_store import require
from .rotation import COLS, ROWS, rotate
from .turnbench import NAMES, OTHER_HISTORY, PREVIOUS, NOUNS


_NAMES = {
    "drill": ("hedgehog", "windmill", "backhoe", "camel", "pillow", "lamp shade", "tower", "clock"),
    "drill2": ("robin", "tent", "yo-yo", "keyhole"),
    "calibration": ("campfire", "tiger", "ladybug", "cucumber"),
    "calibration2": ("wagon", "deer", "coconut", "suitcase"),
    "novel": ("balloon", "cello", "koala", "goose", "suit", "tunnel"),
    "reordered": ("rabbit", "pear tree", "mug", "shark", "truck", "doll"),
    "interference": ("bee", "fox", "kidney bean", "train"),
    "compose": ("tractor", "bicycle", "shoe box", "zebra", "cabin", "log"),
    "further": ("lighthouse", "sock puppet", "brick", "pear slice"),
}
TRAIN = ("drill", "drill2")
TUNE = ("calibration", "calibration2")
BLIND = ("novel", "reordered", "interference", "compose", "further")
_DECODE = (
    (" Its final column is on the", " Its final row is at the"),
    (" The {n} ends up in the column on the", " The {n} ends up in the row at the"),
    (
        " Looking only at its final column, it is on the",
        " Looking only at its final row, it is at the",
    ),
)
_HELD = (
    (
        " In the final view, the occupied column is on the",
        " In the final view, the occupied row is at the",
    ),
    (" The {n} has moved to the column on the", " The {n} has moved to the row at the"),
)
_FIT = (
    "I have a square with a picture of a {n} on its {c} side, at the {r}. I rotate the square ninety degrees {d}.",
    "A {n} is printed in the {c} column at the {r} of a card that is square. Turn it {d} through 90 degrees.",
    "I rotate a square sheet 90 degrees {d} from a position where the {n} was in the {r} {c}.",
    "A square paper turns {d} through a quarter circle. Before that happened a {n} was in the {r} {c} corner.",
    "The {n} is at the {r} {c} corner of a square tray. Swing the tray through 90 degrees {d}.",
    "Look at a square. You can see a {n} in its {r} {c} corner. Make a quarter turn {d}.",
    "Please rotate the square {d} by a quarter turn. The starting location of the {n} is its {r} {c} corner.",
    "The first square is blank. A second square has a {n} at its {r} {c}. Spin the second square {d} one quarter turn.",
)
_DEV = (
    "The square has a {n} drawn near the {c} edge, at the {r}. It rotates 90 degrees {d}.",
    "Someone turns a square a quarter turn {d} after putting a {n} at its {r} {c}.",
    "A {n} occupies the {r} {c} of my square photograph. Give the photo a {d} turn through ninety degrees.",
)
_SINGLE = (
    "A square stamp shows a {n} in the {r} {c} corner. Give the stamp one quarter turn {d}.",
    "The {r} {c} corner of a square contains a {n}. Turn the entire thing ninety degrees {d}.",
    "See the {n} at the {r} {c} of a square? The picture turns {d} through 90 degrees.",
    "A {n} marks the {r} {c} corner of a square cutout. The cutout spins through a {d} quarter turn.",
    "I stick a {n} at the {r} {c} of a square board and rotate the board a quarter turn {d}.",
    "A square window has a {n} at the {r} {c}. Now turn the window 90 degrees {d} about its center.",
)
_REVERSE = (
    "Turn a square coaster 90 degrees {d} with a {n} initially in the {r} {c} corner.",
    "A square moves through a {d} quarter turn. The starting corner of the {n} was the {r} {c}.",
    "The task was to rotate a picture 90 degrees {d}. A {n} was at the {r} {c} of this square before I did so.",
    "On the {c} of a square, in the {r} corner, sits a {n}. Revolve the sheet one quarter turn {d}.",
    "Here is a square with a {n} in the {c} column of the {r} row. The whole square rotates {d} ninety degrees.",
    "Turning {d} by a quarter of a circle, a square carries a {n} from its original {r} {c} corner.",
)
_DISTRACT = (
    "A separate diagram has a mark in the {side} corner. The square we are turning has a {n} at the {r} {c}. Rotate our square 90 degrees {d}.",
    "My {n} is in the {r} {c} of a square. Another square has a letter at its {side}. Turn only my square a quarter turn {d}.",
    "The mark on yesterday's square was at the {side}. Today a {n} is at the {r} {c} of a different square, which now turns 90 degrees {d}.",
    "A square image shows a {n} at the {r} {c}. Beside the image is a note with a star at its {side}. Rotate the image ninety degrees {d}.",
)
_LATER = (
    " Rotate it again by 90 degrees {d}.",
    " Next the square turns a quarter turn {d}.",
    " There is one further ninety degree rotation {d}.",
    " Then I give the square a {d} quarter turn.",
)
_FINAL = (
    " Spin the same picture 90 degrees {d} from there.",
    " One more quarter turn takes place, going {d}.",
    " Next, the square rotates by ninety degrees {d}.",
    " From that point, rotate it a quarter turn {d}.",
)
_END = " Finish with a third quarter turn {d}."
_DIR = ("counterclockwise", "clockwise")


def oracle(x, y, directions):
    path = ((0, 0), (1, 0), (1, 1), (0, 1))
    return path[(path.index((x, y)) + sum(1 if k else -1 for k in directions)) % 4]


def cases(panel):
    require(panel in _NAMES, "unknown navigation panel")
    forms = (
        _FIT
        if panel in TRAIN
        else _DEV
        if panel in TUNE
        else {
            "novel": _SINGLE,
            "reordered": _REVERSE,
            "interference": _DISTRACT,
            "compose": _SINGLE[:4],
            "further": _REVERSE[:2],
        }[panel]
    )
    count = 3 if panel == "further" else 2 if panel in ("drill2", "calibration2", "compose") else 1
    distract = ("top right", "bottom left") if panel == "interference" else (None,)
    found = []
    for i, template in enumerate(forms):
        for j, name in enumerate(_NAMES[panel]):
            extra = (_LATER if panel in TRAIN + TUNE else _FINAL)[(i + j) % 4]
            cue = (
                _DECODE[(i + j) % 3]
                if panel in TRAIN + TUNE
                else _DECODE[0]
                if i % 3 == 0
                else _HELD[(i - 1) % 2]
            )
            for x, y, *steps in product((0, 1), repeat=2 + count):
                a, b = x, y
                for cw in steps:
                    a, b = rotate(a, b, cw)
                require((a, b) == oracle(x, y, steps), "rotation or coordinate mismatch")
                for k, side in enumerate(distract):
                    start = template.format(
                        r=ROWS[y], c=COLS[x], d=_DIR[steps[0]], n=name, side=side
                    )
                    prefix = start
                    if count >= 2:
                        prefix += extra.format(d=_DIR[steps[1]])
                    if count == 3:
                        prefix += _END.format(d=_DIR[steps[2]])
                    for axis in range(2):
                        row = dict(
                            x=x,
                            y=y,
                            cw=steps[0],
                            final_x=a,
                            final_y=b,
                            axis=axis,
                            form=i,
                            noun=name,
                            group=f"{panel}/{i}/{name}/{k}",
                            case=f"{panel}/{len(found)}",
                            pair=len(found) // 2,
                            prefix=prefix,
                            suffix=cue[axis].format(n=name),
                            truth=COLS[a] if axis == 0 else ROWS[b],
                            turns=steps,
                            distractor=side,
                        )
                        if count >= 2:
                            p, q = rotate(x, y, steps[0])
                            row.update(first=start, middle=p + 2 * q, cw2=steps[1])
                        if count == 3:
                            row.update(cw3=steps[2])
                        found.append(row)
    return found


def protocol():
    previous = set(NAMES).union(OTHER_HISTORY, *PREVIOUS.values(), *NOUNS.values())
    text = set()
    info = {}
    for k in TRAIN + TUNE + BLIND:
        names = set(_NAMES[k])
        require(names.isdisjoint(previous) and len(names) == len(_NAMES[k]), "overlapping names")
        previous.update(names)
        v = cases(k)
        asked = {r["prefix"] + r["suffix"] for r in v}
        require(len(asked) == len(v) and asked.isdisjoint(text), "repeated prompt")
        text.update(asked)
        raw = json.dumps(v, sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode(
            "ascii"
        )
        info[k] = dict(count=len(v), boards=len(v) // 2, sha256=sha256(raw).hexdigest())
    return dict(training=list(TRAIN), tuning=list(TUNE), reserved=list(BLIND), sets=info)
