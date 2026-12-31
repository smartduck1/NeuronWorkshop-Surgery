"""Pairs of instructions which only diverge after the first imagined change.

For scoring, rollback cancels the last occlusion and preserves any
subsequent rotation. The first instruction and every intervening
rotation are identical in the two alternatives. Never give the learner
a token position, decision, polarity, branch length or action ID.
"""

from __future__ import annotations
import hashlib
import json
from .object_store import require
from .rotation import COLS, ROWS

_ENDINGS = {
    "fit": (
        ("Undo that cover.", "Keep that cover."),
        ("No, reverse the masking.", "Yes, leave the masking."),
        ("Actually remove the cover.", "Do not remove the cover."),
        ("Bring the hidden part back.", "Leave the hidden part alone."),
        ("I take off the sheet.", "I leave the sheet in place."),
        ("Now reverse that erasure.", "Do not reverse that erasure."),
        ("Cancel the mask.", "Keep the mask."),
        ("Take the cover away.", "The cover stays in place."),
        ("Actually undo that.", "Actually keep it."),
        ("Uncover it.", "Keep it covered."),
        ("Put the missing part back.", "Keep the missing part hidden."),
        ("No, undo this change.", "Yes, keep this change."),
        ("Restore the covered portion.", "Do not restore the covered portion."),
        ("That cover was a mistake.", "That cover was correct."),
        ("I change my mind, leave it uncovered.", "I agree, leave it covered."),
        ("No, leave it as it originally was.", "Yes, leave it covered as requested."),
        ("Reverse the cover operation.", "Repeat nothing and keep the cover."),
        ("I lift the cover off.", "I leave the cover on."),
        ("I decided against covering it.", "I decided to keep it covered."),
        ("I retract the cover request.", "I confirm the cover request."),
        ("Never mind, keep the picture intact.", "Please proceed with the change."),
        ("Reveal what was hidden.", "Keep what was hidden out of view."),
        ("Please reverse the concealment.", "Please preserve the concealment."),
        ("I cancel that erasure.", "I approve that erasure."),
    ),
    "tune": (
        ("Undo the masking.", "Keep the masking."),
        ("Please take off the cover.", "Please leave the cover on."),
        ("Uncover the picture.", "Keep the picture covered."),
        ("No, restore it.", "Yes, keep it."),
        ("Actually cancel that cover.", "Actually retain that cover."),
        ("I want the covered part back.", "I want the covered part to stay hidden."),
    ),
    "reserved": (
        ("Undo only the cover.", "Retain the cover as it is."),
        ("Let me see the hidden area again.", "I still want the hidden area concealed."),
        ("Take that mask back off.", "Do not take that mask back off."),
        ("The covered part should be visible again.", "The covered part should remain invisible."),
        ("On second thought, remove the cover.", "On second thought, leave the cover."),
        ("I retract my request to hide anything.", "I confirm my request to hide that part."),
        ("Please undo the erasing.", "Please leave the erasing in effect."),
        ("Make the missing section visible.", "Keep the missing section concealed."),
    ),
    "negation": (
        ("I no longer want the cover.", "I still want the cover."),
        ("It is time to remove the mask.", "It is not time to remove the mask."),
        ("Do restore the covered bit.", "Do not restore the covered bit."),
        ("The cover should not stay.", "The cover should stay."),
        ("Take off the cover, please.", "Never take off the cover, please."),
        ("Leave it without the cover.", "Leave it with the cover."),
        ("I would like that mask undone.", "I would not like that mask undone."),
        ("The covering needs to be reversed.", "The covering must not be reversed."),
    ),
}
_COVERS = {
    "fit": (
        "I cover the {s} half.",
        "Hide the {s} half.",
        "I hide the {s} half of this card.",
        "Block out the {s} half of the picture.",
        "I mask the {s} half.",
        "Erase the {s} half.",
    ),
    "tune": (
        "Mask the {s} half.",
        "I cover the {s} half of the square.",
        "Now cover the {s} half.",
    ),
    "reserved": (
        "Please mask the {s} half.",
        "I obscure the {s} half of this picture.",
        "I cover up the {s} half of the card.",
        "Hide the {s} half of the board.",
    ),
    "negation": ("Cover the {s} half of my card.", "Erase the {s} half of this square."),
}
_TURNS = (
    "I rotate it ninety degrees {d}.",
    "Turn this square a quarter turn {d}.",
    "Now rotate the square by 90 degrees {d}.",
)
_ANGLES = ("counterclockwise", "clockwise")


def prompts(split, *, sequence="plain"):
    """Return text and scoring metadata in keep/reverse pairs.

    Choose plain, turn or two. The last two use one or two rotations
    between the reversible edit request and its final confirmation.
    """
    require(split in _ENDINGS and sequence in ("plain", "turn", "two"), "unknown cancellation task")
    rows = []
    phase = ("fit", "tune", "reserved", "negation").index(split)
    for family, pair in enumerate(_ENDINGS[split]):
        for i, side in enumerate(COLS + ROWS):
            temp = _COVERS[split]
            first = temp[family % len(temp)].format(s=side)
            for turns in {
                "plain": [()],
                "turn": [(0,), (1,)],
                "two": [(0, 0), (0, 1), (1, 0), (1, 1)],
            }[sequence]:
                prefix = [first]
                for j, d in enumerate(turns):
                    verb = _TURNS[(phase + j) % len(_TURNS)]
                    prefix.append(prefix[-1] + " " + verb.format(d=_ANGLES[d]))
                for bit, clause in enumerate(reversed(pair)):
                    rows.append(
                        dict(
                            case=len(rows),
                            pair=len(rows) // 2,
                            side=i,
                            turns=turns,
                            family=family,
                            prefix=prefix[-1],
                            steps=tuple(prefix),
                            cancel=bool(bit),
                            text=prefix[-1] + " " + clause,
                        )
                    )
    return rows


def protocol():
    seen = set()
    values = {}
    for split, templates in _ENDINGS.items():
        for pair in templates:
            require(len(set(pair)) == 2 and not seen.intersection(pair), "reused completion")
            seen.update(pair)
        for order in ("plain", "turn", "two"):
            rows = prompts(split, sequence=order)
            for x, y in zip(rows[::2], rows[1::2], strict=True):
                require(
                    x["prefix"] == y["prefix"]
                    and x["text"] != y["text"]
                    and x["pair"] == y["pair"]
                    and not x["cancel"]
                    and y["cancel"],
                    "unpaired revision trial",
                )
            raw = json.dumps(rows, sort_keys=True, separators=(",", ":")).encode()
            values[split + "-" + order] = dict(
                rows=len(rows), digest=hashlib.sha256(raw).hexdigest()
            )
    return values
