"""Contrastive requests about past, present and forecast pictures.

These strings generate training and evaluation sequences for a neural
reader. The neural circuit does not import the prompts or inspect text.
No example supplies its direction, the displacement, or a future frame.
A correct phase decision alone never earns a correct position.
"""

from __future__ import annotations
from dataclasses import dataclass
from .object_store import require


@dataclass(frozen=True)
class Cue:
    level: int
    preface: str
    column: str
    row: str

    def both(self):
        return self.preface + self.column, self.preface + self.row


SETS = {
    "fit": (
        ("the first frame", "the current frame", "the next frame"),
        ("the previous image", "the present image", "the predicted image"),
        ("the earlier picture", "the later picture shown", "the upcoming picture"),
        ("frame one", "frame two", "frame three"),
        ("the initial observation", "the latest observation", "the future observation"),
        ("the picture from a moment ago", "the picture visible now", "the picture one step ahead"),
        ("the original view", "the most recent view", "the expected next view"),
        ("what you saw first", "what you see now", "what you expect to see next"),
        ("the start of the motion", "the current state", "the forecast state"),
        ("the first position", "the position at present", "the next position"),
        ("the past", "the present", "the future"),
        ("the older photograph", "the newer photograph", "the photograph that comes next"),
    ),
    "tune": (
        ("the first image", "the current image", "the next image"),
        ("the previous location", "the latest location", "the predicted location"),
        ("the earliest picture", "the second picture", "the third picture"),
        ("what you just saw before this", "what is visible now", "what will appear next"),
        ("the starting view", "the view right now", "the view one step later"),
        ("the scene in the past", "the scene at present", "the scene in the future"),
    ),
    "transfer": (
        ("the frame before this one", "the frame we have reached", "the forthcoming frame"),
        ("the beginning", "the current instant", "the subsequent instant"),
        ("the opening shot", "the shot on screen", "the shot that follows"),
        ("the image initially displayed", "the image now displayed", "the image not yet displayed"),
        (
            "the former of the two views",
            "the latter of the two views",
            "a continuation beyond both views",
        ),
        ("the first sighting", "the last sighting", "a projection forward in time"),
        ("where it was", "where it is", "where it will be"),
        ("the object a step back", "the object this instant", "the object a step forward"),
    ),
}

STEMS = {
    "fit": (" Consider {}.", " Focus on {}.", " Please use {}.", " I am asking about {}."),
    "tune": (" Think about {}.", " Refer to {}.", " Use {}."),
    "transfer": (
        " Take {} as your reference.",
        " Give your answer for {}.",
        " Let's return to {}.",
    ),
}

ENDING = (
    (" Its column is on the", " Its row is at the"),
    (" The picture is in the column on the", " The picture is in the row at the"),
    (" Its column is the one on the", " Its row is the one at the"),
)

DECOYS = {
    "fit": (
        " The camera recorded two pictures.",
        " Someone is moving a photograph.",
        " I wonder how dark it is.",
        " The scene may contain more than one object.",
        " Track the same object.",
        " A still frame has a clear outline.",
        " The color could be different.",
        " Ignore the lighting.",
        " We have a picture on a board.",
        " There might be a problem.",
        " Examine both frames.",
        " What do the two pictures have in common?",
        " A frame is a snapshot.",
        " I am interested in its size.",
        " A square has four corners.",
        " Compare the two photos.",
    ),
    "tune": (
        " Look at the pair of photographs.",
        " Are these two images similar?",
        " Ignore any changes in color.",
        " I see an object.",
        " Observe the moving subject.",
        " The object has an outline.",
        " There is more than one frame.",
        " A square picture is moving.",
    ),
    "transfer": (
        " Check whether the subject has disappeared.",
        " These could be consecutive observations.",
        " Why is the subject moving?",
        " This is a recording.",
        " A single object appears in both views.",
        " The background may have changed.",
        " Does the subject stay in view?",
        " Concentrate on the foreground.",
    ),
}


def cues(split):
    """Return balanced triples grouped by wording. Level -1 requests no recall."""
    require(split in SETS, "unknown temporal prompt split")
    result = []
    for i, stem in enumerate(STEMS[split]):
        for j, phrase in enumerate(SETS[split]):
            ending = ENDING[(i + j) % len(ENDING)]
            result.extend(Cue(k, stem.format(txt), *ending) for k, txt in enumerate(phrase))
    return result


def decoys(split):
    """Unmarked requests. Their suffix tests the ordinary prediction pathway."""
    require(split in SETS, "unknown temporal prompt split")
    return [Cue(-1, q, *ENDING[i % len(ENDING)]) for i, q in enumerate(DECOYS[split])]


def contrasts(split):
    """Opposite statements followed by an explicit correction of the time reference."""
    require(split in SETS, "unknown temporal prompt split")
    result = []
    for j, phrase in enumerate(SETS[split]):
        for k in range(3):
            other = (k + 1 + j % 2) % 3
            text = " Ignore " + phrase[other] + ". I mean " + phrase[k] + "."
            result.append(Cue(k, text, *ENDING[j % len(ENDING)]))
    return result
