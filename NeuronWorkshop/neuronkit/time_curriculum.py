"""Matched families of additions, corrections and non-requests about time.

Use the first split for fitting, the second for model selection. Keep the
transfer panels in time_language separate. Score revised requests against
the *last* affirmative cue. The earlier statements in a rejection and all
tokens in a distractor count as negative events. Keep both axes and all
three phases on the same scene within each group of six questions.
"""

from .time_language import Cue, ENDING, SETS
from .object_store import require

_FIT = (
    ("the previous snapshot", "the current snapshot", "the predicted snapshot"),
    ("the first step", "the second step", "the third step"),
    ("the original frame", "the second frame", "the third frame"),
    ("the previous picture", "the present picture", "the future picture"),
    ("the image at the start", "the image at this point", "the image after one more step"),
    ("an instant earlier", "this instant", "an instant later"),
    ("the view at the start", "the view so far", "the view after another step"),
    ("where it came from", "where it currently stands", "where it is headed"),
    ("what was visible", "what is visible", "what will be visible"),
    ("the first observation", "the second observation", "the third observation"),
    ("its former position", "its position now", "its position one step from now"),
    ("the oldest image", "the newest image", "the expected image"),
    ("the first moment", "the moment right now", "the moment after this"),
    ("the past state", "the observed state now", "the state that will follow"),
    ("the prior shot", "the latest shot", "a possible next shot"),
    ("a past view", "a present view", "a future view"),
)
_TUNE = (
    ("the step at the start", "this step in the sequence", "the continuation of the sequence"),
    ("the earlier observation", "the observation right now", "the observation after this one"),
    ("its old place", "its current place", "its anticipated place"),
    ("the previous point in time", "this point in time", "the next point in time"),
    ("the initial snapshot", "the final snapshot shown", "an extrapolated snapshot"),
    ("the picture earlier on", "the picture for this moment", "the picture immediately after this"),
    ("the opening position", "the latest position", "the projected position"),
    ("the one it started with", "the one we see now", "the one that comes after that"),
)

_DIRECT = {
    "fit": (" Pay attention to {}.", " Please show {}.", " I want {}."),
    "tune": (" Look carefully at {}.", " Now consider {}."),
}
_CORRECT = {
    "fit": (
        " Ignore {no}. I mean {yes}.",
        " Disregard {no}. Look at {yes}.",
        " Skip {no}. I'm asking about {yes}.",
    ),
    "tune": (" Forget {no}. Consider {yes}.", " Set aside {no}. Instead use {yes}."),
}
_SIDEBAR = {
    "fit": (" Do not use {}.", " Check the lighting in {}.", " Ignore {}."),
    "tune": (" I'll ask about {} another time.", " Disregard {}."),
}


def _set(split):
    require(split in ("fit", "tune"), "use fit or tune")
    return _FIT if split == "fit" else _TUNE


def directions(split):
    """New requests. Preserve common phrasing and endings within each triple."""
    phrases = _set(split)
    return [
        Cue(k, stem.format(p), *ENDING[(i + j) % len(ENDING)])
        for i, stem in enumerate(_DIRECT[split])
        for j, words in enumerate(phrases)
        for k, p in enumerate(words)
    ]


def corrections(split):
    """Rotate the rejected phrase across all phases, away from the target."""
    phrases = SETS[split] + _set(split)
    result = []
    for i, stem in enumerate(_CORRECT[split]):
        for j in range(i, len(phrases), len(_CORRECT[split])):
            for k in range(3):
                diff = 1 + (i + j) % 2
                text = stem.format(no=phrases[j][(k + diff) % 3], yes=phrases[j][k])
                result.append(Cue(k, text, *ENDING[j % len(ENDING)]))
    return result


def sidebars(split):
    """Mention time without a spatial recall instruction. Score unwanted reads."""
    patterns = _SIDEBAR[split]
    return [
        Cue(-1, patterns[j % len(patterns)].format(p), *ENDING[j % len(ENDING)])
        for j, words in enumerate(_set(split))
        for p in words
    ]
