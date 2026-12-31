"""Contrasts between discarded references and genuine changes of mind.

One task can have several causal events. A clear request may already
have fired before a speaker revises it. Score both contacts. Ignore a
reported, rejected or postponed reference. Never pass these annotations
to the model during inference. They describe the requested time only.
"""

from __future__ import annotations
from dataclasses import dataclass
from .time_language import Cue, ENDING, SETS
from .time_curriculum import _set
from .object_store import require


@dataclass(frozen=True)
class Dialogue:
    cue: Cue
    events: tuple

    def steps(self, encode, *, prefix=2):
        """Return (zero-based token position, phase) on either question axis."""
        require(callable(encode) and type(prefix) is int and prefix >= 0, "bad tokenizer settings")
        text = self.cue.preface
        full = tuple(encode(text))
        require(
            full and all(tuple(encode(t))[: len(full)] == full for t in self.cue.both()),
            "annotation ends inside a token",
        )
        out = []
        for start, k in self.events:
            p = tuple(encode(start))
            require(
                type(k) is int
                and 0 <= k < 3
                and p
                and text.startswith(start)
                and full[: len(p)] == p,
                "inconsistent annotated prefix",
            )
            at = prefix + len(p) - 1
            require(not out or at > out[-1][0], "events must be in causal order")
            out.append((at, k))
        require(
            (not out and self.cue.level == -1) or (out and out[-1][1] == self.cue.level),
            "incorrect final reference",
        )
        return tuple(out)


_REVISION = {
    "fit": (
        (" Consider {}.", " Wait, use {} instead."),
        (" Show me {}.", " Actually I mean {}."),
        (" Look at {}.", " Sorry, switch to {}."),
        (" Please use {}.", " Let me correct that. I want {}."),
    ),
    "tune": (
        (" Refer to {}.", " On second thought, give me {}."),
        (" I want {}.", " Change my request to {}."),
    ),
}
_DEFER = {
    "fit": (
        " Ask me about {} later.",
        " Leave {} for another question.",
        " I might ask about {} tomorrow.",
        " Someone else asked for {}.",
        " Yesterday we discussed {}.",
        " Skip {} for now.",
        " No questions about {} today.",
        " The caption mentioned {}.",
        " We can return to {} some other time.",
        " I will save {} for later.",
        " My friend likes {}.",
        " You can ignore {}.",
        " Set {} aside.",
        " That question about {} can wait.",
    ),
    "tune": (
        " The discussion of {} is over.",
        " Maybe we will look at {} tomorrow.",
        " Put {} on hold.",
        " She read about {}.",
        " No need to describe {}.",
        " Let's leave {} until later.",
    ),
}


def revisions(split):
    """Return triples with a cyclic shift. Every valid request is marked."""
    phrases = _set(split) + SETS[split]
    result = []
    for i, triple in enumerate(phrases):
        a, b = _REVISION[split][i % len(_REVISION[split])]
        for k in range(3):
            previous = (k + 1 + i % 2) % 3
            early = a.format(triple[previous])
            full = early + b.format(triple[k])
            result.append(
                Dialogue(Cue(k, full, *ENDING[i % len(ENDING)]), ((early, previous), (full, k)))
            )
    return result


def deferred(split):
    """Report references with no current instruction to reactivate a view."""
    phrases = _set(split) + SETS[split]
    templates = _DEFER[split]
    return [
        Dialogue(Cue(-1, templates[i % len(templates)].format(p), *ENDING[i % len(ENDING)]), ())
        for i, triple in enumerate(phrases)
        for p in triple
    ]
