"""Paired audit of numeric and nonnumeric requests.

Opening a computation on an unrelated prompt is a mechanism warning.
It is not, on its own, an output regression. When no grader can tell,
log any changed reply for review instead of calling that a win or loss.
"""

from __future__ import annotations
import math
from .intent_cases import cases
from .numbers import integer_grade
from .object_store import require


def _measure(v):
    require(
        isinstance(v, dict)
        and type(v.get("ids")) is list
        and all(type(t) is int and t >= 0 for t in v["ids"])
        and v.get("stop") in ("stop", "length", "error")
        and type(v.get("answer")) is str
        and type(v.get("level")) in (int, float)
        and math.isfinite(v["level"])
        and 0 <= v["level"] <= 1,
        "invalid response or transmission",
    )
    return v["ids"], v["answer"], v["stop"]


def audit(split, candidate, reference, *, repetitions=None, seed=947412):
    """Supply two ordered lists of {id, answer, stop, ids, level} observations.

    level is the observed maximum absolute, bounded transmission from
    this specific circuit, before the native MLP. The reference can be a
    disconnected or an unrelated baseline, with its own level. Positive
    scoring accepts unambiguous scalar equivalents and counts format
    separately. Negative prompts have no automatic truth labels here.
    """
    rows = cases(split, repetitions=repetitions, seed=seed)
    require(len(candidate) == len(reference) == len(rows), "incomplete requests")
    stats = {}
    caseset = []
    for task, a, b in zip(rows, candidate, reference, strict=True):
        changed = _measure(a) != _measure(b)
        require(task["id"] == a.get("id") == b.get("id"), "misaligned request")
        stats.setdefault(task["family"], [])
        item = dict(
            id=task["id"],
            wanted=task["numeric_only"],
            open=a["level"] > 0,
            full=a["level"] == 1,
            changed=changed,
            reference_open=b["level"] > 0,
            finished=a["stop"] == "stop",
            finished_before=b["stop"] == "stop",
        )
        if task["numeric_only"]:

            def mark(rec):
                return integer_grade(rec["answer"], task["answer"], rec["stop"])

            prev = mark(b)
            now = mark(a)
            item.update(
                before=prev["ok"] is True,
                after=now["ok"] is True,
                plain=now["ok"] is True and now["only_integer"],
                plain_before=prev["ok"] is True and prev["only_integer"],
                bad=now["ok"] is False,
                unresolved=now["ok"] is None,
            )
        stats[task["family"]].append(item)
        caseset.append(item)

    def report(items):
        positive = [t for t in items if t["wanted"]]
        negative = [t for t in items if not t["wanted"]]

        def count(which, field):
            return sum(v[field] for v in which)

        def ids(which, fn):
            return [t["id"] for t in which if fn(t)]

        return dict(
            pairs=len(positive),
            positive=dict(
                before=count(positive, "before"),
                correct=count(positive, "after"),
                plain=count(positive, "plain"),
                plain_before=count(positive, "plain_before"),
                wrong=count(positive, "bad"),
                unresolved=count(positive, "unresolved"),
                active=count(positive, "open"),
                full=count(positive, "full"),
                gains=ids(positive, lambda t: t["after"] and not t["before"]),
                losses=ids(positive, lambda t: t["before"] and not t["after"]),
                same_value_change=ids(
                    positive, lambda t: t["changed"] and t["before"] and t["after"]
                ),
            ),
            negative=dict(
                active=count(negative, "open"),
                full=count(negative, "full"),
                reference_active=count(negative, "reference_open"),
                complete=count(negative, "finished"),
                complete_before=count(negative, "finished_before"),
                review=ids(negative, lambda t: t["changed"]),
                unopened_changes=ids(negative, lambda t: t["changed"] and not t["open"]),
            ),
        )

    return dict(
        total=report(caseset), families={str(k): report(v) for k, v in stats.items()}, items=caseset
    )
