"""Compare full answers over runs with a stable key for each question.

Use grades True, False and None (undecided). The strict retention
criterion protects every question ever answered correctly by a baseline.
The tabulation also reports reproducible improvements and regressions
separately. A wording difference is never counted as a regression by itself.
No response text or question IDs appear in summary(), even on failures.
"""

from __future__ import annotations
from collections import Counter
from collections.abc import Mapping
from dataclasses import dataclass
from .object_store import require


@dataclass(frozen=True)
class Answer:
    """text is the exact answer for comparing rewrites, not the grade."""

    text: str
    grade: bool | None
    active: bool | None = None

    def __post_init__(self):
        require(
            type(self.text) is str
            and type(self.grade) in (bool, type(None))
            and type(self.active) in (bool, type(None)),
            "need text and Boolean or missing observations",
        )


@dataclass(frozen=True)
class Event:
    key: str
    baseline: str
    candidate: str
    status: str
    changed: bool
    varies: bool
    rewrite: bool
    active: str

    @property
    def at_risk(self):
        return "P" in self.baseline and self.candidate.count("P") < len(self.candidate)

    @property
    def recovered(self):
        return "P" not in self.baseline and self.candidate.count("P") == len(self.candidate)


@dataclass(frozen=True)
class Ledger:
    cases: tuple[Event, ...]

    def summary(self):
        """Pattern letters P, F and U denote pass, fail and unresolved."""
        table = Counter((a.baseline, a.candidate) for a in self.cases)
        first = self.cases[0]
        return dict(
            cases=len(self.cases),
            reference_runs=len(first.baseline),
            candidate_runs=len(first.candidate),
            prior_any=sum("P" in a.baseline for a in self.cases),
            prior_all=sum(set(a.baseline) == {"P"} for a in self.cases),
            later_any=sum("P" in a.candidate for a in self.cases),
            later_all=sum(set(a.candidate) == {"P"} for a in self.cases),
            strict_risk=sum(a.at_risk for a in self.cases),
            strict_gain=sum(a.recovered for a in self.cases),
            inconsistent_grade=sum(len(set(a.candidate)) > 1 for a in self.cases),
            inconsistent_answer=sum(a.varies for a in self.cases),
            correct_rewrites=sum(a.rewrite for a in self.cases),
            candidate_missing=sum("U" in a.candidate for a in self.cases),
            status=dict(sorted(Counter(a.status for a in self.cases).items())),
            patterns=[
                dict(baseline=a, candidate=b, count=c) for (a, b), c in sorted(table.items())
            ],
        )

    def failures(self):
        """Yield the first exposed regression or uncertainty for each protected question."""
        for a in self.cases:
            if a.at_risk:
                i = next(i for i, r in enumerate(a.candidate) if r != "P")
                yield dict(
                    key=a.key, trial=i, grade=a.candidate[i], signal=a.active[i], status=a.status
                )


def _classify(a, b):
    if set(a) == {"P"} and set(b) == {"F"}:
        return "confirmed_loss"
    if set(a) == {"F"} and set(b) == {"P"}:
        return "confirmed_gain"
    if "P" in a:
        if set(b) == {"P"}:
            return "preserved"
        if "F" in b:
            return "intermittent_loss"
        return "unresolved_risk"
    if set(b) == {"P"}:
        return "new_after_unknown"
    if "P" in b:
        return "intermittent_gain"
    if "U" in a + b:
        return "unresolved"
    return "failed"


def compare(baseline, candidate):
    """Each side is an ordered list of maps {case_id: Answer}.

    Use stable nonempty strings for IDs, e.g. hashes over prompt, expected
    answer, rubric and fixed context. The maps can have different iteration
    orders. Match the baseline and candidate test layouts where possible.
    Run counts are an exposure count, not independent confidence samples.
    'confirmed' means every supplied grade agrees on its side. Compare two
    or more replicates per side for evidence about repeatability.
    """
    require(
        type(baseline) in (list, tuple)
        and baseline
        and type(candidate) in (list, tuple)
        and candidate,
        "need at least one run on each side",
    )
    first = baseline[0]
    require(
        isinstance(first, Mapping) and first and all(type(k) is str and k for k in first),
        "expected nonempty stable question IDs",
    )
    for run in (*baseline, *candidate):
        require(
            isinstance(run, Mapping)
            and run.keys() == first.keys()
            and all(isinstance(t, Answer) for t in run.values()),
            "missing, extra or invalid response",
        )
    mark = {True: "P", False: "F", None: "U"}
    mode = {True: "1", False: "0", None: "?"}
    output = []
    for key in first:
        old = [r[key] for r in baseline]
        new = [r[key] for r in candidate]
        a, b = ["".join(mark[q.grade] for q in group) for group in (old, new)]
        texts = [set(q.text for q in group) for group in (old, new)]
        changed = texts[0] != texts[1]
        output.append(
            Event(
                key,
                a,
                b,
                _classify(a, b),
                changed,
                len(texts[1]) > 1,
                changed and set(a + b) == {"P"},
                "".join(mode[q.active] for q in new),
            )
        )
    return Ledger(tuple(output))
