"""Compare evidence on an identical task across engines, devices or repeated runs.

A recording can preserve the accepted answer with different words or token IDs.
Two results can also have identical totals and fail entirely different cases.
Regrade each recording independently before comparing. This diagnostic never
replaces a replay with the intended runtime or authorizes a graded bake.
"""

from __future__ import annotations

import math
from collections import Counter, defaultdict

from .common import as_int, canonical, digest, require
from .evaluation import _grade, check_evidence

_FIELDS = (
    "observations",
    "answer_changes",
    "stop_changes",
    "accepted_rewrites",
    "grade_changes",
    "new_failures",
    "recoveries",
    "incomplete",
    "lost_checks",
    "recovered_checks",
    "prompt_changes",
    "token_changes",
    "missing_token_stream",
    "unaligned_scores",
    "rank_changes",
    "compared_scores",
    "score_changes",
    "different_traces",
    "missing_trace",
)
_EXACT = ("base", "revision", "schema", "tensor_id", "lineage", "panel")


def _first(a, b):
    for i, (u, v) in enumerate(zip(a, b, strict=False)):
        if u != v:
            return i
    return min(len(a), len(b)) if len(a) != len(b) else None


def _magnitude(x, y):
    value = abs(float(x) - float(y))
    require(math.isfinite(value), "Difference exceeds finite float range")
    return value


def _trace(a, b):
    left, right = a.get("trace"), b.get("trace")
    if not left and not right:
        return None
    if not left or not right:
        return {"unmatched": True}
    for v, w in zip(left, right, strict=False):
        if v["layer"] != w["layer"] or len(v["values"]) != len(w["values"]):
            return {"unmatched": True, "left": v["layer"], "right": w["layer"]}
        if v["values"] != w["values"]:
            index, magnitude = max(
                (
                    (i, _magnitude(x, y))
                    for i, (x, y) in enumerate(
                        zip(v["values"], w["values"], strict=True)
                    )
                ),
                key=lambda item: item[1],
            )
            return dict(layer=v["layer"], index=index, max_abs=magnitude)
    if len(left) != len(right):
        return {"unmatched": True}
    return None


def _ratings(case, original, other, counts, info):
    changed = canonical(original["answer"]) != canonical(other["answer"])
    stop = original["stop"] != other["stop"]
    if changed:
        counts["answer_changes"] += 1
    if stop:
        counts["stop_changes"] += 1
    if "stop" != original["stop"] or "stop" != other["stop"]:
        counts["incomplete"] += 1
    if not changed and not stop:
        return

    def grade(raw):
        return _grade(case, raw["answer"]) if raw["stop"] == "stop" else (None, None)

    (prev, check_a), (after, check_b) = grade(original), grade(other)
    info.update(
        answer_changed=changed, stop_changed=stop, was_correct=prev, is_correct=after
    )
    if prev != after:
        counts["grade_changes"] += 1
    if prev is True and after is not True:
        counts["new_failures"] += 1
    if after is True and prev is not True:
        counts["recoveries"] += 1
    if changed and prev is True and after is True:
        counts["accepted_rewrites"] += 1
    if check_a is not None or check_b is not None:
        n = len(check_a or check_b)
        check_a = check_a if check_a is not None else [None] * n
        check_b = check_b if check_b is not None else [None] * n
        for key, a, b in [
            ("lost_checks", check_a, check_b),
            ("recovered_checks", check_b, check_a),
        ]:
            diff = [
                i
                for i, (u, v) in enumerate(zip(a, b, strict=True))
                if u is True and v is not True
            ]
            if diff:
                counts[key] += len(diff)
                info[key] = diff[:16]


def _streams(a, b, counts, info):
    if a.get("prompt_ids") != b.get("prompt_ids"):
        counts["prompt_changes"] += 1
        info["prompt_changed"] = True
    left, right = a.get("tokens"), b.get("tokens")
    if (left is None) != (right is None):
        counts["missing_token_stream"] += 1
        info["missing_token_stream"] = True
    elif left != right:
        counts["token_changes"] += 1
        info["first_token"] = _first(left, right)
    trace = _trace(a, b)
    if trace:
        counts["missing_trace" if trace.get("unmatched") else "different_traces"] += 1
        info["first_trace"] = trace
    # Logits are comparable only for the same reported pair and prefix.
    # Token IDs alone cannot establish tokenizer or vocabulary equivalence.
    first = a.get("scores", [])
    second = b.get("scores", [])
    n = max(len(first), len(second))
    if not n:
        return 0.0
    peak = 0.0
    aligned = True
    for i, (u, v) in enumerate(zip(first, second, strict=False)):
        if "prompt_changed" in info or not aligned:
            counts["unaligned_scores"] += 1
            continue
        if (u["preferred"], u["second"], u["emitted"]) != (
            v["preferred"],
            v["second"],
            v["emitted"],
        ):
            counts["rank_changes"] += 1
            info.setdefault("first_rank_change", i)
            counts["unaligned_scores"] += 1
        else:
            counts["compared_scores"] += 1
            delta = max(
                _magnitude(x, y) for x, y in zip(u["logits"], v["logits"], strict=True)
            )
            if delta:
                counts["score_changes"] += 1
                peak = max(peak, delta)
        if left[i] != right[i]:
            aligned = False
    counts["unaligned_scores"] += abs(len(first) - len(second))
    return peak


def _read(report):
    payload, summary = check_evidence(report)
    return (
        payload,
        summary,
        dict(
            id=digest(payload),
            runtime=payload["runtime"],
            eligible=summary["eligible"],
            baseline=summary["baseline"],
            candidate=summary["candidate"],
            gains=len(summary["gains"]),
            losses=len(summary["losses"]),
            review=len(summary["review"]),
        ),
    )


def compare_reports(reference, trial, *, detail=24):
    """Recheck two complete reports. Count every run and report distinct affected case IDs.

    The order is reference first, then trial. Answers and model inputs are
    omitted from the output. IDs, group and layer names can be sensitive.
    """
    limit = as_int(detail, "sample limit", 0, maximum=10000)
    a, s1, ref = _read(reference)
    b, s2, other = _read(trial)
    for key in _EXACT:
        require(
            canonical(a[key]) == canonical(b[key]),
            "Reports differ in "
            + key
            + ". Repeat the original panel on the same checkpoint.",
        )
    panel = a["panel"]
    cases = {c["id"]: c for c in panel["cases"]}
    passes = [
        (width, rep) for width in panel["batches"] for rep in range(panel["repeats"])
    ]
    total = Counter(dict.fromkeys(_FIELDS, 0))
    observed = defaultdict(set)
    by_run = []
    examples = {}
    biggest = None
    for rev in a["lineage"]:
        for (width, rep), x, y in zip(
            passes, a["runs"][rev], b["runs"][rev], strict=True
        ):
            loc = dict(revision=rev, batch=width, repeat=rep)
            require(x["request"] == y["request"], "Request order or inputs changed")
            counts = Counter()
            peak = 0.0
            for u, v in zip(x["rows"], y["rows"], strict=True):
                case = u["id"]
                require(case == v["id"], "Answer order changed")
                info = {}
                event = Counter(observations=1)
                _ratings(cases[case], u, v, event, info)
                delta = _streams(u, v, event, info)
                if delta > peak:
                    peak = delta
                if delta and (biggest is None or delta > biggest["max_abs"]):
                    biggest = dict(**loc, id=case, max_abs=delta)
                for key in event.keys() - {"compared_scores", "observations"}:
                    if event[key]:
                        observed[key].add(case)
                if info:
                    priority = (
                        4
                        if event["new_failures"] or event["lost_checks"]
                        else 3
                        if event["grade_changes"] or event["incomplete"]
                        else 2
                        if event["answer_changes"]
                        else 1
                    )
                    if case not in examples or priority > examples[case][0]:
                        examples[case] = (priority, dict(**loc, id=case, **info))
                counts.update(event)
            total.update(counts)
            by_run.append(
                dict(
                    **loc,
                    counts=dict(counts),
                    max_abs=peak if counts["compared_scores"] else None,
                )
            )

    def changed(field):
        first = set(s1[field])
        second = set(s2[field])
        return dict(
            shared=len(first & second),
            removed=sorted(first - second),
            added=sorted(second - first),
        )

    trials = {k: changed(k) for k in ("gains", "losses", "review")}
    for key in (
        "new_failures",
        "recoveries",
        "accepted_rewrites",
        "lost_checks",
        "incomplete",
    ):
        observed.setdefault(key, set())
    same_grades = not (
        total["grade_changes"] or total["lost_checks"] or total["recovered_checks"]
    )
    same_test = (
        all(not (v["added"] or v["removed"]) for v in trials.values())
        and s1["eligible"] == s2["eligible"]
    )
    samples = [row for _, row in sorted(examples.values(), key=lambda t: -t[0])][:limit]
    return dict(
        type="workshop.parity.v1",
        reference=ref,
        trial=other,
        revision=a["revision"],
        panel=digest(panel),
        questions=len(cases),
        passes=len(passes),
        checkpoints=len(a["lineage"]),
        same_runtime=a["runtime"] == b["runtime"],
        same_answers_and_stops=not (total["answer_changes"] or total["stop_changes"]),
        same_grades=same_grades,
        same_outcome_sets=same_test,
        counts=dict(total),
        largest_aligned_score_delta=biggest,
        changes=trials,
        affected={k: sorted(v) for k, v in sorted(observed.items())},
        runs=by_run,
        examples=samples,
    )
