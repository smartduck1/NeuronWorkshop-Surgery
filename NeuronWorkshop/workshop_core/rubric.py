"""Audit the sensitivity of saved grades to additional accepted wording.

A diagnostic may expose a hidden loss or a gain credited to formatting.
It is never an evaluation or a release decision. A derived panel is always
validation-only. Reserve independent cases for subsequent confirmation.
"""

from __future__ import annotations

from collections import Counter

from . import partition
from .common import as_int, canonical, digest, keys, name_ok, require
from .evaluation import _grade, _summarize, check_evidence, panel_spec

_ENGLISH = ("Reply {answer}", "Answer: {answer}", "The answer is {answer}", "{answer}.")
_STATUS = ("gain", "loss", "review", "before", "after", "required")
_MAX_ALIASES = 200_000
_MAX_BYTES = 16 << 20


def _text_value(value):
    return type(value) is str and value.strip() and len(value) <= 4096


def _policy(value, cases):
    if value is None:
        value = dict(forms=list(_ENGLISH))
    keys(value, [], ["forms", "groups", "alternatives"], label="wording rules")
    groups = value.get("groups", [])
    forms = value.get("forms", [])
    aliases = value.get("alternatives", {})
    require(
        type(forms) is list and len(forms) <= 32, "Use a list of up to 32 wording forms"
    )
    require(
        type(groups) is list and ("groups" not in value or groups),
        "Select at least one group",
    )
    require(type(aliases) is dict, "Alternatives map case IDs to lists of text")
    require(
        all(
            type(form) is str
            and len(form) <= 256
            and form.count("{answer}") == 1
            and form.count("{") == form.count("}") == 1
            and form.strip() != "{answer}"
            for form in forms
        ),
        "Each form needs literal text and one {answer} placeholder",
    )
    require(len(forms) == len(set(forms)), "Remove duplicate forms")
    known = {c.get("group", "overall") for c in cases.values()}
    require(
        all(name_ok(g) in known for g in groups) and len(groups) == len(set(groups)),
        "Use distinct group names from the recording",
    )
    for key, values in aliases.items():
        require(name_ok(key) in cases, "Unknown case in alternatives")
        require(
            type(values) is list
            and 0 < len(values) <= 128
            and all(_text_value(t) for t in values),
            "Each case needs a short list of nonempty text alternatives",
        )
        require(
            not groups or cases[key].get("group", "overall") in groups,
            "Alternative belongs to an excluded group",
        )
    return dict(
        forms=forms.copy(),
        alternatives={k: v.copy() for k, v in aliases.items()},
        **({"groups": groups.copy()} if groups else {}),
    )


def _expanded(panel, rules):
    copy = panel_spec(panel)
    cases = {c["id"]: c for c in copy["cases"]}
    mode = _policy(rules, cases)
    count, size = 0, 0
    changed = set()
    for key, case in cases.items():
        if "groups" in mode and case.get("group", "overall") not in mode["groups"]:
            continue
        extra = mode["alternatives"].get(key, [])
        if case.get("grade", "exact") not in ("text", "fold", "exact") or not all(
            type(s) is str and s.strip() for s in case["accept"]
        ):
            require(
                not extra,
                "Only text, fold and string-only exact cases take new alternatives",
            )
            continue
        original = list(case["accept"])
        seen = set(original)

        def additions():
            yield from extra
            for text in original:
                if len(text) <= 4096:
                    for form in mode["forms"]:
                        yield form.replace("{answer}", text)

        for word in additions():
            if word in seen:
                continue
            count += 1
            size += len(canonical(word))
            require(
                count <= _MAX_ALIASES and size <= _MAX_BYTES,
                "Too many new answers. Limit forms or select fewer groups.",
            )
            seen.add(word)
            case["accept"].append(word)
            changed.add(key)
    copy["split"] = "validation"
    return copy, mode, changed, count


def _summaries(score):
    return {
        k: score[k]
        for k in (
            "questions",
            "baseline",
            "candidate",
            "gains",
            "losses",
            "review",
            "groups",
        )
    }


def _families(panel, by_id):
    grouped = partition.clusters(panel)
    out = Counter()
    for family in grouped:
        out["count"] += 1
        out["variants"] += len(family) > 1
        out["baseline_all"] += all(by_id[k]["before"] for k in family)
        out["candidate_all"] += all(by_id[k]["after"] for k in family)
        loss = any(by_id[k]["loss"] for k in family)
        review = any(by_id[k]["review"] for k in family)
        gain = any(by_id[k]["gain"] for k in family)
        out["lost"] += loss
        out["review"] += review
        out["clean_gain"] += gain and not loss and not review
    return dict(out)


def _witnesses(payload, original, revised, changed, samples, include_answers):
    """Track later-pass and intermediate matches without collecting private text by default."""
    incompletes = Counter()
    stops = set()
    matches = set()
    samples_by_id = {row["id"]: row for row in samples}
    for depth, key in enumerate(payload["lineage"]):
        for i, trial in enumerate(payload["runs"][key]):
            repeat = payload["panel"].get("repeats", 2)
            width = payload["panel"].get("batches", [1])[i // repeat]
            for raw in trial["rows"]:
                cid = raw["id"]
                row = samples_by_id.get(cid)
                if row is not None and key == payload["revision"]:
                    full = raw["stop"] == "stop"
                    x = raw["answer"]
                    accepted = full and _grade(revised[cid], x)[0]
                    previous = row.get("outcome")
                    if previous is None or (previous["accepted"] and not accepted):
                        result = dict(
                            batch=width,
                            repeat=i % repeat + 1,
                            accepted=accepted,
                            stop=raw["stop"],
                        )
                        if include_answers and type(x) is str:
                            result.update(answer=x[:512], truncated=len(x) > 512)
                        row["outcome"] = result
                if raw["stop"] != "stop":
                    incompletes[raw["stop"]] += 1
                    stops.add(cid)
                    continue
                if cid not in changed:
                    continue
                x = raw["answer"]
                if _grade(original[cid], x)[0] or not _grade(revised[cid], x)[0]:
                    continue
                matches.add(cid)
                if row is None:
                    continue
                which = "selected" if key == payload["revision"] else "earlier"
                witness = row.setdefault(
                    which,
                    dict(
                        checkpoint=key, depth=depth, batch=width, repeat=i % repeat + 1
                    ),
                )
                if include_answers and "answer" not in witness:
                    witness["answer"] = x[:512]
                    witness["truncated"] = len(x) > 512
    return dict(
        matched_cases=len(matches),
        incomplete_cases=sorted(stops),
        incomplete_counts=dict(incompletes),
    )


def audit_grades(
    evidence, policy=None, *, detail=24, include_answers=False, include_panel=False
):
    """Recheck immutable evidence under additional wording and measure sensitivity.

    The optional policy accepts literal forms with one {answer}, case-specific
    alternatives and a list of groups. English forms are a diagnostic default.
    An explicit empty policy performs a source and completeness audit only.
    Use an independent test after designing a new grading rule.
    """
    as_int(detail, "sample count", maximum=1024)
    require(
        type(include_answers) is bool and type(include_panel) is bool,
        "Choose true or false for output options",
    )
    payload, saved = check_evidence(evidence)
    panel, settings, edited, added = _expanded(payload["panel"], policy)
    revised = _summarize({**payload, "panel": panel}) if edited else saved
    left = {c["id"]: c for c in saved["cases"]}
    right = {c["id"]: c for c in revised["cases"]}
    original = {c["id"]: c for c in payload["panel"]["cases"]}
    expanded = {c["id"]: c for c in panel["cases"]}

    def changed(k):
        return any(left[k][s] != right[k][s] for s in _STATUS)

    def delta(a, b, field):
        return sorted(set(a[field]) - set(b[field]))

    new_loss = delta(revised, saved, "losses")
    lost_gain = delta(saved, revised, "gains")
    changed_ids = sorted(filter(changed, left))
    priorities = list(dict.fromkeys([*new_loss, *lost_gain, *changed_ids]))
    examples = []
    for k in priorities[:detail]:
        row = dict(id=k, group=right[k]["group"])
        for dest, grades in (("recorded", left), ("alternative", right)):
            row[dest] = {field: grades[k][field] for field in _STATUS}
        examples.append(row)
    witnesses = _witnesses(
        payload, original, expanded, edited, examples, include_answers
    )
    record = dict(
        type="workshop.wording-review.v1",
        evidence_id=digest(payload),
        revision=payload["revision"],
        panel_id=digest(payload["panel"]),
        policy_id=digest(settings),
        validation_panel_id=digest(panel),
        diagnostic_only=True,
        affected_cases=len(edited),
        added_forms=added,
        recorded=_summaries(saved),
        alternative=_summaries(revised),
        new_losses=new_loss,
        removed_gains=lost_gain,
        removed_losses=delta(saved, revised, "losses"),
        new_gains=delta(revised, saved, "gains"),
        changed_cases=changed_ids,
        details=examples,
        families=dict(
            recorded=_families(panel, left), alternative=_families(panel, right)
        ),
        **witnesses,
    )
    if include_panel:
        record["validation_panel"] = panel
    return record
