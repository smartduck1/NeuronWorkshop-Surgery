"""Audit staged wiring records and locate the first recorded loss of any individual case."""

from pathlib import Path
from hashlib import sha256
import json


def _need(value, reason):
    if not value:
        raise ValueError(reason)


def audit(directory, case=None):
    directory = Path(directory)
    book = json.loads((directory / "report.json").read_bytes())
    stream = [
        json.loads(x) for x in (directory / "trials.jsonl").read_bytes().splitlines()
    ]
    _need(
        len(stream) > 0 and stream[1:] == book["attempts"], "inconsistent trial journal"
    )
    header = stream[0]
    _need(
        all(book[k] == header[k] for k in ("baseline", "groups", "labels"))
        and header["levels"] == book["steps"],
        "wrong header",
    )

    def verify(file, digest):
        path = directory / file
        _need(
            path.is_file() and sha256(path.read_bytes()).hexdigest() == digest,
            "hash mismatch for " + file,
        )

    verify("target.safetensors", header["target"])
    now = book["baseline"].copy()
    _need(case is None or case in now, "unknown case ID")
    current = 0
    first = {}
    values = {k: 0.0 for g in book["groups"] for k in g}
    levels = [0.0] + book["steps"]
    blocked = {}
    for j, row in enumerate(book["attempts"], 1):
        _need(j == row["id"] and current == row["parent"], "broken parent chain")
        group = row["group"]
        _need(
            group
            and all(
                k in values
                and levels.index(values[k]) + 1 == levels.index(row["level"])
                for k in group
            ),
            "skipped or reversed step",
        )
        lost = set(row["lost"])
        won = set(row["won"])
        _need(
            lost <= now.keys()
            and won <= now.keys()
            and all(now[k] for k in lost)
            and not any(now[k] for k in won),
            "invalid score transition",
        )
        _need(
            sum(now.values()) - len(lost) + len(won) == row["correct"],
            "case count mismatch",
        )
        _need(
            row["accepted"] == (not lost and row["kind"] != "diagnostic"),
            "acceptance mismatch",
        )
        for k in sorted(lost):
            first.setdefault(
                k, dict(trial=j, parent=current, labels=group, level=row["level"])
            )
        if len(group) == 1 and lost and (case is None or case in lost):
            blocked.setdefault(
                group[0],
                dict(id=j, lost=sorted(lost), parent=current, level=row["level"]),
            )
        if row["accepted"]:
            current = j
            now.update({k: True for k in won})
            values.update({k: row["level"] for k in group})
            expected = "step-%04d.safetensors" % j
            _need(row["file"] == expected, "unexpected checkpoint path")
            verify(expected, row["sha256"])
    if current:
        verify("selected.safetensors", book["sha256"])
    _need(
        current == book["revision"]
        and now == book["final"]
        and values == book["levels"],
        "final state mismatch",
    )
    return dict(
        trials=len(stream) - 1,
        revision=current,
        correct=sum(now.values()),
        baseline=sum(book["baseline"].values()),
        verified=True,
        first_loss=first.get(case) if case is not None else first,
        first_single_group_failure=blocked
        if case is None
        else {k: v for k, v in blocked.items() if case in v["lost"]},
    )
