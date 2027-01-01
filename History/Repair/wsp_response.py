"""Find every observed grade transition, including later reversals, across tested blend strengths."""

from pathlib import Path
from wsp_eval import registry, load
from wsp_counterexample import vulnerable
from wsp_dose import split
from wsp_verdict import require


def transitions(grades):
    return [
        dict(lower=left, upper=right, effect="pass" if grades[right] else "fail")
        for left, right in zip(sorted(grades), sorted(grades)[1:])
        if grades[left] != grades[right]
    ]


def response(root):
    rt = registry(root)
    series = load(root, "dose", rt)["dose"]
    if (root / "plans/dense.json").exists():
        series.update(load(root, "dense", rt)["dense"])
    targets, c7, old = vulnerable(root)
    scorecard = []
    changes = {}
    for name, answers in sorted(series.items(), key=lambda r: split(r[0])[1]):
        spec, pct = split(name)
        require(set(answers) == {c["id"] for c in targets}, "wrong case set")
        ok = {k for k, c in answers.items() if c["ok"]}
        scorecard.append(
            dict(
                name=name,
                percent=pct,
                correct=len(ok),
                iterator=answers["python12"]["answer"],
                binary=answers["new_binary3"]["answer"],
                missed=sorted(c7 - ok),
                older=sorted(old - ok),
                priority=[c["id"] for c in targets[:6] if c["id"] not in ok],
            )
        )
        for k, v in answers.items():
            changes.setdefault(k, {})[pct] = v["ok"]
    return dict(scorecard=scorecard, transitions={k: transitions(v) for k, v in changes.items()})


if __name__ == "__main__":
    data = response(Path.cwd())
    for r in data["scorecard"]:
        print(
            r["percent"],
            r["correct"],
            r["iterator"],
            r["binary"],
            r["priority"],
            r["missed"],
            r["older"],
        )
    for k, v in data["transitions"].items():
        if v:
            print(k, v)
