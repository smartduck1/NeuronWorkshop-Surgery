"""Make rigorous partial progress when some component combinations have not completed."""

import argparse
from itertools import product
from pathlib import Path

from wsp_cube import NAMES, effects, label, replay
from wsp_deck import write
from wsp_verdict import require


def bounds(grades):
    require(
        len(grades) == 8 and all(x in (0, 1, None) for x in grades), "need eight grades or nulls"
    )
    missing = [i for i, v in enumerate(grades) if v is None]
    paths = []
    for choices in product((0, 1), repeat=len(missing)):
        vals = list(grades)
        for k, x in zip(missing, choices):
            vals[k] = x
        paths.append(effects(vals))
    intervals = {}
    for name in NAMES:
        scores = [p["shapley"][name] for p in paths]
        intervals[name] = [min(scores), max(scores)]
    known_edges = [
        e for e in paths[0]["edges"] if e["parent"] not in missing and e["child"] not in missing
    ]
    consistent = set.intersection(*(set(p["minimal"]) for p in paths))
    possible = set.union(*(set(p["minimal"]) for p in paths))
    return dict(
        credits=intervals,
        observed=known_edges,
        always_minimal=sorted(consistent),
        possible_minimal=sorted(possible),
        completions=len(paths),
    )


def audit(deck, panel, recipes, source, hide=()):
    rows, runs, accepted = replay(deck, panel, recipes, source, partial=True)
    for k in hide:
        runs.pop(str(k), None)
    accepted = [r for r in accepted if r["run"] in runs]
    require("0" in runs and "7" in runs, "both active endpoints needed")
    controls = {}
    for a, b in [("0", "null"), ("7", "full")]:
        if b in runs:
            controls[b] = [
                c["id"] for c in rows if runs[a][c["id"]]["ok"] != runs[b][c["id"]]["ok"]
            ]
    unknown = [i for i in range(8) if str(i) not in runs]
    confirmed = [i for i in range(8) if i not in unknown]
    cases = []
    for c in rows:
        key = c["id"]
        vals = [runs[str(i)][key]["ok"] if str(i) in runs else None for i in range(8)]
        cases.append(
            dict(
                c,
                values=vals,
                answers={k: v[key]["answer"] for k, v in runs.items()},
                **bounds(vals),
            )
        )
    required = [r for r in cases if r["values"][0] or r["values"][7]]
    scores = {str(i): sum(r["values"][i] for r in cases) for i in confirmed}
    admissible = [i for i in confirmed if all(r["values"][i] for r in required)]
    credit = {name: [sum(c["credits"][name][j] for c in cases) for j in [0, 1]] for name in NAMES}

    # Every missing bit can vary independently per question. Each credit is an affine function of those bits.
    def leverage(i):
        alone = [int(k == i) for k in range(8)]
        v = effects(alone)["shapley"]
        return sum(abs(w) for w in v.values()) * len(cases)

    todo = [
        dict(
            mask=m,
            group=label(m),
            credit_width_removed=leverage(m),
            newly_measured_edges=sum((m ^ bit) in confirmed for bit in [1, 2, 4]),
        )
        for m in unknown
    ]
    todo.sort(key=lambda r: (-r["credit_width_removed"], -r["newly_measured_edges"], r["mask"]))
    return dict(
        present=confirmed,
        missing=unknown,
        observed_scores=scores,
        controls=controls,
        controls_ok=len(controls) == 2 and not any(controls.values()),
        observed_safe_union=admissible,
        unresolved=bool(unknown),
        component_intervals=credit,
        next=todo,
        cases=cases,
        accepted=accepted,
        note="Unknown grades are enumerated both ways. Intervals bound Shapley credit over this panel, assuming measured grades stay fixed. They are not statistical confidence intervals. No incomplete run contributes even one answer.",
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("source", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--deck", type=Path, default=Path("deck"))
    p.add_argument("--panel", type=Path, default=Path("panel.json"))
    p.add_argument("--recipes", type=Path, default=Path("cube_recipes"))
    p.add_argument("--hide", type=int, nargs="+", choices=range(1, 7), default=[])
    a = p.parse_args()
    obj = audit(a.deck, a.panel, a.recipes, a.source, a.hide)
    write(a.out, obj)
    print(obj["observed_scores"], obj["component_intervals"], obj["next"])
