"""Contrast shared session state, WhiteMatter-only resets, all-state resets and a virtual 50 ms step."""

import argparse
import random
import re
from pathlib import Path
from types import SimpleNamespace

from wsp_deck import sha, write
from wsp_equivalence import regrade
from wsp_verdict import batch, deck_data, read, require

MODES = ["shared", "wm", "fresh", "fixed"]
TAGS = ["0shared", "3fixed", "3wm", "0fresh", "0wm", "3fresh", "3shared", "0fixed"]
CHALLENGES = [
    "keys2",
    "median1",
    "range2",
    "index1",
    "counter1",
    "reasoning12",
    "xor1",
    "counter2",
    "range1",
    "closure1",
]
CONTROLS = ["leap1", "truth2", "walk1", "python06"]
NEW = [
    ("bytes", "How many bytes are in 11 KiB plus 25 bytes?", 11289),
    ("series", "What integer does Python 3 print?\nprint(len(range(7, 29, 4)))", 6),
    ("box", "What is the median of 2, 9, 11, 8, 93, 16, 77?", 11),
    ("flip", "What integer does Python 3 print?\nprint(29 ^ 3 << 1)", 27),
]


def panel(deck):
    core = {c["id"]: c for c in deck_data(deck)[2]}
    cases = [
        dict(core[key], source=key, cohort="unstable" if key in CHALLENGES else "control")
        for key in CHALLENGES + CONTROLS
    ]
    cases += [
        dict(id=k, source=k, cohort="new", group=k, expected=n, prompt=q, kind="int")
        for k, q, n in NEW
    ]
    rng = random.Random(9751)
    rng.shuffle(cases)
    extra = cases.copy()
    rng.shuffle(extra)
    orders = [cases, list(reversed(cases)), extra]
    # Avoid two consecutive copies of one question at block boundaries.
    orders[1] = orders[1][2:] + orders[1][:2]
    if orders[2][0] == orders[1][-1]:
        orders[2] = orders[2][1:] + orders[2][:1]
    return [dict(c, id=c["id"] + "_" + str(i)) for i, order in enumerate(orders) for c in order]


def run(a):
    import wsp_native

    root = a.out.resolve()
    plan, _, _ = deck_data(a.deck)
    name = next(x for x in plan["bases"] if x.startswith("Inkling"))
    require(sha(a.models / plan["families"]["i"] / name) == plan["bases"][name], "base mismatch")
    binary = (a.build / "build/src/inkling2/strata-inkling.exe").resolve()
    require(binary.is_file(), "compile the instrumented engine first")
    root.mkdir(exist_ok=False, parents=True)
    write(root / "cases.json", panel(a.deck))
    write(
        root / "manifest.json",
        dict(
            base=plan["bases"][name],
            engine=sha(binary),
            driver=sha(Path(wsp_native.__file__)),
            patch=sha(a.build / "isolation.patch"),
            order=TAGS,
            suite=sha(root / "cases.json"),
        ),
    )
    for tag in TAGS:
        if before := getattr(a, "before_gpu", None):
            before()
        args = SimpleNamespace(
            models=a.models.resolve(),
            pool=a.pool.resolve(),
            out=root,
            ai=a.ai.resolve(),
            suite=root / "cases.json",
            binary=binary,
            bench=tag[1:],
        )
        wsp_native.trial(args, "i" + tag)


def evaluate(cases, runs):
    out = {}
    for tag, run in runs.items():
        result = []
        for c in cases[: len(cases) // 3]:
            k = c["source"]
            obs = [run[k + "_" + str(i)] for i in range(3)]
            answers = [o["answer"] for o in obs]
            scores = [o["ok"] for o in obs]
            result.append(
                dict(
                    id=k,
                    expected=c["expected"],
                    cohort=c["cohort"],
                    answers=answers,
                    scores=scores,
                    drift=len(set(answers)) > 1,
                    unstable=len(set(scores)) > 1,
                )
            )
        out[tag] = dict(
            n=len(result),
            correct=[sum(c["scores"][i] for c in result) for i in range(3)],
            rewrites=[c["id"] for c in result if c["drift"]],
            flips=[c["id"] for c in result if c["unstable"]],
            cases=result,
        )
    return out


def replay(deck, root, patch, grader=regrade):
    cfg = read(root / "manifest.json")
    plan, ref, _ = deck_data(deck)
    cases = read(root / "cases.json")
    require(
        cfg["order"] == TAGS
        and cfg["suite"] == sha(root / "cases.json")
        and cases == panel(deck)
        and cfg["patch"] == sha(patch)
        and cfg["driver"] == sha(Path(__file__).with_name("wsp_native.py"))
        and cfg["base"] == next(v for k, v in plan["bases"].items() if k.startswith("Inkling")),
        "trial inputs",
    )
    runs = {}
    for tag in TAGS:
        folder = root / ("i" + tag)
        mode = tag[1:]
        config = dict(ref["i" + tag[0]], engine=cfg["engine"], suite=cfg["suite"], bench=mode)
        runs[tag] = batch(folder, config, cases)
        log = (folder / "engine.log").read_text(encoding="utf8", errors="replace")
        resets = list(map(int, re.findall(r"\[WSP-BENCH\] reset=(\d+)", log)))
        require(
            "[WSP-BENCH] mode=" + mode + " slots=1" in log
            and resets == list(range(1, len(resets) + 1))
            and len(resets) >= len(cases),
            "missing reset instrumentation",
        )
    revised, accepted = grader(cases, runs)
    return dict(
        arms=evaluate(cases, revised),
        accepted=accepted,
        note="Selected diagnostics, three positions per item in one process per arm. No general accuracy estimate.",
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=["run", "report"])
    p.add_argument("--ai", type=Path, default=Path.home() / "AI")
    p.add_argument("--pool", type=Path)
    p.add_argument("--models", type=Path)
    p.add_argument("--deck", type=Path, default=Path("deck"))
    p.add_argument("--out", type=Path, default=Path("state"))
    p.add_argument("--build", type=Path, default=Path("bench"))
    p.add_argument("--report", type=Path, default=Path("state.json"))
    from wsp_capacity import parse

    a = parse(p)
    if a.action == "run":
        run(a)
    else:
        result = replay(a.deck, a.out, a.build / "isolation.patch")
        write(a.report, result)
        for k, x in result["arms"].items():
            print(k, len(x["rewrites"]), len(x["flips"]), x["correct"])
