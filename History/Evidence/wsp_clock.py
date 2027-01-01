"""Sweep virtual step times in an isolated, no-reuse Inkling build. The program never sleeps between tokens."""

import argparse
import json
import os
import re
from pathlib import Path

from wsp_carryover import evaluate, panel
from wsp_deck import sha, write
from wsp_equivalence import regrade
from wsp_verdict import batch, deck_data, read, require

STEPS = (10, 20, 50, 100, 200, 500)
ORDER = [
    ("0", 50),
    ("3", 200),
    ("0", 10),
    ("3", 500),
    ("0", 100),
    ("3", 20),
    ("0", 20),
    ("3", 100),
    ("0", 500),
    ("3", 10),
    ("0", 200),
    ("3", 50),
]
SOURCE = "a31a0317345147fbad11260c7facee086ed3f6012f61ac16585b6664dae2287a"


def patch(source, dest):
    require(sha(source) == SOURCE, "use only an isolated splitbench copy")
    data = source.read_bytes()
    a = b"    double bench_clock = 0.0;"
    b = b"        bench_mode = value;"
    c = b"(bench_clock += 0.05)"
    require(all(data.count(mark) == 1 for mark in (a, b, c)), "unexpected clock source")
    edited = (
        data.replace(a, a + b"\n    double bench_seconds = 0.05;")
        .replace(
            b,
            b
            + rb"""
        const char* raw_step = std::getenv("WSP_CLOCK_INPUT");
        std::string step = raw_step ? raw_step : "";
        if (bench_mode != "fixed" ||
            (step != "10" && step != "20" && step != "50" && step != "100" && step != "200" && step != "500")) {
            std::fprintf(stderr, "[WSP-CLOCK] invalid duration\n");
            std::abort();
        }
        bench_seconds = std::atoi(step.c_str()) / 1000.0;
        std::fprintf(stderr, "[WSP-CLOCK] ms=%s\n", step.c_str());""",
        )
        .replace(c, b"(bench_clock += bench_seconds)")
    )
    with dest.open("xb") as f:
        f.write(edited)
    print(sha(dest))


def trial(root, binary):
    from wsp_replica import run

    for profile, step in ORDER:
        os.environ["WSP_CLOCK_INPUT"] = str(step)
        run(
            "clock",
            "i" + profile + "t" + str(step),
            "state/cases.json",
            bench="fixed",
            binary=binary,
        )
    print("completed clock sweep")


def tokens(root):
    return [json.loads(x)["ids"] for x in (root / "raw.jsonl").read_bytes().splitlines()]


def compare(result, controls):
    profiles = {}
    for arm in "03":
        arms = [result[arm + "t" + str(ms)] for ms in STEPS]
        base = arms[STEPS.index(50)]
        items = []
        for i, c in enumerate(base["cases"]):
            obs = [a["cases"][i] for a in arms]
            require(all(v["id"] == c["id"] for v in obs), "unaligned timer experiment")
            grades = [v["scores"] for v in obs]
            stable = all(min(v) == max(v) for v in grades)
            items.append(
                dict(
                    id=c["id"],
                    expected=c["expected"],
                    grades=grades,
                    answers=[x["answers"] for x in obs],
                    stable=stable,
                    sensitive=stable and len({s[0] for s in grades}) > 1,
                )
            )
        profiles[arm] = dict(
            items=items,
            correct=[v["correct"] for v in arms],
            sensitive=[v["id"] for v in items if v["sensitive"]],
            unstable=[v["id"] for v in items if not v["stable"]],
            control=controls[arm],
        )
    return dict(
        steps=list(STEPS), profiles=profiles, control_ok=all(n == 54 for n in controls.values())
    )


def replay(root, grader=regrade):
    plan, ref, _ = deck_data(root / "deck")
    study = root / "clock"
    cases = read(root / "state/cases.json")
    require(cases == panel(root / "deck"), "changed clock comparison")
    manifest = read(study / "manifest.json")
    require(
        manifest["order"] == [list(t) for t in ORDER]
        and manifest["base"] == plan["bases"]["Inkling-2-Mini-SQ-10.strata"]
        and manifest["suite"] == sha(root / "state/cases.json")
        and manifest["source"] == SOURCE,
        "unregistered schedule",
    )
    runs = {}
    for profile, step in ORDER:
        tag = profile + "t" + str(step)
        f = study / ("i" + tag)
        cfg = dict(
            ref["i" + profile], engine=manifest["engine"], suite=manifest["suite"], bench="fixed"
        )
        runs[tag] = batch(f, cfg, cases)
        logs = (f / "engine.log").read_text(encoding="utf8", errors="replace")
        resets = [int(m) for m in re.findall(r"\[WSP-BENCH\] reset=(\d+)", logs)]
        require(
            re.findall(r"\[WSP-CLOCK\] ms=(\d+)", logs) == [str(step)]
            and "[WSP-BENCH] mode=fixed slots=1" in logs
            and len(resets) >= len(cases)
            and resets == list(range(1, len(resets) + 1)),
            "clock instrumentation",
        )
    controls = {
        p: sum(
            x == y
            for x, y in zip(
                tokens(study / ("i" + p + "t50")),
                tokens(root / "split" / ("i" + p + "fixed")),
                strict=True,
            )
        )
        for p in "03"
    }
    return compare(evaluate(cases, grader(cases, runs)[0]), controls)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("action", choices=("patch", "run", "report"))
    ap.add_argument("--source", type=Path)
    ap.add_argument("--dest", type=Path)
    ap.add_argument("--binary", type=Path)
    args = ap.parse_args()
    if args.action == "patch":
        patch(args.source, args.dest)
    elif args.action == "run":
        trial(Path.cwd(), args.binary.resolve())
    else:
        write(args.dest, replay(Path.cwd()))
