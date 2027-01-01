"""Run and decompose a complete 2x2x2 native experiment. Never promote from a selected panel."""

import argparse
import math
import shutil
from pathlib import Path
from types import SimpleNamespace

from wsp_deck import sha, write
from wsp_equivalence import regrade
from wsp_splice import BASE, LABEL, cube, qwen
from wsp_verdict import batch, deck_data, read, require

NAMES = ("core", "gate", "coda")
ORDER = ["0", "null", "5", "2", "7", "full", "4", "3", "6", "1"]
PANEL = (
    "arithmetic08",
    "python12",
    "python06",
    "python07",
    "equalkeys03",
    "equalkeys04",
    "arithmetic07",
    "structured05",
    "reasoning12",
    "python10",
    "binary2",
    "stars1",
    "hand1",
    "reverse2",
    "table2",
    "keys2",
)


def select(pool, dest):
    prior = read(pool / "suite.json") + read(pool / "challenge.json")
    byid = {c["id"]: c for c in prior}
    byid.update(
        {
            c["id"]: c
            for c in deck_data(Path(__file__).resolve().parent / "deck")[2]
            if c["split"] in ("fresh", "transfer")
        }
    )
    rows = [
        dict(byid[k], kind="int" if byid[k]["kind"] == "number" else byid[k]["kind"])
        for k in PANEL
    ]
    write(dest, rows)


def label(n):
    return " + ".join(name for j, name in enumerate(NAMES) if n >> j & 1) or "baseline"


def masks(n):
    return [k for k in range(8) if k & n == k]


def effects(vals):
    """Möbius inversion, Shapley credit and all minimal coalitions that flip a score."""
    require(len(vals) == 8 and all(math.isfinite(v) for v in vals), "need all eight corners")
    delta = []
    for n in range(8):
        delta.append(vals[n] - sum(delta[k] for k in masks(n) if k != n))
    credit = {
        name: sum(delta[k] / k.bit_count() for k in range(1, 8) if k & (1 << i))
        for i, name in enumerate(NAMES)
    }
    require(
        math.isclose(sum(credit.values()), vals[7] - vals[0], abs_tol=1e-10), "credit mismatch"
    )
    minimal = [
        n
        for n in range(1, 8)
        if vals[n] != vals[0] and all(vals[k] == vals[0] for k in masks(n) if k != n)
    ]
    reversals = [
        dict(parent=k, child=n, step=label(n ^ k), effect=vals[n] - vals[k])
        for n in range(8)
        for k in masks(n)
        if (k ^ n).bit_count() == 1 and vals[k] != vals[n]
    ]
    return dict(
        values=vals,
        interactions={label(i): x for i, x in enumerate(delta) if i and x},
        shapley=credit,
        minimal=[label(x) for x in minimal],
        edges=reversals,
    )


def report(panel, runs):
    require(set(runs) == set(ORDER), "missing corner or control")

    def compare(x, y):
        return {
            metric: [
                c["id"] for c in panel if runs[x][c["id"]][metric] != runs[y][c["id"]][metric]
            ]
            for metric in ("answer", "ok")
        }

    controls = {"baseline": compare("0", "null"), "full": compare("7", "full")}
    cases = []
    for c in panel:
        key = c["id"]
        y = [runs[str(n)][key]["ok"] for n in range(8)]
        cases.append(
            dict(
                c,
                **effects(y),
                answers={k: v[key]["answer"] for k, v in runs.items()},
                suspect=any(key in v["ok"] for v in controls.values()),
            )
        )
    score = [sum(c["values"][n] for c in cases) for n in range(8)]
    corners = []
    for n in range(8):
        wins = [c["id"] for c in cases if c["values"][n] > c["values"][0]]
        losses = [c["id"] for c in cases if c["values"][n] < c["values"][0]]
        corners.append(dict(mask=n, label=label(n), score=score[n], wins=wins, losses=losses))
    frontier = [
        n
        for n in range(8)
        if not any(
            all(c["values"][m] >= c["values"][n] for c in cases) and score[m] > score[n]
            for m in range(8)
        )
    ]
    return dict(
        panel="selected historical diagnostics only",
        decision="research only",
        controls=controls,
        cases=cases,
        corners=corners,
        frontier=frontier,
        aggregate=effects(score),
        control_clean=not any(v["ok"] for v in controls.values()),
    )


def loop_name(k):
    return (
        BASE
        if k == "0"
        else LABEL + ".safetensors"
        if k == "full"
        else "mask" + k + ".safetensors"
    )


def reuse_completed(source, root, rows, ref, recs):
    """Import only completed, verified arms into a new comparison folder."""
    manifest = read(root / "manifest.json")
    require(read(source / "manifest.json") == manifest, "resume manifest drift")
    finished = set()
    for k in ORDER:
        work = source / ("q3m" + k)
        if not (work / "receipt.json").is_file():
            continue
        weights = ref["q3"]["weights"].copy()
        weights.pop(LABEL + ".safetensors")
        weights[loop_name(k)] = recs[k]["sha256"]
        expected = dict(ref["q3"], weights=weights, suite=manifest["panel"])
        batch(work, expected, rows)
        dest = root / work.name
        dest.mkdir()
        for name in ("engine.log", "config.json", "raw.jsonl", "receipt.json"):
            shutil.copyfile(work / name, dest / name)
        batch(dest, expected, rows)
        finished.add(k)
    return finished


def execute(a):
    import wsp_native

    _, ref, _ = deck_data(a.deck)
    compiler = qwen(a.pool, a.models, a.deck)
    require(compiler.audit() == read(a.recipes / "audit.json"), "unexpected donor or base")
    root = a.out.resolve()
    root.mkdir(exist_ok=False, parents=True)
    panel = a.panel.resolve()
    plan = read(a.deck / "plan.json")
    bases = {
        name: sha(a.models / plan["families"]["q"] / name)
        for name in plan["bases"]
        if name.startswith("Qwen")
    }
    require(all(plan["bases"][k] == v for k, v in bases.items()), "base hash")
    recs = {m: read(a.recipes / (m + ".json")) for m in ORDER}
    for k, groups in cube().items():
        require(recs[k] == compiler.recipe(groups), "altered recipe")
    write(
        root / "manifest.json",
        dict(
            panel=sha(panel),
            driver=sha(Path(wsp_native.__file__)),
            bases=bases,
            recipes={m: sha(a.recipes / (m + ".json")) for m in ORDER},
            order=ORDER,
        ),
    )
    finished = set()
    if previous := getattr(a, "reuse", None):
        finished = reuse_completed(previous.resolve(), root, read(panel), ref, recs)
        print("Verified earlier corners", sorted(finished), flush=True)
    for k in ORDER:
        if k in finished:
            continue
        if boundary := getattr(a, "before_gpu", None):
            boundary()
        print("running", k, flush=True)
        if k == "0":
            path = (a.models / "Qwen4-35B-A3B" / BASE).resolve()
        else:
            path = root / loop_name(k)
            compiler.restore(recs[k], path)
        args = SimpleNamespace(
            models=a.models.resolve(),
            pool=a.pool.resolve(),
            out=root,
            ai=a.ai.resolve(),
            suite=panel,
            loop=path,
            loop_digest=recs[k]["sha256"],
        )
        wsp_native.trial(args, "q3m" + k)
        if k != "0" and path.parent == root and sha(path) == recs[k]["sha256"]:
            path.unlink()  # this invocation created this exact temporary checkout
    print("complete", flush=True)


def replay(deck, panel, recipes, root, partial=False):
    plan, ref, _ = deck_data(deck)
    manifest = read(root / "manifest.json")
    rows = read(panel)
    require([r["id"] for r in rows] == list(PANEL), "unexpected diagnostic panel")
    require(
        manifest
        == dict(
            panel=sha(panel),
            driver=sha(Path(__file__).with_name("wsp_native.py")),
            bases={k: v for k, v in plan["bases"].items() if k.startswith("Qwen")},
            recipes={m: sha(recipes / (m + ".json")) for m in ORDER},
            order=ORDER,
        ),
        "changed panel, base, driver or recipe",
    )
    audit = read(recipes / "audit.json")
    require(
        audit["base"] == ref["q0"]["weights"][BASE]
        and audit["donor"] == ref["q3"]["weights"][LABEL + ".safetensors"],
        "incorrect audit",
    )
    runs = {}
    for k, groups in cube().items():
        cfg = dict(ref["q3"], suite=sha(panel))
        weights = cfg["weights"].copy()
        weights.pop(LABEL + ".safetensors")
        rec = read(recipes / (k + ".json"))
        require(
            rec["groups"] == sorted(groups)
            and rec["changes"]
            == {t: r for t, r in audit["tensors"].items() if r["group"] in groups}
            and (rec["base"], rec["donor"]) == (audit["base"], audit["donor"]),
            "wrong tensor group",
        )
        if k in ("0", "full"):
            require(rec["sha256"] == audit["base" if k == "0" else "donor"], "parent mismatch")
        weights[loop_name(k)] = rec["sha256"]
        cfg["weights"] = weights
        if partial and not (root / ("q3m" + k) / "receipt.json").is_file():
            continue
        runs[k] = batch(root / ("q3m" + k), cfg, rows)
    revised, accepted = regrade(rows, runs)
    if partial:
        return rows, revised, accepted
    return dict(report(rows, revised), accepted=accepted)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=("panel", "run", "report"))
    p.add_argument("--ai", type=Path, default=Path.home() / "AI")
    p.add_argument("--deck", type=Path, default=Path("deck"))
    p.add_argument("--panel", type=Path, default=Path("panel.json"))
    p.add_argument("--recipes", type=Path, default=Path("cube_recipes"))
    p.add_argument("--out", type=Path, default=Path("ablation"))
    p.add_argument(
        "--reuse",
        type=Path,
        help="Import completed cases from an earlier folder. Set --out to a new location.",
    )
    p.add_argument("--report", type=Path, default=Path("cube.json"))
    p.add_argument("--models", type=Path)
    p.add_argument("--pool", type=Path)
    from wsp_capacity import parse

    a = parse(p)
    if a.action == "panel":
        select(a.pool, a.panel)
    elif a.action == "run":
        execute(a)
    else:
        result = replay(a.deck, a.panel, a.recipes, a.out)
        write(a.report, result)
        print(result["controls"], result["aggregate"])
