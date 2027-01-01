"""Prospective test of the gate-only transplant against both endpoints under fixed V2 routing."""

import argparse
import itertools
import math
import random
from pathlib import Path
from types import SimpleNamespace

from wsp_cube import loop_name
from wsp_deck import sha, write
from wsp_equivalence import regrade
from wsp_splice import BASE, LABEL, cube, qwen
from wsp_verdict import batch, deck_data, read, require, sign

ORDER = ["2", "0", "full"]
CHECKS = [
    "arithmetic08",
    "equalkeys04",
    "python06",
    "reverse2",
    "python12",
    "keys2",
    "hand1",
    "python07",
]


def make(panel, deck):
    data = []

    def add(group, idx, prompt, answer, kind="int"):
        data.append(
            dict(
                id="new_" + group + str(idx),
                prompt=prompt,
                group=group,
                expected=answer,
                kind=kind,
                split="new",
            )
        )

    for idx, (a, b) in enumerate([(427, 707), (657, 999), (899, 1147)], 1):
        add("gcd", idx, f"Calculate gcd({a}, {b}). Give an integer.", math.gcd(a, b))
        s = ["committee", "bookkeeper", "tattletale"][idx - 1]
        add("reverse", idx, f"Spell the word {s} backwards, lowercase.", s[::-1], "word")
        n = [4, 9, 13][idx - 1]
        seq = [1, True, 1.0, n, str(n), n + 1, float(n), False, 0] + (
            [None] if idx == 2 else [str(n + 1)] if idx == 3 else []
        )
        add(
            "keys",
            idx,
            f"What single integer will Python 3 output?\nxs = {seq}\nprint(len(set(xs)))",
            len(set(seq)),
        )
        vals = [n, 3, n + 1, 2]
        add(
            "iter",
            idx,
            f"What integer does this print in Python 3?\nx={vals}; it=iter(x); next(it); next(it); x.append({n + 2}); print(sum(it))",
            sum(vals[2:]) + n + 2,
        )
        persons = n + 6
        add(
            "hand",
            idx,
            f"Each pair among {persons} players plays exactly one game. Three games are canceled. How many are actually played?",
            math.comb(persons, 2) - 3,
        )
        length = 7 + idx
        words = itertools.product([0, 1], repeat=length)
        add(
            "binary",
            idx,
            f"How many binary sequences of length {length} contain exactly three ones, with no two ones consecutive?",
            sum(sum(w) == 3 and all(not (x and y) for x, y in zip(w, w[1:])) for w in words),
        )
        add(
            "closure",
            idx,
            f"Give the integer printed by Python 3.\nfuncs = [lambda: 2*k for k in range({idx + 3})]\nprint(sum(fn() for fn in funcs))",
            2 * (idx + 2) * (idx + 3),
        )
        vals2 = [12, 3, 5, n, 6, 7, 9 - n]
        add(
            "table",
            idx,
            "Transactions are (type,amount): "
            + ", ".join(f"({'K' if j % 2 == 0 else 'M'},{x})" for j, x in enumerate(vals2))
            + ". Sum only transactions of type K.",
            sum(vals2[::2]),
        )
    original = read(panel)
    require(
        not {c["prompt"] for c in data}.intersection(
            {c["prompt"] for c in original + deck_data(deck)[2]}
        ),
        "prompt reuse",
    )
    require(len({x["prompt"] for x in data}) == 24, "not unique")
    anchored = [dict(c, split="anchor") for c in original if c["id"] in CHECKS]
    require(len(anchored) == len(CHECKS), "missing anchor")
    data += anchored
    random.Random(525978).shuffle(data)
    return data


def prepare(a):
    a.out.mkdir(exist_ok=False, parents=True)
    write(a.out / "questions.json", make(a.panel, a.deck))
    plan = dict(
        order=ORDER,
        question_sha=sha(a.out / "questions.json"),
        driver=sha(Path(__file__).with_name("wsp_native.py")),
        recipes={k: sha(a.recipes / (k + ".json")) for k in ORDER},
        grading=sha(Path(__file__).with_name("wsp_equivalence.py")),
        selection="Mask 2 chosen after the first four diagnostic profiles, before these questions ran. Selected because it improved four diagnostic answers without losing baseline wins.",
        rule="Compare mask 2 with baseline and full C7 separately, all using V2 routing. Require a positive net score for unseen prompts and zero losses per comparison, with no new anchor loss. Single pass, diagnostic only.",
    )
    write(a.out / "plan.json", plan)
    print(sha(a.out / "plan.json"))


def check(a):
    require(sha(a.out / "plan.json") == a.digest, "wrong confirmation plan")
    plan = read(a.out / "plan.json")
    require(
        plan["question_sha"] == sha(a.out / "questions.json")
        and plan["driver"] == sha(Path(__file__).with_name("wsp_native.py"))
        and plan["order"] == ORDER
        and plan["grading"] == sha(Path(__file__).with_name("wsp_equivalence.py")),
        "plan drift",
    )
    for k in ORDER:
        require(sha(a.recipes / (k + ".json")) == plan["recipes"][k], "confirmation recipe")
    require(
        read(a.out / "questions.json") == make(a.panel, a.deck), "confirmation prompts changed"
    )
    return plan


def execute(a):
    import wsp_native

    plan = check(a)
    compiler = qwen(a.pool, a.models, a.deck)
    manifest = read(a.deck / "plan.json")
    bases = {
        k: sha(a.models / manifest["families"]["q"] / k)
        for k in manifest["bases"]
        if k.startswith("Qwen")
    }
    require(all(v == manifest["bases"][k] for k, v in bases.items()), "wrong base")
    write(a.out / "base.json", bases)
    for k in plan["order"]:
        if boundary := getattr(a, "before_gpu", None):
            boundary()
        rec = read(a.recipes / (k + ".json"))
        require(rec == compiler.recipe(cube()[k]), "recipe mismatch")
        folder = a.out.resolve()
        if k == "0":
            p = (a.models / "Qwen4-35B-A3B" / BASE).resolve()
        else:
            p = folder / loop_name(k)
            compiler.restore(rec, p)
        args = SimpleNamespace(
            models=a.models.resolve(),
            pool=a.pool.resolve(),
            out=folder,
            ai=a.ai.resolve(),
            suite=folder / "questions.json",
            loop=p,
            loop_digest=rec["sha256"],
        )
        wsp_native.trial(args, "q3t" + k)
        if k != "0" and p.parent == folder and sha(p) == rec["sha256"]:
            p.unlink()


def replay(a):
    plan = check(a)
    main, ref, _ = deck_data(a.deck)
    require(
        read(a.out / "base.json")
        == {k: v for k, v in main["bases"].items() if k.startswith("Qwen")},
        "base files",
    )
    rows = read(a.out / "questions.json")
    runs = {}
    for k in ORDER:
        cfg = dict(ref["q3"], suite=plan["question_sha"])
        weights = cfg["weights"].copy()
        weights.pop(LABEL + ".safetensors")
        weights[loop_name(k)] = read(a.recipes / (k + ".json"))["sha256"]
        cfg["weights"] = weights
        runs[k] = batch(a.out / ("q3t" + k), cfg, rows)
    verified, accepted = regrade(rows, runs)
    from wsp_review import updated

    reviewed, extra = updated(rows, verified)

    def analyze(scores):
        comparisons = {}
        for other in ("0", "full"):

            def diff(c):
                return scores["2"][c["id"]]["ok"] - scores[other][c["id"]]["ok"]

            comparisons[other] = {}
            for kind in ("new", "anchor"):
                selected = [c for c in rows if c["split"] == kind]
                blocks = {c["group"] for c in selected}
                totals = {
                    g: sum(diff(c) for c in selected if c["group"] == g) for g in sorted(blocks)
                }
                comparisons[other][kind] = dict(
                    fixed=[c["id"] for c in selected if diff(c) > 0],
                    lost=[c["id"] for c in selected if diff(c) < 0],
                    net=sum(totals.values()),
                    groups=totals,
                    p=sign(
                        sum(t > 0 for t in totals.values()), sum(t < 0 for t in totals.values())
                    ),
                )
            z = comparisons[other]
            z["cleared"] = (
                z["new"]["net"] > 0 and not z["new"]["lost"] and not z["anchor"]["lost"]
            )
        return dict(
            counts={
                kind: {
                    k: sum(scores[k][c["id"]]["ok"] for c in rows if c["split"] == kind)
                    for k in ORDER
                }
                for kind in ("new", "anchor")
            },
            comparisons=comparisons,
        )

    return dict(
        strict=analyze(runs),
        semantic=analyze(verified),
        reviewed=analyze(reviewed),
        extra=extra,
        review_records=[dict(c, results={k: reviewed[k][c["id"]] for k in ORDER}) for c in rows],
        accepted=accepted,
        records=[dict(c, results={k: verified[k][c["id"]] for k in ORDER}) for c in rows],
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=["prepare", "run", "report"])
    p.add_argument("--out", type=Path, default=Path("transfer"))
    p.add_argument("--deck", type=Path, default=Path("deck"))
    p.add_argument("--panel", type=Path, default=Path("panel.json"))
    p.add_argument("--recipes", type=Path, default=Path("cube_recipes"))
    p.add_argument("--digest")
    p.add_argument("--ai", type=Path, default=Path.home() / "AI")
    p.add_argument("--pool", type=Path)
    p.add_argument("--models", type=Path)
    p.add_argument("--report", type=Path, default=Path("transfer.json"))
    from wsp_capacity import parse

    a = parse(p)
    if a.action == "prepare":
        prepare(a)
    if a.action == "run":
        execute(a)
    if a.action == "report":
        result = replay(a)
        write(a.report, result)
        print(result["semantic"]["counts"])
