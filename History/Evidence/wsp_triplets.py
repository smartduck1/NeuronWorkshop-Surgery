"""Probe a model with a question, an equivalent rewrite and a minimal change that requires a new answer."""

import argparse
import math
import random
from pathlib import Path

from wsp_deck import sha, write
from wsp_equivalence import regrade
from wsp_splice import BASE, LABEL
from wsp_verdict import batch, deck_data, holm, read, require, sign

# Each profile uses the same Qwen model, temperature, seed, length and context.
PROFILES = {
    "base1": ("0", "0"),
    "full1": ("1", "full"),
    "base2": ("2", "0"),
    "core2": ("3", "1"),
    "gates2": ("3", "2"),
    "full2": ("3", "full"),
}
FIRST = ["core2", "base1", "gates2", "full2", "full1", "base2"]
ORDER = [(k, o) for o in "ab" for k in (FIRST if o == "a" else FIRST[::-1])]
PAIRS = [
    ("base2", "core2"),
    ("base2", "gates2"),
    ("base2", "full2"),
    ("base1", "base2"),
    ("full1", "full2"),
    ("base1", "full1"),
    ("base1", "full2"),
]


def cases():
    out = []

    def group(name, a, b, c, x, y):
        require(x != y and type(x) is type(y) is int, "invalid contrast")
        for suffix, prompt, expected in zip("abc", (a, b, c), (x, x, y), strict=True):
            out.append(
                dict(
                    id=name + str(i) + suffix,
                    group=name,
                    block=name + str(i),
                    kind="int",
                    prompt=prompt,
                    expected=expected,
                )
            )

    for i in range(2):
        n = [7, 9][i]
        v = [11, 14][i]
        a = [2, 5][i]
        b = [3, 4][i]
        seq = [n, v, a, b]
        group(
            "cursor",
            f"Python: x={seq}; it=iter(x); next(it); x.pop(0); print(sum(it))",
            f"In Python, an iterator over {seq} has yielded its first item. Delete index 0 of the original list. What is the sum of the items still yielded by this iterator?",
            f"Python: x={seq}; it=iter(x); next(it); x.pop(); print(sum(it))",
            a + b,
            v + a,
        )
        step = 3 + i
        lim = v + step
        group(
            "stride",
            f"Python: print(sum(range({lim},{a},-{step})))",
            f"Starting at {lim}, repeatedly subtract {step}. Sum the terms strictly greater than {a}, including the start.",
            f"Python: print(sum(range({lim},{a + step},-{step})))",
            sum(range(lim, a, -step)),
            sum(range(lim, a + step, -step)),
        )
        group(
            "aliases",
            f"Python: t=[[{n}]]*{b}; t[0][0]+={a}; print(sum(s[0] for s in t))",
            f"Python: row=[{n}]; t=[row for j in range({b})]; row[0]+={a}; print(sum(map(sum,t)))",
            f"Python: t=[[{n}] for j in range({b})]; t[0][0]+={a}; print(sum(s[0] for s in t))",
            b * (n + a),
            n * b + a,
        )
        group(
            "ballot",
            f"How many strictly increasing triples of distinct integers can be chosen from 1 to {n} inclusive?",
            f"How many subsets of size 3 does a set of size {n} have?",
            f"How many strictly increasing triples of distinct integers can be chosen from 1 to {n + 1} inclusive?",
            math.comb(n, 3),
            math.comb(n + 1, 3),
        )
        group(
            "residue",
            f"How many integers from 1 through {v * 5} leave remainder {a} on division by {n}?",
            f"Count x with 0 < x <= {v * 5} and x mod {n} = {a}.",
            f"How many integers from 1 through {v * 5 + n} leave remainder {a} on division by {n}?",
            len(range(a, v * 5 + 1, n)),
            len(range(a, v * 5 + n + 1, n)),
        )
        vals = [n, -a, v, -b]
        group(
            "signed",
            f"Add only the negative numbers in {vals}.",
            f"Sum entries below zero in {vals[::-1]}.",
            f"Add only the negative numbers in {[n, a, v, -b]}.",
            -a - b,
            -b,
        )
        group(
            "coin",
            f"Using only 1 and {b} as parts, how many ordered sums equal {n}?",
            f"How many paths go from 0 to {n} using steps of +1 or +{b}?",
            f"Using only 1 and {b} as parts, how many ordered sums equal {n + 1}?",
            *[sum(math.comb(m - (b - 1) * j, j) for j in range(m // b + 1)) for m in (n, n + 1)],
        )
        group(
            "offset",
            f"A clock reads 23:{v:02d}. What is the minute field after {n * 10} minutes?",
            f"At 11:{v:02d} PM, start a {n * 10}-minute timer. At the end what number is in the minutes part of the time?",
            f"A clock reads 23:{v:02d}. What is the minute field after {n * 10 + 5} minutes?",
            (v + n * 10) % 60,
            (v + n * 10 + 5) % 60,
        )
        group(
            "runs",
            f"How many times does 'aaa' occur in '{'a' * n}' if overlaps count?",
            f"Count 3-character windows equal to aaa in a string of {n} consecutive lowercase a characters.",
            f"How many times does 'aaa' occur in '{'a' * n}' if overlaps are forbidden? Use the maximum count.",
            n - 2,
            n // 3,
        )
        group(
            "grid",
            f"How many distinct axis-aligned rectangles are there in a {b} by {a} grid of unit squares, including squares?",
            f"Given {b + 1} vertical lines and {a + 1} horizontal lines, how many rectangles have all sides on those lines?",
            f"How many distinct axis-aligned rectangles are there in a {b + 1} by {a} grid of unit squares, including squares?",
            math.comb(b + 1, 2) * math.comb(a + 1, 2),
            math.comb(b + 2, 2) * math.comb(a + 1, 2),
        )
        group(
            "inventory",
            f"A stock of {n * v} items loses {b} boxes of {a} items each. How many items remain?",
            f"Compute {n * v} - {b} * {a}.",
            f"A stock of {n * v} items gains {b} boxes of {a} items each. How many items are there now?",
            n * v - a * b,
            n * v + a * b,
        )
        group(
            "bits",
            f"How many ones are in the binary representation of {2**n - 3}?",
            f"Python: print(({2**n - 3}).bit_count())",
            f"How many ones are in the binary representation of {2**n - 1}?",
            n - 1,
            n,
        )
        group(
            "closure2",
            f"Python: f=[lambda: x for x in range({n})]; print(f[0]()+f[1]())",
            f"Python: fs=[lambda: j for j in range({n})]; print(sum(h() for h in fs[:2]))",
            f"Python: f=[lambda x=x: x for x in range({n})]; print(f[0]()+f[1]())",
            2 * (n - 1),
            1,
        )
        group(
            "slicing",
            f"Python: print(sum({seq}[::-2]))",
            f"Take the last element of {seq}, then every second element going backward. What is their sum?",
            f"Python: print(sum({seq}[::2]))",
            v + b,
            n + a,
        )
        group(
            "edges",
            f"In a simple undirected graph, {n} vertices all have degree {2 * b}. How many edges are there?",
            f"A network has {n} nodes, each connected to {2 * b} others. How many undirected links does it have?",
            f"In a simple undirected graph, {n} vertices all have degree {2 * b - 2}. How many edges are there?",
            n * b,
            n * (b - 1),
        )
        group(
            "paths",
            f"Using moves right and up only, how many paths go from (0,0) to ({b},{a}) on a unit grid, one unit per move?",
            f"How many distinct permutations are there of the letters in {'R' * b + 'U' * a}?",
            f"Using moves right and up only, how many paths go from (0,0) to ({b},{a + 1}) on a unit grid, one unit per move?",
            math.comb(b + a, b),
            math.comb(b + a + 1, b),
        )
    require(len({c["prompt"] for c in out}) == len(out) == 96, "repeated prompt")
    random.Random(782316).shuffle(out)
    return out


def plan(folder, recipes):
    return dict(
        orders={o: sha(folder / (o + ".json")) for o in "ab"},
        profiles=PROFILES,
        order=ORDER,
        comparisons=PAIRS,
        driver=sha(Path(__file__).with_name("wsp_native.py")),
        grading=sha(Path(__file__).with_name("wsp_equivalence.py")),
        recipes={k: sha(recipes / (k + ".json")) for k in ("0", "1", "2", "full")},
        primary="Verified exact integer, all three variants correct in both orders. Compare net block gains by template, sign test with Holm correction across seven comparisons. Diagnostic only.",
        selection="Core and gates chosen after the sixteen-item diagnostic. Two variants per template are correlated. All treatments and both orders locked before generation.",
    )


def prepare(root):
    target = root / "triplets"
    rows = cases()
    previous = (
        read(root / "transfer/questions.json")
        + read(root / "deck/a.json")
        + read(root / "panel.json")
    )
    require(
        not set(x["prompt"] for x in previous) & set(x["prompt"] for x in rows),
        "prompt already used",
    )
    target.mkdir(exist_ok=False)
    write(target / "a.json", rows)
    write(target / "b.json", rows[::-1])
    write(target / "plan.json", plan(target, root / "cube_recipes"))
    print(sha(target / "plan.json"))


LOCK = "40fcbef7a52cd802501f3970fac75c8ec64a94aa50692cb1e093588ba1ff0d4b"


def validate(root):
    import json

    folder = root / "triplets"
    require(
        sha(folder / "plan.json") == LOCK
        and read(folder / "plan.json")
        == json.loads(json.dumps(plan(folder, root / "cube_recipes"))),
        "triplet plan changed",
    )
    rows = read(folder / "a.json")
    require(rows == cases() and rows[::-1] == read(folder / "b.json"), "triplet order changed")
    return rows


def tag(name, order):
    return "q" + PROFILES[name][0] + "x" + name + order


def execute(root, ai, pool, models):
    from types import SimpleNamespace

    import wsp_native
    from wsp_cube import loop_name
    from wsp_splice import qwen

    validate(root)
    folder = root / "triplets"
    main = read(root / "deck/plan.json")
    for f, h in main["bases"].items():
        if f.startswith("Qwen"):
            require(sha(models / main["families"]["q"] / f) == h, "base changed")
    compiler = qwen(pool, models, root / "deck")
    for name, order in ORDER:
        k = PROFILES[name][1]
        rec = read(root / "cube_recipes" / (k + ".json"))
        p = models / "Qwen4-35B-A3B" / BASE if k == "0" else folder / "adapters" / loop_name(k)
        if not p.exists():
            compiler.restore(rec, p)
        args = SimpleNamespace(
            ai=ai,
            pool=pool,
            models=models,
            out=folder,
            suite=folder / (order + ".json"),
            loop=p,
            loop_digest=rec["sha256"],
        )
        run = tag(name, order)
        wsp_native.trial(args, run)
        print("completed triplets", run, flush=True)


def stable(scores):
    require(
        len(scores) == 2
        and all(
            len(row) == 3 and all(type(x) is int and x in (0, 1) for x in row) for row in scores
        ),
        "need two binary triples",
    )
    return dict(
        pass_all=int(all(all(row) for row in scores)),
        missed_rewrite=any(a and not b for a, b, c in scores),
        missed_change=any(a and b and not c for a, b, c in scores),
        order_flip=scores[0] != scores[1],
    )


def summarize(rows, runs):
    blocks = {}
    for c in rows:
        blocks.setdefault(c["block"], []).append(c)
    metrics = {}
    for name in PROFILES:
        observed = {}
        for key, items in sorted(blocks.items()):
            items = sorted(items, key=lambda c: c["id"])
            require(
                len(items) == 3
                and items[0]["expected"] == items[1]["expected"] != items[2]["expected"],
                "invalid triplet",
            )
            answers = [[runs[tag(name, o)][c["id"]] for c in items] for o in "ab"]
            scores = [[r["ok"] for r in trial] for trial in answers]
            observed[key] = dict(
                group=items[0]["group"],
                scores=scores,
                answers=[[r["answer"] for r in trial] for trial in answers],
                **stable(scores),
            )
        metrics[name] = dict(
            items=observed,
            correct=[sum(sum(b["scores"][j]) for b in observed.values()) for j in (0, 1)],
            **{
                k: sum(b[k] for b in observed.values())
                for k in ["pass_all", "missed_rewrite", "missed_change", "order_flip"]
            },
        )

    def value(name, key):
        return metrics[name]["items"][key]["pass_all"]

    pairs = {}
    for a, b in PAIRS:
        diff = {k: value(b, k) - value(a, k) for k in blocks}
        groups = {}
        for k, d in diff.items():
            g = blocks[k][0]["group"]
            groups[g] = groups.get(g, 0) + d
        gain = sorted(k for k, d in diff.items() if d > 0)
        loss = sorted(k for k, d in diff.items() if d < 0)
        p = sign(sum(v > 0 for v in groups.values()), sum(v < 0 for v in groups.values()))
        pairs[a + "-" + b] = dict(
            before=a,
            after=b,
            net=len(gain) - len(loss),
            gained=gain,
            lost=loss,
            groups=groups,
            p=p,
        )
    for name, p in holm({k: v["p"] for k, v in pairs.items()}).items():
        pairs[name]["holm"] = p
    # Joint effect minus the two isolated effects for each complete block.
    interaction = {
        k: value("full2", k) - value("full1", k) - value("base2", k) + value("base1", k)
        for k in sorted(blocks)
    }
    return dict(profiles=metrics, comparisons=pairs, interactions=interaction)


def replay(root):
    from wsp_cube import loop_name

    rows = validate(root)
    _, ref, _ = deck_data(root / "deck")
    runs = {}
    for name, o in ORDER:
        folder = root / "triplets"
        key = tag(name, o)
        k = PROFILES[name][1]
        base = ref["q0" if name.endswith("1") else "q3"]
        weights = {
            n: v for n, v in base["weights"].items() if n not in (BASE, LABEL + ".safetensors")
        }
        weights[loop_name(k)] = read(root / "cube_recipes" / (k + ".json"))["sha256"]
        cfg = dict(base, weights=weights, suite=sha(folder / (o + ".json")))
        runs[key] = batch(folder / key, cfg, rows if o == "a" else rows[::-1])
    revised, accepted = regrade(rows, runs)
    from wsp_review import updated

    reviewed, extra = updated(rows, revised)
    return dict(
        reviewed=summarize(rows, reviewed),
        extra=extra,
        semantic=summarize(rows, revised),
        strict=summarize(rows, runs),
        accepted=accepted,
        questions=rows,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=["prepare", "run", "report"])
    p.add_argument("--root", type=Path, default=Path.cwd())
    p.add_argument("--ai", type=Path, default=Path("ai"))
    p.add_argument("--pool", type=Path, default=Path("pool"))
    p.add_argument("--models", type=Path, default=Path("models"))
    p.add_argument("--out", type=Path, default=Path("triplet-results.json"))
    args = p.parse_args()
    root = args.root.resolve()
    if args.action == "prepare":
        prepare(root)
    elif args.action == "run":
        execute(root, args.ai.resolve(), args.pool.resolve(), args.models.resolve())
    else:
        write(args.out, replay(root))
