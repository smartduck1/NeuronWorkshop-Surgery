"""Freeze a single direct weight recipe, rebuild bytes, then compare it with C7 in the same engine."""

from pathlib import Path
import os, sys, itertools, json, random
from wsp_coda import build
from wsp_splice import qwen
from wsp_q4_trace import (
    read,
    save,
    sha,
    cases,
    FOCUS,
    ORIGIN,
    Bench,
    recipe,
    check,
    REPAIR,
)
from wsp_chaintrace import compare, retain, digest
from wsp_intervene import same
from wsp_eval import registry


def fresh(seed=5189257):
    known = {row["prompt"] for row in cases().values()}
    rng = random.Random(seed)
    items = {}

    def add(group, prompt, answer):
        if prompt in known:
            return False
        k = f"new_{group}_{len(items)}"
        known.add(prompt)
        items[k] = dict(id=k, group=group, prompt=prompt, expected=answer, kind="int")
        return True

    for _ in range(4):
        while True:
            digits = rng.sample(range(10), 4)
            n = sum(
                z[0] != 0 and z[-1] % 2 == 0 for z in itertools.permutations(digits)
            )
            if add(
                "parity",
                f"Count even four-digit numbers formed without repetition using the digits {digits}.",
                n,
            ):
                break
        while True:
            x = rng.sample(range(1, 16), 4)
            extra = rng.randrange(2, 18)
            prompt = f"Python 3 output? v={x}; it=iter(v[:]); next(it); v.append({extra}); print(sum(it))"
            if add("frozen", prompt, sum(x[1:])):
                break
        while True:
            n = rng.randrange(2, 20)
            extra = rng.randrange(1, 240)
            if add(
                "bytes",
                f"How many bytes are in {n} KiB plus {extra} bytes?",
                n * 1024 + extra,
            ):
                break
        while True:
            a, b, c = -rng.randrange(3, 20), rng.randrange(3, 20), rng.randrange(2, 6)
            if add(
                "neg",
                f"Python 3 output? print(sum(range({a}, {b}, {c})))",
                sum(range(a, b, c)),
            ):
                break
        while True:
            x, y, z = rng.sample(range(2, 15), 3)
            if add(
                "tab",
                f"Entries are [(X,{x}),(Y,9),(X,-{y}),(Z,7),(X,{z}),(Y,9)]. Sum only X values.",
                x - y + z,
            ):
                break
    return items


def complete(folder):
    d = read(folder / "complete.json")
    check(
        d["log"] == sha(folder / "engine.log")
        and d["rows"] == sha(folder / "trials.jsonl"),
        "unfinished or modified run",
    )
    rows = [json.loads(s) for s in (folder / "trials.jsonl").read_bytes().splitlines()]
    check(len(rows) == d["requests"], "request count")
    return rows


def record(r, item, tok, tokenizer):
    # No scores from shortened or intervened trials enter this dataset.
    check(
        r["free"] and r["limit"] == 48 and r["force"][0] < 0 and r["layer"] is None,
        "intervened evidence",
    )
    return dict(
        r,
        pieces=[tok.id_to_token(t) for t in r["ids"]],
        expected=item["expected"],
        prompt=item["prompt"],
        tokenizer=tokenizer,
        rubric=digest([item, "review+proof"]),
        context=digest(["state reset", "fixed20", 71, 48, "2passes"]),
    )


def validate(study, dest):
    samples = complete(study)
    search = read(study / "search.json")
    root = Path(os.environ["CHAIN_REPAIR"])
    registry(root)
    check(
        sha(root / "suites/blind.json")
        == "8b27f538ab8f8ce8fd0005b2a9cb884bdbba5112f496f39d8e245f963cb88619",
        "suite drift",
    )
    m = search["selected"]
    originals = {
        r["id"]: r for r in samples if r["tag"] == "direct" and r["mask"] == ORIGIN
    }
    screens = {
        r["id"]: r
        for r in samples
        if r["tag"] == "reverse_candidate" and r["mask"] == m
    }
    check(set(originals) == set(screens) == set(FOCUS), "incomplete panel")
    dest.mkdir(exist_ok=False)
    compiler = qwen(
        Path(os.environ["CHAIN_POOL"]),
        Path(os.environ["CHAIN_AI"]) / "Strata-models",
        root / "deck",
    )
    check(
        build(compiler, REPAIR)[1] == read(root / "recipes" / (REPAIR + ".json")),
        "mismatched adapter compiler",
    )
    data, manifest = build(compiler, recipe(m))
    file = dest / "experimental.safetensors"
    with file.open("xb") as f:
        f.write(data)
    check(sha(file) == manifest["sha256"], "write integrity")
    save(dest / "recipe.json", manifest)
    deck = cases()
    new = fresh()
    deck.update(new)
    groups = {
        "search": FOCUS,
        "remaining": [k for k in cases() if k not in FOCUS],
        "fresh": list(new),
    }
    save(
        dest / "preregistered.json",
        dict(
            groups=groups, deck=deck, sha=sha(file), search=sha(study / "search.json")
        ),
    )
    result = {}
    with Bench(dest / "replay", challenger=(file, manifest["sha256"])) as b:
        config = read(b.path / "config.json")
        before = read(study / "config.json")
        check(
            all(
                config[k] == before[k]
                for k in (
                    "engine",
                    "tokenizer",
                    "clock",
                    "loop",
                    "bundle",
                    "passes",
                    "seed",
                    "base_files",
                )
            ),
            "runtime drift",
        )
        for label in ["search", "fresh", "remaining"]:
            details = []
            a = {}
            c = {}
            for index, k in enumerate(groups[label]):
                item = deck[k]
                masks = [ORIGIN, "1" * 36]
                orders = masks[::-1] if index % 2 else masks
                pair = {
                    q: record(
                        b.run(item, q, label)[0], item, b.tok, config["tokenizer"]
                    )
                    for q in orders
                }
                left, right = [pair[q] for q in masks]
                if label == "search":
                    same(left, originals[k])
                    same(right, screens[k])
                test = compare(left, right)
                a[k] = left["ok"]
                c[k] = right["ok"]
                if test["state"] != "equal":
                    details.append(
                        dict(
                            edge=test,
                            prompt=item["prompt"],
                            expected=item["expected"],
                            answers=[v["answer"] for v in [left, right]],
                            grades=[v["reason"] for v in [left, right]],
                        )
                    )
                if (index + 1) % 10 == 0:
                    print(
                        label, index + 1, sum(a.values()), sum(c.values()), flush=True
                    )
            stats = dict(
                n=len(a),
                before=sum(a.values()),
                after=sum(c.values()),
                **retain([a], c),
            )
            print(label, stats, flush=True)
            result[label] = dict(stats=stats, changes=details)
            save(dest / (label + ".json"), result[label])
    complete(dest / "replay")
    save(dest / "summary.json", result)


if __name__ == "__main__":
    validate(Path(sys.argv[1]), Path(sys.argv[2]))
