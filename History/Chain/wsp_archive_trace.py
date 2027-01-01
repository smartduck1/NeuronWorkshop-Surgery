"""Verify archived prompt IDs, decodes and grades, then locate disagreements in each order."""

import os, sys
from pathlib import Path
from tokenizers import Tokenizer
from wsp_eval import registry, load, raw
from wsp_witness import confirm
from wsp_q4_trace import REPAIR, read, save, sha, assess, check
from wsp_chaintrace import trace, digest


def tag(profile, q):
    if q:
        return ("q0" if profile == "orig" else "q3") + profile
    p, exe, clock, ms, pause = profile
    return (
        "i" + p + ("delay" if pause else "plain") + exe + (clock or "default") + str(ms)
    )


def panel(out, r, rt, plan, folders, names, profiles):
    verified = load(r, plan, rt)
    studies = read(r / "plans" / (plan + ".json"))
    ref = read(r / "deck/reference.json")
    paths = [next(s for s in studies if s["folder"] == folder) for folder in folders]
    q = paths[0]["family"] == "q"
    family = "Qwen4-35B-A3B" if q else "Inkling-2-Mini"
    tokp = (
        Path(os.environ["CHAIN_AI"])
        / "Strata-models"
        / family
        / ("tokenizer/tokenizer.json" if q else "tokenizer.json")
    )
    tokenhash = sha(tokp)
    check(tokenhash == ref["q3" if q else "i3"]["tokenizer"], "wrong tokenizer")
    tok = Tokenizer.from_file(str(tokp))
    rep = []
    data = []
    for order, s in enumerate(paths):
        profileset = profiles[order]
        suite = read(r / "suites" / (s["suite"] + ".json"))
        nodes = []
        mapping = {}
        for j, (p, name) in enumerate(zip(profileset, names, strict=True)):
            label = p if q else "/".join(map(str, p))
            source = verified[s["folder"]][label]
            log = r / s["folder"] / tag(p, q)
            rows = []
            for item, rec in zip(suite, raw(log), strict=True):
                k = item["id"]
                check(
                    k == rec["id"] and rec["ids"] == source[k]["tokens"], "order drift"
                )
                confirm(tok, q, item, rec)
                stop = rec["done"].split()[5]
                row = dict(
                    id=k,
                    ids=rec["ids"],
                    prompt_ids=rec["prompt_ids"],
                    pieces=[tok.id_to_token(i) for i in rec["ids"]],
                    prompt=item["prompt"],
                    expected=item["expected"],
                    tokenizer=tokenhash,
                    context=digest(
                        [family, s["digest"], order, "native-48", rec["pause"]]
                    ),
                    rubric=digest(
                        [item, sha(r / "wsp_review.py"), sha(r / "wsp_proof.py")]
                    ),
                    answer=rec["answer"],
                    stop=stop,
                    free=True,
                    **assess(item, rec["answer"], stop),
                )
                rows.append(row)
            nodes.append(
                dict(
                    name=name,
                    parent=names[j - 1] if j else None,
                    identity=sha(log / "config.json"),
                    source=sha(log / "raw.jsonl"),
                    rows=rows,
                )
            )
            mapping[name] = {z["id"]: z for z in rows}
        result = trace(nodes)
        save(out / ("runs" + str(order) + ".json"), nodes)
        save(out / ("edges" + str(order) + ".json"), result)
        rep.append(result)
        data.append(mapping)
    totals = []
    illustrations = []
    for j, new in enumerate(names[1:]):
        old = names[j]
        edges = [{e["id"]: e for e in p[j + 1]["events"]} for p in rep]
        counts = dict(
            gain=0, loss=0, kept=0, unresolved=0, review=0, unstable=0, unchanged=0
        )
        for k, l in data[0][old].items():
            pairs = [[d[old][k], d[new][k]] for d in data]
            check(
                all(
                    p[0]["prompt_ids"] == l["prompt_ids"]
                    and p[0]["expected"] == l["expected"]
                    for p in pairs
                ),
                "order mix",
            )
            if not any(k in row for row in edges):
                counts["unchanged"] += 1
                continue
            stable = all(
                [(v["ids"], v["ok"], v["stop"]) for v in p]
                == [(v["ids"], v["ok"], v["stop"]) for v in pairs[0]]
                for p in pairs
            )
            kind = edges[0][k]["verdict"] if stable else "unstable"
            counts[kind] += 1
            illustrations.append(
                dict(
                    key=k,
                    old=old,
                    new=new,
                    kind=kind,
                    prompt=l["prompt"],
                    expected=l["expected"],
                    pairs=[
                        dict(
                            edge=e.get(k),
                            answers=[
                                {
                                    z: v[z]
                                    for z in (
                                        "answer",
                                        "ok",
                                        "strict",
                                        "ids",
                                        "pieces",
                                        "reason",
                                        "stop",
                                    )
                                }
                                for v in p
                            ],
                        )
                        for e, p in zip(edges, pairs)
                    ],
                )
            )
        totals.append(
            dict(
                old=old,
                new=new,
                counts=counts,
                correct=[[p[j]["correct"], p[j + 1]["correct"]] for p in rep],
                n=rep[0][0]["total"],
            )
        )
    print(out.name, totals, flush=True)
    save(out / "summary.json", dict(family=family, totals=totals, events=illustrations))


def run(out):
    r = Path(os.environ["CHAIN_REPAIR"])
    rt = registry(r)
    out.mkdir(exist_ok=False)
    q = ["orig", "full", REPAIR]
    clock = [["3", "ink20", "wall", 0, 1], ["3", "ink20", None, 0, 1]]
    jobs = [
        (
            "qwen",
            "blindtest",
            ["heldout", "heldrev"],
            ["Original", "C7", "14 switches"],
            [q, q],
        ),
        (
            "inkling",
            "slow",
            ["slowdirect", "slowreverse"],
            ["Wall", "Logical 20 ms"],
            [clock, clock],
        ),
        (
            "inkweights",
            "twenty",
            ["twentylive", "twentylive"],
            ["Original", "Edited"],
            [[[k, "ink20", None, 0, i] for k in ("0", "3")] for i in [0, 1]],
        ),
    ]
    for name, label, folders, names, profiles in jobs:
        sub = out / name
        sub.mkdir()
        panel(sub, r, rt, label, folders, names, profiles)


if __name__ == "__main__":
    run(Path(sys.argv[1]))
