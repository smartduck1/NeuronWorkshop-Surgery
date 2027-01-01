"""Paired function synthesis benchmark. Inputs and oracles are withheld until after free generation."""

from pathlib import Path
import sys
from code_checks import tasks
from collect import build_panel
from live_results import write_evidence, show
from repair import loadrun, causal, directions
from wsp_q4_trace import check, read, save, sha
from wsp_chaintrace import digest
from visual_report import render


def run(model, files, dest, seed=119802, diagnose=True, suite="both"):
    deck = tasks(seed, suite)
    dest.mkdir(parents=True, exist_ok=False)
    check(1 <= len(files) <= 2, "expected one or two proposals")
    names = ["base", "donor", "proposal", "controller"][: 2 + len(files)]
    save(
        dest / "plan.json",
        dict(
            deck=deck,
            passes=2,
            budget=112,
            seed=seed,
            suite=suite,
            proposals=[sha(p) for p in files],
        ),
    )
    if model == "qwen":
        from q_native import QSession as Engine, packed
    else:
        from ink_native import InkSession as Engine, base, edit
    with Engine(dest / "run") as b:
        if model == "qwen":
            values = [
                packed(b.weights.old),
                packed(b.weights.new),
                *[b.weights.load(p) for p in files],
            ]
            ids = [x[0] for x in values]
        else:
            values = [base, edit, *files]
            ids = [b.weights.pack(s)[0] for s in values]
        check(len(set(ids)) == len(values), "duplicate code proposal")
        specs = dict(zip(names, values))
        masks = dict(zip(names, ids))
        first = {n: {} for n in names}
        save(dest / "masks.json", masks)
        for j in range(2):
            for k in list(deck)[:: 1 if j == 0 else -1]:
                offset = list(deck).index(k) % len(names)
                cycle = names[offset:] + names[:offset]
                for n in cycle[:: 1 if j == 0 else -1]:
                    row = b.run(deck[k], specs[n], f"functions.{n}.{j}", limit=112)[0]
                    check(
                        row["free"] and row.get("profile", row["mask"]) == masks[n],
                        "invalid live identity",
                    )
                    if j == 0:
                        first[n][k] = row
                    print(j, k, n, row["passed"], row["stop"], flush=True)
        # Counterfactuals run only when there is a confirmed pass/fail transition.
        for which in names[2:]:
            effects = []
            if diagnose:
                for before in ["base", "donor"]:
                    pairs = directions(deck, first[before], first[which])
                    lost = [k for k, (_, _, ok) in pairs.items() if ok]
                    if lost:
                        subset = {k: deck[k] for k in lost}
                        effects = causal(
                            b,
                            subset,
                            first[before],
                            first[which],
                            specs[before],
                            specs[which],
                            model == "inkling",
                        )
                        for z in effects:
                            z["profiles"] = [before, which]
                        break
            save(dest / (which + "-causes.json"), effects)
    for which in names[2:]:
        raw = evidence(model, dest, which)
        result = write_evidence(dest / (which + ".json.gz"), raw)
        render([result], dest / (which + ".html"))
        show(result)


def evidence(model, dest, which):
    plan = read(dest / "plan.json")
    cfg = read(dest / "run/config.json")
    deck = plan["deck"]
    check(
        digest(deck) == digest(tasks(plan["seed"], plan.get("suite", "core"))),
        "changed hidden suite",
    )
    order = read(dest / "masks.json")
    data = loadrun(dest / "run")
    rows = {}
    for tag, n in zip(["base", "donor", "proposal"], ["base", "donor", which]):
        rows[tag] = [
            [r for r in data if r["tag"] == f"functions.{n}.{j}"] for j in range(2)
        ]
        check(
            all(
                r.get("profile", r["mask"]) == order[n]
                for phase in rows[tag]
                for r in phase
            ),
            "wrong code profile",
        )
    result = build_panel(
        model,
        deck,
        rows,
        cfg["tokenizer"],
        digest([cfg, 112, "function", plan["seed"]]),
    )
    source = dict(
        proposal=plan["proposals"][0 if which == "proposal" else 1],
        masks=order,
        engine=cfg["engine"],
        reference=sha(dest / "run/complete.json"),
        variant=which,
        seed=plan["seed"],
    )
    return dict(
        version=1,
        model=model,
        source=source,
        panels={"functions": result},
        causes=read(dest / (which + "-causes.json")),
    )


if __name__ == "__main__":
    run(sys.argv[1], [Path(x).resolve() for x in sys.argv[3:]], Path(sys.argv[2]))
